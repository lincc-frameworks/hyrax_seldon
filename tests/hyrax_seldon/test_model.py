import copy
import logging
import shutil

import numpy as np
import pytest
import torch
import yaml
from hyrax_seldon.models.seldon import SELDON_CONFIG_FILENAME, HyraxSeldon
from seldon_fixtures import collate_light_curves, prepare_inputs, random_light_curve

DETERMINISTIC_KEYS = ["reconstructed", "error", "z_mean", "z_sigma", "z", "memory", "class_emb"]
STOCHASTIC_KEYS = ["z_sample"]
PARAMETER_KEYS = ["offset", "amplitude", "redshift"]

#: How far outputs on the runtime's device may be from SELDON's on the CPU, as a fraction of
#: the reference's largest magnitude. CPU and GPU kernels round differently; the test asks
#: for the same model, not bit-identical arithmetic.
DEVICE_MARGIN = 0.02


@pytest.fixture
def model(hyrax_config, seldon_checkpoint):
    """HyraxSeldon with the synthetic run's checkpoint loaded, in eval mode.

    Hyrax's loader puts the model on the runtime's device (CUDA or MPS when available), so
    these tests cover the device code paths.
    """
    model = HyraxSeldon(config=hyrax_config)
    model.load(seldon_checkpoint)
    return model.eval()


def _device(model):
    return next(model.parameters()).device


def _checkpoint_state_dict(checkpoint_path):
    """The Lightning checkpoint's weights, as SELDON saved them."""
    return torch.load(checkpoint_path, map_location="cpu", weights_only=True)["state_dict"]


def _light_curves(lengths, seed=0, detected_fractions=None):
    rng = np.random.default_rng(seed)
    detected_fractions = detected_fractions or [0.9] * len(lengths)
    pairs = zip(lengths, detected_fractions, strict=True)
    return [random_light_curve(rng, n, fraction) for n, fraction in pairs]


@pytest.fixture
def batch(model, hyrax_config):
    """Prepared model inputs for light curves of several lengths, the last with few detections.

    The inputs are on the model's device, as Hyrax places them.
    """
    light_curves = _light_curves([150, 600, 70, 40], detected_fractions=[0.9, 0.9, 0.9, 0.1])
    prepared = prepare_inputs(collate_light_curves(light_curves), hyrax_config)
    return {key: torch.from_numpy(value).to(_device(model)) for key, value in prepared.items()}


def _cpu(batch):
    return {key: value.cpu() for key, value in batch.items()}


@pytest.fixture
def seldon_model(model, seldon_checkpoint):
    """The reference: the checkpoint loaded into SELDON's model built with SELDON's factory, on the CPU."""
    from TAE.models.factory import get_module

    params = copy.deepcopy(model.settings.model_params)
    seldon_model = get_module(params["name"], params["config"])
    for module in seldon_model.modules():
        module._compiled_call_impl = None
    # SELDON's Lightning experiment holds the model as `model`.
    state_dict = {
        key.removeprefix("model."): value for key, value in _checkpoint_state_dict(seldon_checkpoint).items()
    }
    seldon_model.load_state_dict(state_dict, strict=True)
    return seldon_model.eval()


def test_checkpoint_has_seldon_lightning_layout(seldon_checkpoint):
    """The synthetic run's checkpoint is weights only, every key under SELDON's `model`."""
    checkpoint = torch.load(seldon_checkpoint, map_location="cpu", weights_only=True)

    assert "hyper_parameters" not in checkpoint
    assert len(checkpoint["state_dict"]) == 172
    assert all(key.startswith("model.") for key in checkpoint["state_dict"])


def test_load_lightning_checkpoint(hyrax_config, seldon_checkpoint):
    """Hyrax's load path restores a SELDON Lightning checkpoint's weights exactly."""
    model = HyraxSeldon(config=hyrax_config)
    model.load(seldon_checkpoint)

    original = _checkpoint_state_dict(seldon_checkpoint)
    assert model.state_dict().keys() == original.keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value.cpu(), original[key]), key


def _copy_run_dir(seldon_run_dir, tmp_path):
    """Copy the synthetic run directory, and return the copy's checkpoint."""
    run_dir = tmp_path / "run"
    shutil.copytree(seldon_run_dir, run_dir)
    (checkpoint,) = (run_dir / "checkpoints").glob("*.ckpt")
    return checkpoint


@pytest.mark.parametrize("change", ["missing", "unexpected"])
def test_mismatched_checkpoint_rejected(hyrax_config, seldon_run_dir, tmp_path, change):
    """A checkpoint whose weights do not match the run config's model fails to load."""
    checkpoint_path = _copy_run_dir(seldon_run_dir, tmp_path)
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    if change == "missing":
        checkpoint["state_dict"].pop(next(iter(checkpoint["state_dict"])))
    else:
        checkpoint["state_dict"]["extra.weight"] = torch.zeros(1)
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(RuntimeError, match="Missing key|Unexpected key"):
        HyraxSeldon(config=hyrax_config).load(checkpoint_path)


def test_load_checkpoint_warns_on_different_run_config(hyrax_config, seldon_run_dir, tmp_path, caplog):
    """A checkpoint whose run's hparams.yaml differs from the run config in use warns."""
    checkpoint_path = _copy_run_dir(seldon_run_dir, tmp_path)
    hparams = checkpoint_path.parent.parent / "hparams.yaml"
    config = yaml.safe_load(hparams.read_text())
    config["dataset"]["config"]["flux_stats"]["max"] *= 2
    hparams.write_text(yaml.safe_dump(config))

    with caplog.at_level(logging.WARNING, logger="hyrax_seldon.models.seldon"):
        HyraxSeldon(config=hyrax_config).load(checkpoint_path)

    assert str(hparams) in caplog.text


def test_load_checkpoint_does_not_warn_on_its_own_run_config(hyrax_config, seldon_checkpoint, caplog):
    """Loading a run's checkpoint with that run's hparams.yaml does not warn."""
    with caplog.at_level(logging.WARNING, logger="hyrax_seldon.models.seldon"):
        HyraxSeldon(config=hyrax_config).load(seldon_checkpoint)

    assert "run config" not in caplog.text


def _call_seldon(seldon_model, batch):
    """SELDON's own forward(), then its class prediction and decoder, as its experiment calls them."""
    x = batch["x_input"]
    out = seldon_model(
        time_nn=x[..., 0],
        flux_nn=x[..., 1],
        flux_error_nn=x[..., 2],
        band_idx=batch["band_idx"][..., 0],
        detection_flag=x[..., 3].long(),
        mask=batch["pad_mask_part"],
        class_idx=torch.zeros(len(x), dtype=torch.long, device=x.device),  # replaced below
    )
    out["class_idx"] = seldon_model.predict_class(out["memory"])
    out["class_emb"] = seldon_model.compute_class_embedding(out["class_idx"])
    out["reconstructed"], out["error"], out["parameters"] = seldon_model.decode(
        out["z"], batch["time_full"], batch["band_idx_full"]
    )
    return out


def _assert_within_margin(ours, reference, name):
    """Assert ``ours`` is within DEVICE_MARGIN of ``reference``, relative to its largest magnitude."""
    difference = (ours.cpu() - reference).abs().max()
    scale = reference.abs().max()
    assert difference <= DEVICE_MARGIN * scale, f"{name}: max difference {difference} vs scale {scale}"


def test_infer_batch_matches_seldon(model, seldon_model, batch):
    """Every deterministic output matches SELDON's model called directly on the CPU."""
    with torch.no_grad():
        ours = model.infer_batch(batch)
        reference = _call_seldon(seldon_model, _cpu(batch))

    for key in DETERMINISTIC_KEYS:
        _assert_within_margin(ours[key], reference[key], key)
    for key in PARAMETER_KEYS:
        _assert_within_margin(ours[f"parameters_{key}"], reference["parameters"][key], key)
    assert torch.equal(ours["class_idx"].cpu(), reference["class_idx"])


def test_stochastic_outputs_match_seldon_under_the_same_seed(model, seldon_model, batch):
    """z_sample is passed through as SELDON draws it.

    Random draws from one seed differ between devices, so the reference runs on the model's
    device here.
    """
    seldon_model = copy.deepcopy(seldon_model).to(_device(model))
    with torch.no_grad():
        torch.manual_seed(7)
        ours = model.infer_batch(batch)
        torch.manual_seed(7)
        reference = _call_seldon(seldon_model, batch)

    for key in STOCHASTIC_KEYS:
        assert torch.equal(ours[key], reference[key]), key


def test_output_keys_and_fixed_shapes(model, batch):
    """Every output key is present with a fixed per-row shape."""
    with torch.no_grad():
        out = model.infer_batch(batch)

    expected = {
        "reconstructed": (384,),
        "error": (384,),
        "z_mean": (6,),
        "z_sigma": (6,),
        "z_sample": (6,),
        "z": (6,),
        "memory": (256,),
        "parameters_offset": (),
        "parameters_amplitude": (),
        "parameters_redshift": (),
        "class_idx": (),
        "class_emb": (32,),
        "pad_mask_full": (384,),
        "short_lightcurve": (),
    }
    assert {key: tuple(value.shape[1:]) for key, value in out.items()} == expected
    assert all(value.shape[0] == 4 for value in out.values())


def test_short_lightcurve_flag(model, batch):
    """Light curves with fewer than min_points detections, by SELDON's count, are flagged."""
    with torch.no_grad():
        out = model.infer_batch(batch)

    assert out["short_lightcurve"].tolist() == (batch["n_detections"] < 8).tolist()
    assert out["short_lightcurve"].tolist() == [False, False, False, True]


def test_pad_mask_full_passed_through(model, batch):
    """pad_mask_full marks which per-point outputs are real points."""
    with torch.no_grad():
        out = model.infer_batch(batch)

    assert torch.equal(out["pad_mask_full"], batch["pad_mask_full"])
    assert out["pad_mask_full"].sum(dim=1).tolist() == [150, 384, 70, 40]


def test_save_load_round_trip(model, hyrax_config, batch, tmp_path):
    """Saved weights reload into an identical model, with the run config saved beside them."""
    model.save(tmp_path / "weights.pth")

    assert (tmp_path / "prepare_inputs.py").exists()
    assert (tmp_path / SELDON_CONFIG_FILENAME).read_bytes() == model.settings.seldon_config_path.read_bytes()

    reloaded = HyraxSeldon(config=hyrax_config)
    reloaded.load(tmp_path / "weights.pth")
    reloaded.eval()

    with torch.no_grad():
        first = model.infer_batch(batch)
        second = reloaded.infer_batch(batch)
    for key in DETERMINISTIC_KEYS:
        assert torch.equal(first[key], second[key]), key


def test_load_warns_on_different_run_config(model, hyrax_config, tmp_path, caplog):
    """Loading weights saved with a different run config warns, naming the saved config."""
    model.save(tmp_path / "weights.pth")
    saved = tmp_path / SELDON_CONFIG_FILENAME
    config = yaml.safe_load(saved.read_text())
    config["dataset"]["config"]["flux_stats"]["max"] *= 2
    saved.write_text(yaml.safe_dump(config))

    with caplog.at_level(logging.WARNING, logger="hyrax_seldon.models.seldon"):
        HyraxSeldon(config=hyrax_config).load(tmp_path / "weights.pth")

    assert str(saved) in caplog.text


def test_load_does_not_warn_on_same_run_config(model, hyrax_config, tmp_path, caplog):
    """A byte-for-byte copy of the run config in use is not a mismatch."""
    model.save(tmp_path / "weights.pth")

    with caplog.at_level(logging.WARNING, logger="hyrax_seldon.models.seldon"):
        HyraxSeldon(config=hyrax_config).load(tmp_path / "weights.pth")

    assert "differs" not in caplog.text


def test_train_batch_not_supported(model, batch):
    """Training is not supported yet."""
    with pytest.raises(NotImplementedError, match="training"):
        model.train_batch(batch)


def test_prepare_inputs_uses_run_context(hyrax_config):
    """prepare_inputs reads the config from Hyrax's run context, as verbs provide it."""
    from hyrax.context import run_context

    raw = collate_light_curves(_light_curves([40]))
    with run_context("infer", config=hyrax_config):
        prepared = HyraxSeldon.prepare_inputs({"data": raw, "object_id": np.array(["a"])})

    assert prepared["x_input"].shape == (1, 256, 4)


def test_compile_neutralized(hyrax_config, capsys):
    """The model runs eagerly by default, and SELDON's construction prints do not leak out."""
    model = HyraxSeldon(config=hyrax_config)
    assert all(module._compiled_call_impl is None for module in model.modules())
    assert capsys.readouterr().out == ""
