import pytest
import yaml
from hyrax_seldon import _seldon
from hyrax_seldon.settings import NotSupportedError, SeldonSettings
from seldon_fixtures import LSST_BANDS, TARGET_CONFIG


def _write_run_config(tmp_path, run_config_path, edit):
    """Copy the synthetic run config with ``edit(config)`` applied, and return its path."""
    with open(run_config_path) as f:
        config = yaml.safe_load(f)
    edit(config)
    path = tmp_path / "hparams.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(config, f)
    return path


def test_reads_run_config(seldon_config):
    """Settings come from the run config's dataset.config and flux_stats."""
    settings = SeldonSettings.from_config(seldon_config)

    assert settings.min_points == 8
    assert len(settings.class_names) == 10
    assert settings.model_params["name"] == "ModularSELDONModel"


def test_data_module_is_the_runs(seldon_config):
    """The data module is configured from the run config, keeping the run's statistics."""
    settings = SeldonSettings.from_config(seldon_config)
    dataset_config = settings.run_config["dataset"]["config"]
    data_module = settings.data_module

    assert type(data_module).__name__ == "FlexibleLightCurveDataLoader"
    assert data_module.flux_stats == dataset_config["flux_stats"]
    assert data_module.band_weights == dataset_config["band_weights"]
    assert data_module.max_points == 256
    assert data_module.kwargs["max_length"] == 384
    assert data_module.manager is None
    # The data module is built once per run config.
    assert SeldonSettings.from_config(seldon_config).data_module is data_module


def test_lsst_band_indices(seldon_config):
    """The band index map is SELDON's, built from the run config's band names."""
    settings = SeldonSettings.from_config(seldon_config)

    assert {band: settings.band_index_map[band] for band in LSST_BANDS} == {
        "u": 23,
        "g": 20,
        "r": 22,
        "i": 21,
        "z": 25,
        "y": 24,
    }


def test_transmission_paths_resolved_to_installed_files():
    """Cluster paths in a run config point at the installed TAE/data files."""
    data_dir = _seldon.tae_data_dir()
    name = next(data_dir.iterdir()).name

    resolved = _seldon.resolve_transmission_paths({"a": [{"filedict": {"u": f"/cluster/{name}"}}]})
    assert resolved == {"a": [{"filedict": {"u": str(data_dir / name)}}]}


def test_seldon_config_required(model_config):
    """seldon_config = false is an error that says what to set."""
    with pytest.raises(ValueError, match="seldon_config"):
        SeldonSettings.from_config({"model": {"HyraxSeldon": model_config}})


def test_plain_repo_yaml_rejected(model_config):
    """A repo yaml has no dataset statistics, so it is not a run config."""
    from pathlib import Path

    import TAE

    model_config["seldon_config"] = str(Path(TAE.__file__).parent / "configs" / TARGET_CONFIG)
    with pytest.raises(ValueError, match="flux_stats"):
        SeldonSettings.from_config({"model": {"HyraxSeldon": model_config}})


@pytest.mark.parametrize(
    "key, value",
    [
        ("include_meta_data", False),
        ("t_max", "infer"),
        ("time_normalization", "minmax"),
        ("mode", "pickle"),
        ("zero_non_detections", True),
        ("gumbel_transform", True),
        ("convert_bands_to_sncosmo_from_filename", True),
    ],
)
def test_unsupported_settings_rejected(tmp_path, run_config_path, model_config, key, value):
    """Unsupported SELDON settings raise an error naming the key and value."""

    def edit(config):
        config["dataset"]["config"][key] = value

    model_config["seldon_config"] = str(_write_run_config(tmp_path, run_config_path, edit))
    with pytest.raises(NotSupportedError, match=f"dataset.config.{key} = {value!r}"):
        SeldonSettings.from_config({"model": {"HyraxSeldon": model_config}})


def test_unsupported_model_rejected(tmp_path, run_config_path, model_config):
    """Only ModularSELDONModel is supported."""

    def edit(config):
        config["model_params"]["name"] = "SELDONDictModel"

    model_config["seldon_config"] = str(_write_run_config(tmp_path, run_config_path, edit))
    with pytest.raises(NotSupportedError, match="model_params.name = 'SELDONDictModel'"):
        SeldonSettings.from_config({"model": {"HyraxSeldon": model_config}})


def test_unsupported_data_module_rejected(tmp_path, run_config_path, model_config):
    """Only FlexibleLightCurveDataLoader is supported."""

    def edit(config):
        config["dataset"]["name"] = "SNDataModuleParquet"

    model_config["seldon_config"] = str(_write_run_config(tmp_path, run_config_path, edit))
    with pytest.raises(NotSupportedError, match="dataset.name = 'SNDataModuleParquet'"):
        SeldonSettings.from_config({"model": {"HyraxSeldon": model_config}})


def test_run_config_without_band_weights_rejected(tmp_path, run_config_path, model_config):
    """SELDON's preprocessor needs the run's band weights."""

    def edit(config):
        del config["dataset"]["config"]["band_weights"]

    model_config["seldon_config"] = str(_write_run_config(tmp_path, run_config_path, edit))
    with pytest.raises(ValueError, match="band_weights"):
        SeldonSettings.from_config({"model": {"HyraxSeldon": model_config}})
