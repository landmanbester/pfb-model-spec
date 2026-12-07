"""Tests for the .mds spec registry and one-way upgrade path."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_array_equal

from pfb_model_spec import __version__
from pfb_model_spec.utils import spec as spec_module
from pfb_model_spec.utils.spec import LEGACY_SPEC, SPEC_VERSION, open_mds, spec_of, upgrade
from tests._genesis import COEFFS, LOC_X, LOC_Y, genesis_dataset
from tests._spec_0_1 import spec_0_1_dataset


def _minor(version: str) -> tuple[int, int]:
    major, minor = version.split(".")[:2]
    return int(major), int(minor)


def test_spec_version_is_not_behind_the_package():
    """Bumping the package to a new minor needs a new spec step (even a no-op one)."""
    assert _minor(SPEC_VERSION) >= _minor(__version__)


def test_upgrade_genesis_gives_the_current_schema():
    up = upgrade(genesis_dataset())
    assert spec_of(up) == SPEC_VERSION == "0.2"
    assert up.coefficients.dims == ("stokes", "par", "comps")
    assert_array_equal(up.coefficients.values, COEFFS[None])
    assert list(up.stokes.values) == ["I"]
    assert up.location_x.dims == ("comps",) and up.location_y.dims == ("comps",)
    # stored pixel indices are untouched: the (Y, X) change is render-order only
    assert_array_equal(up.location_x.values, LOC_X)
    assert_array_equal(up.location_y.values, LOC_Y)
    assert up.attrs["writer-version"] == "0.0.3"
    assert "pfb-imaging-version" not in up.attrs
    assert "stokes" not in up.attrs


def test_upgrade_keeps_every_other_attr():
    g = genesis_dataset()
    up = upgrade(g)
    moved = {"spec", "stokes", "pfb-imaging-version"}
    for key, value in g.attrs.items():
        if key not in moved:
            assert up.attrs[key] == value, key


def test_upgrade_does_not_mutate_its_input():
    g = genesis_dataset()
    before = dict(g.attrs)
    upgrade(g)
    assert g.attrs == before
    assert g.coefficients.dims == ("par", "comps")


def test_missing_spec_attr_means_genesis():
    g = genesis_dataset(spec=None)
    assert spec_of(g) == LEGACY_SPEC
    assert spec_of(upgrade(g)) == SPEC_VERSION


def test_missing_version_attr_still_upgrades():
    up = upgrade(genesis_dataset(**{"pfb-imaging-version": None}))
    assert up.attrs["writer-version"] == "unknown"


def test_multi_stokes_genesis_is_rejected():
    with pytest.raises(ValueError, match="single Stokes"):
        upgrade(genesis_dataset(stokes="IQ"))


def test_unknown_spec_is_rejected():
    with pytest.raises(ValueError, match="Unknown .mds spec 'exodus'"):
        upgrade(genesis_dataset(spec="exodus"))


def test_newer_spec_asks_for_a_newer_package():
    with pytest.raises(ValueError, match=r"needs pfb-model-spec >= 9\.9"):
        upgrade(genesis_dataset(spec="9.9"))


def test_upgrade_of_current_spec_is_a_no_op():
    up = upgrade(genesis_dataset())
    assert upgrade(up) is up


def test_open_mds_upgrades_on_read(tmp_path):
    path = tmp_path / "g.mds"
    genesis_dataset().to_zarr(path)
    ds = open_mds(path)
    assert spec_of(ds) == SPEC_VERSION
    assert np.array_equal(ds.coefficients.values, COEFFS[None])


def test_genesis_without_a_stokes_attr_is_rejected_clearly():
    with pytest.raises(ValueError, match="no 'stokes' attr"):
        upgrade(genesis_dataset(stokes=None))


def test_genesis_with_multi_correlation_coefficients_is_rejected_clearly():
    import xarray as xr

    ds = genesis_dataset()
    ds = ds.assign(coefficients=(("corr", "par", "comps"), ds.coefficients.values[None]))
    assert isinstance(ds, xr.Dataset)
    with pytest.raises(ValueError, match="multi-correlation"):
        upgrade(ds)


_WEIGHTING_ATTRS = ("weighting", "robustness", "weight_density")
_PFB_IMAGING_VERSIONS = ("0.0.9rc1", "0.0.9", "0.0.10", "0.0.11")


def _weighting_of(ds: xr.Dataset) -> dict:
    return {k: ds.attrs[k] for k in _WEIGHTING_ATTRS if k in ds.attrs}


def _rest_of(attrs: dict) -> dict:
    return {k: v for k, v in attrs.items() if k != "spec" and k not in _WEIGHTING_ATTRS}


@pytest.mark.parametrize("writer", _PFB_IMAGING_VERSIONS)
def test_upgrade_0_1_infers_a_known_pfb_imaging_writers_default_weighting(writer):
    """Every pfb-imaging release that records its version defaults to natural weighting."""
    old = spec_0_1_dataset(**{"writer-version": writer})
    up = upgrade(old)
    assert spec_of(up) == SPEC_VERSION == "0.2"
    assert _weighting_of(up) == {"weighting": "natural"}
    xr.testing.assert_equal(up, old)  # values, dims and coords
    assert _rest_of(up.attrs) == _rest_of(old.attrs)
    # the input is not mutated
    assert old.attrs["spec"] == "0.1" and not _weighting_of(old)


def test_upgrade_0_1_maps_a_briggs_default(monkeypatch):
    """A row with a default robustness writes Briggs, that robustness and its density."""
    monkeypatch.setitem(spec_module._PFB_IMAGING_DEFAULT_WEIGHTING, "9.9.9", (-0.3, "weights"))
    up = upgrade(spec_0_1_dataset(**{"writer-version": "9.9.9"}))
    assert _weighting_of(up) == {"weighting": "briggs", "robustness": -0.3, "weight_density": "weights"}
    assert type(up.attrs["robustness"]) is float


@pytest.mark.parametrize(
    "writer",
    [
        "0.1.1rc1",  # pfb-model-spec's model2comps (the fixture's default)
        "0.1.0",
        "0.0.3",  # pfb-model-spec 0.0.3's model2comps, written as pfb-imaging-version
        "0.0.8",  # no pfb-imaging release before 0.0.9rc1 recorded a version
        "unknown",
        "test",
        None,
    ],
)
def test_upgrade_0_1_leaves_an_unknown_writers_weighting_unknown(writer):
    old = spec_0_1_dataset(**{"writer-version": writer})
    up = upgrade(old)
    assert spec_of(up) == SPEC_VERSION
    assert not _weighting_of(up)
    xr.testing.assert_equal(up, old)
    assert _rest_of(up.attrs) == _rest_of(old.attrs)


@pytest.mark.parametrize(
    "existing",
    [
        {"weighting": "briggs", "robustness": 0.5, "weight_density": "counts"},
        {"weighting": "natural"},
        {"robustness": 1.0},  # malformed, but not this step's to rewrite
    ],
)
def test_upgrade_0_1_leaves_an_existing_weighting_alone(existing):
    old = spec_0_1_dataset(**{"writer-version": "0.0.11", **existing})
    up = upgrade(old)
    assert spec_of(up) == SPEC_VERSION
    assert _weighting_of(up) == existing


def test_open_mds_upgrades_a_0_1_store_on_read(tmp_path):
    path = tmp_path / "old.mds"
    spec_0_1_dataset(**{"writer-version": "0.0.11"}).to_zarr(path)
    ds = open_mds(path)
    assert spec_of(ds) == SPEC_VERSION
    assert _weighting_of(ds) == {"weighting": "natural"}
    assert ds.attrs["flux_scale"] == "intrinsic"
    assert_array_equal(ds.coefficients.values, COEFFS[None])
    assert_array_equal(ds.weights.values, spec_0_1_dataset().weights.values)
    # the store itself is untouched
    assert "weighting" not in xr.open_zarr(path, chunks=None).attrs


@pytest.mark.parametrize(
    "version, expected",
    [
        ("0.0.11", {"weighting": "natural"}),  # pfb-imaging 0.0.11's deconv/kclean/sara/model2comps
        ("0.0.3", {}),  # the fixture default: pfb-model-spec 0.0.3's model2comps
        (None, {}),  # pfb-imaging <= 0.0.8 recorded no version
    ],
)
def test_genesis_upgrades_through_0_1_to_the_current_spec(version, expected):
    up = upgrade(genesis_dataset(**{"pfb-imaging-version": version}))
    assert spec_of(up) == SPEC_VERSION
    assert _weighting_of(up) == expected
