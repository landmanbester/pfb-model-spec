"""Synthetic, self-contained tests of pfb_model_spec.utils.io (spec 0.2)."""

from typing import Any

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from pfb_model_spec.utils.io import build_mds_dataset, model_to_ds
from pfb_model_spec.utils.modelspec import model_from_mds
from pfb_model_spec.utils.spec import SPEC_VERSION, open_mds, upgrade
from tests._genesis import genesis_dataset
from tests._spec_0_1 import spec_0_1_dataset
from tests._synth import gaussian2d, give_edges


def _schema(ds: xr.Dataset):
    return (
        {k: v.dims for k, v in ds.data_vars.items()},
        {k: v.dims for k, v in ds.coords.items()},
        sorted(ds.attrs),
    )


def _cube_yx(freq, nx, ny, nsource=10, seed=420):
    """Multi-Gaussian power-law cube, built x-major and returned (nchan, ny, nx)."""
    rng = np.random.default_rng(seed)
    freq0 = float(freq.mean())
    model = np.zeros((freq.size, nx, ny))
    border = max(int(0.15 * nx), int(0.15 * ny))
    xs = rng.integers(border, nx - border, nsource)
    ys = rng.integers(border, ny - border, nsource)
    alpha = -0.7 + 0.1 * rng.standard_normal(nsource)
    ref_flux = 1.0 + np.exp(rng.standard_normal(nsource))
    ex = rng.integers(3, int(0.1 * nx) + 3, nsource)
    ey = rng.integers(3, int(0.1 * ny) + 3, nsource)
    pas = rng.random(nsource) * 180
    xin, yin = np.meshgrid(-(nx / 2) + np.arange(nx), -(ny / 2) + np.arange(ny), indexing="ij")
    for i in range(nsource):
        gauss = gaussian2d(xin, yin, gausspar=(max(ex[i], ey[i]), min(ex[i], ey[i]), pas[i]))
        mx, my, gx, gy = give_edges(xs[i], ys[i], nx, ny, nx, ny)
        model[:, mx, my] += (ref_flux[i] * (freq / freq0) ** alpha[i])[:, None, None] * gauss[None, gx, gy]
    return model.transpose(0, 2, 1)


def test_model_to_ds_roundtrip(tmp_path):
    nchan, nx, ny = 8, 64, 48
    freq = np.linspace(1.0e9, 2.0e9, nchan)
    cell_rad = np.deg2rad(2.5 / 3600.0)
    model_i = _cube_yx(freq, nx, ny)
    model = np.stack([model_i, 0.1 * model_i], axis=1)  # (nchan, 2, ny, nx)
    time = np.array([0.0])
    mds_name = str(tmp_path / "test.mds")

    # nbasisf == nband and ntime == 1 make the Legendre fit exact
    new_model = model_to_ds(
        time,
        freq,
        np.ones(nchan, dtype=bool),
        model,
        np.ones((nchan, 2)),
        mds_name,
        cell_rad,
        nx,
        ny,
        0.0,
        0.0,
        False,
        False,
        False,
        (0.1, -0.2),
        ["I", "V"],
        "test-version",
        nbasisf=nchan,
        sigmasq=0.0,
    )
    assert new_model.shape == model.shape
    mask = model != 0
    assert_allclose(new_model[mask], model[mask], atol=1e-8)

    mds = xr.open_zarr(mds_name, chunks=None)
    assert mds.attrs["spec"] == SPEC_VERSION
    assert mds.coefficients.dims == ("stokes", "par", "comps")
    assert list(mds.stokes.values) == ["I", "V"]
    assert "stokes" not in mds.attrs
    assert mds.attrs["writer-version"] == "test-version"
    assert mds.attrs["npix_x"] == nx and mds.attrs["npix_y"] == ny
    assert mds.attrs["cell_rad_x"] == cell_rad
    assert_allclose(mds.freqs.values, freq)
    assert_allclose(mds.times.values, time)


def test_model_to_ds_rerenders_unfitted_bands(tmp_path):
    """Bands outside fsel are still rendered from the fit."""
    nchan, nx, ny = 4, 32, 24
    freq = np.linspace(1.0e9, 1.3e9, nchan)
    model = np.zeros((nchan, 1, ny, nx))
    model[:, 0, 5, 20] = 1.0  # flat spectrum
    fsel = np.array([True, True, False, True])
    out = model_to_ds(
        np.array([0.0]),
        freq,
        fsel,
        model,
        np.ones((nchan, 1)),
        str(tmp_path / "m.mds"),
        1e-5,
        nx,
        ny,
        0.0,
        0.0,
        False,
        False,
        False,
        (0.0, 0.0),
        ["I"],
        "v",
        sigmasq=0.0,
    )
    assert_allclose(out[:, 0, 5, 20], 1.0, atol=1e-10)


def test_build_mds_dataset_matches_the_upgraded_genesis_schema():
    """The writer and the genesis upgrade step must produce the same schema."""
    up = upgrade(genesis_dataset())
    built = build_mds_dataset(
        up.coefficients.values,
        up.location_y.values,
        up.location_x.values,
        up.attrs["parametrisation"],
        list(up.params.values),
        up.attrs["texpr"],
        up.attrs["fexpr"],
        up.times.values,
        up.freqs.values,
        up.attrs["cell_rad_x"],
        up.attrs["npix_x"],
        up.attrs["npix_y"],
        up.attrs["center_x"],
        up.attrs["center_y"],
        up.attrs["flip_u"],
        up.attrs["flip_v"],
        up.attrs["flip_w"],
        (up.attrs["ra"], up.attrs["dec"]),
        list(up.stokes.values),
        "0.0.3",
    )
    assert _schema(built) == _schema(up)
    assert built.attrs == up.attrs
    assert_allclose(built.coefficients.values, up.coefficients.values)


def test_build_mds_dataset_rejects_a_stokes_length_mismatch():
    with pytest.raises(ValueError, match="stokes"):
        build_mds_dataset(
            np.zeros((2, 1, 1)),
            np.array([0]),
            np.array([0]),
            "t0",
            ["t0"],
            "t",
            "f",
            np.array([0.0]),
            np.array([1.0e9]),
            1e-5,
            4,
            4,
            0.0,
            0.0,
            False,
            False,
            False,
            (0.0, 0.0),
            ["I"],
            "v",
        )


def test_model_to_ds_rejects_a_transposed_model(tmp_path):
    nband, nx, ny = 2, 16, 12
    freq = np.linspace(1.0e9, 2.0e9, nband)
    wrong = np.zeros((nband, 1, nx, ny))  # (nband, nstokes, nx, ny): transposed, non-square
    with pytest.raises(ValueError, match=r"\(nband, nstokes, ny, nx\)"):
        model_to_ds(
            np.array([0.0]),
            freq,
            np.ones(nband, dtype=bool),
            wrong,
            np.ones((nband, 1)),
            str(tmp_path / "x.mds"),
            1e-5,
            nx,
            ny,
            0.0,
            0.0,
            False,
            True,
            False,
            (0.0, 0.0),
            ["I"],
            "test",
        )


def _tiny_args(nband=3, ny=16, nx=24):
    freq = np.linspace(1.0e9, 1.4e9, nband)
    model = np.zeros((nband, 1, ny, nx))
    model[:, 0, 5, 7] = np.linspace(1.0, 2.0, nband)
    return freq, model


def test_model_to_ds_writes_the_sampling_fields(tmp_path):
    freq, model = _tiny_args()
    fsel = np.array([True, False, True])
    wgt = np.array([[0.5], [0.3], [0.2]])
    fb = np.stack([freq - 1e8, freq + 1e8], axis=1)
    tb = np.array([[10.0, 70.0]])
    name = str(tmp_path / "s.mds")
    model_to_ds(
        np.array([40.0]), freq, fsel, model, wgt, name, 1e-5, 24, 16, 0.0, 0.0,
        False, False, False, (0.1, -0.2), ["I"], "t",
        freq_bounds=fb, time_bounds=tb, flux_scale="intrinsic",
    )  # fmt: skip
    mds = xr.open_zarr(name, chunks=None)
    assert mds.freq_bounds.dims == ("f", "bound")
    assert_allclose(mds.freq_bounds.values, fb)
    assert mds.time_bounds.dims == ("t", "bound")
    assert_allclose(mds.time_bounds.values, tb)
    assert mds.weights.dims == ("stokes", "t", "f")
    # unselected band is explicitly zero
    assert_allclose(mds.weights.values, [[[0.5, 0.0, 0.2]]])
    assert mds.attrs["flux_scale"] == "intrinsic"
    # the default tent fit takes the fitted bands' edges from freq_bounds[fsel]: band 0
    # [0.9, 1.1] GHz has mean 1 and band 2 [1.3, 1.5] GHz mean 2, the unfitted gap splits at
    # 1.2 GHz, and the end values are held beyond the outer edges
    freqs = np.array([0.8, 0.9, 1.0, 1.15, 1.25, 1.4, 1.5, 1.6]) * 1e9
    rendered = model_from_mds(name, freqs)[0, :, 0, 5, 7]
    assert_allclose(rendered, [0.75, 0.75, 1.0, 1.25, 1.75, 2.0, 2.25, 2.25], atol=1e-12)


def test_build_mds_dataset_omits_absent_sampling_fields():
    freq, model = _tiny_args()
    coeffs = np.ones((1, 1, 2))
    ds = build_mds_dataset(
        coeffs, np.array([1, 2]), np.array([3, 4]), "t0", ["t0"], "t", "f",
        np.array([0.0]), freq, 1e-5, 24, 16, 0.0, 0.0, False, False, False,
        (0.0, 0.0), ["I"], "t",
    )  # fmt: skip
    for name in ("freq_bounds", "time_bounds", "weights"):
        assert name not in ds.variables
    assert "flux_scale" not in ds.attrs


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"freq_bounds": np.zeros((2, 2))}, "freq_bounds"),
        ({"time_bounds": np.zeros((1, 3))}, "time_bounds"),
        ({"weights": np.zeros((1, 1, 2))}, "weights"),
        ({"flux_scale": "bogus"}, "flux_scale"),
    ],
)
def test_build_mds_dataset_validates_sampling_fields(kwargs, match):
    freq, _ = _tiny_args()
    with pytest.raises(ValueError, match=match):
        build_mds_dataset(
            np.ones((1, 1, 2)), np.array([1, 2]), np.array([3, 4]), "t0", ["t0"], "t", "f",
            np.array([0.0]), freq, 1e-5, 24, 16, 0.0, 0.0, False, False, False,
            (0.0, 0.0), ["I"], "t", **kwargs,
        )  # fmt: skip


def test_an_empty_model_round_trips(tmp_path):
    from pfb_model_spec.utils.degrid import render_model_region
    from pfb_model_spec.utils.spec import open_mds

    freq, model = _tiny_args()
    model[:] = 0.0
    name = str(tmp_path / "empty.mds")
    out = model_to_ds(
        np.array([0.0]), freq, np.ones(3, bool), model, np.ones((3, 1)), name, 1e-5, 24, 16,
        0.0, 0.0, False, False, False, (0.0, 0.0), ["I"], "t",
    )  # fmt: skip
    assert out.shape == model.shape and not out.any()
    ds = open_mds(name)
    assert ds.sizes["comps"] == 0
    img = render_model_region(ds, time=0.0, freq_out=1.2e9)
    assert img.shape == (1, 16, 24) and not img.any()


def _build_tiny(**kwargs: Any) -> xr.Dataset:
    freq, _ = _tiny_args()
    return build_mds_dataset(
        np.ones((1, 1, 2)), np.array([1, 2]), np.array([3, 4]), "t0", ["t0"], "t", "f",
        np.array([0.0]), freq, 1e-5, 24, 16, 0.0, 0.0, False, False, False,
        (0.0, 0.0), ["I"], "t", **kwargs,
    )  # fmt: skip


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, {}),
        ({"weighting": "natural"}, {"weighting": "natural"}),
        (
            {"weighting": "briggs", "robustness": 0, "weight_density": "counts"},
            {"weighting": "briggs", "robustness": 0.0, "weight_density": "counts"},
        ),
        (
            {"weighting": "briggs", "robustness": -2.0, "weight_density": "weights"},
            {"weighting": "briggs", "robustness": -2.0, "weight_density": "weights"},
        ),
        # legacy defaults: an unnamed Briggs density summed the weights
        (
            {"weighting": "briggs", "robustness": -0.5},
            {"weighting": "briggs", "robustness": -0.5, "weight_density": "weights"},
        ),
        # legacy defaults: a robustness alone means Briggs
        ({"robustness": 0.5}, {"weighting": "briggs", "robustness": 0.5, "weight_density": "weights"}),
        (
            {"robustness": 1.0, "weight_density": "counts"},
            {"weighting": "briggs", "robustness": 1.0, "weight_density": "counts"},
        ),
    ],
)
def test_model_to_ds_round_trips_the_weighting_attrs(tmp_path, kwargs, expected):
    """What is written is what open_mds reads back, legacy defaults filled in; unknown writes nothing."""
    freq, model = _tiny_args()
    name = str(tmp_path / "w.mds")
    model_to_ds(
        np.array([0.0]), freq, np.ones(3, bool), model, np.ones((3, 1)), name, 1e-5, 24, 16,
        0.0, 0.0, False, False, False, (0.0, 0.0), ["I"], "t", **kwargs,
    )  # fmt: skip
    ds = open_mds(name)
    got = {k: ds.attrs[k] for k in ("weighting", "robustness", "weight_density") if k in ds.attrs}
    assert got == expected
    if "robustness" in got:
        assert type(got["robustness"]) is float


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"weighting": "uniform"}, "weighting must be one of"),
        ({"weighting": "briggs", "robustness": 0.0, "weight_density": "bogus"}, "weight_density must be one of"),
        ({"weight_density": "bogus"}, "weight_density must be one of"),
        ({"weighting": "briggs"}, "weighting='briggs', which needs a robustness"),
        ({"weight_density": "counts"}, "weight_density='counts' implies Briggs, which needs a robustness"),
        ({"weighting": "briggs", "robustness": float("nan")}, "robustness must be finite"),
        ({"robustness": float("inf")}, "robustness must be finite"),
        ({"weighting": "natural", "robustness": 0.0}, "robustness contradicts weighting='natural'"),
        ({"weighting": "natural", "weight_density": "counts"}, "weight_density contradicts weighting='natural'"),
    ],
)
def test_build_mds_dataset_validates_the_weighting_fields(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _build_tiny(**kwargs)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"weighting": "briggs", "robustness": "0.5"}, "got str '0.5'"),
        ({"robustness": True}, "got bool True"),
        ({"weighting": "briggs", "robustness": np.bool_(False)}, "got bool np.False_"),
        ({"weighting": "briggs", "robustness": 1 + 0j}, "got complex"),
        ({"weighting": "natural", "robustness": "0"}, "got str '0'"),
    ],
)
def test_build_mds_dataset_requires_a_real_robustness(kwargs, match):
    with pytest.raises(TypeError, match=f"robustness must be an int or a float, {match}"):
        _build_tiny(**kwargs)


@pytest.mark.parametrize("robustness", [1, -2, 0.5, np.float32(0.25), np.int64(1), np.float64(-1.5)])
def test_build_mds_dataset_stores_any_real_robustness_as_a_float(robustness):
    ds = _build_tiny(weighting="briggs", robustness=robustness)
    assert ds.attrs["robustness"] == float(robustness) and type(ds.attrs["robustness"]) is float


def test_model_to_ds_rejects_bad_weighting_before_writing(tmp_path):
    freq, model = _tiny_args()
    name = tmp_path / "never.mds"
    with pytest.raises(ValueError, match="needs a robustness"):
        model_to_ds(
            np.array([0.0]), freq, np.ones(3, bool), model, np.ones((3, 1)), str(name), 1e-5, 24, 16,
            0.0, 0.0, False, False, False, (0.0, 0.0), ["I"], "t", weighting="briggs",
        )  # fmt: skip
    assert not name.exists()


def test_build_mds_dataset_matches_the_upgraded_0_1_schema():
    """A 0.1 store with every optional field upgrades to what the writer builds today."""
    up = upgrade(spec_0_1_dataset())
    built = build_mds_dataset(
        up.coefficients.values, up.location_y.values, up.location_x.values,
        up.attrs["parametrisation"], list(up.params.values), up.attrs["texpr"], up.attrs["fexpr"],
        up.times.values, up.freqs.values, up.attrs["cell_rad_x"], up.attrs["npix_x"],
        up.attrs["npix_y"], up.attrs["center_x"], up.attrs["center_y"], up.attrs["flip_u"],
        up.attrs["flip_v"], up.attrs["flip_w"], (up.attrs["ra"], up.attrs["dec"]),
        list(up.stokes.values), up.attrs["writer-version"],
        freq_bounds=up.freq_bounds.values, time_bounds=up.time_bounds.values,
        weights=up.weights.values, flux_scale=up.attrs["flux_scale"],
    )  # fmt: skip
    assert _schema(built) == _schema(up)
    assert built.attrs == up.attrs
