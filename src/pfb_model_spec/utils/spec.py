"""`.mds` spec versions and the one-way upgrade path between them.

Policy (see `.agents/rules/component-model.md`): a spec is named after the ``major.minor``
of the pfb-model-spec release that introduced it, and any schema change requires a breaking
version bump. ``"genesis"`` is the legacy name of every pre-versioning ``.mds`` (a literal ``"0.0"`` is not
a known spec). Older specs
always upgrade to newer ones; there is no downgrade path, because a newer spec may hold
things an older one cannot express.

Every step in ``_UPGRADES`` is a pure ``Dataset -> Dataset`` function. Readers call
:func:`open_mds` (or :func:`upgrade` on an already-open dataset), so a `.mds` written under
any known spec keeps working; ``pfbspec convert`` persists the same upgrade to disk.
"""

import os
from collections.abc import Callable

import xarray as xr

SPEC_VERSION = "0.2"
LEGACY_SPEC = "genesis"

_STOKES = ("I", "Q", "U", "V")


def spec_of(ds: xr.Dataset) -> str:
    """Return the spec a `.mds` dataset declares; a missing attr means ``"genesis"``.

    Args:
        ds: An opened `.mds` dataset.

    Returns:
        The value of its ``spec`` attr, or ``"genesis"`` for a store written before specs had versions.
    """
    return str(ds.attrs.get("spec", LEGACY_SPEC))


def _genesis_to_0_1(ds: xr.Dataset) -> xr.Dataset:
    """genesis -> 0.1: add a length-1 Stokes axis and put the locations on ``comps``.

    Lossless: no values change. ``location_x`` indexes FITS ``NAXIS1`` in both specs; the
    ``(Y, X)`` change in 0.1 affects only the axis order of rendered cubes.
    """
    if ds.coefficients.ndim != 2:
        raise ValueError(
            f"This genesis .mds has multi-correlation coefficients (dims {ds.coefficients.dims}); "
            "it cannot be upgraded -- re-fit it with `pfbspec model2comps`"
        )
    if "stokes" not in ds.attrs:
        raise ValueError(
            "genesis .mds has no 'stokes' attr, so its Stokes product is unknown; "
            "it cannot be upgraded -- re-fit it with `pfbspec model2comps`"
        )
    attrs = dict(ds.attrs)
    stokes = str(attrs.pop("stokes"))
    if stokes not in _STOKES:
        raise ValueError(f"A genesis .mds carries a single Stokes product, got {stokes!r}")
    attrs["writer-version"] = attrs.pop("pfb-imaging-version", "unknown")
    attrs["spec"] = "0.1"
    # rebuilt from .values so no zarr encoding from the old layout leaks into a later write
    return xr.Dataset(
        data_vars={"coefficients": (("stokes", "par", "comps"), ds.coefficients.values[None])},
        coords={
            "stokes": (("stokes",), [stokes]),
            "location_x": (("comps",), ds.location_x.values),
            "location_y": (("comps",), ds.location_y.values),
            "params": (("par",), ds.params.values),
            "times": (("t",), ds.times.values),
            "freqs": (("f",), ds.freqs.values),
        },
        attrs=attrs,
    )


_WEIGHTING_ATTRS = ("weighting", "robustness", "weight_density")

# writer-version -> (default robustness, default Briggs density) of each pfb-imaging release that
# records its version in a .mds; robustness None means natural weighting. Read from
# ratt-ru/pfb-imaging's tags: the version is importlib.metadata's (src/pfb_imaging/__init__.py),
# and the weights come from `grid --robustness` (None at every tag below) and, from v0.0.11, from
# `imager --robustness` (None). The density summed the weights at every tag. Releases up to v0.0.8
# recorded no version, so their stores read "unknown" and match nothing here.
# - "0.0.11" is also every main commit since the release (version still 0.0.11 at faf0b15). From
#   ratt-ru/pfb-imaging#436 main's density defaults to counts, which cannot matter here, because
#   the default robustness is still None.
# - pfb-imaging's model2comps writes the same version whether it converted a pfb model or a WSClean
#   one, so a WSClean model converted by these releases is read as natural too.
# - pfb-model-spec's own model2comps records pfb-model-spec's version (0.0.2, 0.0.3, 0.1.x), and
#   none of those appear here.
_PFB_IMAGING_DEFAULT_WEIGHTING: dict[str, tuple[float | None, str]] = {
    "0.0.9rc1": (None, "weights"),  # tag v0.0.9rc1: cli/grid.py robustness = None
    "0.0.9": (None, "weights"),  # tag v0.0.9: cli/grid.py robustness = None
    "0.0.10": (None, "weights"),  # tag v0.0.10: cli/grid.py robustness = None
    "0.0.11": (None, "weights"),  # tag v0.0.11 and main to faf0b15: cli/grid.py, cli/imager.py None
}


def _default_weighting(writer_version: str) -> dict[str, str | float]:
    """The weighting attrs a known pfb-imaging writer used by default; empty when not known."""
    if writer_version not in _PFB_IMAGING_DEFAULT_WEIGHTING:
        return {}
    robustness, weight_density = _PFB_IMAGING_DEFAULT_WEIGHTING[writer_version]
    if robustness is None:
        return {"weighting": "natural"}
    return {"weighting": "briggs", "robustness": float(robustness), "weight_density": weight_density}


def _0_1_to_0_2(ds: xr.Dataset) -> xr.Dataset:
    """0.1 -> 0.2: infer the imaging weighting from the pfb-imaging version that wrote the store.

    0.2 adds the optional ``weighting``/``robustness``/``weight_density`` attrs (#57). A store
    whose ``writer-version`` is a pfb-imaging release in ``_PFB_IMAGING_DEFAULT_WEIGHTING`` gets
    that release's default weighting: the step assumes the defaults were used. Any other writer
    stays unknown (no attrs), and a store that already carries any weighting attr is left alone.
    Values are never changed, and the input is not mutated.
    """
    attrs: dict[str, str | float] = {"spec": "0.2"}
    if not any(key in ds.attrs for key in _WEIGHTING_ATTRS):
        attrs.update(_default_weighting(str(ds.attrs.get("writer-version", ""))))
    return ds.assign_attrs(attrs)


# from-spec -> (to-spec, step). A breaking release that leaves the schema alone still adds
# a no-op step here, so that every spec name is explicitly defined.
_UPGRADES: dict[str, tuple[str, Callable[[xr.Dataset], xr.Dataset]]] = {
    LEGACY_SPEC: ("0.1", _genesis_to_0_1),
    "0.1": ("0.2", _0_1_to_0_2),
}


def _as_version(spec: str) -> tuple[int, int] | None:
    parts = spec.split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return None
    return int(parts[0]), int(parts[1])


def upgrade(ds: xr.Dataset) -> xr.Dataset:
    """Upgrade a `.mds` dataset to ``SPEC_VERSION``; a current dataset is returned as is.

    Args:
        ds: An opened `.mds` dataset at any known spec.

    Returns:
        The dataset at ``SPEC_VERSION``. The input is never mutated.

    Raises:
        ValueError: If the spec is newer than this package understands, unknown, or the
            dataset cannot be expressed in the newer spec.
    """
    spec = spec_of(ds)
    while spec != SPEC_VERSION:
        if spec not in _UPGRADES:
            version = _as_version(spec)
            if version is not None and version > _as_version(SPEC_VERSION):
                raise ValueError(
                    f"This .mds uses spec {spec!r}, which needs pfb-model-spec >= {spec}; "
                    f"this installation reads spec {SPEC_VERSION!r}"
                )
            known = sorted([*_UPGRADES, SPEC_VERSION])
            raise ValueError(f"Unknown .mds spec {spec!r}; known specs: {known}")
        spec, step = _UPGRADES[spec]
        ds = step(ds)
    return ds


def open_mds(path: str | os.PathLike) -> xr.Dataset:
    """Open a `.mds` zarr store (local path or remote URI) and upgrade it to ``SPEC_VERSION``.

    Args:
        path: The store's local path or remote URI (``s3://``, ``gs://``, ...).

    Returns:
        The dataset at ``SPEC_VERSION``, without dask chunks: variables load as NumPy arrays when read.

    Raises:
        ValueError: If the store's spec is newer than this package understands, unknown, or cannot
            be upgraded (see :func:`upgrade`).
    """
    return upgrade(xr.open_zarr(str(path), chunks=None))
