"""Frozen writer for spec-`0.1` `.mds` fixtures.

The library writes spec 0.2 since pfb-model-spec#57, so this pins what a 0.1 `.mds` looked
like at pfb-model-spec 0.1.1rc1, optional sampling fields included. Do NOT update this
module to track library changes -- its whole value is that it does not move.

The model is the genesis fixture's, with a length-1 Stokes axis and the locations on
``comps``: exactly what ``upgrade(genesis_dataset())`` produced at 0.1.
"""

from typing import Any

import numpy as np
import xarray as xr

from tests._genesis import CELL_RAD, COEFFS, EXPR, FEXPR, FREQS, LOC_X, LOC_Y, NX, NY, PARAMS, TEXPR, TIMES

FREQ_BOUNDS = np.stack([FREQS - 5.0e7, FREQS + 5.0e7], axis=1)
TIME_BOUNDS = np.array([[-30.0, 30.0]])
WEIGHTS = np.array([[[1.0, 0.0, 2.0]]])  # (stokes, t, f)


def spec_0_1_dataset(**attr_overrides: Any) -> xr.Dataset:
    """A spec-0.1 `.mds` dataset; an override value of ``None`` deletes that attr."""
    attrs = {
        "writer-version": "0.1.1rc1",
        "spec": "0.1",
        "cell_rad_x": CELL_RAD,
        "cell_rad_y": CELL_RAD,
        "npix_x": NX,
        "npix_y": NY,
        "texpr": TEXPR,
        "fexpr": FEXPR,
        "center_x": 0.0,
        "center_y": 0.0,
        "flip_u": False,
        "flip_v": True,
        "flip_w": False,
        "ra": 0.1,
        "dec": -0.5,
        "parametrisation": EXPR,
        "flux_scale": "intrinsic",
    }
    for key, value in attr_overrides.items():
        if value is None:
            attrs.pop(key, None)
        else:
            attrs[key] = value
    return xr.Dataset(
        data_vars={
            "coefficients": (("stokes", "par", "comps"), COEFFS[None]),
            "weights": (("stokes", "t", "f"), WEIGHTS),
        },
        coords={
            "stokes": (("stokes",), ["I"]),
            "location_x": (("comps",), LOC_X),
            "location_y": (("comps",), LOC_Y),
            "params": (("par",), PARAMS),
            "times": (("t",), TIMES),
            "freqs": (("f",), FREQS),
            "freq_bounds": (("f", "bound"), FREQ_BOUNDS),
            "time_bounds": (("t", "bound"), TIME_BOUNDS),
        },
        attrs=attrs,
    )
