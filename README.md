# pfb-model-spec

The component model used by [pfb-imaging](https://github.com/ratt-ru/pfb-imaging), stored in a `.mds`
("model dataset") zarr store, with the routines that fit a model cube into a component model, render it back
to images at any time, frequency and resolution, and degrid it to visibilities.

**Documentation:** <https://pfb-model-spec.readthedocs.io>

## Installation

```bash
pip install pfb-model-spec           # the CLI; commands run in a container
pip install "pfb-model-spec[full]"   # Python 3.11+: native runs and the library
```

The lightweight install pulls only [hip-cargo](https://github.com/landmanbester/hip-cargo) and Typer. When
the scientific stack is missing, each command runs in the pfb-model-spec container instead (Docker, Podman,
Apptainer or Singularity, picked with `--backend`). It is the only install on Python 3.10.

## Commands

| Command | What it does |
|---|---|
| `pfbspec model2comps` | Fit a WSClean model cube (`<prefix>-####-model.fits`, one file per band) into a `.mds`. |
| `pfbspec convert` | Upgrade a `.mds` written under an older spec to the current one. |

Run `pfbspec <command> --help` for the options; `model2comps --fit-mode` picks the fit method. Each command also ships as a
[Stimela](https://github.com/caracal-pipeline/stimela) cab, in `pfb_model_spec/cabs/`.

## Fit methods

A fit compresses the frequency axis of a model cube (and, for the polynomial bases, its time axis) into a few
coefficients per component. Pick the method with `method=` in Python or `--fit-mode` on the command line:

| Method | Kind | What it does |
|---|---|---|
| `Legendre` | Polynomial basis | Legendre polynomials over the scaled axis. The `model2comps` default. |
| `poly` | Polynomial basis | Monomials. |
| `fakenodes` | Polynomial basis | Chebyshev polynomials of a cosine-mapped axis. Does not ring between bands, at the cost of a small bias near the outer band edges. |
| `box` | Histopolation | Holds each band's value across the band. |
| `tent` | Histopolation | Adds a limited slope through each band's value. The `model_to_ds` default. |

The polynomial bases approximate the band values, and ring between band centres when there are about as many
basis functions as bands. The histopolations reproduce every band value exactly at its frequency and keep a
non-negative model non-negative; they fit a single time.

## Degridding

`pfb_model_spec.utils.degrid` turns a component model into visibilities for one chunk of data (its `uvw` and
frequencies), using ducc0's wgridder. It is pure NumPy: data selection, chunking and I/O belong to the calling
application, such as pfb-imaging's `degrid-msv4`.

| Function | Step |
|---|---|
| `render_model_region` | Render the model at the chunk's time and frequency, on its own grid or another one. The frequency may lie between fitted bands. |
| `interp_mueller`, `apply_mueller` | Attenuate the image by a primary beam, given as a Mueller matrix on a coarse grid of direction cosines (`pixel_lm` gives the pixels'). |
| `degrid_stokes` | Degrid each Stokes plane to visibilities. |
| `stokes_vis_to_corr` | Convert Stokes visibilities to the data's correlations. |
| `model_to_apparent_vis_for_regions` | All of the above in one call, for one or more regions of the model (`crop_bbox`), each degridded on a grid cropped to its bounding box, with a beam per group of rows (`BeamTerm`). |

## Python library

With the `full` extra, `pfb_model_spec.utils` is the library pfb-imaging builds on:

| Module | What it does |
|---|---|
| `io` | `model_to_ds` fits a model cube, writes it to a `.mds` and re-renders it. |
| `spec` | `open_mds` opens a `.mds` of any spec, local or remote, and upgrades it to the current spec. |
| `modelspec` | Fit a model cube into a component model (`fit_image_cube`) and render it back to cubes or slices. |
| `remap` | Flux-conserving remapping between rectilinear grids. |
| `degrid` | Degrid a component model to visibilities (see above). |
| `fits` | Write a rendered model to FITS with a celestial and spectral WCS. |
