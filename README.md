# pfb-model-spec

The component model used by [pfb-imaging](https://github.com/ratt-ru/pfb-imaging): a sky model stored as
polynomial coefficients over time and frequency in a `.mds` ("model dataset") zarr store, with the routines
that fit an image cube into those coefficients and render them back to images or visibilities.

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

Run `pfbspec <command> --help` for the options. Each command also ships as a
[Stimela](https://github.com/caracal-pipeline/stimela) cab, in `pfb_model_spec/cabs/`.

## Python library

With the `full` extra, `pfb_model_spec.utils` is the library pfb-imaging builds on:

| Module | What it does |
|---|---|
| `io` | `model_to_ds` fits a model cube, writes it to a `.mds` and re-renders it. |
| `spec` | `open_mds` opens a `.mds` of any spec, local or remote, and upgrades it to the current spec. |
| `modelspec` | Fit an image cube to coefficients (`fit_image_cube`) and render them back to cubes or slices. |
| `remap` | Flux-conserving regridding between rectilinear grids. |
| `degrid` | Render a `.mds`, optionally through a primary beam, and degrid it to visibilities. |
| `fits` | Write a rendered model to FITS with a celestial and spectral WCS. |
