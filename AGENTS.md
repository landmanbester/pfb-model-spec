# AGENTS.md — Project Context

**pfb-model-spec** owns the *component model* used by
[pfb-imaging](https://github.com/ratt-ru/pfb-imaging): a compact `.mds` ("model dataset")
representation of a sky model as Legendre/polynomial coefficients over time and frequency,
together with the routines that fit a pixelated image cube into those coefficients and render
them back to images.

It is a **[hip-cargo](https://github.com/landmanbester/hip-cargo) package**: a lightweight
Typer CLI (`pfbspec`) whose commands are decorated so that Stimela cab definitions are generated
automatically, with container-fallback execution. The project prioritizes **simplicity and
minimalism**; when in doubt, consult [The Twelve Factor App](https://12factor.net/).

Detailed architecture, domain logic, Python standards and CI/CD rules live in `.agents/rules/`.
Before editing, read the rule file for the area you are working in:

| Rule file | Read when |
|---|---|
| `.agents/rules/architecture.md` | editing `src/pfb_model_spec/**` |
| `.agents/rules/component-model.md` | working on `src/pfb_model_spec/utils/{modelspec,io,spec,remap}.py`, the `.mds` format, or the fit/render routines |
| `.agents/rules/python-standards.md` | editing or creating any `**/*.py` |
| `.agents/rules/testing-and-ci.md` | editing `tests/**`, `.github/workflows/**` or `docs/`, committing, or cutting a release |

## Current status

- **Spec library** `pfb_model_spec/utils/modelspec.py` (fit + render), plus
  `pfb_model_spec/utils/io.py` (`model_to_ds` — fit a model cube, write it to a `.mds`, re-render;
  `build_mds_dataset` — the single owner of the `.mds` schema). pfb-imaging imports these directly
  (its `deconv.py` calls `model_to_ds`), so the historical "byte-for-byte vendored copy" no longer
  applies — pfb-model-spec is now canonical (see `component-model.md` → "Ownership").
- **`model2comps` converter** (`cli/` + `core/model2comps.py`): the portable **WSClean FITS →
  `.mds`** path, migrated from pfb-imaging (ratt-ru/pfb-imaging#286). Reads `*-model.fits`, fits
  the component model, writes the `.mds`, and renders a sanity FITS via the portable FITS I/O in
  `utils/fits.py` (`save_fits`/`set_wcs`, astropy-only). The legacy `.dds`-input path was **not**
  migrated (dropped — daskms-coupled and no longer producible in-repo).
- **Degrid kernel** (`utils/degrid.py`): renders a `.mds` to an image, optionally attenuates
  it with a Mueller beam, degrids to visibilities (ducc0) and converts Stokes to
  correlations; multi-region with per-row beam terms. Pure numpy — the calling application owns chunking, distribution and I/O.
  Consumed by pfb-imaging's `degrid-msv4` (ratt-ru/pfb-imaging#278). See
  `.agents/rules/component-model.md` → "The degrid API".
- **Flux-conserving remap** (`utils/remap.py`, #23): `eval_coeffs_to_slice` / `render_model_region`
  render on the model's grid and remap onto any rectilinear output grid with a `"box"` or `"tent"`
  kernel (conserves flux when refining, coarsening or shifting; no wrap-around). `remap_coefficients`
  is a box-only shortcut for parametrisations linear in their coefficients; the image-space path must
  always remain available. See `.agents/rules/component-model.md` → "The remap API".
- **Frequency fit methods** (#29): `fit_image_cube` offers polynomial bases plus `"fakenodes"`
  and the band-value-preserving histopolations `"box"`/`"tent"`; `model_to_ds` defaults to `"tent"`. See
  `.agents/rules/component-model.md` → "The library API".
- **Spec versioning + `pfbspec convert`** (`utils/spec.py`, `core/convert.py`) — the current spec is
  `"0.2"`: 0.1's Stokes axis and `(Y, X)` cubes, plus optional `weighting`/`robustness`/
  `weight_density` attrs (#57). Older `.mds` stores upgrade on read; a schema change needs a
  breaking version bump plus a registry step. See `.agents/rules/component-model.md` → "Spec versions".
  Spec 0.2 is unreleased, so the next release must be 0.2.0, not a 0.1.x patch.
- **hip-cargo 0.5.0 pre-release chain (#52):** both hip-cargo floors are `>=0.5.0rc2` (from
  PyPI), shipped as pfb-model-spec 0.1.1rc1. For the next release (0.2.0, see above), raise them
  to `>=0.5.0` once hip-cargo 0.5.0 is out. Every `full` requirement carries `python_version >= '3.11'`.
- **Deferred (not yet built):** the pfb-imaging `.dds` reading path (coupled to pfb-imaging's
  dataset format / daskms). See `.agents/rules/component-model.md`.

The full design + plan live in `docs/superpowers/specs/` and `docs/superpowers/plans/`.

## Mandatory dev workflow

```bash
uv run ruff format . && uv run ruff check . --fix      # after every code change
uv run --extra full pytest -v                           # run tests (the `full` extra is REQUIRED)
```

- **Keep the project `.venv` synced before committing**: the `generate-cabs` hook runs
  `uv run --no-sync hip-cargo …` from it — see `.agents/rules/testing-and-ci.md` → "Committing".
- **Never change the container image tag** (`_container_image.py`, or the `image:` line in
  `cabs/*.yml`). The maintainer sets it by hand. This overrides older plans under `docs/superpowers/`
  that say otherwise — see `.agents/rules/architecture.md` §6.
- **Commit messages must be [Conventional Commits](https://www.conventionalcommits.org/)**
  (enforced by a `commit-msg` hook).
- **The docs are generated** from the README, the CLI help strings, the docstrings and `GLOSSARY.md`
  (Sphinx, on Read the Docs): a fact a user needs goes in the docstring or help string that owns it. After changing
  one, build them strictly — see `.agents/rules/testing-and-ci.md` → "Documentation".

## Detailed rules (read on demand)

| Read this | When |
|---|---|
| `.agents/rules/architecture.md` | editing `src/pfb_model_spec/**` — package layout, cli/core split, container fallback, cab generation, image-tag lifecycle |
| `.agents/rules/component-model.md` | working on the spec library, the `.mds` format, or the fit/render routines |
| `.agents/rules/python-standards.md` | writing any `**/*.py` — type hints, Typer syntax, imports |
| `.agents/rules/testing-and-ci.md` | editing `tests/**`, `.github/workflows/**` or `docs/`, committing, or cutting a release |

## Project structure

```
src/pfb_model_spec/
├── __init__.py            # stays light: only __version__ (must NOT import utils/modelspec)
├── _container_image.py    # CONTAINER_IMAGE — single source of truth for the image tag
├── cli/                   # lightweight Typer wrappers — generate-cabs parses these
├── core/                  # heavy implementations mirroring cli/ commands (one per command)
├── utils/                 # spec.py (versions/upgrade) + modelspec.py (fit/render) + remap.py (flux-conserving regrid) + io.py (.mds write/re-render) + fits.py (portable FITS I/O)
└── cabs/                  # AUTO-GENERATED Stimela YAMLs — never hand-edit
tests/                     # synthetic, MS-free tests (+ _synth.py helpers)
docs/                      # Sphinx generators + pages that arrange them; agent records (agents/, superpowers/) stay out of the site
```

## Agent skills

### Issue tracker

Issues live in GitHub Issues on `landmanbester/pfb-model-spec` (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root (ADRs created lazily). The glossary is also the docs' glossary page. See `docs/agents/domain.md`.
