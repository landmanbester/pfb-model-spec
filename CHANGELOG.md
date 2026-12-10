# Changelog

All notable changes to pfb-model-spec are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-10

### Added

- **spec**: Infer a pfb-imaging writer's default weighting on upgrade
- **io**: Assume pfb-imaging's legacy weighting defaults
- **io**: Record the imaging weighting in the .mds (spec 0.2)

### CI

- Limit Dependabot to security updates, run the locked ruff in pre-commit

### Dependencies

- Keep pre-commit off Python 3.10 so filelock can be patched
- Require hip-cargo 0.5.0
- Bump the python-security group across 1 directory with 3 updates
- Bump the python-security group across 1 directory with 3 updates
- Bump astral-sh/uv

### Documentation

- Separate the phase centre from the pointing centre
- Build on Python 3.12 on Read the Docs, as CI does
- Describe the fit methods and degridding in the README
- Document modelspec's renderers and give each remap argument its own entry
- Allow documentation-only changes to the canonical spec library
- Drop references to the purged docs/superpowers folder
- Add a glossary and publish it as the docs glossary page
- Purge docs/superpowers folder
- Record the generated-docs convention for agents
- Rewrite the README as the docs home page
- Fill docstring gaps and fix help-string typos the site shows
- Generate the reference docs with Sphinx on Read the Docs

### Fixed

- **docs**: Keep multi-paragraph descriptions out of nested paragraphs
- **io**: Require a real-number robustness

### Miscellaneous

- Group build commits in the changelog
- Keep issue references in the changelog
- Trigger the first Read the Docs pull request preview
- Ignore per-developer agent setup and route agents to rules
- Make AGENTS.md the canonical agent guide

### Testing

- Pin the field tables with a small Sphinx build


## [0.1.1rc1] - 2026-11-30

### Build

- **docker**: Install from uv.lock with --locked, deps layer first
- **docker**: Install the image from uv.lock

### CI

- Take hip-cargo 0.5.0rc2's workflow and Dependabot templates
- Run the test suite before publishing to PyPI
- Run CI on pull requests only and drop the skip-checks gate
- Publish a multi-arch container image
- Bracket the test matrix and add a lightweight 3.10 job
- Publish the container on main and on demand, not on every PR push

### Changed

- **core**: Import astropy at module scope in model2comps
- **cli**: Regenerate wrappers with hip-cargo main
- Drop dead FITS options and identity-grid render boilerplate

### Dependencies

- Depend on hip-cargo 0.5.0rc2 from PyPI and keep [full] off 3.10
- Move hip-cargo to main at 9e29a01 and regenerate the CLIs
- **docker**: Take uv from a Dependabot-tracked stage at 0.13.9
- Track hip-cargo main ahead of the 0.5.0 release
- Bump ruff
- Bump ruff

### Documentation

- Describe the hip-cargo pre-flight, 3.10 markers and Dependabot policy
- Describe PR-only CI, the new fallback rules and uv-run hooks
- Describe the hip-cargo 0.5.0 wrappers, CI and image-tag rule
- Configure agent skills (issue tracker, triage labels, domain docs)

### Fixed

- **ci**: Share container metadata so labels match the published tags
- **ci**: Keep OCI labels on the multi-arch container images
- **docker**: Install the hip-cargo commit pinned in uv.lock

### Miscellaneous

- Take hip-cargo's git-cliff template
- **hooks**: Run the locked hip-cargo and each hook once per commit
- Reduce cabs/__init__.py to a docstring

### Testing

- Fail the core-signature check on a stale core import
- Adopt hip-cargo's current round-trip and pre-commit templates
- Pin the pre-commit ruff to the locked v0.17.5
- Adopt hip-cargo's two-way round-trip and pre-commit ruff tests


## [0.1.0] - 2026-11-05

### Added

- **degrid**: Multi-region degrid with per-row beam terms (#27)
- **degrid**: Separable bilinear interpolation of a coarse Mueller block
- **degrid**: Region crop helpers move here from pfb-imaging (#27)
- **degrid**: Pixel_lm, the sky coordinates of a model grid
- Band-average-preserving box/tent frequency fits, tent by default (#29)
- Fake-nodes basis so the model can be rendered between band centres (#29)
- Remap coefficients of linear parametrisations onto a new grid
- Minmod-limited tent kernel for the flux-conserving remap
- Flux-conserving box remap between rectilinear grids (#23)
- Optional sampling fields and flux_scale in .mds spec 0.1
- Add pfbspec convert to upgrade .mds datasets to the current spec
- Add pfbspec convert to upgrade .mds datasets to the current spec
- **BREAKING:** Model2comps writes spec 0.1 (Y, X) models with a Stokes axis
- **BREAKING:** Degrid (ny, nx) spec 0.1 models and upgrade older specs on read
- **BREAKING:** Write spec 0.1 .mds datasets from build_mds_dataset and model_to_ds
- **BREAKING:** Merge fit functions into a multi-Stokes (Y, X) fit_image_cube
- Add .mds spec registry with genesis -> 0.1 upgrade

### CI

- Bump ruff-pre-commit to v0.17.0 to match the locked ruff

### Changed

- **BREAKING:** **degrid**: Fold model_to_apparent_vis_for_region into the plural wrapper
- **degrid**: Interp_mueller keeps the beam block's precision

### Dependencies

- Bump the python-minor-patch group across 1 directory with 3 updates
- Bump ruff
- Bump ruff
- Update uv-build requirement
- Bump the python-minor-patch group across 1 directory with 3 updates
- Update uv-build requirement

### Documentation

- The degrid API has more than five functions now
- The multi-region beam API
- Bring agent docs up to date with the flux-conserving remap
- Implementation plan for flux-conserving remap (#23)
- Rename remap kernel to tent, note pfb-imaging coarsening guard
- Design for flux-conserving spatial remapping (#23)
- Document spec versioning, convert, and the 0.1 schema
- Implementation plan for spec versioning, convert and spec 0.1
- Design for .mds spec versioning, convert command and spec 0.1

### Fixed

- **BREAKING:** **degrid**: Require stokes_out when beam_terms are given
- **degrid**: Per-plane beam degrid, complex Mueller in the singular wrapper
- Anchor each tent piece at its band's freq, not the edge midpoint (#29)
- Conserve flux when rendering a model onto a different grid (#23)
- Refuse nested convert stores, fit zero-weight single samples, upgrade once in degrid wrapper
- Remote filesystems in full extra, clear genesis upgrade errors, model_to_ds shape checks, rollout notes

### Testing

- **degrid**: Restore the empty-mask crop assertions


## [0.0.3] - 2026-09-11

### Added

- **degrid**: Add the fused model-to-apparent-visibility entry point
- **degrid**: Apply a Stokes-basis Mueller beam to a model
- **degrid**: Render a component model onto an arbitrary grid
- **degrid**: Degrid Stokes images to visibilities with ducc0
- **degrid**: Add Stokes to correlation conversion

### CI

- Exclude Markdown from ruff formatting

### Dependencies

- Bump the python-minor-patch group with 3 updates

### Documentation

- Document the degrid kernel API
- **degrid**: Document the exceptions the fused entry point raises
- Add the degrid kernel implementation plan

### Fixed

- **degrid**: Let callers name the apparent Stokes products

### Other

- Revise component model function documentation


## [0.0.2] - 2026-07-22

### Added

- **model2comps**: Portable WSClean FITS -> .mds converter
- Keep models (X, Y) until spec if formally updated

### Build

- Update hip-cargo dep

### CI

- Bump actions/setup-python from 6 to 7 in the github-actions group
- Bump actions/cache from 5 to 6 in the github-actions group
- Bump actions/checkout from 6 to 7 in the github-actions group

### Dependencies

- Bump the python-minor-patch group across 1 directory with 3 updates
- Bump the python-minor-patch group across 1 directory with 2 updates

### Documentation

- Sync guidance with post-migration state

### Fixed

- **model2comps**: Respect --overwrite when writing the sanity FITS

### Miscellaneous

- Also remove roundtrip test for onboard
- Remove placeholder onboard command
- Merge in main
- Move modelspec into utils sub-module
- Update container tag


## [0.0.1] - 2026-06-02

### Added

- Vendor component-model spec library with synthetic tests

### CI

- Add LICENSE to build context
- Enforce conventional commits via pre-commit commit-msg hook
- Update dependabot config and add CODEOWNDERS file
- Install full extra so modelspec tests can import numpy/sympy

### Dependencies

- Update uv-build requirement
- **deps**: Add numpy, scipy, sympy, xarray to full extra

### Documentation

- Update CLAUDE.md and add copilot-instructions
- Add phase-1 modelspec implementation plan
- Add phase-1 modelspec extraction design

### Fixed

- **cli**: Regenerate onboard wrapper from cab definition

### Miscellaneous

- Add changelog tooling and .python-version for release parity
- Update _container_image name
- Initial project scaffold

### Testing

- Guard lightweight top-level import
- Tidy synthetic modelspec test bounds and comments


[0.2.0]: https://github.com/landmanbester/pfb-model-spec/compare/v0.1.1rc1...v0.2.0
[0.1.1rc1]: https://github.com/landmanbester/pfb-model-spec/compare/v0.1.0...v0.1.1rc1
[0.1.0]: https://github.com/landmanbester/pfb-model-spec/compare/v0.0.3...v0.1.0
[0.0.3]: https://github.com/landmanbester/pfb-model-spec/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/landmanbester/pfb-model-spec/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/landmanbester/pfb-model-spec/releases/tag/v0.0.1

