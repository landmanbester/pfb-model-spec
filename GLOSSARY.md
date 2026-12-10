# pfb-model-spec

pfb-model-spec defines the component model that [pfb-imaging](https://github.com/ratt-ru/pfb-imaging)
writes and reads, and the routines that fit pixelated sky models into it and render it back to images
or visibilities.

## Language

### The model

**Component model**:
A sky model stored as coefficients of a parametrisation in time and frequency at a sparse set of
components, rather than as a pixel value at every time, band and pixel.
_Avoid_: comps model, coefficient model

**Model dataset**:
The zarr store, named with a `.mds` suffix, that holds one component model together with its spec, grid,
and optional sampling and weighting records.
_Avoid_: mds file, model store, dds (pfb-imaging's dirty dataset, a different thing)

**Component**:
A pixel location that is non-zero in at least one Stokes plane of the fitted model cube. Every Stokes
plane shares the same components.
_Avoid_: source, pixel (for a stored location)

**Coefficients**:
The numbers, per Stokes plane and component, that the parametrisation turns into brightness at a given
time and frequency.
_Avoid_: comps, parameters (the parametrisation's symbols)

**Parametrisation**:
The symbolic expression, shared by every component and Stokes plane, that gives brightness as a
function of time, frequency and the coefficients.
_Avoid_: expr, basis (a basis is one way to build a parametrisation)

**Model grid**:
The pixel grid the model was fitted on: pixel counts, cell size, the centre offset and the phase centre's
right ascension and declination.
_Avoid_: geometry, image grid

### Fitting and rendering

**Model cube**:
A pixelated sky model sampled at a set of times and bands, with one image per Stokes plane. A fit
consumes one and a render produces one.
_Avoid_: image cube, model image

**Band**:
One frequency bin of a model cube, with its edges and a representative frequency.
_Avoid_: channel (a visibility frequency, much finer than a band), subband

**Fit**:
Compressing a model cube into a component model.
_Avoid_: compress, convert (the command that upgrades a model dataset)

**Fit method**:
How a fit treats the frequency axis: a polynomial basis, which approximates the band values, or a
histopolation, which reproduces them.
_Avoid_: basis (for a histopolation), interpolation

**Histopolation**:
A fit method that treats each band's value as the average brightness over that band, so a render at the
band's frequency returns the band value exactly.
_Avoid_: interpolation

**Render**:
Evaluating a component model at chosen times and frequencies onto a pixel grid, giving a model cube or a
slice.
_Avoid_: evaluate, restore (restoring convolves with a clean beam, which this package never does)

**Slice**:
A render at a single time and frequency: one image per Stokes plane.
_Avoid_: plane, frame

**Remap**:
Moving a rendered image onto another rectilinear pixel grid while conserving its total flux.
_Avoid_: regrid, resample, interpolate

**Kernel**:
The brightness profile a remap or histopolation assumes inside one pixel or band: a box (uniform) or a tent
(piecewise linear, with a limited slope).
_Avoid_: interpolation order

### Specs

**Spec**:
A named version of the model dataset's schema, named after the `major.minor` of the pfb-model-spec release
that introduced it.
_Avoid_: schema version, format version

**Genesis**:
The first spec, written by pfb-imaging before specs were named; a model dataset with no spec recorded is
genesis.
_Avoid_: 0.0, legacy format, v0

**Upgrade**:
The one-way rewrite of a model dataset from an older spec to the current one, done whenever one is read
and kept on disk by `pfbspec convert`.
_Avoid_: migration, conversion

**Writer version**:
The name and version of the software that wrote a model dataset.
_Avoid_: pfb-imaging version (genesis's name for it)

### Sampling and weighting

**Flux scale**:
Whether a model's brightness is intrinsic (on the sky) or apparent (as seen through the primary beam).
_Avoid_: beam-corrected, flat-noise

**Weighting**:
The imaging weighting a model was fitted under: natural, or Briggs with a robustness and a weight density.
Unknown when the model dataset does not record it.
_Avoid_: imaging weights (the per-visibility values the weighting produces)

**Robustness**:
The Briggs parameter that moves the weighting between uniform and natural.
_Avoid_: robust, robust factor

**Weight density**:
What Briggs weighting counts in each uv cell: the number of visibilities (counts) or the sum of their
weights (weights).
_Avoid_: density mode

### Degridding

**Degrid**:
Turning a rendered model into visibilities for one chunk of data, optionally through a primary beam.
_Avoid_: predict (for this package's step), forward model

**Region**:
A masked part of a model that is degridded on its own, on a grid cropped to its bounding box.
_Avoid_: facet, tile

**Beam term**:
One primary beam, as a Mueller matrix over the sky, together with the rows of data it applies to.
_Avoid_: beam model, Jones term

**Phase centre**:
The tangent point of a model grid, from which its `l` and `m` are measured: the model's right ascension and declination. It may differ from the pointing centre.
_Avoid_: field centre, image centre

**Pointing centre**:
The sky direction the dishes track. A primary beam is centred on it.
_Avoid_: field centre, beam centre
