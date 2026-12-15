# CAFS-HyperSBL

CAFS estimates the peak location and spatial extent of cortical activity from an event-centered EEG average. The main clinical function, **[`solve_clinical`](src/free_bisc_hypersbl/clinical.py)**, takes the EEG waveform, an individual boundary element model (BEM) lead field, and a cortical mesh. If you already have MNE objects, use `solve_clinical_mne`.

[Clinical workflow](#clinical) | [Results](#output) | [MNE interface](#mne) | [Multifrequency HGA](#hga)

## Installation

Install the package from the repository root with Python 3.11.

```bash
python -m pip install -e .
```

To include the MNE interface, install the optional dependencies.

```bash
python -m pip install -e ".[mne]"
```

<a id="clinical"></a>

## Clinical workflow

### Prepare the inputs

The examples use arrays you supply. Let `C` be the number of selected electrodes, `T` the number of time samples, `V` the number of cortical vertices, and `F` the number of triangular faces.

| Input | Shape or unit | Description |
| --- | --- | --- |
| `eeg_v` | `(C, T)`, volts | Average of epochs aligned to the same event type, with one electrode per row |
| `fs_hz` | Hz | EEG sampling rate |
| `vertices_mm` | `(V, 3)`, mm | Cortical vertex coordinates in lead-field order |
| `faces` | `(F, 3)`, integers | Three zero-based vertex indices per triangle |
| `bem_lead` | `(C, 3*V)` | Real, unwhitened BEM lead field with consecutive X, Y, Z columns for each vertex |
| `highpass_hz`, `lowpass_hz` | Hz | Effective passband of the recorded waveform, used to select frequencies |

### Localize a marked event

```python
from free_bisc_hypersbl import solve_clinical

result = solve_clinical(
    eeg=eeg_v,
    fs_hz=fs_hz,
    vertices_mm=vertices_mm,
    faces=faces,
    leadfield=bem_lead,
    highpass_hz=highpass_hz,
    lowpass_hz=lowpass_hz,
)

peak_vertex = result.location
peak_xyz_mm = result.location_mm
core_area_mm2 = result.source.area_mm2[result.core90_indices].sum()
```

**Channel order.** By default, EEG and lead-field rows must follow the same electrode order. If the order differs or the EEG has extra channels, pass both `eeg_channels` and `lead_channels`. Each list must contain unique names. The solver selects and orders EEG rows to match the lead field.

**Event timing.** The optional argument `event_frames=(onset, half_rise, peak)` uses one-based frame numbers. For EEG sampled at 125 Hz, supply frames at 125 Hz. For all other sampling rates, supply frames at 250 Hz. The solver converts them to waveform samples. If you omit the frames, it locates the global field power peak within the central 60% of the waveform.

### How the solver works

1. Remove the common reference, estimate a shrinkage covariance from a background window, and apply the same whitening transform to the EEG and lead field. Apply three discrete prolate spheroidal sequence (DPSS) tapers to obtain three complex spectral snapshots per retained frequency.
2. At each candidate site, evaluate five spatial profiles where supported by the mesh and lead field. These are a point source, a narrow Gaussian, a flat top, a broad coherent patch, and a dual-mode patch. A complex Student-t fit estimates source strengths and noise while refining source centers within cortical triangles.
3. Hold the centers and per-band noise fixed, match the physical penalty strength across extended profiles at each site, and refit power with a Gaussian likelihood. The solver computes the peak location and regional extent separately.

<a id="output"></a>

### Read the results

| `ClinicalResult` field | Interpretation |
| --- | --- |
| `location`, `location_mm` | Zero-based index and coordinates in millimeters of the peak power-density vertex |
| `frequencies_hz` | Retained frequencies in the same order as the first axis of `source.second_moment` |
| `noise_window`, `event_samples` | Zero-based background window and event landmarks. The window excludes the end sample |
| `source.native` | Mean of the band-normalized nodal second moments. The peak maximizes `source.native / source.area_mm2` |
| `source.integral` | Regional power map. Each band is divided by vertex area before normalization and averaging |
| `core90_indices` | Vertices accumulated in descending power-density order until they account for 90% of integrated power |
| `regions` | Connected regions with vertex indices (`vertices`), a representative vertex (`representative`), and an energy score (`confidence_descriptive`) |
| `location_region_discordance` | Whether the shortest mesh path from the peak to the core exceeds the median mesh edge length |

Region scores describe relative energy. They do not estimate the probability of an event. Incompatible inputs or an empty frequency selection raise `ValueError`. A failed convergence check or a map with no positive localization power raises `ArithmeticError`.

<a id="mne"></a>

### MNE interface

Supply an MNE `Raw` object containing only the target average, a free-orientation `Forward` object, and cortical vertices in the head coordinate frame in millimeters. The interface matches source columns by position and electrodes by name. It reads the sampling rate and passband from the recording.

```python
from free_bisc_hypersbl import solve_clinical_mne

result_mne = solve_clinical_mne(
    raw, forward, vertices_mm, faces, channels=channel_names
)
```

Use `channel_names` to specify the order of EEG channels shared by both objects, excluding channels marked as bad. If you omit `channels`, the interface selects 33 usable electrodes by spatial separation. With fewer than 33 available electrodes, pass the channel list explicitly.

<a id="hga"></a>

## Multifrequency HGA

The [HGA forward model](src/free_bisc_hypersbl/forward/geometry.py) uses spherical harmonics to represent the brain, skull, and scalp interfaces. It enforces continuity of potential and normal current at the internal boundaries and computes a complex lead field for each frequency.

[CAFS-HGA-TypeII](src/free_bisc_hypersbl/inverse/cafs/solver.py) estimates the signal rank in each band and takes the lower median across bands. A rank of zero yields a zero map. A rank of one selects the shared five-profile model. Higher ranks select a separate directional source fit for each band.

Use the EEG and sampling parameters above with the cortical mesh for the HGA head model. Rows of `electrodes_mm` must follow the channel order of `eeg_v`. Express the vertices, electrodes, and expansion center `center_mm` in millimeters in the same coordinate frame.

```python
from free_bisc_hypersbl.clinical import prepare_eeg
from free_bisc_hypersbl.forward import build_hga_leadfields
from free_bisc_hypersbl.inverse import solve_cafs_hga

spectrum = prepare_eeg(
    eeg_v, fs_hz, highpass_hz=highpass_hz, lowpass_hz=lowpass_hz
)
fields = build_hga_leadfields(
    vertices_mm,
    electrodes_mm,
    center_mm=center_mm,
    radius_scale_mm=radius_scale_mm,
    log_radius_coefficients=log_radius_coefficients,
    frequencies_hz=spectrum.frequencies_hz,
)
hga = solve_cafs_hga(
    vertices_mm, faces, spectrum.whitener @ fields, spectrum.observations
)
if not hga.qualified:
    raise ArithmeticError("HGA fit did not pass the convergence check")
integrated_power = hga.integral
```

- **Geometry.** Supply a positive `radius_scale_mm` and a `(3, 169)` array of `log_radius_coefficients`. The rows describe the inner skull, outer skull, and scalp surface, in that order. Each row expands `log(radius_mm / radius_scale_mm)` in orthonormal real spherical harmonics of degree 0 through 12. Order the coefficients by increasing degree `l`, then by `m` from `-l` through `l`. For negative orders use the imaginary part of the complex harmonic of order `abs(m)`. For nonnegative orders use the real part. Multiply all nonzero orders by `sqrt(2)`.
- **Sensor coordinates.** The shape of `fields` is `(bands, C, 3*V)`, with bands ordered by `spectrum.frequencies_hz`. The whitener also removes the common reference, leaving `C-1` sensor rows per band.
- **Precomputed inputs.** With a static system matrix, receiver matrix, and source terms, use [`hga_leadfields(system, receiver, source_rhs, frequencies_hz)`](src/free_bisc_hypersbl/forward/hga.py) to generate `fields`. If the lead fields and spectral snapshots already share the same whitened sensor coordinates, pass them directly to `solve_cafs_hga`.
