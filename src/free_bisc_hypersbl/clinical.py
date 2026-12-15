"""Clinical CAFS localization for an averaged, event-centered EEG waveform."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import helmert
from scipy.signal.windows import dpss
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.covariance import ledoit_wolf

from .inverse.cafs import CAFSResult
from .inverse.cafs.geometry import SourceSpace
from .inverse.cafs.selection import compact_sites
from .inverse.cafs.solver import _spatial

MASS_CORE = 0.90


@dataclass(frozen=True)
class EEGSpectrum:
    """Complex snapshots and the sensor transform shared by all lead fields."""

    whitener: np.ndarray
    observations: tuple[np.ndarray, ...]
    frequencies_hz: tuple[float, ...]
    noise_window: tuple[int, int]
    event_samples: tuple[int | None, int, int]


@dataclass(frozen=True)
class ClinicalInput:
    """Whitened lead and three complex DPSS snapshots per retained frequency."""

    leadfield: np.ndarray
    observations: tuple[np.ndarray, ...]
    frequencies_hz: tuple[float, ...]
    noise_window: tuple[int, int]
    event_samples: tuple[int | None, int, int]


@dataclass(frozen=True)
class Region:
    vertices: np.ndarray
    representative: int
    confidence_descriptive: float


@dataclass(frozen=True)
class ClinicalResult:
    """Location from the native map and a separate 90% integral-mass summary."""

    source: CAFSResult
    location: int
    location_mm: np.ndarray
    frequencies_hz: tuple[float, ...]
    noise_window: tuple[int, int]
    event_samples: tuple[int | None, int, int]
    core90_indices: np.ndarray
    regions: tuple[Region, ...]
    core_distance_mm: float | None
    location_region_discordance: bool | None


def _phases(data, fs, event_frames):
    """Map one-based annotation frames or use the central global field power peak."""
    n = data.shape[1]
    power = np.mean((data - data.mean(axis=0)) ** 2, axis=0)
    duration = n / fs
    if event_frames is not None:
        onset, half, peak = event_frames
        expected_rate = 125.0 if fs == 125.0 else 250.0
        if np.isfinite([onset, half, peak]).all() and onset < half <= peak:
            ref = np.rint(
                (np.array([onset, half, peak]) - 1.0) * fs / expected_rate
            ).astype(int)
            if 0 < ref[0] and ref[2] < n and abs(ref[2] / fs - duration / 2) <= 0.075:
                return tuple(map(int, ref))
    core = np.arange(int(0.2 * n), max(int(0.8 * n), int(0.2 * n) + 1))
    peak = int(core[np.argmax(power[core])])
    crossing = np.flatnonzero(power[:peak] < 0.25 * power[peak])
    half = int(crossing[-1] + 1) if len(crossing) else peak
    return None, half, peak


def _legal_bands(high, low, samples, fs):
    half_bandwidth = 2.0 * fs / samples

    def eligible(f):
        lower, upper = f - half_bandwidth, f + half_bandwidth
        return lower >= high and upper <= low and not (lower <= 52 and upper >= 48)

    available = [f for f in (15, 29, 53) if eligible(f)]
    if available:
        return available
    # Try adjacent bins for a short waveform with a narrow passband.
    for f in (15, 19, 13, 22, 11):
        if eligible(f):
            return [f]
    return []


def _whiten(data, fs, event):
    """Estimate shrinkage covariance in the reference-free sensor subspace."""
    onset, half, _ = event
    ref = helmert(len(data), full=False)
    projected = ref @ data
    n = data.shape[1]
    original_n = min(n, int(0.20 * fs))
    if original_n < 16:
        raise ValueError("noise window requires at least 16 samples")
    start = 0
    if onset is not None and onset - round(0.02 * fs) >= 16:
        stop = min(onset - round(0.02 * fs), original_n)
    else:
        width = min(original_n, max(16, int(0.10 * fs)))
        gfp_squares = np.mean(projected**2, axis=0)
        sums = np.convolve(gfp_squares, np.ones(width), mode="valid")
        before = np.arange(max(0, half - round(0.03 * fs) - width + 1))
        available = before if len(before) else np.arange(len(sums))
        start = int(available[np.argmin(sums[available])])
        stop = start + width
    cov, _ = ledoit_wolf(projected[:, start:stop].T)
    eig, vec = np.linalg.eigh(cov)
    if eig.min() <= 0 or not np.all(np.isfinite(eig)):
        raise ValueError("invalid projected noise covariance")
    whitening = (vec / np.sqrt(eig)).T @ ref
    y = whitening @ data
    y -= y.mean(axis=1, keepdims=True)
    return whitening, y, (start, stop)


def _align(data, lead, eeg_channels, lead_channels):
    if eeg_channels is None and lead_channels is None:
        if len(data) != len(lead):
            raise ValueError("EEG and lead rows must match")
        return data, lead
    if eeg_channels is None or lead_channels is None:
        raise ValueError("both sets of channel names are required for alignment")
    for labels, count in ((eeg_channels, len(data)), (lead_channels, len(lead))):
        if len(labels) != count or len(set(labels)) != count:
            raise ValueError("each row requires a unique channel name")
    rows = {name: i for i, name in enumerate(eeg_channels)}
    if any(name not in rows for name in lead_channels):
        raise ValueError("missing EEG channel for the selected lead")
    return data[[rows[name] for name in lead_channels]], lead


def prepare_eeg(
    eeg, fs_hz, *, highpass_hz, lowpass_hz, event_frames=None
) -> EEGSpectrum:
    """Whiten a channel-by-time average in volts and compute DPSS snapshots.

    The returned whitener applies to unreferenced fields in EEG channel order.
    Filter limits describe the existing recording in Hz.
    """
    if np.iscomplexobj(eeg):
        raise ValueError("expected a real EEG waveform")
    data = np.asarray(eeg, dtype=float)
    if (
        data.ndim != 2
        or len(data) < 2
        or data.shape[1] < 16
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            "expected finite EEG with at least two channels and 16 samples"
        )
    fs = float(fs_hz)
    if not np.isfinite(fs) or not 0 <= highpass_hz < lowpass_hz <= fs / 2:
        raise ValueError("invalid sampling frequency or passband")
    event = _phases(data, fs, event_frames)
    bands = _legal_bands(highpass_hz, lowpass_hz, data.shape[1], fs)
    if not bands:
        raise ValueError("no DPSS band fits the passband and recording duration")
    white, y, window = _whiten(data, fs, event)
    y -= y.mean(axis=1, keepdims=True)
    ts = np.arange(data.shape[1]) / fs
    taper, _ = dpss(len(ts), 2.0, Kmax=3, return_ratios=True)
    ys = tuple(y @ (taper * np.exp(-2j * np.pi * freq * ts)).T for freq in bands)
    return EEGSpectrum(white, ys, tuple(bands), window, event)


def prepare_clinical(
    eeg,
    fs_hz,
    leadfield,
    *,
    highpass_hz,
    lowpass_hz,
    event_frames=None,
    eeg_channels=None,
    lead_channels=None,
) -> ClinicalInput:
    """Project an averaged EEG epoch and the matching unwhitened BEM lead.

    Rows follow the selected electrode order of the lead field. Optional channel
    names allow an EEG with reordered or additional channels. Filter limits are
    the effective acquisition passband in Hz. Optional onset, half-rise and peak
    frames are one-based at 125 Hz for 125 Hz EEG and at 250 Hz otherwise.
    Output sample indices are zero-based with an exclusive noise-window end.
    """
    if np.iscomplexobj(leadfield):
        raise ValueError("expected an unwhitened real BEM lead")
    data = np.asarray(eeg)
    matrix = np.asarray(leadfield, dtype=float)
    if (
        data.ndim != 2
        or matrix.ndim != 2
        or len(matrix) < 2
        or not matrix.shape[1]
        or matrix.shape[1] % 3
        or not np.isfinite(matrix).all()
    ):
        raise ValueError(
            "expected channels by samples and finite channels by XYZ arrays"
        )
    data, matrix = _align(data, matrix, eeg_channels, lead_channels)
    spectrum = prepare_eeg(
        data,
        fs_hz,
        highpass_hz=highpass_hz,
        lowpass_hz=lowpass_hz,
        event_frames=event_frames,
    )
    lead = spectrum.whitener @ matrix
    if np.linalg.matrix_rank(lead) != len(lead):
        raise ValueError("projected lead is rank deficient")
    return ClinicalInput(
        lead,
        spectrum.observations,
        spectrum.frequencies_hz,
        spectrum.noise_window,
        spectrum.event_samples,
    )


def _adjacency(vertices, faces):
    directed = np.concatenate((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]))
    paired = np.vstack((directed, directed[:, ::-1]))
    g = csr_matrix(
        (np.ones(len(paired), int), (paired[:, 0], paired[:, 1])),
        shape=(vertices, vertices),
    )
    g.data[:] = 1
    return g


def _core(mass, area):
    if (
        mass.shape != area.shape
        or not np.all(np.isfinite(mass))
        or np.min(mass) < 0.0
        or np.min(area) <= 0.0
    ):
        raise ValueError("Invalid nonnegative mass on the fixed surface")
    total = float(mass.sum())
    if not total:
        return np.empty(0, int)
    order = np.lexsort((np.arange(len(area)), -mass / area))
    edge = np.searchsorted(np.cumsum(mass[order]), MASS_CORE * total)
    return order[: edge + 1]


def _regions(mass, area, graph, sensor_energy, selected):
    if not selected.size:
        return ()
    mask = np.zeros(len(area), bool)
    mask[selected] = True
    # Close a one-vertex gap with two core neighbours. No crossing empty anatomical components.
    closed = mask | ((graph @ mask.astype(int)) >= 2)
    included = np.flatnonzero(closed)
    _, labels = connected_components(graph[included][:, included], directed=False)
    total = mass.sum()
    result = []
    for label in np.unique(labels):
        vertices = included[labels == label]
        charged = vertices[mask[vertices]]
        if not charged.size:
            continue
        representative = int(charged[np.argmax(mass[charged] / area[charged])])
        confidence = float(sensor_energy * mass[charged].sum() / total)
        result.append(Region(vertices, representative, confidence))
    return tuple(
        sorted(result, key=lambda r: (-r.confidence_descriptive, r.representative))
    )


def solve_clinical(
    eeg,
    fs_hz,
    vertices_mm,
    faces,
    leadfield,
    *,
    highpass_hz,
    lowpass_hz,
    event_frames=None,
    eeg_channels=None,
    lead_channels=None,
) -> ClinicalResult:
    """Localize an already marked event with the five-family B estimator.

    EEG is in volts, shaped (channels,samples). Supply vertices in millimetres,
    zero-based triangular faces and an unwhitened BEM matrix (channels,3*vertices)
    with interleaved XYZ columns. Acquisition parameters follow prepare_clinical.
    Region scores describe relative energy only.
    """
    prepared = prepare_clinical(
        eeg,
        fs_hz,
        leadfield,
        highpass_hz=highpass_hz,
        lowpass_hz=lowpass_hz,
        event_frames=event_frames,
        eeg_channels=eeg_channels,
        lead_channels=lead_channels,
    )
    head = SourceSpace(vertices_mm, faces, prepared.leadfield, prepared.observations)
    source = _spatial(head, compact_sites(head))
    area = source.area_mm2
    if source.native.sum() <= 0:
        raise ArithmeticError("no positive localization mass")
    peak = int(np.argmax(source.native / area))
    core = _core(source.integral, area)
    graph = _adjacency(head.size, head.mesh.faces)
    energy = float(np.mean(abs(np.asarray(head.data)) ** 2))
    regions = _regions(source.integral, area, graph, energy, core)
    edges = head.mesh.metric.graph.data
    distance = (
        float(np.min(head.mesh.metric.distances([peak], core))) if len(core) else None
    )
    disagreement = bool(distance > np.median(edges)) if distance is not None else None
    return ClinicalResult(
        source,
        peak,
        head.mesh.vertices[peak].copy(),
        prepared.frequencies_hz,
        prepared.noise_window,
        prepared.event_samples,
        core,
        regions,
        distance,
        disagreement,
    )


def _choose_sensors(xyz, avail, n=33):
    avail = np.asarray(avail, dtype=int)
    if len(avail) < n or not np.isfinite(xyz[avail]).all():
        raise ValueError("insufficient finite measured electrodes")
    normalized = xyz[avail] - np.mean(xyz[avail], axis=0, keepdims=True)
    i = int(np.argmax(normalized[:, 2]))
    out = []
    nearest = np.full(len(avail), np.inf)
    for _ in range(n):
        out.append(i)
        nearest = np.minimum(nearest, np.sum((normalized - normalized[i]) ** 2, axis=1))
        nearest[out] = -np.inf
        i = int(np.argmax(nearest))
    return np.sort(avail[out])


def solve_clinical_mne(
    raw,
    forward,
    vertices_mm,
    faces,
    *,
    channels=None,
    highpass_hz=None,
    lowpass_hz=None,
    event_frames=None,
) -> ClinicalResult:
    """Localize a marked epoch supplied as MNE Raw and a free-orientation Forward.

    Supply the cortical mesh in the head coordinate frame. Forward sites are
    matched to mesh vertices by position. Explicit channel names preserve the
    prepared montage. Otherwise select 33 usable EEG electrodes by spacing.
    Optional passband limits narrow the values stored in the recording.
    """
    if forward.get("surf_ori"):
        from mne import convert_forward_solution

        forward = convert_forward_solution(
            forward, surf_ori=False, force_fixed=False, copy=True, verbose="error"
        )
    rr = np.asarray(forward["source_rr"]) * 1000.0
    field = forward["sol"]
    matrix = np.asarray(field["data"])
    names = tuple(field["row_names"])
    if len(set(names)) != len(names) or matrix.shape != (len(names), 3 * len(rr)):
        raise ValueError("expected unique sensor rows and three XYZ columns per source")
    sites = np.asarray(vertices_mm, dtype=float)
    if sites.ndim != 2 or sites.shape[1] != 3 or not len(sites):
        raise ValueError("expected a nonempty vertex array with three coordinates")
    delta, chosen = cKDTree(rr).query(sites)
    if delta.max() > 2e-5 or len(np.unique(chosen)) != len(sites):
        raise ValueError("mesh vertices must map uniquely to BEM sources")
    columns = (3 * chosen[:, None] + np.arange(3)).ravel()
    recorded = {
        name
        for name, kind in zip(raw.ch_names, raw.get_channel_types(), strict=True)
        if kind == "eeg"
    }
    available = recorded.difference(raw.info["bads"])
    if channels is None:
        positions = {ch["ch_name"]: ch["loc"][:3] for ch in forward["info"]["chs"]}
        pool = [i for i, name in enumerate(names) if name in available]
        if len(pool) == 33:
            rows = pool
        else:
            xyz = np.asarray(
                [positions.get(name, np.full(3, np.nan)) for name in names]
            )
            rows = _choose_sensors(xyz, pool)
        channels = tuple(names[i] for i in rows)
    else:
        channels = tuple(channels)
        if len(set(channels)) != len(channels) or not set(
            channels
        ) <= available.intersection(names):
            raise ValueError(
                "selected EEG channels must be unique and available in both inputs"
            )
        rows = [names.index(name) for name in channels]
    high, low = raw.info["highpass"], raw.info["lowpass"]
    return solve_clinical(
        raw.get_data(picks=list(channels)),
        raw.info["sfreq"],
        sites,
        faces,
        matrix[:, columns][rows],
        highpass_hz=high if highpass_hz is None else max(high, highpass_hz),
        lowpass_hz=low if lowpass_hz is None else min(low, lowpass_hz),
        event_frames=event_frames,
    )


__all__ = [
    "ClinicalInput",
    "ClinicalResult",
    "EEGSpectrum",
    "Region",
    "prepare_clinical",
    "prepare_eeg",
    "solve_clinical",
    "solve_clinical_mne",
]
