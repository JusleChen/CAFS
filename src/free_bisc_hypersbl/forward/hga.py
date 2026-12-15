"""Frequency-dependent three-layer HGA transfer on a common modal geometry."""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

EPSILON_ZERO = 8.8541878128e-12
ADMITTANCE_REFERENCE_HZ = 20.0
UNITS_TO_SECONDS = np.array([1e-12, 1e-9, 1e-6, 1e-3])
CONDUCTIVITY = np.array([0.33, 0.013, 0.33])

# Four-pole Cole-Cole coefficients for grey matter, cortical bone and wet skin.
# Gabriel, Lau and Gabriel (1996), equation 4, Table 1, doi 10.1088/0031-9155/41/11/003.
_COLE_COLE = (
    (
        4.0,
        0.02,
        (45.0, 400.0, 2.0e5, 4.5e7),
        (7.96, 15.92, 106.1, 5.305),
        (0.1, 0.15, 0.22, 0.0),
    ),
    (
        2.5,
        0.02,
        (10.0, 180.0, 5.0e3, 1.0e5),
        (13.26, 79.58, 159.15, 15.915),
        (0.2, 0.2, 0.2, 0.0),
    ),
    (
        4.0,
        0.0004,
        (39.0, 280.0, 3.0e4, 3.0e4),
        (7.96, 79.58, 1.59, 1.592),
        (0.1, 0.0, 0.16, 0.2),
    ),
)


def hga_admittance(frequency_hz: float) -> np.ndarray:
    """Layer admittances in S/m with a common real conductivity anchor at 20 Hz."""
    if not np.isfinite(frequency_hz) or frequency_hz < 0.0:
        raise ValueError("expected a nonnegative frequency")

    def spectrum(freq, parameter):
        eps_inf, ionic, weights, times, alpha = parameter
        omega = 2.0 * np.pi * freq
        eps = eps_inf + np.sum(
            np.asarray(weights)
            / (
                1.0
                + (1j * omega * np.asarray(times) * UNITS_TO_SECONDS)
                ** (1.0 - np.asarray(alpha))
            )
        )
        return ionic + 1j * omega * EPSILON_ZERO * eps

    f = max(frequency_hz, 10.0)
    return np.asarray(
        [
            base * spectrum(f, p) / spectrum(ADMITTANCE_REFERENCE_HZ, p).real
            for base, p in zip(CONDUCTIVITY, _COLE_COLE, strict=True)
        ]
    )


def _receiver(matrix, receiver, gamma):
    n = len(matrix) // 5
    brain, skull, scalp = gamma / CONDUCTIVITY
    matrix = matrix.astype(np.complex128, copy=True)
    matrix[n : 2 * n, :n] *= brain
    matrix[n : 2 * n, n : 3 * n] *= skull
    matrix[3 * n : 4 * n, n : 3 * n] *= skull
    matrix[3 * n : 4 * n, 3 * n :] *= scalp
    matrix[4 * n + 1 :, 3 * n :] *= scalp
    # The 4*n gauge row is a potential row. The impressed dipole's
    # primary potential is 1/gamma_brain, and its current flux is invariant.
    r = 1.0 / np.maximum(np.linalg.norm(matrix, axis=1), 1e-30)
    c = 1.0 / np.maximum(np.linalg.norm(matrix, axis=0), 1e-30)
    scaled = r[:, None] * matrix * c[None, :]
    factored = lu_factor(scaled, check_finite=False)
    receiver_rhs = (receiver * c).T
    # This is the linear map D C A_eq^{-1} R. The transpose here belongs to
    # algebraic linear solving. Covariance and inverse use Hermitian adjoints.
    dual = lu_solve(factored, receiver_rhs, trans=1, check_finite=False)
    transfer = dual.T * r
    residual = np.linalg.norm(scaled.T @ dual - receiver_rhs) / max(
        np.linalg.norm(receiver_rhs), 1e-30
    )
    if not np.isfinite(residual) or residual > 1e-9:
        raise ArithmeticError("HGA transfer failed the scaled residual bound")
    return transfer, 1.0 / brain


def hga_leadfields(
    system, receiver, source_rhs, frequencies_hz=(15.0, 29.0)
) -> np.ndarray:
    """Build unreferenced XYZ lead fields from the static HGA Galerkin operators.

    The (5N,5N) system uses regular brain, regular and decaying skull, and
    regular and decaying scalp blocks. The zero-mean gauge is row 4N.
    Receiver rows sample scalp potentials. The source RHS has shape
    (5N,vertices,3) with the primary potential followed by primary flux.
    The output axes are frequency, sensor and interleaved vertex XYZ.
    """
    matrix = np.asarray(system)
    receiver = np.asarray(receiver)
    rhs = np.asarray(source_rhs)
    bands = tuple(frequencies_hz)
    if (
        matrix.ndim != 2
        or not matrix.size
        or matrix.shape[0] != matrix.shape[1]
        or len(matrix) % 5
        or receiver.ndim != 2
        or not len(receiver)
        or receiver.shape[1] != len(matrix)
        or rhs.ndim != 3
        or rhs.shape[0] != len(matrix)
        or rhs.shape[1] < 1
        or rhs.shape[2] != 3
        or not bands
    ):
        raise ValueError("invalid HGA operator dimensions or empty frequency set")
    if not all(np.isfinite(v).all() for v in (matrix, receiver, rhs)):
        raise ValueError("HGA inputs must be finite")
    n = len(matrix) // 5
    fields = np.empty((len(bands), len(receiver), rhs.shape[1], 3), dtype=np.complex128)
    for band, hz in enumerate(bands):
        transfer, ratio = _receiver(matrix, receiver, hga_admittance(hz))
        for start in range(0, rhs.shape[1], 64):
            block = (
                rhs[:, start : start + 64]
                .astype(np.complex128, copy=True)
                .reshape(len(matrix), -1)
            )
            block[:n] *= ratio
            fields[band, :, start : start + 64] = (transfer @ block).reshape(
                len(receiver), -1, 3
            )
    if not np.isfinite(fields).all():
        raise ArithmeticError("nonfinite HGA lead field")
    return fields.reshape(len(bands), len(receiver), -1)
