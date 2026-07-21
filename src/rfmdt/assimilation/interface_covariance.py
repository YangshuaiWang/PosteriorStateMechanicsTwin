"""Structured model-error covariance and low-rank interface whitening.

The legacy block handoff adds ``sigma_Q**2 * I`` to the pushed-forward field
covariance and factors the resulting dense interface matrix.  This module adds
two capabilities without changing the Gaussian information passed downstream:

* a deterministic low-rank-plus-diagonal model-error covariance; and
* an exact low-rank square-root action for matrices of the form
  ``diag_sigma**2 I + W W.T``.

The RBF factor uses a deterministic Nyström construction.  No reference field is
needed to build it; its hyperparameters can be selected with sensor prequential
scores by replaying the existing recursion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.linalg import solve_triangular


def _as_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points[:, None]
    if points.ndim != 2 or points.shape[0] == 0:
        raise ValueError("interface points must have shape (n, d) with n > 0")
    if not np.all(np.isfinite(points)):
        raise ValueError("interface points must be finite")
    return points


def _sqdist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x2 = np.sum(x * x, axis=1)[:, None]
    y2 = np.sum(y * y, axis=1)[None, :]
    return np.maximum(x2 + y2 - 2.0 * (x @ y.T), 0.0)


def _farthest_point_indices(points: np.ndarray, rank: int) -> np.ndarray:
    """Deterministic farthest-point landmarks, starting nearest the centroid."""
    n = points.shape[0]
    rank = int(max(1, min(rank, n)))
    centre = np.mean(points, axis=0, keepdims=True)
    first = int(np.argmin(_sqdist(points, centre)[:, 0]))
    selected = [first]
    min_d2 = _sqdist(points, points[[first]])[:, 0]
    for _ in range(1, rank):
        nxt = int(np.argmax(min_d2))
        selected.append(nxt)
        min_d2 = np.minimum(min_d2, _sqdist(points, points[[nxt]])[:, 0])
    return np.asarray(selected, dtype=int)


@dataclass(frozen=True)
class StructuredInterfaceCovariance:
    """Low-rank RBF model discrepancy plus an independent diagonal floor.

    Parameters are standard deviations, rather than variances.  Setting
    ``corr_sigma=0`` recovers the scalar legacy model ``diag_sigma**2 I``.
    ``rank`` controls the Nyström factor dimension and therefore the cost of
    the correlated discrepancy term.
    """

    diag_sigma: float
    corr_sigma: float = 0.0
    length_scale: float = 0.2
    rank: int = 0
    jitter: float = 1.0e-10

    def __post_init__(self):
        if not np.isfinite(self.diag_sigma) or self.diag_sigma <= 0.0:
            raise ValueError("diag_sigma must be finite and positive")
        if not np.isfinite(self.corr_sigma) or self.corr_sigma < 0.0:
            raise ValueError("corr_sigma must be finite and non-negative")
        if self.corr_sigma > 0.0 and (not np.isfinite(self.length_scale) or self.length_scale <= 0.0):
            raise ValueError("length_scale must be finite and positive")
        if int(self.rank) < 0:
            raise ValueError("rank must be non-negative")
        if not np.isfinite(self.jitter) or self.jitter <= 0.0:
            raise ValueError("jitter must be finite and positive")

    @property
    def label(self) -> str:
        return (
            f"diag={self.diag_sigma:.6g},corr={self.corr_sigma:.6g},"
            f"ell={self.length_scale:.6g},rank={int(self.rank)}"
        )

    def lowrank_factor(self, points: np.ndarray, components: np.ndarray | None = None) -> np.ndarray:
        # ``components`` is accepted and ignored so that this component-blind model
        # and ComponentAwareInterfaceCovariance share the whitening code path.
        points = _as_points(points)
        n = points.shape[0]
        if self.corr_sigma == 0.0 or int(self.rank) == 0:
            return np.zeros((n, 0), dtype=float)

        rank = min(int(self.rank), n)
        idx = _farthest_point_indices(points, rank)
        landmarks = points[idx]
        ell2 = self.length_scale * self.length_scale
        cross = np.exp(-0.5 * _sqdist(points, landmarks) / ell2)
        core = np.exp(-0.5 * _sqdist(landmarks, landmarks) / ell2)
        core = 0.5 * (core + core.T) + self.jitter * np.eye(rank)
        L = np.linalg.cholesky(core)
        # cross @ core^{-1/2}; solve on the small landmark system only.
        factor = solve_triangular(L, cross.T, lower=True).T
        return self.corr_sigma * factor

    def matrix(self, points: np.ndarray, components: np.ndarray | None = None) -> np.ndarray:
        points = _as_points(points)
        U = self.lowrank_factor(points, components)
        return (self.diag_sigma ** 2) * np.eye(points.shape[0]) + U @ U.T


@dataclass(frozen=True)
class ComponentAwareInterfaceCovariance:
    """Component-aware interface discrepancy for vector fields.

    The interface degrees of freedom of a vector field stack several displacement
    components at each node, and a physical discrepancy need not have the same
    amplitude in each component.  This model keeps the shared spatial Nyström
    factor of :class:`StructuredInterfaceCovariance` and scales the correlated
    contribution of row :math:`i` by a per-component amplitude
    ``component_scales[c_i]``, where ``c_i`` is the component index of that row.

    With ``component_scales`` all equal this reduces exactly to the component-blind
    :class:`StructuredInterfaceCovariance`; the independent diagonal floor
    ``diag_sigma**2 I`` is left component-blind, since it represents unstructured
    residual noise.  The correlated factor for row ``i`` is
    ``s_{c_i} * corr_sigma * (spatial Nystrom factor)_i``.
    """

    diag_sigma: float
    corr_sigma: float = 0.0
    length_scale: float = 0.2
    rank: int = 0
    component_scales: tuple = (1.0,)
    jitter: float = 1.0e-10

    def __post_init__(self):
        if not np.isfinite(self.diag_sigma) or self.diag_sigma <= 0.0:
            raise ValueError("diag_sigma must be finite and positive")
        if not np.isfinite(self.corr_sigma) or self.corr_sigma < 0.0:
            raise ValueError("corr_sigma must be finite and non-negative")
        if self.corr_sigma > 0.0 and (not np.isfinite(self.length_scale) or self.length_scale <= 0.0):
            raise ValueError("length_scale must be finite and positive")
        if int(self.rank) < 0:
            raise ValueError("rank must be non-negative")
        scales = np.asarray(self.component_scales, dtype=float)
        if scales.ndim != 1 or scales.size == 0 or np.any(scales < 0.0) or not np.all(np.isfinite(scales)):
            raise ValueError("component_scales must be a finite non-negative 1-D sequence")
        if not np.isfinite(self.jitter) or self.jitter <= 0.0:
            raise ValueError("jitter must be finite and positive")

    @property
    def label(self) -> str:
        scales = ",".join(f"{s:.3g}" for s in self.component_scales)
        return (
            f"diag={self.diag_sigma:.6g},corr={self.corr_sigma:.6g},"
            f"ell={self.length_scale:.6g},rank={int(self.rank)},scales=[{scales}]"
        )

    def _base(self) -> StructuredInterfaceCovariance:
        return StructuredInterfaceCovariance(
            diag_sigma=self.diag_sigma,
            corr_sigma=self.corr_sigma,
            length_scale=self.length_scale,
            rank=int(self.rank),
            jitter=self.jitter,
        )

    def lowrank_factor(self, points: np.ndarray, components: np.ndarray | None = None) -> np.ndarray:
        points = _as_points(points)
        factor = self._base().lowrank_factor(points)
        if factor.shape[1] == 0:
            return factor
        if components is None:
            raise ValueError("ComponentAwareInterfaceCovariance requires per-row component indices")
        components = np.asarray(components, dtype=int).ravel()
        if components.shape[0] != points.shape[0]:
            raise ValueError("components must have one entry per interface row")
        scales = np.asarray(self.component_scales, dtype=float)
        if components.max(initial=0) >= scales.size:
            raise ValueError("component index exceeds the number of component_scales")
        return scales[components][:, None] * factor

    def matrix(self, points: np.ndarray, components: np.ndarray | None = None) -> np.ndarray:
        points = _as_points(points)
        U = self.lowrank_factor(points, components)
        return (self.diag_sigma ** 2) * np.eye(points.shape[0]) + U @ U.T


def coerce_interface_covariance(spec, points: np.ndarray) -> StructuredInterfaceCovariance | np.ndarray:
    """Normalize legacy scalar, structured, callable, or explicit covariance input."""
    points = _as_points(points)
    if isinstance(spec, (StructuredInterfaceCovariance, ComponentAwareInterfaceCovariance)):
        return spec
    if np.isscalar(spec):
        return StructuredInterfaceCovariance(diag_sigma=float(spec))
    if callable(spec):
        spec = spec(points)
    matrix = np.asarray(spec, dtype=float)
    if matrix.shape != (points.shape[0], points.shape[0]):
        raise ValueError(
            f"interface covariance has shape {matrix.shape}, expected {(points.shape[0], points.shape[0])}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("interface covariance must be finite")
    return 0.5 * (matrix + matrix.T)


def inverse_sqrt_lowrank_action(diag_sigma: float, W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Apply ``(diag_sigma**2 I + W W.T)^(-1/2)`` without a dense factor.

    The returned symmetric inverse square root is a valid Gaussian whitener.  It
    need not equal a Cholesky inverse; both produce the same information matrix.
    """
    diag_sigma = float(diag_sigma)
    if not np.isfinite(diag_sigma) or diag_sigma <= 0.0:
        raise ValueError("diag_sigma must be finite and positive")
    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    if W.ndim != 2:
        raise ValueError("W must be a matrix")
    if X.shape[0] != W.shape[0]:
        raise ValueError("W and X must have the same leading dimension")
    if W.shape[1] == 0:
        return X / diag_sigma

    U, singular, _ = np.linalg.svd(W, full_matrices=False)
    tol = np.finfo(float).eps * max(W.shape) * (singular[0] if singular.size else 0.0)
    keep = singular > tol
    if not np.any(keep):
        return X / diag_sigma
    U = U[:, keep]
    singular = singular[keep]
    coeff = 1.0 / np.sqrt(diag_sigma * diag_sigma + singular * singular) - 1.0 / diag_sigma
    return X / diag_sigma + U @ (coeff[:, None] * (U.T @ X))


def candidate_grid(
    diag_sigmas: Iterable[float],
    corr_sigmas: Iterable[float],
    length_scales: Iterable[float],
    ranks: Iterable[int],
) -> list[StructuredInterfaceCovariance]:
    """Build a deterministic structured-covariance candidate grid."""
    out: list[StructuredInterfaceCovariance] = []
    for diag in diag_sigmas:
        for corr in corr_sigmas:
            if float(corr) == 0.0:
                out.append(StructuredInterfaceCovariance(diag_sigma=float(diag)))
                continue
            for ell in length_scales:
                for rank in ranks:
                    out.append(
                        StructuredInterfaceCovariance(
                            diag_sigma=float(diag),
                            corr_sigma=float(corr),
                            length_scale=float(ell),
                            rank=int(rank),
                        )
                    )
    # Remove duplicates created by the corr=0 branch.
    unique = {item.label: item for item in out}
    return list(unique.values())


def component_candidate_grid(
    diag_sigmas: Iterable[float],
    corr_sigmas: Iterable[float],
    length_scales: Iterable[float],
    ranks: Iterable[int],
    component_scale_patterns: Iterable[Iterable[float]],
) -> list[ComponentAwareInterfaceCovariance]:
    """Component-aware candidate grid.

    Each entry combines the shared spatial hyperparameters with one per-component
    amplitude pattern.  Patterns are normalised so that their largest entry is one,
    which removes the scale degeneracy between ``corr_sigma`` and the pattern; the
    all-ones pattern reproduces the component-blind model.
    """
    normalised: list[tuple] = []
    seen: set[tuple] = set()
    for pattern in component_scale_patterns:
        arr = np.asarray(list(pattern), dtype=float)
        peak = float(np.max(arr)) if arr.size else 0.0
        if peak <= 0.0:
            raise ValueError("each component-scale pattern needs a positive entry")
        key = tuple(np.round(arr / peak, 6).tolist())
        if key not in seen:
            seen.add(key)
            normalised.append(key)

    out: list[ComponentAwareInterfaceCovariance] = []
    for diag in diag_sigmas:
        for corr in corr_sigmas:
            if float(corr) == 0.0:
                continue
            for ell in length_scales:
                for rank in ranks:
                    for pattern in normalised:
                        out.append(
                            ComponentAwareInterfaceCovariance(
                                diag_sigma=float(diag),
                                corr_sigma=float(corr),
                                length_scale=float(ell),
                                rank=int(rank),
                                component_scales=pattern,
                            )
                        )
    unique = {item.label: item for item in out}
    return list(unique.values())
