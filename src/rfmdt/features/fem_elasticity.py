"""Small plane-stress FEM utilities for operator-adapted elastic modes.

The routines here intentionally stay dependency-light: only NumPy/SciPy sparse
linear algebra is used. They build structured triangular elasticity meshes,
assemble unit-Young-modulus stiffness and mass matrices, apply a clamped-left
boundary, and compute mass-normalised vibration modes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh


@dataclass
class ElasticFEMBasis:
    nodes: np.ndarray
    elements: np.ndarray
    free_dofs: np.ndarray
    fixed_dofs: np.ndarray
    K_unit: csr_matrix
    M: csr_matrix
    eigvals: np.ndarray
    modes: np.ndarray

    @property
    def n_free(self) -> int:
        return int(self.free_dofs.size)

    @property
    def n_modes(self) -> int:
        return int(self.eigvals.size)

    def free_rows_for_nodes(self, node_ids: np.ndarray, component: str = "uy") -> np.ndarray:
        """Return row indices in the reduced displacement vector for sensor DOFs."""
        comp = {"ux": 0, "uy": 1}[component]
        full = 2 * np.asarray(node_ids, dtype=int) + comp
        pos = {int(d): i for i, d in enumerate(self.free_dofs)}
        return np.array([pos[int(d)] for d in full if int(d) in pos], dtype=int)

    def feature_rows(self, row_ids: np.ndarray, young: float, t: float) -> np.ndarray:
        """Rows of the modal displacement feature matrix at time t."""
        omega = np.sqrt(np.maximum(young * self.eigvals, 0.0))
        return self.modes[np.asarray(row_ids, dtype=int), :] * np.cos(omega * float(t))[None, :]

    def feature_matrix(self, young: float, t: float) -> np.ndarray:
        return self.feature_rows(np.arange(self.n_free), young, t)


def structured_cantilever_mesh(nx: int, ny: int, length: float, height: float):
    """Structured rectangle [0,L]x[0,H] split into two triangles per cell."""
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, height, ny + 1)
    nodes = np.array([(x, y) for x in xs for y in ys], dtype=float)

    def nid(i: int, j: int) -> int:
        return i * (ny + 1) + j

    elems = []
    for i in range(nx):
        for j in range(ny):
            n00 = nid(i, j)
            n10 = nid(i + 1, j)
            n01 = nid(i, j + 1)
            n11 = nid(i + 1, j + 1)
            elems.append((n00, n10, n11))
            elems.append((n00, n11, n01))
    return nodes, np.asarray(elems, dtype=int)


def _drop_unused_nodes(nodes: np.ndarray, elements: np.ndarray):
    used = np.unique(elements.ravel())
    remap = -np.ones(nodes.shape[0], dtype=int)
    remap[used] = np.arange(used.size)
    return nodes[used], remap[elements]


def structured_plate_with_holes_mesh(
    nx: int,
    ny: int,
    length: float,
    height: float,
    holes: list[dict[str, float]] | None = None,
):
    """Structured triangular plate mesh with centroid-cut elliptical holes.

    Each hole dictionary accepts ``cx``, ``cy`` and either ``radius`` or
    anisotropic radii ``rx``/``ry``. The centroid rule keeps the implementation
    light while still producing a non-box FEM topology for modal studies.
    """
    nodes, elements = structured_cantilever_mesh(nx, ny, length, height)
    if not holes:
        return nodes, elements
    centroids = nodes[elements].mean(axis=1)
    keep = np.ones(elements.shape[0], dtype=bool)
    for hole in holes:
        cx = float(hole["cx"])
        cy = float(hole["cy"])
        radius = float(hole.get("radius", 0.0))
        rx = float(hole.get("rx", radius))
        ry = float(hole.get("ry", radius))
        if rx <= 0.0 or ry <= 0.0:
            raise ValueError("hole radii must be positive")
        inside = ((centroids[:, 0] - cx) / rx) ** 2 + ((centroids[:, 1] - cy) / ry) ** 2 <= 1.0
        keep &= ~inside
    return _drop_unused_nodes(nodes, elements[keep])


def _cst_B_and_area(xy: np.ndarray):
    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]
    area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(area2)
    if area <= 0:
        raise ValueError("degenerate triangle")
    b = np.array([y2 - y3, y3 - y1, y1 - y2], dtype=float)
    c = np.array([x3 - x2, x1 - x3, x2 - x1], dtype=float)
    B = np.zeros((3, 6), dtype=float)
    for a in range(3):
        B[0, 2 * a] = b[a]
        B[1, 2 * a + 1] = c[a]
        B[2, 2 * a] = c[a]
        B[2, 2 * a + 1] = b[a]
    B /= 2.0 * area
    return B, area


def assemble_plane_stress(
    nodes: np.ndarray,
    elements: np.ndarray,
    nu: float,
    thickness: float = 1.0,
    density: float = 1.0,
    element_stiffness: np.ndarray | None = None,
):
    """Assemble K for E=1 and the consistent mass matrix.

    ``element_stiffness`` optionally scales the stiffness of each element. It is
    useful for local-damage or heterogeneous-material truth models while keeping
    the global Young-modulus multiplier separate.
    """
    ndof = 2 * nodes.shape[0]
    if element_stiffness is None:
        element_stiffness = np.ones(elements.shape[0], dtype=float)
    element_stiffness = np.asarray(element_stiffness, dtype=float)
    if element_stiffness.shape != (elements.shape[0],):
        raise ValueError("element_stiffness must have one value per element")
    if np.any(element_stiffness <= 0.0):
        raise ValueError("element_stiffness values must be positive")
    rows: list[int] = []
    cols: list[int] = []
    kvals: list[float] = []
    mvals: list[float] = []
    D = np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]],
        dtype=float,
    ) / (1.0 - nu**2)
    m_template = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]])
    for eidx, elem in enumerate(elements):
        xy = nodes[elem]
        B, area = _cst_B_and_area(xy)
        Ke = float(element_stiffness[eidx]) * thickness * area * (B.T @ D @ B)
        Me3 = density * thickness * area / 12.0 * m_template
        dofs = np.array([[2 * n, 2 * n + 1] for n in elem], dtype=int).ravel()
        Me = np.zeros((6, 6), dtype=float)
        for a in range(3):
            for b in range(3):
                Me[2 * a, 2 * b] = Me3[a, b]
                Me[2 * a + 1, 2 * b + 1] = Me3[a, b]
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.extend(rr.ravel().tolist())
        cols.extend(cc.ravel().tolist())
        kvals.extend(Ke.ravel().tolist())
        mvals.extend(Me.ravel().tolist())
    K = coo_matrix((kvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    M = coo_matrix((mvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K, M


def clamped_left_dofs(nodes: np.ndarray, tol: float = 1e-12):
    left = np.where(np.abs(nodes[:, 0] - nodes[:, 0].min()) <= tol)[0]
    fixed = np.sort(np.concatenate([2 * left, 2 * left + 1]))
    all_dofs = np.arange(2 * nodes.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    return free, fixed


def build_cantilever_basis(
    nx: int,
    ny: int,
    length: float,
    height: float,
    nu: float,
    n_modes: int,
    thickness: float = 1.0,
    density: float = 1.0,
) -> ElasticFEMBasis:
    nodes, elements = structured_cantilever_mesh(nx, ny, length, height)
    return build_elastic_basis_from_mesh(nodes, elements, nu, n_modes, thickness, density)


def build_elastic_basis_from_mesh(
    nodes: np.ndarray,
    elements: np.ndarray,
    nu: float,
    n_modes: int,
    thickness: float = 1.0,
    density: float = 1.0,
    element_stiffness: np.ndarray | None = None,
) -> ElasticFEMBasis:
    """Build a clamped-left modal basis from an arbitrary triangular mesh."""
    K_full, M_full = assemble_plane_stress(nodes, elements, nu, thickness, density, element_stiffness)
    free, fixed = clamped_left_dofs(nodes)
    K = K_full[free, :][:, free].tocsr()
    M = M_full[free, :][:, free].tocsr()
    eigvals, modes = eigsh(K, k=n_modes, M=M, sigma=0.0, which="LM")
    order = np.argsort(eigvals)
    eigvals = np.asarray(eigvals[order], dtype=float)
    modes = np.asarray(modes[:, order], dtype=float)
    for j in range(modes.shape[1]):
        mass_norm = float(np.sqrt(modes[:, j].T @ (M @ modes[:, j])))
        modes[:, j] /= mass_norm
        if modes[np.argmax(np.abs(modes[:, j])), j] < 0:
            modes[:, j] *= -1.0
    return ElasticFEMBasis(nodes, elements, free, fixed, K, M, eigvals, modes)


def build_plate_hole_basis(
    nx: int,
    ny: int,
    length: float,
    height: float,
    holes: list[dict[str, float]],
    nu: float,
    n_modes: int,
    thickness: float = 1.0,
    density: float = 1.0,
    element_stiffness: np.ndarray | None = None,
) -> ElasticFEMBasis:
    nodes, elements = structured_plate_with_holes_mesh(nx, ny, length, height, holes)
    return build_elastic_basis_from_mesh(nodes, elements, nu, n_modes, thickness, density, element_stiffness)


def modal_displacement(
    modes: np.ndarray,
    eigvals: np.ndarray,
    coeffs: np.ndarray,
    young: float,
    t: float,
    damage_ratio: float | None = None,
    damage_time: float | None = None,
) -> np.ndarray:
    """Free vibration from modal amplitudes, optionally after global stiffness loss."""
    coeffs = np.asarray(coeffs, dtype=float)
    omega0 = np.sqrt(np.maximum(young * eigvals, 0.0))
    if damage_ratio is None or damage_time is None or t <= damage_time:
        q = coeffs * np.cos(omega0 * t)
    else:
        td = float(damage_time)
        tau = float(t) - td
        omegad = np.sqrt(np.maximum(young * damage_ratio * eigvals, 1e-300))
        qd = coeffs * np.cos(omega0 * td)
        vd = -coeffs * omega0 * np.sin(omega0 * td)
        q = qd * np.cos(omegad * tau) + (vd / omegad) * np.sin(omegad * tau)
    return modes @ q
