"""Small 3D linear-elastic FEM utilities for modal digital-twin tests.

The module builds structured tetrahedral cantilever meshes, assembles unit-
Young-modulus isotropic elasticity stiffness and consistent mass matrices,
applies a clamped-left boundary, and computes mass-normalised vibration modes.
It intentionally mirrors ``fem_elasticity.py`` but for 3D displacement fields.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh


@dataclass
class Elastic3DBasis:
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

    def free_rows_for_nodes(self, node_ids: np.ndarray, components: list[str] | tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        comp_index = {"ux": 0, "uy": 1, "uz": 2}
        pos = {int(d): i for i, d in enumerate(self.free_dofs)}
        rows: list[int] = []
        row_nodes: list[int] = []
        row_components: list[str] = []
        for node in np.asarray(node_ids, dtype=int):
            for comp in components:
                dof = 3 * int(node) + comp_index[str(comp)]
                if dof in pos:
                    rows.append(pos[dof])
                    row_nodes.append(int(node))
                    row_components.append(str(comp))
        return np.asarray(rows, dtype=int), np.asarray(row_nodes, dtype=int), np.asarray(row_components)

    def feature_rows(self, row_ids: np.ndarray, young: float, t: float) -> np.ndarray:
        omega = np.sqrt(np.maximum(float(young) * self.eigvals, 0.0))
        return self.modes[np.asarray(row_ids, dtype=int), :] * np.cos(omega * float(t))[None, :]

    def feature_matrix(self, young: float, t: float) -> np.ndarray:
        return self.feature_rows(np.arange(self.n_free), young, t)


def structured_cuboid_tet_mesh(nx: int, ny: int, nz: int, length: float, height: float, width: float):
    """Structured cuboid mesh split into six tetrahedra per brick."""
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, height, ny + 1)
    zs = np.linspace(0.0, width, nz + 1)
    nodes = np.array([(x, y, z) for x in xs for y in ys for z in zs], dtype=float)

    def nid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    elems: list[tuple[int, int, int, int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                n000 = nid(i, j, k)
                n100 = nid(i + 1, j, k)
                n010 = nid(i, j + 1, k)
                n110 = nid(i + 1, j + 1, k)
                n001 = nid(i, j, k + 1)
                n101 = nid(i + 1, j, k + 1)
                n011 = nid(i, j + 1, k + 1)
                n111 = nid(i + 1, j + 1, k + 1)
                elems.extend(
                    [
                        (n000, n100, n110, n111),
                        (n000, n110, n010, n111),
                        (n000, n010, n011, n111),
                        (n000, n011, n001, n111),
                        (n000, n001, n101, n111),
                        (n000, n101, n100, n111),
                    ]
                )
    return nodes, np.asarray(elems, dtype=int)


def _tet_B_and_volume(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    P = np.column_stack([np.ones(4), xyz])
    det = float(np.linalg.det(P))
    volume = abs(det) / 6.0
    if volume <= 0.0:
        raise ValueError("degenerate tetrahedron")
    coeff = np.linalg.inv(P)
    grads = coeff[1:, :].T
    B = np.zeros((6, 12), dtype=float)
    for a, (gx, gy, gz) in enumerate(grads):
        c = 3 * a
        B[0, c] = gx
        B[1, c + 1] = gy
        B[2, c + 2] = gz
        B[3, c + 1] = gz
        B[3, c + 2] = gy
        B[4, c] = gz
        B[4, c + 2] = gx
        B[5, c] = gy
        B[5, c + 1] = gx
    return B, volume


def assemble_linear_elastic_3d(
    nodes: np.ndarray,
    elements: np.ndarray,
    nu: float,
    density: float = 1.0,
    element_stiffness: np.ndarray | None = None,
):
    """Assemble 3D isotropic linear elasticity matrices for E=1."""
    ndof = 3 * nodes.shape[0]
    if element_stiffness is None:
        element_stiffness = np.ones(elements.shape[0], dtype=float)
    element_stiffness = np.asarray(element_stiffness, dtype=float)
    if element_stiffness.shape != (elements.shape[0],):
        raise ValueError("element_stiffness must have one value per tetrahedron")
    if np.any(element_stiffness <= 0.0):
        raise ValueError("element_stiffness values must be positive")

    lame_lambda = float(nu) / ((1.0 + float(nu)) * (1.0 - 2.0 * float(nu)))
    lame_mu = 1.0 / (2.0 * (1.0 + float(nu)))
    D = np.array(
        [
            [lame_lambda + 2 * lame_mu, lame_lambda, lame_lambda, 0, 0, 0],
            [lame_lambda, lame_lambda + 2 * lame_mu, lame_lambda, 0, 0, 0],
            [lame_lambda, lame_lambda, lame_lambda + 2 * lame_mu, 0, 0, 0],
            [0, 0, 0, lame_mu, 0, 0],
            [0, 0, 0, 0, lame_mu, 0],
            [0, 0, 0, 0, 0, lame_mu],
        ],
        dtype=float,
    )

    rows: list[int] = []
    cols: list[int] = []
    kvals: list[float] = []
    mvals: list[float] = []
    mass_template = np.full((4, 4), 1.0)
    np.fill_diagonal(mass_template, 2.0)
    for eidx, elem in enumerate(elements):
        B, volume = _tet_B_and_volume(nodes[elem])
        Ke = float(element_stiffness[eidx]) * volume * (B.T @ D @ B)
        Me4 = float(density) * volume / 20.0 * mass_template
        dofs = np.array([[3 * n, 3 * n + 1, 3 * n + 2] for n in elem], dtype=int).ravel()
        Me = np.zeros((12, 12), dtype=float)
        for a in range(4):
            for b in range(4):
                for comp in range(3):
                    Me[3 * a + comp, 3 * b + comp] = Me4[a, b]
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.extend(rr.ravel().tolist())
        cols.extend(cc.ravel().tolist())
        kvals.extend(Ke.ravel().tolist())
        mvals.extend(Me.ravel().tolist())
    K = coo_matrix((kvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    M = coo_matrix((mvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K, M


def clamped_left_dofs_3d(nodes: np.ndarray, tol: float = 1e-12):
    left = np.where(np.abs(nodes[:, 0] - nodes[:, 0].min()) <= tol)[0]
    fixed = np.sort(np.concatenate([3 * left, 3 * left + 1, 3 * left + 2]))
    all_dofs = np.arange(3 * nodes.shape[0], dtype=int)
    free = np.setdiff1d(all_dofs, fixed)
    return free, fixed


def build_elastic3d_basis_from_mesh(
    nodes: np.ndarray,
    elements: np.ndarray,
    nu: float,
    n_modes: int,
    density: float = 1.0,
    element_stiffness: np.ndarray | None = None,
) -> Elastic3DBasis:
    K_full, M_full = assemble_linear_elastic_3d(nodes, elements, nu, density, element_stiffness)
    free, fixed = clamped_left_dofs_3d(nodes)
    K = K_full[free, :][:, free].tocsr()
    M = M_full[free, :][:, free].tocsr()
    eigvals, modes = eigsh(K, k=int(n_modes), M=M, sigma=0.0, which="LM")
    order = np.argsort(eigvals)
    eigvals = np.asarray(eigvals[order], dtype=float)
    modes = np.asarray(modes[:, order], dtype=float)
    for j in range(modes.shape[1]):
        mass_norm = float(np.sqrt(modes[:, j].T @ (M @ modes[:, j])))
        modes[:, j] /= mass_norm
        if modes[np.argmax(np.abs(modes[:, j])), j] < 0:
            modes[:, j] *= -1.0
    return Elastic3DBasis(nodes, elements, free, fixed, K, M, eigvals, modes)


def build_cuboid_cantilever_basis(
    nx: int,
    ny: int,
    nz: int,
    length: float,
    height: float,
    width: float,
    nu: float,
    n_modes: int,
    density: float = 1.0,
    element_stiffness: np.ndarray | None = None,
) -> Elastic3DBasis:
    nodes, elements = structured_cuboid_tet_mesh(nx, ny, nz, length, height, width)
    return build_elastic3d_basis_from_mesh(nodes, elements, nu, n_modes, density, element_stiffness)


def modal_displacement3d(modes: np.ndarray, eigvals: np.ndarray, coeffs: np.ndarray, young: float, t: float) -> np.ndarray:
    omega = np.sqrt(np.maximum(float(young) * eigvals, 0.0))
    return modes @ (np.asarray(coeffs, dtype=float) * np.cos(omega * float(t)))


def modal_velocity3d(modes: np.ndarray, eigvals: np.ndarray, coeffs: np.ndarray, young: float, t: float) -> np.ndarray:
    omega = np.sqrt(np.maximum(float(young) * eigvals, 0.0))
    return modes @ (-np.asarray(coeffs, dtype=float) * omega * np.sin(omega * float(t)))


def continued_displacement3d(modes: np.ndarray, eigvals: np.ndarray, q0: np.ndarray, qdot0: np.ndarray, young: float, tau: float) -> np.ndarray:
    omega = np.sqrt(np.maximum(float(young) * eigvals, 1e-300))
    q = q0 * np.cos(omega * float(tau)) + (qdot0 / omega) * np.sin(omega * float(tau))
    return modes @ q


def element_centroids3d(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    return nodes[elements].mean(axis=1)
