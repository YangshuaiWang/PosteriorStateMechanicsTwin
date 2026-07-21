import numpy as np

from rfmdt.features.elasticity3d import (
    build_elastic3d_basis_from_mesh,
    modal_displacement3d,
    structured_cuboid_tet_mesh,
)


def test_elasticity3d_basis_shapes_and_sensor_rows():
    nodes, elements = structured_cuboid_tet_mesh(2, 1, 1, 2.0, 1.0, 0.5)
    basis = build_elastic3d_basis_from_mesh(nodes, elements, nu=0.30, n_modes=4)

    assert nodes.shape == (12, 3)
    assert elements.shape == (12, 4)
    assert basis.n_modes == 4
    assert basis.modes.shape == (basis.n_free, 4)
    assert np.all(basis.eigvals > 0.0)

    right_nodes = np.where(np.isclose(nodes[:, 0], nodes[:, 0].max()))[0]
    rows, row_nodes, comps = basis.free_rows_for_nodes(right_nodes[:2], ["uy", "uz"])
    assert rows.shape == (4,)
    assert row_nodes.shape == (4,)
    assert set(comps.tolist()) == {"uy", "uz"}

    Phi = basis.feature_rows(rows, young=1.0, t=0.25)
    coeffs = np.array([0.1, -0.04, 0.02, 0.01])
    u = modal_displacement3d(basis.modes, basis.eigvals, coeffs, young=1.0, t=0.25)
    assert Phi.shape == (4, 4)
    np.testing.assert_allclose(Phi @ coeffs, u[rows])
