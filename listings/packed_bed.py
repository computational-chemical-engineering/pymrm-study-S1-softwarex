"""Example 3: packed bed with a resolved catalyst particle at every axial cell.

Bulk c_b(z) and particles c_p(z, r) are one multi-index field c[i, j, s]: j < n_r are the
particle cells, j = n_r is the bulk. Each block is built on its own shape and placed into
the state with update_array_indices, so no index is computed by hand.
"""
import numpy as np
from scipy.sparse import eye_array
from pymrm import (construct_boundary_value_matrices, construct_convflux_upwind,
                   construct_div, construct_grad, update_array_indices, NumJac, newton)


def packed_bed(n_z=200, n_r=40, alpha=0.5, phi=2.0, biot=(5.0, 10.0), delta=(1.0, 0.5),
               K_A=1.0, K_B=2.0, linear=False):
    m = 2                                                  # species A, B
    bi, de = np.reshape(biot, (1, 1, m)), np.reshape(delta, (1, 1, m))
    shape = (n_z, n_r + 1, m)                              # c[:, :n_r] particles, c[:, n_r] bulk
    shape_p, shape_b = (n_z, n_r, m), (n_z, 1, m)
    at_p, at_b = (0, 0, 0), (0, n_r, 0)                    # where each domain sits in c
    z_f, r_f = np.linspace(0.0, 1.0, n_z + 1), np.linspace(0.0, 1.0, n_r + 1)

    def place(block, rows, cols, row_at, col_at):
        return update_array_indices(block, (rows, cols), (shape, shape), offset=(row_at, col_at))

    # bulk: plug flow with c_A = 1, c_B = 0 at the inlet
    bc_b = ({"a": 0, "b": 1, "d": [[1.0, 0.0]]}, {"a": 1, "b": 0, "d": 0})
    conv, conv_bc = construct_convflux_upwind(shape_b, z_f, bc=bc_b, v=1.0, axis=0)
    div_z = construct_div(shape_b, z_f, nu=0, axis=0)
    # particle: symmetry at r = 0, film at r = 1: dc/dr + (Bi/delta) c = (Bi/delta) c_b,
    # where d is a coefficient on the bulk field (shapes_d)
    bc_p = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": bi / de, "d": bi / de})
    grad, _, grad_b = construct_grad(shape_p, r_f, bc=bc_p, axis=1, shapes_d=(None, shape_b))
    div_r = construct_div(shape_p, r_f, nu=2, axis=1)     # sphere
    surf, surf_b = construct_boundary_value_matrices(     # c_s = surf c_p + surf_b c_b
        shape_p, r_f, bc=bc_p[1], axis=1, bound_id=1, shape_d=shape_b)
    d_f = np.broadcast_to(de, (n_z, n_r + 1, m)).reshape(-1, 1)
    film = 3 * alpha * np.broadcast_to(bi, shape_b).reshape(-1, 1)

    # particle: div(-delta grad c_p); bulk: dc_b/dz + 3 alpha Bi (c_b - c_s)
    lin = (place(div_r @ -(grad.multiply(d_f)), shape_p, shape_p, at_p, at_p)
           + place(div_r @ -(grad_b.multiply(d_f)), shape_p, shape_b, at_p, at_b)
           + place(div_z @ conv + (eye_array(n_z * m) - surf_b).multiply(film), shape_b, shape_b, at_b, at_b)
           + place(-surf.multiply(film), shape_b, shape_p, at_b, at_p)).tocsc()
    g_0 = np.zeros(shape)
    g_0[:, n_r:] = (div_z @ conv_bc).toarray().reshape(shape_b)

    def rate(c):
        c_A, c_B = c[..., 0], c[..., 1]
        rho = phi**2 * c_A if linear else phi**2 * c_A / (1 + K_A * c_A + K_B * c_B) ** 2
        r = np.stack([rho, -rho], axis=-1)                 # consumption of A, production of B
        r[:, n_r] = 0.0                                    # no reaction in the bulk
        return r

    numjac = NumJac(shape)                                 # one 2x2 block per cell

    def model(c):
        c = np.reshape(c, shape)
        f, jac_r = numjac(rate, c)
        return lin @ c.ravel() + g_0.ravel() + f.ravel(), lin + jac_r

    c_0 = np.zeros(shape)
    c_0[..., 0] = 1.0
    sol = newton(model, c_0, tol=1e-12, maxfev=50, solver="spsolve")
    return sol, model, shape, z_f, r_f, bc_b
