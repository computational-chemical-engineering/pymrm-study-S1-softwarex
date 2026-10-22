"""Example 4: 2-D channel with a catalytic wall at y = 0.

The field is c[i, j, 0]. With wall="unknown", j = 0 holds the wall concentration c_w and
j >= 1 the fluid cells: the fluid sees the wall rate as a flux condition, and c_w is the wall
value of the fluid for that flux. With wall="cell", the rate is evaluated at the cell next to
the wall (the first, first-order version of the example).
"""
import numpy as np
from scipy.sparse import eye_array
from pymrm import (construct_boundary_value_matrices, construct_convflux_upwind, construct_div,
                   construct_grad, generate_grid, update_array_indices, NumJac, newton)

L, H, D, u_max, k_s, K = 4.0, 1.0, 0.1, 1.0, 0.4, 2.0


def wall_rate(c_w):
    return k_s * c_w / (1.0 + K * c_w)


def channel(n_x, n_y, wall="unknown"):
    shape_f, shape_w = (n_x, n_y, 1), (n_x, 1, 1)          # fluid cells, wall values
    n_w = 1 if wall == "unknown" else 0
    shape = (n_x, n_y + n_w, 1)
    at_w, at_f = (0, 0, 0), (0, n_w, 0)
    x_f, x_c = generate_grid(n_x, [0, L], generate_x_c=True)
    y_f, y_c = generate_grid(n_y, [0, H], generate_x_c=True)
    u = u_max * (2 * y_c / H - (y_c / H) ** 2)              # 0 at the wall, u_max at y = H
    v = np.broadcast_to(u[None, :, None], (n_x + 1, n_y, 1))

    def place(block, rows, cols, row_at, col_at):
        return update_array_indices(block, (rows, cols), (shape, shape), offset=(row_at, col_at))

    # x: inlet c = 1, zero-gradient outlet; y = H: symmetry.
    # y = 0 (outward normal -y): D dc/dy = r, that is dc/dn = -r/D, with r an external field
    conv, conv_bc = construct_convflux_upwind(
        shape_f, x_f, x_c, bc=({"a": 0, "b": 1, "d": 1}, {"a": 1, "b": 0, "d": 0}), v=v, axis=0)
    bc_wall = {"a": 1, "b": 0, "d": -1 / D}
    grad, grad_r, _ = construct_grad(shape_f, y_f, y_c, bc=(bc_wall, {"a": 1, "b": 0, "d": 0}),
                                     axis=1, shapes_d=(shape_w, None))
    div_x = construct_div(shape_f, x_f, nu=0, axis=0)
    div_y = construct_div(shape_f, y_f, nu=0, axis=1)
    lin = place(div_x @ conv - D * (div_y @ grad), shape_f, shape_f, at_f, at_f)
    rate_to_c = place(-D * (div_y @ grad_r), shape_f, shape_w, at_f, at_w)
    if wall == "unknown":
        # wall rows: c_w - (c_s c_fluid + c_s_r r(c_w)) = 0
        c_s, c_s_r = construct_boundary_value_matrices(
            shape_f, y_f, y_c, bc=bc_wall, axis=1, bound_id=0, shape_d=shape_w)
        lin = lin + place(eye_array(n_x), shape_w, shape_w, at_w, at_w) \
            + place(-c_s, shape_w, shape_f, at_w, at_f)
        rate_to_c = rate_to_c + place(-c_s_r, shape_w, shape_w, at_w, at_w)
    lin, rate_to_c = lin.tocsc(), rate_to_c.tocsc()
    g_0 = np.zeros(shape)
    g_0[:, n_w:] = (div_x @ conv_bc).toarray().reshape(shape_f)

    def rate(c):                                             # r(c) at j = 0, zero elsewhere
        r = np.zeros_like(c)
        r[:, 0] = wall_rate(c[:, 0])
        return r

    numjac = NumJac(shape)                                   # 1x1 blocks: a diagonal

    def model(c):
        c = np.reshape(c, shape)
        f, jac_r = numjac(rate, c)
        return lin @ c.ravel() + g_0.ravel() + rate_to_c @ f.ravel(), lin + rate_to_c @ jac_r

    sol = newton(model, np.ones(shape), tol=1e-12, maxfev=50, solver="spsolve")
    c_fluid = sol.x.reshape(shape)[:, n_w:, 0]
    return sol, model, c_fluid, dict(x_f=x_f, x_c=x_c, y_f=y_f, y_c=y_c, u=u)


def conversion(grid, c_fluid):
    dy = np.diff(grid["y_f"])
    return 1.0 - np.sum(grid["u"] * c_fluid[-1, :] * dy) / np.sum(grid["u"] * dy)
