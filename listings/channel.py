"""Example 4: 2-D channel with a catalytic wall at y = 0.

The field is c[i, j, 0]. With wall="unknown", j = 0 holds the wall concentration c_w and
j >= 1 the fluid cells: the fluid sees the wall rate as a flux condition, and c_w is the wall
value of the fluid for that flux. With wall="cell", the rate is evaluated at the cell next to
the wall (the first, first-order version of the example).

The extensions use the same model: a TVD limiter in x as a deferred correction (the
correction to the upwind flux enters the residual, the Jacobian stays the upwind one), and the
start-up from a clean channel by implicit Euler steps with two inner iterations per step. The
steady TVD state is the long-time limit of the start-up.
"""
import numpy as np
from scipy.sparse import diags_array, eye_array
from scipy.sparse.linalg import spsolve
from pymrm import (construct_boundary_value_matrices, construct_convflux_upwind, construct_div,
                   construct_grad, generate_grid, interp_cntr_to_stagg_tvd, update_array_indices,
                   NumJac, newton)

L, H, D, u_max, k_s, K = 4.0, 1.0, 0.1, 1.0, 0.4, 2.0
OUTLET = {"outflow": True}                                  # pure convection along x: no outlet condition


def wall_rate(c_w):
    return k_s * c_w / (1.0 + K * c_w)


def channel_model(n_x, n_y, wall="unknown", limiter=None):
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
    bc_x = ({"a": 0, "b": 1, "d": 1}, OUTLET)
    conv, conv_bc = construct_convflux_upwind(shape_f, x_f, x_c, bc=bc_x, v=v, axis=0)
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
        g = (lin @ c.ravel() + g_0.ravel() + rate_to_c @ f.ravel()).reshape(shape)
        if limiter is not None:                              # TVD in x as a deferred correction
            _, dc_f = interp_cntr_to_stagg_tvd(c[:, n_w:], x_f, x_c, bc_x, v, limiter, axis=0)
            g[:, n_w:] += (div_x @ (v * dc_f).reshape(-1)).reshape(shape_f)
        return g.ravel(), lin + rate_to_c @ jac_r

    grid = dict(x_f=x_f, x_c=x_c, y_f=y_f, y_c=y_c, u=u, v=v, bc_x=bc_x, limiter=limiter)
    return model, shape, n_w, grid


def channel(n_x, n_y, wall="unknown", limiter=None):
    model, shape, n_w, grid = channel_model(n_x, n_y, wall, limiter)
    sol = newton(model, np.ones(shape), tol=1e-12, maxfev=200, solver="spsolve")
    c_fluid = sol.x.reshape(shape)[:, n_w:, 0]
    return sol, model, c_fluid, grid


def startup(n_x, n_y, dt, n_steps, limiter=None, n_inner=2):
    """Start-up from a clean channel (c = 0) with the inlet at c = 1: implicit Euler steps."""
    model, shape, n_w, grid = channel_model(n_x, n_y, "unknown", limiter)
    hold = np.zeros(shape)
    hold[:, n_w:] = 1.0 / dt                                 # accumulation in the fluid rows only
    acc = diags_array(hold.ravel(), format="csc")

    c, conversions, c_range = np.zeros(shape).ravel(), [], [0.0, 0.0]
    for _ in range(n_steps):
        c_old = c.copy()
        for _ in range(n_inner):                             # inner iterations of one step
            g, jac = model(c)
            c = c - spsolve(jac + acc, g + acc @ (c - c_old))
        c_fluid = c.reshape(shape)[:, n_w:, 0]
        conversions.append(conversion(grid, c_fluid))
        c_range = [min(c_range[0], c_fluid.min()), max(c_range[1], c_fluid.max())]
    return dict(conversion=np.array(conversions), c=c_fluid, grid=grid, model=model, x=c, range=c_range)


def conversion(grid, c_fluid):
    """1 - outlet flow / inlet flow, with the outlet value from the face (pitfalls P8): the
    upwind face value is the last cell value, a TVD face value is not."""
    c_f, _ = interp_cntr_to_stagg_tvd(c_fluid[..., None], grid["x_f"], grid["x_c"], grid["bc_x"], grid["v"],
                                      grid["limiter"], axis=0)
    dy = np.diff(grid["y_f"])
    return 1.0 - np.sum(grid["u"] * c_f[-1, :, 0] * dy) / np.sum(grid["u"] * dy)
