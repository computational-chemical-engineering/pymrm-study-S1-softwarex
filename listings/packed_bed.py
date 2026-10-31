"""Example 3: packed bed with a resolved particle at every axial cell, catalytic or adsorbing.

Bulk c_b(z) and particles c_p(z, r) of one species are one field c[i, j, 0]: j < n_r are the
particle cells, j = n_r is the bulk. A BlockLayout names the two domains; each block is built
on its own shape and placed by domain name, and the bulk takes the particle surface flux
through a selection of the outer face, so no index is computed by hand.

packed_bed is the steady catalytic bed, with the rate phi^2 c / (1 + K c) of Example 2.
breakthrough is the same column with an adsorbing particle, started clean with c = 1 at the
inlet and integrated by implicit Euler steps; the accumulated amount c + q(c) is the local term that
NumJac differentiates.
"""
import numpy as np
from pymrm import (construct_convflux_upwind, construct_div, construct_grad,
                   BlockLayout, NumJac, newton)


def bed_operators(n_z, n_r, alpha, biot):
    """Layout, linear operator and inlet term of the column."""
    shape_p, shape_b = (n_z, n_r, 1), (n_z, 1, 1)
    layout = BlockLayout({"particle": shape_p, "bulk": shape_b}, axis=1)   # c[:, :n_r], c[:, n_r]
    z_f, r_f = np.linspace(0.0, 1.0, n_z + 1), np.linspace(0.0, 1.0, n_r + 1)

    # bulk: plug flow with c = 1 at the inlet and a pure outflow at z = 1
    bc_b = ({"a": 0, "b": 1, "d": 1}, {"outflow": True})
    conv, conv_bc = construct_convflux_upwind(shape_b, z_f, bc=bc_b, v=1.0, axis=0)
    div_z = construct_div(shape_b, z_f, nu=0, axis=0)
    # particle: symmetry at r = 0, film at r = 1: dc/dr + Bi c = Bi c_b,
    # where d is a coefficient on the bulk field (shapes_d)
    bc_p = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": biot, "d": biot})
    grad, _, grad_b = construct_grad(shape_p, r_f, bc=bc_p, axis=1, shapes_d=(None, shape_b))
    div_r = construct_div(shape_p, r_f, nu=2, axis=1)     # sphere
    flux, flux_b = -grad, -grad_b                          # -dc/dr
    faces = BlockLayout({"inner": shape_p, "outer": shape_b}, axis=1)
    outer = faces.pick("outer")                            # selects the face r = 1

    # particle: div(-grad c_p); bulk: dc_b/dz = -3 alpha (-dc/dr) at r = 1
    place = layout.place
    lin = (place(div_r @ flux, "particle", "particle")
           + place(div_r @ flux_b, "particle", "bulk")
           + place(div_z @ conv - 3 * alpha * outer @ flux_b, "bulk", "bulk")
           + place(-3 * alpha * outer @ flux, "bulk", "particle"))
    g_0 = np.zeros(layout.shape)
    layout.put(g_0, "bulk", (div_z @ conv_bc).toarray())
    return layout, lin, g_0, z_f, r_f, bc_b


def packed_bed(n_z=200, n_r=40, alpha=0.5, phi=2.0, biot=5.0, K=1.0):
    layout, lin, g_0, z_f, r_f, bc_b = bed_operators(n_z, n_r, alpha, biot)
    shape = layout.shape                                   # (n_z, n_r + 1, 1)

    def rate(c):
        r = phi**2 * c / (1 + K * c)
        layout.view(r, "bulk")[...] = 0.0                  # no reaction in the bulk
        return r

    numjac = NumJac(shape)                                 # one entry per cell

    def model(c):
        c = np.reshape(c, shape)
        r, jac_r = numjac(rate, c)
        return lin @ c.ravel() + g_0.ravel() + r.ravel(), lin + jac_r

    sol = newton(model, np.ones(shape), tol=1e-12, maxfev=50, solver="spsolve")
    return sol, model, shape, z_f, r_f, bc_b


def breakthrough(n_z=100, n_r=20, dt=0.02, t_end=15.0, alpha=0.5, gamma=1.0, biot=10.0,
                 a=3.0, b=0.0):
    """Outlet concentration after a step c = 1 at the inlet of a clean column.

    Particle: gamma d(c + q)/dt = div(grad c) with q = a c / (1 + b c) (linear for b = 0);
    bulk: dc_b/dt + dc_b/dz = -3 alpha (-dc/dr) at r = 1.
    """
    layout, lin, g_0, *_ = bed_operators(n_z, n_r, alpha, biot)
    shape = layout.shape

    def accumulation(c):                                   # amount per unit volume of a cell
        c_p, c_b = layout.view(c, "particle"), layout.view(c, "bulk")
        accum = np.empty_like(c)
        layout.put(accum, "particle", gamma * (c_p + a * c_p / (1 + b * c_p)))  # gamma (c + q)
        layout.put(accum, "bulk", c_b)
        return accum

    numjac = NumJac(shape)
    c, c_out, its = np.zeros(shape), [], []
    for _ in range(round(t_end / dt)):
        accum_old = accumulation(c)

        def model(c):                                      # one implicit Euler step
            c = np.reshape(c, shape)
            accum, jac_accum = numjac(accumulation, c)
            g = (accum - accum_old).ravel() / dt + lin @ c.ravel() + g_0.ravel()
            return g, jac_accum / dt + lin

        sol = newton(model, c, tol=1e-12, maxfev=20, solver="spsolve")
        assert sol.success
        c = sol.x.reshape(shape)
        c_out.append(layout.view(c, "bulk")[-1, 0, 0])    # outflow face value = last cell
        its.append(sol.nit)
    t = dt * np.arange(1, len(c_out) + 1)
    return t, np.array(c_out), c, max(its)
