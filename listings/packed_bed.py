"""Example 3: packed bed with a resolved particle at every axial cell, catalytic or adsorbing.

Bulk c_b(z) and particles c_p(z, r) are one multi-index field c[i, j, s]: j < n_r are the
particle cells, j = n_r is the bulk. A BlockLayout names the two domains; each block is built
on its own shape and placed by domain name, and the bulk takes the particle surface flux
through a selection of the outer face, so no index is computed by hand.

packed_bed is the steady catalytic bed (A -> B, inhibited by the product). breakthrough is the
same column with an adsorbing particle, started clean with c = 1 at the inlet and integrated
by implicit Euler steps; the holdup c + q(c) is the local term that NumJac differentiates.
"""
import numpy as np
from scipy.sparse import diags_array
from pymrm import (construct_convflux_upwind, construct_div, construct_grad,
                   BlockLayout, NumJac, newton)


def bed_operators(n_z, n_r, m, alpha, biot, D, c_in):
    """Layout, linear operator and inlet term of the column with m species."""
    bi, D_s = np.reshape(biot, (1, 1, -1)), np.reshape(D, (1, 1, -1))
    shape_p, shape_b = (n_z, n_r, m), (n_z, 1, m)
    layout = BlockLayout({"particle": shape_p, "bulk": shape_b}, axis=1)   # c[:, :n_r], c[:, n_r]
    z_f, r_f = np.linspace(0.0, 1.0, n_z + 1), np.linspace(0.0, 1.0, n_r + 1)

    # bulk: plug flow with c = c_in at the inlet and a pure outflow at z = 1
    bc_b = ({"a": 0, "b": 1, "d": [c_in]}, {"outflow": True})
    conv, conv_bc = construct_convflux_upwind(shape_b, z_f, bc=bc_b, v=1.0, axis=0)
    div_z = construct_div(shape_b, z_f, nu=0, axis=0)
    # particle: symmetry at r = 0, film at r = 1: dc/dr + (Bi/D) c = (Bi/D) c_b,
    # where d is a coefficient on the bulk field (shapes_d)
    bc_p = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": bi / D_s, "d": bi / D_s})
    grad, _, grad_b = construct_grad(shape_p, r_f, bc=bc_p, axis=1, shapes_d=(None, shape_b))
    div_r = construct_div(shape_p, r_f, nu=2, axis=1)     # sphere
    shape_f = (n_z, n_r + 1, m)                            # radial faces of the particles
    D_f = diags_array(np.broadcast_to(D_s, shape_f).ravel(), format="csc")
    flux, flux_b = -D_f @ grad, -D_f @ grad_b              # -D dc/dr
    faces = BlockLayout({"inner": (n_z, n_r, m), "outer": shape_b}, axis=1)
    outer = faces.pick("outer")                            # selects the face r = 1

    # particle: div(-D grad c_p); bulk: dc_b/dz = -3 alpha (-D dc/dr) at r = 1
    place = layout.place
    lin = (place(div_r @ flux, "particle", "particle")
           + place(div_r @ flux_b, "particle", "bulk")
           + place(div_z @ conv - 3 * alpha * outer @ flux_b, "bulk", "bulk")
           + place(-3 * alpha * outer @ flux, "bulk", "particle"))
    g_0 = np.zeros(layout.shape)
    layout.put(g_0, "bulk", (div_z @ conv_bc).toarray())
    return layout, lin, g_0, z_f, r_f, bc_b


def packed_bed(n_z=200, n_r=40, alpha=0.5, phi=2.0, biot=(5.0, 10.0), D=(1.0, 0.5),
               K_A=1.0, K_B=2.0, linear=False):
    layout, lin, g_0, z_f, r_f, bc_b = bed_operators(n_z, n_r, 2, alpha, biot, D, [1.0, 0.0])
    shape = layout.shape                                   # (n_z, n_r + 1, 2): species A, B

    def rate(c):
        c_A, c_B = c[..., 0], c[..., 1]
        f = c_A if linear else c_A / (1 + K_A * c_A + K_B * c_B) ** 2
        r = phi**2 * np.stack([f, -f], axis=-1)            # consumption of A, production of B
        layout.view(r, "bulk")[...] = 0.0                  # no reaction in the bulk
        return r

    numjac = NumJac(shape)                                 # one 2x2 block per cell

    def model(c):
        c = np.reshape(c, shape)
        r, jac_r = numjac(rate, c)
        return lin @ c.ravel() + g_0.ravel() + r.ravel(), lin + jac_r

    c_0 = np.zeros(shape)
    c_0[..., 0] = 1.0
    sol = newton(model, c_0, tol=1e-12, maxfev=50, solver="spsolve")
    return sol, model, shape, z_f, r_f, bc_b


def breakthrough(n_z=100, n_r=20, dt=0.02, t_end=15.0, alpha=0.5, gamma=1.0, biot=10.0,
                 K=3.0, b=0.0):
    """Outlet concentration after a step c = 1 at the inlet of a clean column.

    Particle: gamma d(c + q)/dt = div(grad c) with q = K c / (1 + b c) (linear for b = 0);
    bulk: dc_b/dt + dc_b/dz = -3 alpha (-dc/dr) at r = 1.
    """
    layout, lin, g_0, *_ = bed_operators(n_z, n_r, 1, alpha, biot, 1.0, [1.0])
    shape = layout.shape

    def holdup(c):                                         # amount per unit volume of a cell
        h = gamma * (c + K * c / (1 + b * c))
        layout.put(h, "bulk", layout.view(c, "bulk"))
        return h

    numjac = NumJac(shape)
    c, c_out, its = np.zeros(shape), [], []
    for _ in range(round(t_end / dt)):
        h_old = holdup(c)

        def model(c):                                      # one implicit Euler step
            c = np.reshape(c, shape)
            h, jac_h = numjac(holdup, c)
            return (h - h_old).ravel() / dt + lin @ c.ravel() + g_0.ravel(), jac_h / dt + lin

        sol = newton(model, c, tol=1e-12, maxfev=20, solver="spsolve")
        assert sol.success
        c = sol.x.reshape(shape)
        c_out.append(layout.view(c, "bulk")[-1, 0, 0])    # outflow face value = last cell
        its.append(sol.nit)
    t = dt * np.arange(1, len(c_out) + 1)
    return t, np.array(c_out), c, max(its)
