"""Counter-current gas-liquid exchange column on one field of shape (n, 2): phase axis last.
First-order upwind convection with a velocity per phase, linear interphase transfer through
NumJac, steady Newton solve, balance errors from the discrete boundary-face fluxes and comparison
with the exact solution. Writes analysis/out/two_phase.json."""
import json
import os
import sys

import numpy as np
import pymrm
from pymrm import construct_convflux_upwind, construct_div, generate_grid, NumJac, newton
from pymrm.checks import check_jacobian, residual_check, observed_orders

if pymrm.__version__ != "3.4.0":
    sys.exit(f"pymrm 3.4.0 required, found {pymrm.__version__}")

U_G, U_L, KA, M, L = 1.0, 0.5, 3.0, 1.5, 1.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "two_phase.json")
OUTFLOW_TEXT = (
    "construct_convflux_upwind takes a velocity per field (v = [[u_G, -u_L]], broadcast over the "
    "cells) and boundary coefficients a, b, d per field (arrays of shape (1, 2)). The outflow "
    "marker {'outflow': True} is a flag of a whole boundary side (helpers.is_outflow_bc, "
    "substitute_outflow_bc), so per-phase outflow cannot be expressed in one operator: the left "
    "side is the gas inlet and the liquid outlet, the right side the opposite. Each phase's "
    "outlet uses the zero-gradient condition a = 1, b = 0, d = 0 instead. The operator builds "
    "that face value by a second-order one-sided reconstruction with zero slope at the face, "
    "which is not exactly the adjacent cell value.")


def exact_solution():
    alpha, beta = KA / U_G, KA / U_L
    lam = alpha - M * beta
    g = (1.0 - np.exp(-lam * L)) / lam
    c_l0 = beta * g / (1.0 + M * beta * g)          # c_L(L) = c_L0 - beta Delta0 g = 0
    delta0 = 1.0 - M * c_l0

    def fields(x):
        e = np.exp(-lam * x)
        gx = (1.0 - e) / lam
        return 1.0 - alpha * delta0 * gx, c_l0 - beta * delta0 * gx
    return fields, alpha, beta, lam, c_l0


def verify_exact(fields, alpha, beta):
    """Substitute into u_G c_G' = -Ka Delta and -u_L c_L' = +Ka Delta, with derivatives by the
    complex-step method (exact to rounding); also the boundary values."""
    x = np.linspace(0.0, L, 101)
    h = 1e-30
    cg, cl = fields(x)
    cg_p = fields(x + 1j * h)[0].imag / h
    cl_p = fields(x + 1j * h)[1].imag / h
    delta = cg - M * cl
    res_g = U_G * cg_p + KA * delta
    res_l = -U_L * cl_p - KA * delta
    cg0, _ = fields(0.0)
    _, clL = fields(L)
    return float(max(np.max(np.abs(res_g)), np.max(np.abs(res_l)))), float(abs(cg0 - 1.0)), float(abs(clL))


def build(n):
    shape = (n, 2)
    x_f, x_c = generate_grid(n, [0.0, L], generate_x_c=True)
    v = np.array([[U_G, -U_L]])                      # velocity in x per phase
    bc = ({"a": [[0, 1]], "b": [[1, 0]], "d": [[1, 0]]},    # x = 0: gas c = 1; liquid outlet, dc/dn = 0
          {"a": [[1, 0]], "b": [[0, 1]], "d": [[0, 0]]})    # x = L: gas outlet, dc/dn = 0; liquid c = 0
    conv, conv_bc = construct_convflux_upwind(shape, x_f, x_c, bc=bc, v=v, axis=0)
    conv_bc = conv_bc.toarray().ravel() if hasattr(conv_bc, "toarray") else np.asarray(conv_bc).ravel()
    div = construct_div(shape, x_f, nu=0, axis=0)
    numjac = NumJac(shape)                           # one 2 x 2 block per cell

    def transfer(c):                                  # N = Ka (c_G - m c_L): out of gas, into liquid
        nn = KA * (c[..., 0] - M * c[..., 1])
        return np.stack([-nn, nn], axis=-1)

    def model(c):
        s, jac_s = numjac(transfer, c)
        g = -div @ (conv @ c.ravel() + conv_bc) + s.ravel()
        return g, -div @ conv + jac_s

    def faces(c):
        return (conv @ np.asarray(c).ravel() + conv_bc).reshape(n + 1, 2)
    return shape, x_f, model, faces, transfer


fields, alpha, beta, lam, c_l0 = exact_solution()
ode_res, bc_err_g, bc_err_l = verify_exact(fields, alpha, beta)
print(f"exact solution: ODE residual {ode_res:.2e}, inlet gas error {bc_err_g:.1e}, "
      f"liquid outlet error {bc_err_l:.1e}, lambda={lam:.3f}, c_L0={c_l0:.6f}")
if ode_res > 1e-10 or bc_err_g > 1e-12 or bc_err_l > 1e-12:
    sys.exit("exact solution does not satisfy the equations")
c_g_exact = float(fields(L)[0])

rows, nits = [], {}
for n in (25, 50, 100, 200, 400, 800):
    shape, x_f, model, faces, transfer = build(n)
    guess = np.zeros(shape)
    guess[:, 0] = 1.0
    res = newton(model, guess)
    c = res.x
    F = faces(c)
    dx = np.diff(x_f)
    n_dx = float(np.sum(KA * (c[:, 0] - M * c[:, 1]) * dx))
    f_g_in, f_g_out = F[0, 0], F[n, 0]
    f_l_in, f_l_out = -F[n, 1], -F[0, 1]            # liquid flows in -x: signed flux is negative
    rows.append({"n": n, "success": bool(res.success), "nit": int(res.nit),
                 "balance_gas": float((f_g_in - f_g_out - n_dx) / f_g_in),
                 "balance_liquid": float((f_l_in - f_l_out + n_dx) / f_g_in),
                 "balance_global": float((f_g_in + f_l_in - f_g_out - f_l_out) / f_g_in),
                 "cG_out_cell": float(c[-1, 0]), "cG_out": float(F[n, 0] / U_G),
                 "cG_out_exact": c_g_exact, "err": float(abs(F[n, 0] / U_G - c_g_exact)),
                 "f_g_in": float(f_g_in), "f_l_in": float(f_l_in)})
    nits[n] = int(res.nit)
    r = rows[-1]
    print(f"n={n:4d} nit={res.nit} cG_out={r['cG_out']:.8f} err={r['err']:.3e} "
          f"bal gas {r['balance_gas']:.1e} liq {r['balance_liquid']:.1e} glob {r['balance_global']:.1e}")

errs = [r["err"] for r in rows]
orders = [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]


def cg_out(n):
    shape, x_f, model, faces, _ = build(n)
    guess = np.zeros(shape)
    guess[:, 0] = 1.0
    return faces(newton(model, guess).x)[n, 0] / U_G


obs = observed_orders(cg_out, [25, 50, 100, 200, 400, 800])
print("orders from exact error:", [f"{o:.3f}" for o in orders])
print("observed_orders (no exact):", [f"{o:.3f}" for o in obs["orders"]])

shape, x_f, model, faces, _ = build(200)
guess = np.zeros(shape)
guess[:, 0] = 1.0
res = newton(model, guess)
jc = check_jacobian(model, guess * 0.7 + 0.1)
rc = residual_check(model, res.x)

out = {"pymrm_version": pymrm.__version__, "u_G": U_G, "u_L": U_L, "Ka": KA, "m": M, "L": L,
       "exact_ode_residual": ode_res, "exact_lambda": float(lam), "exact_cL0": float(c_l0),
       "grids": rows, "orders": orders, "orders_observed_orders": obs["orders"],
       "jac_check_ok": bool(jc["ok"]), "jac_check_rel_err": jc["max_rel_error"],
       "backward_error": rc["backward_error"],
       "newton_its": int(res.nit), "outflow_treatment": OUTFLOW_TEXT}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(out, fh, indent=2)
print({k: v for k, v in out.items() if k not in ("grids", "outflow_treatment")})
