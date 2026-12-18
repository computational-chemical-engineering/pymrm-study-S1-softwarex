"""Steady convection-diffusion-reaction with a steep front (rate k c / (1 + K c), K = 100), solved
with ConvFluxTVD (van Leer) and its exact Jacobian. Primary runs use the analytic (diagonal) rate
derivative; secondary runs use NumJac for the rate. Per Newton iteration: residual, step length,
and the number of interior faces whose limiter piece changed since the previous iterate.
Writes analysis/out/steep_front.json."""
import json
import math
import os
import sys

import numpy as np
import pymrm
from scipy import sparse
from scipy.sparse.linalg import spsolve
from pymrm import (construct_grad, construct_div, generate_grid, NumJac, newton, ConvFluxTVD,
                   vanleer)
from pymrm.checks import check_jacobian, residual_check

if pymrm.__version__ != "3.4.0":
    sys.exit(f"pymrm 3.4.0 required, found {pymrm.__version__}")

U, D, K_RATE, K_SAT = 1.0, 1e-4, 200.0, 100.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "steep_front.json")
PIECES = ["flat", "le0", "parabola", "cap", "ge1"]   # codes 0..4


def build(n, analytic=True):
    shape = (n, 1)
    x_f, x_c = generate_grid(n, [0.0, 1.0], generate_x_c=True)
    # diffusion: c = 1 at x = 0, zero flux at x = 1 (outward normal: a dc/dn = 0)
    bc_d = ({"a": 0, "b": 1, "d": 1.0}, {"a": 1, "b": 0, "d": 0.0})
    grad, grad_bc = construct_grad(shape, x_f, x_c, bc=bc_d, axis=0)
    div = construct_div(shape, x_f, nu=0, axis=0)
    lap = div @ (D * grad)
    lap_bc = (div @ (D * grad_bc)).toarray().ravel()
    # convection: c = 1 at the inlet face, outflow at x = 1
    tvd = ConvFluxTVD(shape, x_f, x_c, bc=({"a": 0, "b": 1, "d": 1.0}, {"outflow": True}),
                      tvd_limiter=vanleer, axis=0)
    numjac = NumJac(shape)

    def rate(c):
        return -K_RATE * c / (1.0 + K_SAT * c)

    def model(c):
        flux, jac_f = tvd(c, U)
        if analytic:    # rate Jacobian is diagonal: d r / d c = -k / (1 + K c)^2
            s = rate(c).reshape(-1)
            jac_s = sparse.diags_array(-K_RATE / (1.0 + K_SAT * c.ravel()) ** 2, format="csc")
        else:
            s, jac_s = numjac(rate, c.reshape(shape))
        g = -div @ flux.ravel() + lap @ c.ravel() + lap_bc + s.ravel()
        return g, -div @ jac_f + lap + jac_s

    return shape, x_f, x_c, model


def classify(c, x_f, x_c):
    """Limiter piece of every interior face (flow in +x, so U = cell k-2 or the inlet face value,
    C = k-1, D = k), recomputed from the state: c_norm = (c_C - c_U) / (c_D - c_U). Codes: 0 flat
    (c_D == c_U, c_norm = 0 by the library's convention), 1 c_norm <= 0, 3 cap (the parabola would
    exceed 1 - c_norm), 4 c_norm >= 1, 2 parabola otherwise."""
    c = c.ravel()
    c_u = np.concatenate(([1.0], c[:-2]))          # inlet Dirichlet value is the upwind point of face 1
    x_u = np.concatenate(([x_f[0]], x_c[:-2]))
    c_c, c_d = c[:-1], c[1:]
    xn_c = (x_c[:-1] - x_u) / (x_c[1:] - x_u)
    xn_d = (x_f[1:-1] - x_u) / (x_c[1:] - x_u)
    dc = c_d - c_u
    flat = dc == 0
    cn = np.zeros_like(c_c)
    np.divide(c_c - c_u, dc, out=cn, where=~flat)
    code = np.full(c_c.shape, 2)
    code[(cn * (1 - cn) * (xn_d - xn_c) / (xn_c * (1 - xn_c))) > 1 - cn] = 3
    code[cn >= 1] = 4
    code[cn <= 0] = 1
    code[flat] = 0
    return code


def terminal_order(r, floor=1e-13):
    """log(r_{k+1}/r_k) / log(r_k/r_{k-1}) from the last three residuals above the floor."""
    big = [x for x in r if x > floor]
    if len(big) < 3:
        return float("nan")
    a, b, c = big[-3:]
    return math.log(c / b) / math.log(b / a)


def solve(n, damping, analytic):
    shape, x_f, x_c, model = build(n, analytic)
    states = [np.ones(shape)]
    res = newton(model, states[0], damping=damping,
                 callback=lambda x, r: states.append(np.array(x, copy=True)))
    resid = [float(np.max(np.abs(model(x)[0]))) for x in states]
    codes = [classify(x, x_f, x_c) for x in states]
    changed = [0] + [int(np.count_nonzero(codes[i] != codes[i - 1])) for i in range(1, len(codes))]
    lam = []                                       # step length of each iteration, from the Newton step
    for i in range(len(states) - 1):
        g, jac = model(states[i])
        dx = spsolve(sparse.csc_array(jac), g).reshape(shape)
        lam.append(float(np.sum((states[i] - states[i + 1]) * dx) / np.sum(dx * dx)))
    pieces_end = {name: int(np.count_nonzero(codes[-1] == k)) for k, name in enumerate(PIECES)}
    row = {"n": n, "damping": damping, "rate_jacobian": "analytic" if analytic else "numjac",
           "success": bool(res.success), "nit": int(res.nit), "residuals": resid,
           "switches_per_iteration": changed, "step_lengths": lam,
           "n_damped_steps": int(sum(1 for x in lam if x < 0.99)),
           "max_switches": int(max(changed)),
           "max_switches_after_first": int(max(changed[2:], default=0)), "last_order": terminal_order(resid),
           "pieces_at_solution": pieces_end, "n_switch_faces": int(sum(
               pieces_end[k] for k in ("flat", "le0", "cap", "ge1"))),
           "n_interior_faces": n - 1, "cell_peclet": U * (1.0 / n) / D}
    return res, row, (shape, x_f, x_c, model)


runs = {"analytic": [], "numjac": []}
for key, analytic in (("analytic", True), ("numjac", False)):
    for n in (100, 200, 400, 800, 1600):
        for damping in ("auto", "monotone"):
            res, row, _ = solve(n, damping, analytic)
            runs[key].append(row)
            print(f"{key:8s} n={n:5d} {damping:8s} ok={row['success']} nit={row['nit']:3d} "
                  f"r_end={row['residuals'][-1]:.1e} order={row['last_order']:.2f} "
                  f"damped={row['n_damped_steps']:2d} max_switch={row['max_switches']:3d} "
                  f"at_solution={row['n_switch_faces']}")

# checks at the converged state of n = 400 (analytic rate Jacobian, monotone solution)
res, row, (shape, x_f, x_c, model) = solve(400, "monotone", True)
jc = check_jacobian(model, res.x)
rc = residual_check(model, res.x)
# states away from the solution: a smooth state, and one whose first cell equals the inlet value,
# so c_norm = 0 exactly at face 1 (a limiter switching point: one-sided derivative, a central
# difference disagrees)
jc_away = check_jacobian(model, (np.linspace(0.9, 0.2, 400) ** 2).reshape(shape))
jc_kink = check_jacobian(model, (np.linspace(1.0, 0.2, 400) ** 2).reshape(shape))

res16, *_ = solve(1600, "monotone", True)
_, x_c16 = generate_grid(1600, [0.0, 1.0], generate_x_c=True)
below = np.nonzero(res16.x.ravel() < 1e-3)[0]
front = float(x_c16[below[0]]) if below.size else float("nan")

out = {"pymrm_version": pymrm.__version__, "u": U, "D": D, "k": K_RATE, "K": K_SAT,
       "runs": runs["analytic"], "runs_numjac": runs["numjac"],
       "jac_check_rel_err": jc["max_rel_error"], "backward_error": rc["backward_error"],
       "jac_check_rel_err_away_smooth": jc_away["max_rel_error"],
       "jac_check_rel_err_at_kink": jc_kink["max_rel_error"],
       "numjac_eps": 1e-6, "front_position": front}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(out, fh, indent=2)
print({k: v for k, v in out.items() if not k.startswith("runs")})
