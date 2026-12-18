"""Cost of NumJac on the three-species counter-diffusion model of listings/counter_diffusion.py:
function-call count, wall time and scaling in time and memory. Writes analysis/out/numjac_cost.json."""
import json
import os
import statistics
import sys
import time
import tracemalloc

import numpy as np
import pymrm
from pymrm import construct_grad, construct_div, generate_grid, NumJac, newton

if pymrm.__version__ != "3.4.0":
    sys.exit(f"pymrm 3.4.0 required, found {pymrm.__version__}")

K, D = 200.0, 1.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "numjac_cost.json")


def build(n):
    """The model of listings/counter_diffusion.py with n cells."""
    shape = (n, 3)
    x_f, x_c = generate_grid(n, [0.0, 1.0], generate_x_c=True)
    bc = ({"a": 0, "b": 1, "d": [[1, 0, 0]]}, {"a": 0, "b": 1, "d": [[0, 1, 0]]})
    grad, grad_bc = construct_grad(shape, x_f, x_c, bc=bc, axis=0)
    div = construct_div(shape, x_f, nu=0, axis=0)
    lap = div @ (D * grad)
    lap_bc = (div @ (D * grad_bc)).toarray().ravel()
    calls = [0]

    def reaction(c):
        calls[0] += 1
        r = K * c[..., 0] * c[..., 1]
        return np.stack([-r, -r, r], axis=-1)

    t0 = time.perf_counter()
    numjac = NumJac(shape)
    t_construct = time.perf_counter() - t0

    def model(c):
        f, jac_r = numjac(reaction, c)
        return lap @ c.ravel() + lap_bc + f.ravel(), lap + jac_r

    return shape, reaction, numjac, model, calls, t_construct


def median_time(fn, reps=7):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


n = 200
shape, reaction, numjac, model, calls, _ = build(n)
rng = np.random.default_rng(0)
c = rng.random(shape)

calls[0] = 0
numjac(reaction, c)
calls_per_jacobian = calls[0]
f0 = reaction(c)
calls[0] = 0
numjac(reaction, c, f_value=f0)
calls_with_f_value = calls[0]

calls[0] = 0
res = newton(model, np.zeros(shape))
solve_calls, solve_nit = calls[0], int(res.nit)

# timings (construction timed on fresh objects, the first one discarded as numba warm-up)
build(n)
t_construct = statistics.median([build(n)[5] for _ in range(7)])
t_jac = median_time(lambda: numjac(reaction, c))
t_solve = median_time(lambda: newton(model, np.zeros(shape)), reps=5)

scaling = []
for n_cells in (10**3, 10**4, 10**5, 10**6):
    sh, rx, nj, _, _, _ = build(n_cells)
    cc = np.random.default_rng(1).random(sh)
    nj(rx, cc)  # warm-up
    t = median_time(lambda: nj(rx, cc), reps=5)
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    _, jac = nj(rx, cc)
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    jac_bytes = jac.data.nbytes + jac.indices.nbytes + jac.indptr.nbytes
    scaling.append({"n_cells": n_cells, "t_jacobian_s": t, "peak_mb": peak / 1e6,
                    "jac_mb": jac_bytes / 1e6})
    print(f"n_cells={n_cells:8d} t={t:.4g}s peak={peak/1e6:.1f}MB jac={jac_bytes/1e6:.1f}MB")

ln = np.log([s["n_cells"] for s in scaling[1:]])
lt = np.log([s["t_jacobian_s"] for s in scaling[1:]])
exponent = float(np.polyfit(ln, lt, 1)[0])

out = {"pymrm_version": pymrm.__version__, "calls_per_jacobian": int(calls_per_jacobian),
       "calls_with_f_value": int(calls_with_f_value), "num_gr": int(numjac.num_gr),
       "solve_calls": int(solve_calls), "solve_newton_its": solve_nit,
       "t_construct_s": t_construct, "t_jacobian_s": t_jac, "t_solve_s": t_solve,
       "scaling": scaling, "time_exponent": exponent}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(out, fh, indent=2)
print({k: v for k, v in out.items() if k != "scaling"})
