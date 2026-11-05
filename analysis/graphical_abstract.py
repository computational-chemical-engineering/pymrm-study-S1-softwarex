"""Graphical abstract of the paper: compose a model from operators, solve it as one sparse
system, check it. The Jacobian is that of Example 3 (packed bed) on a small grid, the field that
of Example 4 (channel), and the observed order is read from paper/numbers.tex, so the picture
shows results of the listings, not a drawing of them.

    python analysis/graphical_abstract.py     (from the repository root, after make paper)

Writes paper/figures/graphical_abstract.pdf and .png (1328 x 531 px at least, as Elsevier asks).
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

import pymrm
from pymrm.checks import check_jacobian, residual_check

sys.path.insert(0, "listings")
from channel import H, L, channel            # noqa: E402
from packed_bed import packed_bed            # noqa: E402

PAPER_VERSION = "3.4.0"
assert pymrm.__version__ == PAPER_VERSION, f"run with pymrm=={PAPER_VERSION}, found {pymrm.__version__}"

macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", Path("paper/numbers.tex").read_text()))
order_y = macros["exChannelWallOrderY"]

plt.rcParams.update({"font.size": 10, "font.family": "sans-serif", "savefig.dpi": 300})
C = ["#2a6fbb", "#5e9f58", "#c0603a", "#7c5ea6"]

fig = plt.figure(figsize=(13.28, 5.31))
ax_eq = fig.add_axes([0.02, 0.10, 0.27, 0.70])
ax_jac = fig.add_axes([0.38, 0.22, 0.22, 0.55])   # square: 0.22 * 13.28 = 0.55 * 5.31
ax_c = fig.add_axes([0.725, 0.36, 0.26, 0.42])
for ax, title in ((ax_eq, "1  compose the balances\n    from sparse operators"),
                  (ax_jac, "2  solve one monolithic\n    sparse system (Newton)"),
                  (ax_c, "3  check the solution\n    with pymrm.checks")):
    fig.text(ax.get_position().x0, 0.86, title, fontsize=13, fontweight="bold", va="bottom")

# 1. balance -> code
ax_eq.axis("off")
ax_eq.text(0.0, 0.88, r"$\partial_t\mathbf{c} + \nabla\cdot(\mathbf{u}\,\mathbf{c})"
           r" - \nabla\cdot(D\,\nabla\mathbf{c}) - \mathbf{R}(\mathbf{c}) = 0$", fontsize=14)
ax_eq.annotate("", xy=(0.45, 0.50), xytext=(0.45, 0.78),
               arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.5))
code = ("conv, _ = construct_convflux_upwind(...)\n"      # Example 4, abridged
        "grad, *_ = construct_grad(...)\n"
        "div_x, div_y = construct_div(...), ...\n"
        "lin = div_x @ conv - D * (div_y @ grad)\n"
        "f, jac_r = numjac(rate, c)\n"
        "g, jac = lin @ c + f, lin + jac_r")
ax_eq.text(0.0, 0.43, code, family="monospace", fontsize=9.5, va="top",
           bbox=dict(boxstyle="round,pad=0.5", fc="#f2f5fa", ec=C[0], lw=1))
ax_eq.text(0.0, 0.0, r"field $c[i,j,s]$: directions, phases, components", fontsize=10.5, color="0.25")

# 2. the Jacobian of the packed bed: particles and bulk in one system
sol, model, shape, *_ = packed_bed(n_z=6, n_r=5)
jac = model(sol.x)[1].tocoo()
ax_jac.scatter(jac.col, jac.row, s=5, marker="s", c=C[0], lw=0)
n = jac.shape[0]
ax_jac.set_xlim(-0.5, n - 0.5); ax_jac.set_ylim(n - 0.5, -0.5); ax_jac.set_aspect("equal")
ax_jac.set_xticks([]); ax_jac.set_yticks([])
for s in ax_jac.spines.values():
    s.set_color("0.6")
ax_jac.set_xlabel("packed bed: bulk and particle cells\nin one Jacobian (transport + NumJac blocks)",
                  fontsize=10.5, color="0.25")

# 3. the channel with the wall concentration as unknown, and its checks
sol_ch, model_ch, c_ch, grid = channel(140, 70)
ok_jac = check_jacobian(model_ch, np.random.default_rng(2).uniform(0.2, 1.0, sol_ch.x.shape))["ok"]
ok_res = residual_check(model_ch, sol_ch.x)["ok"]
assert sol_ch.success and ok_jac and ok_res          # the marks below are these results
X, Y = np.meshgrid(grid["x_c"], grid["y_c"], indexing="ij")
cf = ax_c.contourf(X / L, Y / H, c_ch, levels=np.linspace(0, 1, 21), cmap="viridis")
ax_c.set_xlabel("flow direction $x/L$"); ax_c.set_ylabel("wall distance $y/H$")
ax_c.text(0.98, 0.03, "catalytic wall", transform=ax_c.transAxes, ha="right", va="bottom", fontsize=9.5,
          color="white")
ax_c.axhline(0, color=C[2], lw=3, clip_on=False)
for side in ("top", "right"):
    ax_c.spines[side].set_visible(False)
checks = ("check_jacobian  \u2713\nresidual_check  \u2713\n"
          f"observed_orders: {order_y} in y")
fig.text(0.725, 0.03, checks, family="monospace", fontsize=9.5, va="bottom",
          bbox=dict(boxstyle="round,pad=0.4", fc="#f3f8f2", ec=C[1], lw=1))

for x0, x1 in ((0.305, 0.36), (0.615, 0.66)):
    fig.add_artist(FancyArrowPatch((x0, 0.45), (x1, 0.45), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=22, lw=2, color="0.45"))

out = Path("paper/figures/graphical_abstract")
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"), dpi=150)
print(f"wrote {out}.pdf and .png")
