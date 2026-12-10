"""Picture of why one degree-4 polynomial per piece leaves the path: mazes 1 and 4 (the worst), original min-curvature
path, degree 7 with G3 joints (now), degree 4 with G3 joints. Joints marked.
    cd experiments/2026-12-08_bspline_plan
    uv run --with casadi --with pyyaml --with scipy --with numba --with matplotlib python plot_g3.py
"""
import sys

import numpy as np

sys.argv = sys.argv[:1]
import run as R                                                       # noqa: E402
import matplotlib                                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402

B, pp = R.B, R.pp
PM = R.load_mod("pm", "2026-11-24_perfect_maze")
fig, axs = plt.subplots(2, 1, figsize=(11, 13))
for ax, k in zip(axs, (1, 4)):
    obs = B.perfect_maze(k)
    P, _ = PM.run_mincurv(obs, lambda *_: None)
    P = B.resample(np.column_stack([P, np.full(len(P), B.Z)]), 0.02)
    for x1, y1, x2, y2, rr in B.caps(obs):
        for r_, kw in ((rr, dict(color="0.45", lw=0)), (rr + B.CLEAR, dict(fill=False, ls=":", color="0.6"))):
            ang = np.arctan2(y2 - y1, x2 - x1)
            t1 = np.linspace(ang + np.pi / 2, ang + 3 * np.pi / 2, 20)
            O = np.vstack([np.column_stack([x1 + r_ * np.cos(t1), y1 + r_ * np.sin(t1)]),
                           np.column_stack([x2 + r_ * np.cos(t1 + np.pi), y2 + r_ * np.sin(t1 + np.pi)])])
            ax.add_patch(plt.Polygon(O, closed=True, **kw))
    ax.plot(P[:, 0], P[:, 1], "--", color="0.2", lw=1.2, label="original path (min curvature)")
    for basis, col, lab in (("cheb", "#2a6fdb", "degree 7 + G3 joints (now)"), ("low", "#d6452c", "degree 4 + G3 joints")):
        R.use(basis)
        pcs, _ = pp.pieces_from(P, np.zeros((0, 3)), closed=False)
        zp, _ = pp.smooth_path(pcs, [], np.zeros((0, 3)), 0.0, w_fit=1.0, w_bend=1e-4, closed=False)
        spec = pp.spec_of(pcs, zp)
        S = pp.sample(spec, 300)
        ax.plot(S[:, 0], S[:, 1], "-", color=col, lw=1.8, label=lab)
        if basis == "low":
            J = np.array([pp.point(sp, 0.0) for sp in spec[1:]])
            ax.plot(J[:, 0], J[:, 1], "o", color=col, ms=5, mfc="white", label="joints")
    R.use("cheb")
    ax.set_aspect("equal"); ax.set_xlim(0, B.W); ax.set_ylim(0, B.H)
    ax.set_title(f"maze {k} (grey: walls, dotted: required clearance 0.5 m)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), fontsize=9, ncol=4)
fig.tight_layout()
fig.savefig(R.HERE / "results" / "g3_low_degree.png", dpi=110)
