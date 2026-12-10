"""Maze 3 in joint_bs (MODE cut): original path, the first cuts (only where the path would fold back), the cuts added
when a fit failed (coloured by round), the fitted path of stage A.
    cd experiments/2026-12-08_bspline_plan
    uv run --with casadi --with pyyaml --with scipy --with numba --with matplotlib python plot_m3.py [maze]
"""
import sys

import numpy as np

K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
sys.argv = sys.argv[:1]
import joint_bs as J                                                  # noqa: E402
import matplotlib                                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402

B = J.B
PM = J.R.load_mod("pm", "2026-11-24_perfect_maze")
obs = B.perfect_maze(K)
P, _ = PM.run_mincurv(obs, lambda *_: None)
P = B.resample(np.column_stack([P, np.full(len(P), B.Z)]), 0.02)
kap = np.abs(B.curvature(P))
start, goal = P[0].copy(), P[-1].copy()
pcs = J.cut(P)
first = [pc["ab"][0] for pc in pcs[1:]]
added = []                                   # (round, index into P)
for rnd in range(60):
    orig = [B.clearance(pc["Q"], obs) for pc in pcs]
    zfg, beta, st, it = J.fit(pcs, start, goal)
    bad, o = [], 0
    for i, pc in enumerate(pcs):
        zf = zfg[o:o + J.nP_(pc)]; o += 2 * J.nP_(pc)
        t = np.linspace(-1, 1, 300)
        S = pc["O"] + np.outer(pc["l"] * (t + 1) / 2, pc["e1"]) + np.outer(J.rows(pc, J.KP, t, 0)[0] @ zf, pc["e2"])
        if B.clearance(S, obs) < min(orig[i], B.CLEAR) - J.TOL_CLEAR:
            bad.append(i)
    if not bad:
        break
    new = []
    for i, pc in enumerate(pcs):
        if i in bad:
            two = J.split(P, kap, pc)
            added.append((rnd + 1, two[1]["ab"][0]))
            new += two
        else:
            new.append(pc)
    pcs = new
off, nz = J.layout(pcs)
z = np.zeros(nz); o = 0
for i, pc in enumerate(pcs):
    of, og, oh, oe = off[i]
    z[of:og] = zfg[o:o + J.nP_(pc)]; o += 2 * J.nP_(pc)
S = np.vstack(J.sample_path(pcs, z, off))

fig, ax = plt.subplots(figsize=(12, 7.5))
for x1, y1, x2, y2, rr in B.caps(obs):
    for r_, kw in ((rr, dict(color="0.55", lw=0)), (rr + B.CLEAR, dict(fill=False, ls=":", color="0.7"))):
        ang = np.arctan2(y2 - y1, x2 - x1)
        t1 = np.linspace(ang + np.pi / 2, ang + 3 * np.pi / 2, 20)
        O = np.vstack([np.column_stack([x1 + r_ * np.cos(t1), y1 + r_ * np.sin(t1)]),
                       np.column_stack([x2 + r_ * np.cos(t1 + np.pi), y2 + r_ * np.sin(t1 + np.pi)])])
        ax.add_patch(plt.Polygon(O, closed=True, **kw))
ax.plot(P[:, 0], P[:, 1], "-", color="0.15", lw=2.5, alpha=0.35, label="original path (min curvature)")
ax.plot(S[:, 0], S[:, 1], "-", color="#2a6fdb", lw=1.3, label=f"fitted, stage A ({len(pcs)} pieces)")
ax.plot(P[first, 0], P[first, 1], "s", color="black", ms=11, mfc="none", mew=2,
        label=f"first cuts: path would fold back ({len(first)})")
rounds = sorted({r for r, _ in added})
cm = plt.get_cmap("autumn", max(len(rounds), 2))
for r in rounds:
    idx = [m for rr, m in added if rr == r]
    ax.plot(P[idx, 0], P[idx, 1], "o", color=cm(rounds.index(r)), ms=7, mec="black", mew=0.6,
            label=f"cut after failed fit, round {r} ({len(idx)})")
ax.plot(*start[:2], "g^", ms=11); ax.plot(*goal[:2], "r*", ms=13)
ax.set_aspect("equal"); ax.set_xlim(0, B.W); ax.set_ylim(-0.5, B.H + 0.5)
ax.set_title(f"maze {K}: where the pieces are cut (grey walls, dotted: 0.5 m clearance)", fontsize=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), fontsize=8.5, ncol=3)
fig.tight_layout()
fig.savefig(J.R.HERE / "results" / f"cuts_maze{K}.png", dpi=110)
print(len(first), "first cuts;", len(added), "added in", len(rounds), "rounds;", len(pcs), "pieces")
