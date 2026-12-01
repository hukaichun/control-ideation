"""Heading planned by the optimiser (started from a constant heading 0) along the maze-2 solution: path, speed, heading,
and where each rotor sits at its upper limit. Writes results/heading_maze2.png.
    NAME=maze2_free ADAPT=1 uv run ... python plot_heading.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys                # noqa: E402

import jax                # noqa: E402
import jax.numpy as jnp   # noqa: E402
import matplotlib         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np        # noqa: E402

import formula_h as FH    # noqa: E402
import solve_h as SH      # noqa: E402

R, B, RR, JP = SH.R, SH.B, SH.RR, FH.JP
name = os.environ.get("NAME", "maze2")      # not argv: an imported experiment script parses sys.argv
k = 2
boxes = R.tube(R.cell_path(B.perfect_maze(k)))
P, Qfun, *_ = RR.initial(k)
Pl = FH.HeadingPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
z = np.load(FH.HERE / "results" / f"{name}.npz")["z"]
rows = []
t = 0.0
for i, p in enumerate(Pl.pp):
    xs = z[Pl.core_start[i]] if i in Pl.core_start else p.pc.xc[0]
    xe = z[Pl.core_end[i]] if i in Pl.core_end else p.pc.xc[1]
    zi = jnp.array(z[Pl.off[i]:Pl.off[i + 1]])
    cpsi = jnp.array(z[Pl.psi_off[i]:Pl.psi_off[i + 1]])
    rot, head = FH.kinematics(Pl, p, zi, cpsi)
    xx = np.linspace(xs, xe, 300)
    u, w2 = jax.vmap(rot)(jnp.array(xx))
    hd = jax.vmap(head)(jnp.array(xx))
    pos = np.array(jax.vmap(lambda x: Pl._point(p, zi, x)[2])(jnp.array(xx)))
    cf, cg, cq = p.split(z[Pl.off[i]:Pl.off[i + 1]])
    Q = JP.brows(p.tr, 4, xx, 0) @ cq
    m = 1 + (JP.brows(p.tf, 5, xx, 1) @ cf) ** 2 + (JP.brows(p.tf, 5, xx, 1) @ cg) ** 2
    dt = np.r_[0, np.diff(xx) * np.sqrt(m[:-1] / Q[:-1])]
    tt = t + np.cumsum(dt)
    t = tt[-1]
    tgt = np.degrees(np.unwrap(np.arctan2(np.gradient(pos[:, 1]), np.gradient(pos[:, 0]))))
    rows.append((tt, pos, np.sqrt(Q), np.degrees(np.array(hd[:, 0])), tgt, np.array(u)))
fig, ax = plt.subplots(3, 1, figsize=(10, 11), gridspec_kw=dict(height_ratios=[2, 1, 1]))
for x1, y1, x2, y2, r in B.perfect_maze(k):
    ax[0].plot([x1, x2], [y1, y2], "-", color="0.3", lw=3)
vmin = min(r[2].min() for r in rows)
vmax = max(r[2].max() for r in rows)
for tt, pos, v, ps, tg, u in rows:
    sc = ax[0].scatter(pos[:, 0], pos[:, 1], c=v, s=3, cmap="viridis", vmin=vmin, vmax=vmax)
    for j in range(0, len(tt), 15):                     # heading arrows (body x axis)
        a = np.radians(ps[j])
        ax[0].arrow(pos[j, 0], pos[j, 1], 1.2 * np.cos(a), 1.2 * np.sin(a), head_width=0.25, color="tab:red", lw=0.6)
    ax[1].plot(tt, ps, color="tab:red")
    ax[1].plot(tt, tg, "--", color="0.5")
    for kk in range(4):
        at = u[:, kk] > 0.995 * JP.TMAX
        ax[2].plot(tt, u[:, kk], lw=0.8)
        ax[2].plot(tt[at], u[at, kk], ".", ms=3, color="k")
plt.colorbar(sc, ax=ax[0], label="speed m/s")
ax[0].set_aspect("equal"); ax[0].set_title(f"{name}: path (colour = speed), red arrows = planned heading (body x)")
ax[1].set_ylabel("deg"); ax[1].set_title("planned heading (red) and direction of travel (grey dashed)")
umax = max(r[5].max() for r in rows)
umin = min(r[5].min() for r in rows)
ax[2].axhline(JP.TMAX, color="k", lw=0.6); ax[2].axhline(0, color="k", lw=0.6); ax[2].set_ylim(-2, 10)
ax[2].text(0.01, 0.9, f"range between checkpoints [{umin:.0f}, {umax:.0f}] N (clipped to [-2, 10]); limit [0, {JP.TMAX:.2f}] N",
           transform=ax[2].transAxes); ax[2].set_ylabel("rotor thrust N"); ax[2].set_xlabel("time s")
ax[2].set_title("four rotors; black dots: at the upper limit")
fig.tight_layout()
fig.savefig(FH.HERE / "results" / f"heading_{name}.png", dpi=110)
print("saved", FH.HERE / "results" / f"heading_{name}.png")
