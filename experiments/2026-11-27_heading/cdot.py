"""Collective thrust c = |a + g| and its rate c_dot = (f . f_dot) / |f| along a planned trajectory (user, 2026-11-27:
"你用現在的軌跡算一下 c dot"). Depends on path and speed only (not on the heading). Dense samples (not only the
checkpoints). Writes results/cdot_<name>.png.
    NAME=maze2_zero ADAPT=1 uv run ... python cdot.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import jax                # noqa: E402
import jax.numpy as jnp   # noqa: E402
import matplotlib         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np        # noqa: E402

import formula_h as FH    # noqa: E402
import solve_h as SH      # noqa: E402

R, B, RR, JP = SH.R, SH.B, SH.RR, FH.JP
name = os.environ.get("NAME", "maze2_zero")
k = 2
boxes = R.tube(R.cell_path(B.perfect_maze(k)))
P, Qfun, *_ = RR.initial(k)
Pl = FH.HeadingPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
z = np.load(FH.HERE / "results" / f"{name}.npz")["z"]
T_all, C, CD, V, J = [], [], [], [], []
t0 = 0.0
for i, p in enumerate(Pl.pp):
    sp_ = Pl.spans(p)
    cf, cg, cq = p.split(jnp.array(z[Pl.off[i]:Pl.off[i + 1]]))
    E = jnp.array(p.E)

    def q(x, d):
        return (d == 1) * E[0] + FH.spl(sp_, cf, x, d) * E[1] + FH.spl(sp_, cg, x, d) * E[2]

    def r0(x):
        q1 = q(x, 1)
        return FH.spl(sp_, cq, x, 0, 4) / (q1 @ q1)

    def fvec(x):
        return q(x, 2) * r0(x) + q(x, 1) * jax.grad(r0)(x) / 2 + JP.G * FH.EZ

    def out(x):
        f = fvec(x)
        jerk = jax.jacfwd(fvec)(x) * jnp.sqrt(r0(x))          # f_dot = df/dx * dx/dt
        c = jnp.sqrt(f @ f)
        return c, f @ jerk / c, jnp.sqrt(r0(x) * (q(x, 1) @ q(x, 1))), jnp.sqrt(jerk @ jerk)
    xs = z[Pl.core_start[i]] if i in Pl.core_start else p.pc.xc[0]
    xe = z[Pl.core_end[i]] if i in Pl.core_end else p.pc.xc[1]
    xx = np.linspace(xs, xe, 2000)
    c, cd, v, jn = (np.array(a) for a in jax.vmap(out)(jnp.array(xx)))
    dt = np.r_[0, np.diff(xx) / np.sqrt(np.array(jax.vmap(r0)(jnp.array(xx[:-1]))))]
    tt = t0 + np.cumsum(dt)
    t0 = tt[-1]
    T_all.append(tt); C.append(c); CD.append(cd); V.append(v); J.append(jn)
t, c, cd, v, jn = (np.concatenate(a) for a in (T_all, C, CD, V, J))
print(f"{name}: duration {t[-1]:.3f} s | c in [{c.min():.2f}, {c.max():.2f}] m/s^2 (c_max {JP.CMAX:.2f}) | "
      f"c_dot in [{cd.min():.1f}, {cd.max():.1f}] m/s^3, |c_dot| mean {np.abs(cd).mean():.1f}, "
      f"95th percentile {np.percentile(np.abs(cd), 95):.1f} | |jerk| max {jn.max():.1f} m/s^3, mean {jn.mean():.1f}")
print(f"share of |jerk| along the thrust (|c_dot| / |jerk|): mean {np.mean(np.abs(cd) / np.maximum(jn, 1e-9)):.2f}")
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
ax[0].plot(t, v); ax[0].set_ylabel("speed m/s")
ax[1].plot(t, c); ax[1].axhline(JP.CMAX, color="k", lw=0.6); ax[1].set_ylabel("c m/s^2")
ax[2].plot(t, cd, label="c_dot"); ax[2].plot(t, jn, lw=0.6, label="|jerk|"); ax[2].set_ylabel("m/s^3"); ax[2].legend()
ax[2].set_xlabel("time s"); ax[0].set_title(f"{name}: collective thrust and its rate (dense samples)")
fig.tight_layout(); fig.savefig(FH.HERE / "results" / f"cdot_{name}.png", dpi=110)
