"""Real-time avoidance in the law's pieces (user, 2026-11-25: depth camera, terrain roughly known, sudden obstacles;
"我們不需要 time optimal，只需要做到閃避動作").

Nominal: straight flight along x at speed V, height Z0 (the known plan). An obstacle (vertical cylinder, radius R, on the
path) appears at distance d ahead. Replan only the next 2 pieces (cores [0, d] and [d, 2d] along x):
  variables   f, g, Q of the two pieces (same coarse knots) and the cut coordinates
  constraints start: position, velocity, acceleration, jerk = the vehicle's current state (12 equalities)
              end: the same 12 = the nominal plan's state at x = 2d (joins the unchanged plan)
              junction between the two pieces (12), physical limits on the cores, cylinder distance >= R
  objective   closest to the nominal plan: sum ((z - z_nominal) / scale)^2  (minimal change; "only avoid")
Solver: ../2026-11-25_law_pieces_speed/sqp_tr.py. All JAX functions are compiled and evaluated once before timing
(a real-time version would compile once for a fixed structure, with the obstacle as an input).
    ADAPT=1 uv run --with jax --with numpy --with scipy --with clarabel --with pyyaml --with matplotlib python avoid.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-11-25_law_pieces_speed"))
import jax                 # noqa: E402
import jax.numpy as jnp    # noqa: E402
import numpy as np         # noqa: E402

import lawplan as LP       # noqa: E402
import pieces as PC        # noqa: E402
import sqp_tr              # noqa: E402

Z0, R = 2.0, 0.5
YOFF = 0.1     # obstacle centre 10 cm off the path (exactly on it, the distance has no sideways gradient there:
               # the linearised problem cannot tell which side to go; first run: nothing moved)


def build(d, V):
    x = np.linspace(0, 2 * d, 20001)
    P = np.c_[x, np.zeros_like(x), np.full_like(x, Z0)]
    s = x.copy()
    pcs = [PC.Piece(P, s, 0.0, d + PC.D, (0.0, d)), PC.Piece(P, s, d - PC.D, 2 * d, (d, 2 * d))]
    task = lambda pos: (pos[:, 0] - d) ** 2 + (pos[:, 1] - YOFF) ** 2 - R ** 2
    Pl = LP.Plan(pcs, task=task)
    state_nom = jnp.array([V, 0, 0, 0, 0, 0, 0, 0, 0.0])
    for i, xe, pe in ((0, pcs[0].xc[0], [0.0, 0, Z0]), (1, pcs[1].xc[1], [2 * d, 0, Z0])):
        p = Pl.pp[i]
        pe = jnp.array(pe)

        def g(zi, p=p, xe=xe, pe=pe):
            q, Qd, pos = Pl._point(p, zi, xe)
            return jnp.concatenate([pos - pe, LP.state(*q, *Qd) - state_nom])
        Pl._add(np.arange(Pl.off[i], Pl.off[i + 1]), g, np.zeros(12), np.zeros(12), "state")
    zn = Pl.z0(V)
    Sc = Pl.scale()
    obj = lambda z: jnp.sum(((z - zn) / Sc) ** 2)
    Pl.T, Pl.gradT, Pl.hessT = jax.jit(obj), jax.jit(jax.grad(obj)), jax.jit(jax.hessian(obj))
    return Pl, zn


def warm(Pl, z):
    """compile every function once (not timed)."""
    Pl.cons(z); Pl.jac(z); Pl.hess_lag(z, np.zeros(len(Pl.bounds_g()[0]))); Pl.T(z); Pl.gradT(z); Pl.hessT(z)


def check(Pl, z, fac=40):
    W, TR, CC, D = [], [], [], []
    for i, p in enumerate(Pl.pp):
        a = z[Pl.core_start[i]] if i in Pl.core_start else p.pc.xc[0]
        b = z[Pl.core_end[i]] if i in Pl.core_end else p.pc.xc[1]
        xs = np.linspace(a, b, 2000)
        q, Qd, pos = jax.vmap(lambda x: Pl._point(p, jnp.array(z[Pl.off[i]:Pl.off[i + 1]]), x))(jnp.array(xs))
        ph = np.asarray(LP.VPHYS(*q, *Qd))
        W.append(ph[:, 0]); TR.append(ph[:, 1]); CC.append(ph[:, 2])
        pos = np.asarray(pos)
        D.append(np.hypot(pos[:, 0] - Pl._d, pos[:, 1] - YOFF))
    W, TR, CC, D = (np.concatenate(a) for a in (W, TR, CC, D))
    return W.max(), TR.max(), CC.min(), CC.max(), D.min()


def main():
    out = [f"straight nominal at speed V, height {Z0} m; cylinder radius {R} m, centre {YOFF} m beside the path, at distance d; replan 2 pieces "
           f"(cores [0, d], [d, 2d]); knots ADAPT={PC.ADAPT} KMAX={PC.KMAX}"]
    print(out[0], flush=True)
    for V in (8.0, 12.0):
        for d in (3.0, 4.0, 6.0, 8.0, 12.0):
            Pl, zn = build(d, V)
            Pl._d = d
            t0 = time.perf_counter()
            warm(Pl, zn)
            tc = time.perf_counter() - t0
            z, info = sqp_tr.solve(Pl, zn.copy(), max_it=100, log=lambda s: None)
            W, TR, cmin, cmax, dmin = check(Pl, z)
            ok = info["viol"] < 1e-6
            line = (f"V {V:4.1f} m/s, d {d:4.1f} m: {Pl.nz} variables, {len(Pl.bounds_g()[0])} constraints (compile {tc:.1f} s, not timed) | "
                    f"{'FEASIBLE' if ok else 'not feasible'} | first feasible: "
                    + (f"{info['it_feas']} steps, {1000 * info['t_feas']:.0f} ms" if info["t_feas"] is not None else "never")
                    + f" | stop: {info['it']} steps, {1000 * info['t']:.0f} ms, violation {info['viol']:.1e} | "
                    f"40x: closest to the axis {dmin:.3f} m (R {R}), |w| max {W:.1f}, torque ratio {TR:.2f}, collective [{cmin:.1f}, {cmax:.1f}]")
            print(line, flush=True)
            out.append(line)
            np.save(os.path.join(HERE, "results", f"avoid_V{V:.0f}_d{d:.0f}.npy"), z)
    open(os.path.join(HERE, "results", "avoid.txt"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
