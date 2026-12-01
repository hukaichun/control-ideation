"""Plan only the dodge, let the original law bring the vehicle back (user, 2026-11-25: "假設計劃只做到閃避，然後讓他透過
原本的控制律修正回去可行嗎", "試試看").

Nominal plan and law: straight flight along x at speed V, height Z0 (one law piece: phi = (y, z - Z0), h = -V^2/2).
A vertical cylinder (radius R, centre YOFF beside the path) appears at distance d ahead.
Dodge plan: ONE piece, core [0, d + A] along x (A: how far past the obstacle the dodge piece is planned), tail D beyond:
  variables   f, g, Q (coarse knots), start: position, velocity, acceleration, jerk = current state (12 equalities)
  constraints physical limits and cylinder distance >= R on the core; the end is free (no rejoining)
  objective   closest to the nominal plan (minimal change)
Flight (full quad model, mode B, measured acceleration, the same E-L law and blending as the blended B-spline law):
the dodge piece is the law until x = d + A (fall over +-D around it), then the nominal piece (rise over the same
stretch) pulls the vehicle back. Measured: closest distance to the cylinder axis, deviation from the nominal path
after the hand-over, time until back within 5 cm, motor saturation.
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python dodge.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LPS = os.path.join(HERE, "..", "2026-11-25_law_pieces_speed")
sys.path.insert(0, LPS)
import casadi as ca        # noqa: E402  (only the flight law, as in fly.py)
import jax                 # noqa: E402
import jax.numpy as jnp    # noqa: E402
import numpy as np         # noqa: E402
from scipy.interpolate import BSpline   # noqa: E402

import fly as FL           # noqa: E402  (blended law machinery, simulator)
import lawplan as LP       # noqa: E402
import pieces as PC        # noqa: E402
import sqp_tr              # noqa: E402

BL, fe, B = FL.BL, FL.fe, FL.B
Z0, R, YOFF = 2.0, 0.5, 0.1


def plan(d, V, A):
    L = d + A
    x = np.linspace(0, L + PC.D, 20001)
    P = np.c_[x, np.zeros_like(x), np.full_like(x, Z0)]
    pc = PC.Piece(P, x.copy(), 0.0, L + PC.D, (0.0, L))
    task = lambda pos: (pos[:, 0] - d) ** 2 + (pos[:, 1] - YOFF) ** 2 - R ** 2
    Pl = LP.Plan([pc], task=task)
    p = Pl.pp[0]
    st0 = jnp.array([V, 0, 0, 0, 0, 0, 0, 0, 0.0])

    def g(zi):
        q, Qd, pos = Pl._point(p, zi, 0.0)
        return jnp.concatenate([pos - jnp.array([0.0, 0, Z0]), LP.state(*q, *Qd) - st0])
    Pl._add(np.arange(p.n), g, np.zeros(12), np.zeros(12), "start")
    zn = Pl.z0(V)
    Sc = Pl.scale()
    obj = lambda z: jnp.sum(((z - zn) / Sc) ** 2)
    Pl.T, Pl.gradT, Pl.hessT = jax.jit(obj), jax.jit(jax.grad(obj)), jax.jit(jax.hessian(obj))
    Pl.cons(zn); Pl.jac(zn); Pl.hess_lag(zn, np.zeros(len(Pl.bounds_g()[0]))); Pl.T(zn); Pl.gradT(zn); Pl.hessT(zn)   # compile
    z, info = sqp_tr.solve(Pl, zn.copy(), max_it=100, log=lambda s: None)
    return Pl, z, info


class QPiece:
    """law piece from a planned piece with the speed variable Q: phi = (e2.q - f(x), e3.q - g(x)), V = h = -Q(x)/2."""
    def __init__(self, pc, cf, cg, cq, tq, rise, fall):
        self.O, self.e1, self.e2, self.e3 = pc.O, pc.e1, pc.e2, pc.e3
        self.xa, self.xb = pc.xa, pc.xb
        self.f, self.g = BSpline(pc.f.t, cf, 5), BSpline(pc.f.t, cg, 5)
        self.rise, self.fall = rise, fall
        Q = BSpline(tq, cq, 4)
        p, v, a_, j = (ca.SX.sym(nm, 3) for nm in "pvaj")
        qq = p - ca.DM(self.O)
        xx = ca.dot(ca.DM(self.e1), qq)
        phi = ca.vertcat(ca.dot(ca.DM(self.e2), qq) - BL.spline_expr(self.f, xx), ca.dot(ca.DM(self.e3), qq) - BL.spline_expr(self.g, xx))
        w, info = fe._el_w(p, v, a_, j, phi, -0.5 * BL.spline_expr(Q, xx), 0.0, BL.WP, BL.WH)
        self.F = ca.Function("w", [p, v, a_, j], [w, info])

    weight = BL.Piece.weight


def nominal_piece(V, x0, x1, rise):
    x = np.linspace(x0, x1, 2001)
    P = np.c_[x, np.zeros_like(x), np.full_like(x, Z0)]
    pc = PC.Piece(P, x - x0, 0.0, x1 - x0, (0.0, x1 - x0))
    tq = pc.tk
    cq = np.full(pc.nr, V ** 2)
    return QPiece(pc, np.zeros(len(pc.f.c)), np.zeros(len(pc.g.c)), cq, tq, rise, None)


def fly(Pl, z, d, V, A):
    p = Pl.pp[0]
    cf, cg, cq = p.split(z[:p.n])
    L = d + A
    BL.R_IN, BL.R_OUT = 2.0, 3.0               # lateral window: the dodge stays well inside (single straight leg)
    dodge = QPiece(p.pc, np.asarray(cf), np.asarray(cg), np.asarray(cq), p.tr, None, (L - PC.D, L + PC.D))
    x_end = L + 6 * V                          # nominal piece long enough for the recovery
    nom = nominal_piece(V, L - PC.D - 0.5, x_end, (L - PC.D, L + PC.D))
    pol = BL.BlendPolicy([dodge, nom])
    quad = B.qs.Quad()
    p0, v0 = np.array([0.0, 0, Z0]), np.array([V, 0, 0.0])
    lg = fe.fly(quad, pol, p0, v0, np.zeros(3), np.zeros(3), (L + 4 * V) / V, mode="B")
    pos = lg[:, 4:7]
    clear = np.hypot(pos[:, 0] - d, pos[:, 1] - YOFF)
    near = np.abs(pos[:, 0] - d) < 2.0
    dev = np.hypot(pos[:, 1], pos[:, 2] - Z0)
    after = pos[:, 0] > L
    back = lg[after, 0][np.nonzero(dev[after] > 0.05)[0][-1]] - lg[after, 0][0] if np.any(dev[after] > 0.05) else 0.0
    return dict(clear=float(clear[near].min()) if near.any() else np.nan, dev_after=float(dev[after].max()) if after.any() else np.nan,
                back=float(back), sat=float(lg[:, 8].mean()), ok=bool(np.all(np.isfinite(pos))) and pos[-1, 0] > L, lg=lg,
                wmax=float(lg[:, 7].max()))


def main():
    out = [f"dodge only, then the nominal law pulls back. Cylinder radius {R} m, centre {YOFF} m beside the path; knots "
           f"ADAPT={PC.ADAPT} KMAX={PC.KMAX}"]
    print(out[0], flush=True)
    for V in [float(v) for v in os.environ.get("VS", "8,12").split(",")]:
        for d in (4.0, 6.0, 8.0, 12.0):
            for A in (1.0, 3.0):
                Pl, z, info = plan(d, V, A)
                feas = info["viol"] < 1e-6
                line = (f"V {V:4.1f}, d {d:4.1f}, dodge planned to {A:.0f} m past the obstacle: {Pl.nz} variables, {len(Pl.bounds_g()[0])} constraints | "
                        f"{'feasible' if feas else 'NOT feasible'}: first feasible "
                        + (f"{info['it_feas']} steps / {1000 * info['t_feas']:.0f} ms" if info["t_feas"] is not None else "never")
                        + f", stop {info['it']} steps / {1000 * info['t']:.0f} ms")
                if feas:
                    r = fly(Pl, z, d, V, A)
                    line += (f" | FLOWN: closest to the axis {r['clear']:.3f} m (R {R}), after hand-over max deviation {r['dev_after']:.3f} m, "
                             f"back within 5 cm after {r['back']:.2f} s, motor saturation {100 * r['sat']:.1f}%, max |w_xy| {r['wmax']:.1f}")
                    np.save(os.path.join(HERE, "results", f"dodge_V{V:.0f}_d{d:.0f}_A{A:.0f}.npy"), r["lg"])
                print(line, flush=True)
                out.append(line)
    open(os.path.join(HERE, "results", "dodge.txt"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
