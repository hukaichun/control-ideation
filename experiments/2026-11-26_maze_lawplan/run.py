"""Path and speed planned together in the control law's pieces (lawplan + sqp_tr), on the perfect mazes
(user, 2026-11-26: "那個新的跟著路徑一起規劃的演算法能不能走迷宮", "可以先找出一條水管之後再規劃").

Tube first: the maze's cell path from the start door to the goal door (perfect maze: one way), split into straight
runs of cells; each run is a rectangle (the cells' union) shrunk by wall radius + CLEAR (0.25 + 0.5 m). Two runs
meet in their corner cell (overlap). Inside a run there is no wall, so each rectangle is free.
Then plan: pieces cut from the initial path (min-curvature path of ../2026-11-24_perfect_maze, the same back end's
input), variables f, g, Q per piece (adaptive knots), objective T, physical limits on the cores (heading free,
motor margin 0.9 as the shared back end), junctions (12 equalities), start = START at V_START, end = GOAL position
(speed free), Q <= V_MAX^2 (coefficient bound: sufficient), and the tube: every core checkpoint inside the rectangle
it was assigned to (the one holding its initial position deepest): 4 linear rows per checkpoint.
Check: 10x finer limits and the distance to the walls; flight with the blended law (full quad model, mode B).

    cd experiments/2026-11-26_maze_lawplan
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python run.py [mazes...]
"""
import os
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "2026-11-25_law_pieces_speed"))
sys.path.insert(0, str(EXP / "2026-11-25_avoidance"))
import jax                  # noqa: E402
import jax.numpy as jnp     # noqa: E402
import numpy as np          # noqa: E402

import fly as FL            # noqa: E402  (blended law, simulator, bench)
import jprob as JP          # noqa: E402
import lawplan as LP        # noqa: E402
import pieces as PC         # noqa: E402
import sqp_tr               # noqa: E402
from dodge import QPiece    # noqa: E402

BL, fe, B = FL.BL, FL.fe, FL.B
SRC = EXP / "2026-11-24_perfect_maze" / "results" / "min_curvature"
SHRINK = B.WALL_R + B.CLEAR
MAXIT = int(os.environ.get("MAXIT", 300))
ZLO, ZHI = float(os.environ.get("ZLO", 1.5)), float(os.environ.get("ZHI", 2.5))   # tube height range (user: "飛太低也很可怕")
END_FADE = 2.0                          # m (initial path ends moved onto START / GOAL)
JP.TMAX *= B.MARGIN                      # motor margin 0.9, as the shared back end's speed plan
JP.CMAX = 4 * JP.TMAX / JP.MASS


# ---------------- tube ----------------
def cell_path(caps):
    walls = {tuple(np.round(c[:4], 6)) for c in caps}
    X0, S = B.PM_X0, B.SP
    nx, ny = B.PM_NX - 1, B.PM_NY - 1

    def open_(a, b):
        (i, j), (k, l) = a, b
        if k != i:
            xw = X0 + S * max(i, k)
            return (xw, S * j, xw, S * (j + 1)) not in walls
        yw = S * max(j, l)
        return (X0 + S * i, yw, X0 + S * (i + 1), yw) not in walls
    ds, dg = int(B.START[1] // S), int(B.GOAL[1] // S)
    start, goal = (0, ds), (nx - 1, dg)
    prev, q = {start: None}, deque([start])
    while q:
        c = q.popleft()
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + d[0], c[1] + d[1])
            if 0 <= n[0] < nx and 0 <= n[1] < ny and n not in prev and open_(c, n):
                prev[n] = c
                q.append(n)
    path, c = [], goal
    while c is not None:
        path.append(c)
        c = prev[c]
    return [(-1, ds)] + path[::-1] + [(nx, dg)]          # outside cells at both doors


def tube(cells):
    """straight runs of cells -> rectangles (xlo, ylo, xhi, yhi), shrunk; outside cells reach the map edge."""
    X0, S = B.PM_X0, B.SP
    runs, cur = [], [cells[0]]
    for c in cells[1:]:
        if len(cur) >= 2 and (c[0] - cur[-1][0], c[1] - cur[-1][1]) != (cur[-1][0] - cur[-2][0], cur[-1][1] - cur[-2][1]):
            runs.append(cur)
            cur = [cur[-1]]
        cur.append(c)
    runs.append(cur)
    boxes = []
    for r in runs:
        i = np.array([c[0] for c in r]); j = np.array([c[1] for c in r])
        xlo, xhi = X0 + S * i.min(), X0 + S * (i.max() + 1)
        if i.min() < 0:
            xlo = 0.0
        if i.max() >= B.PM_NX - 1:
            xhi = B.W
        boxes.append((xlo + SHRINK, S * j.min() + SHRINK, xhi - SHRINK, S * (j.max() + 1) - SHRINK))
    return np.array(boxes)


# ---------------- plan ----------------
class MazePlan(LP.Plan):
    """lawplan.Plan with a per-piece task (tube rows), a position-only end and the speed ceiling."""
    def __init__(self, pcs, boxes, start, v_start, goal):
        self.boxes = boxes
        self.goal = goal
        super().__init__(pcs, task=True, ends=[(0, "start", start, v_start)])
        self._goal_end()

    def _assign(self, p, xk):
        F, G = p.pc.f(xk), p.pc.g(xk)
        pos = p.pc.O[None] + xk[:, None] * p.pc.e1 + F[:, None] * p.pc.e2 + G[:, None] * p.pc.e3
        bx = self.boxes
        marg = np.minimum.reduce([pos[:, None, 0] - bx[None, :, 0], pos[:, None, 1] - bx[None, :, 1],
                                  bx[None, :, 2] - pos[:, None, 0], bx[None, :, 3] - pos[:, None, 1]])
        k = np.argmax(marg, axis=1)
        return bx[k], float(marg.max(1).min())

    def _piece(self, i, task):
        p = self.pp[i]
        a0, b0 = p.pc.xc
        nsp = max(1, int(np.sum((np.unique(p.tr) > a0) & (np.unique(p.tr) < b0))) + 1)
        tau_np = np.linspace(0, 1, (LP.NS + 1) * nsp + 1)
        tau = jnp.array(tau_np)
        bx, worst = self._assign(p, a0 + tau_np * (b0 - a0))
        self.init_tube_margin = min(getattr(self, "init_tube_margin", np.inf), worst)
        lo, hi = jnp.array(bx[:, :2]), jnp.array(bx[:, 2:])
        js, je = self.core_start.get(i), self.core_end.get(i)
        n = p.n
        idx = np.r_[np.arange(self.off[i], self.off[i + 1]), [js] if js is not None else [], [je] if je is not None else []].astype(int)

        def g(zz):
            zi = zz[:n]
            xs = zz[n] if js is not None else a0
            xe = zz[n + (js is not None)] if je is not None else b0
            xk = xs + tau * (xe - xs)
            out = jax.vmap(lambda x: self._point(p, zi, x))(xk)
            lim = jax.vmap(LP.limits)(*out[0], *out[1])
            pos = out[2][:, :2]
            h = out[2][:, 2]
            return jnp.concatenate([lim.ravel(), (pos - lo).ravel(), (hi - pos).ravel(), h - ZLO, ZHI - h])
        zt = jnp.array(np.r_[np.zeros(n), [a0] if js is not None else [], [b0] if je is not None else []])
        m = int(np.asarray(jax.jit(g)(zt)).size)
        self._add(idx, g, np.zeros(m), np.full(m, np.inf), "limits+tube")

    def _goal_end(self):
        i = len(self.pp) - 1
        p = self.pp[i]
        geo = self.geo(p, np.array([p.pc.xb]))
        pt = jnp.array(self.goal)
        self._add(np.arange(self.off[i], self.off[i + 1]), lambda zi: geo(zi)[2][0] - pt, np.zeros(3), np.zeros(3), "goal")

    def bounds_z(self, qmin=0.0):
        lo, hi = super().bounds_z(qmin)
        for i, p in enumerate(self.pp):
            hi[self.off[i] + 2 * p.nf:self.off[i + 1]] = B.V_MAX ** 2
        return lo, hi


def initial_path(k):
    d = np.load(SRC / f"maze{k}.npz", allow_pickle=True)
    P, _ = BL.sample_spec(list(d["spec"]))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.arange(0, s[-1], 0.01)
    P = np.column_stack([np.interp(np.r_[u, s[-1]], s, P[:, c]) for c in range(3)])
    # the fitted min-curvature path ends a few mm off START / GOAL; the pieces' chord ends are fixed, so an error along
    # the chord could never be removed: move the ends onto START / GOAL, faded out smoothly over END_FADE m
    sd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    e0, e1 = np.r_[B.START, B.Z] - P[0], np.r_[B.GOAL, B.Z] - P[-1]
    P = P + np.outer(1 - BL.smooth_step(sd / END_FADE), e0) + np.outer(1 - BL.smooth_step((sd[-1] - sd) / END_FADE), e1)
    return P, float(d["time"]), float(d["t_fly"]), max(np.linalg.norm(e0), np.linalg.norm(e1))


def build_pieces(P):
    s, cuts = PC.cut(P)
    n = len(cuts) - 1
    return [PC.Piece(P, s, max(0.0, cuts[i] - (PC.D if i else 0)), min(s[-1], cuts[i + 1] + (PC.D if i < n - 1 else 0)),
                     (cuts[i], cuts[i + 1])) for i in range(n)]


def core_range(Pl, z, i):
    p = Pl.pp[i]
    return (z[Pl.core_start[i]] if i in Pl.core_start else p.pc.xc[0], z[Pl.core_end[i]] if i in Pl.core_end else p.pc.xc[1])


def rotors(q1, q2, q3, q4, Q0, Q1, Q2, Q3):
    """check only, physical units: |w| [rad/s], collective c [m/s^2], worst-heading rotor thrust max and min [N]
    (m c/4 +- sqrt2 J |w'| / (4 l)); the earlier ratio tq / min(T_max - m c/4, m c/4) has no meaning at c = c_max."""
    r0, r1, r2, r3 = LP.r_derivs(q1, q2, q3, q4, Q0, Q1, Q2, Q3)
    f = q2 * r0 + q1 * r1 / 2 + jnp.array([0.0, 0, JP.G])
    fx = q3 * r0 + 1.5 * q2 * r1 + 0.5 * q1 * r2
    fxx = q4 * r0 + 2.5 * q3 * r1 + 2 * q2 * r2 + 0.5 * q1 * r3
    s = r0 * fxx + r1 * fx / 2
    ff = f @ f
    c = jnp.sqrt(ff)
    A = jnp.cross(f, fx)
    N = jnp.cross(f, s) * ff - 2 * r0 * A * (f @ fx)
    tq = np.sqrt(2) * JP.JXY * jnp.sqrt(N @ N) / ff ** 2 / (4 * JP.ARM)
    return jnp.array([jnp.sqrt(r0 * (A @ A)) / ff, c, JP.MASS * c / 4 + tq, JP.MASS * c / 4 - tq])


VROT = jax.vmap(rotors)


def check(Pl, z, caps, fac=10):
    """fac x the checkpoint density on every core; also the values at the checkpoints themselves."""
    out, outc, POS, V, where = [], [], [], [], []
    for i, p in enumerate(Pl.pp):
        xs, xe = core_range(Pl, z, i)
        a0, b0 = p.pc.xc
        nsp = max(1, int(np.sum((np.unique(p.tr) > a0) & (np.unique(p.tr) < b0))) + 1)
        nk = (LP.NS + 1) * nsp
        zi = jnp.array(z[Pl.off[i]:Pl.off[i + 1]])
        for x, dst in ((np.linspace(xs, xe, fac * nk + 1), out), (np.linspace(xs, xe, nk + 1), outc)):
            q, Qd, pos = Pl.geo(p, x)(zi)
            dst.append(np.asarray(VROT(*q, *Qd)))
            if dst is out:
                POS.append(np.asarray(pos)); V.append(np.sqrt(np.maximum(np.asarray(Qd[0]), 0)))
                where += [(i, xx) for xx in x]
    R_, Rc = np.vstack(out), np.vstack(outc)
    POS = np.vstack(POS)
    iw = int(np.argmax(R_[:, 0]))
    return dict(wmax=R_[:, 0].max(), wmax_c=Rc[:, 0].max(), w_at=where[iw], cmax=R_[:, 1].max(), cmax_c=Rc[:, 1].max(),
                umax=R_[:, 2].max(), umax_c=Rc[:, 2].max(), umin=R_[:, 3].min(), clear=B.clearance(POS, caps),
                zr=(POS[:, 2].min(), POS[:, 2].max()), vmax=np.concatenate(V).max(), POS=POS)


def fly(Pl, z, T):
    law = []
    n = len(Pl.pp)
    for i, p in enumerate(Pl.pp):
        cf, cg, cq = (np.asarray(a) for a in p.split(z[Pl.off[i]:Pl.off[i + 1]]))
        xs, xe = core_range(Pl, z, i)
        law.append(QPiece(p.pc, cf, cg, cq, p.tr, (xs - PC.D, xs + PC.D) if i > 0 else None,
                          (xe - PC.D, xe + PC.D) if i < n - 1 else None))
    pol = BL.BlendPolicy(law)
    p = Pl.pp[0]
    q, Qd, pos = Pl._point(p, jnp.array(z[:p.n]), p.pc.xa)
    st = np.asarray(LP.state(*q, *Qd))
    lg = fe.fly(B.qs.Quad(), pol, np.asarray(pos), st[:3], st[3:6], st[6:9], 1.3 * T, mode="B")
    e_end = Pl.pp[-1].pc.e1[:2]
    beyond = np.nonzero((lg[:, 4:6] - B.GOAL) @ e_end >= 0)[0]
    if not len(beyond):
        return dict(ok=False, t_end=float(lg[-1, 0]), lg=lg)
    F = lg[:beyond[0] + 1]
    return dict(ok=True, t=float(F[-1, 0]), miss=float(np.linalg.norm(F[-1, 4:6] - B.GOAL)), phi=float(F[:, 1].max()),
                sat=float(F[:, 8].mean()), wmax=float(F[:, 7].max()), lg=F)


def main(seeds):
    out = []

    def log(s):
        print(s, flush=True)
        out.append(s)
    log(f"maze, path + speed together (lawplan + sqp_tr), tube = corridor rectangles shrunk {SHRINK} m, height [{ZLO}, {ZHI}] m; ADAPT={PC.ADAPT} "
        f"KMAX={PC.KMAX} FTOL={PC.FTOL}; motor margin {B.MARGIN}, V_MAX {B.V_MAX}, V_START {B.V_START}")
    for k in seeds:
        caps = B.perfect_maze(k)
        boxes = tube(cell_path(caps))
        P, t_ref, tf_ref, emiss = initial_path(k)
        t0 = time.perf_counter()
        pcs = build_pieces(P)
        Pl = MazePlan(pcs, boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
        z0 = Pl.z0(3.0)
        lb, ub = Pl.bounds_g()
        Pl.cons(z0); Pl.jac(z0); Pl.hess_lag(z0, np.zeros(len(lb))); Pl.T(z0); Pl.gradT(z0); Pl.hessT(z0)
        tb = time.perf_counter() - t0
        log(f"maze {k}: path {np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)):.1f} m, {len(boxes)} tube boxes, {len(pcs)} pieces, "
            f"{Pl.nz} variables, {len(lb)} constraints | build + compile {tb:.1f} s | initial path inside the tube by "
            f"{Pl.init_tube_margin:+.3f} m (worst), its ends moved {1000 * emiss:.1f} mm onto START / GOAL | min-curvature + speed plan (fixed path): {t_ref:.3f} s planned, {tf_ref:.3f} s flown")
        z, info = sqp_tr.solve(Pl, z0.copy(), max_it=MAXIT, log=lambda s: None)
        feas = info["viol"] < 1e-6
        c = check(Pl, z, caps)
        log(f"   {'feasible' if feas else 'NOT feasible'} (violation {info['viol']:.1e}): T {info['T']:.3f} s "
            f"({100 * (info['T'] / t_ref - 1):+.1f}% vs min-curvature) | {info['it']} SQP steps, {info['t']:.1f} s, first feasible "
            + (f"{info['it_feas']} steps / {info['t_feas']:.1f} s" if info["t_feas"] is not None else "never")
            + f", restorations {info['restorations']}")
        log(f"   check, 10x the checkpoints (at the checkpoints): |w| max {c['wmax']:.2f} ({c['wmax_c']:.2f}) at piece {c['w_at'][0]} "
            f"x {c['w_at'][1]:.2f} [limit {JP.WMAX}], collective max {c['cmax']:.3f} ({c['cmax_c']:.3f}) [limit {JP.CMAX:.3f}], "
            f"rotor thrust needed max {c['umax']:.4f} N ({c['umax_c']:.4f}) [limit {JP.TMAX:.4f}], min {c['umin']:.4f} N [>= 0] | "
            f"speed max {c['vmax']:.1f} m/s, height [{c['zr'][0]:.2f}, {c['zr'][1]:.2f}] m, distance to the walls {c['clear']:.3f} m (CLEAR {B.CLEAR})")
        np.savez(HERE / "results" / f"maze{k}.npz", z=z, POS=c["POS"], P0=P, boxes=boxes)
        if feas:
            r = fly(Pl, z, info["T"])
            if r["ok"]:
                log(f"   flight: goal line at {r['t']:.3f} s ({r['miss']:.2f} m from the goal), |phi| max {r['phi']:.3f} m, "
                    f"distance to the walls {B.clearance(r['lg'][:, 4:7], caps):.3f} m, motor saturation {100 * r['sat']:.1f}%, max |w| {r['wmax']:.1f}")
            else:
                log(f"   flight: did not reach the goal (log ends {r['t_end']:.2f} s)")
            np.save(HERE / "results" / f"fly_maze{k}.npy", r["lg"])
        (HERE / "results" / "run.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4])
