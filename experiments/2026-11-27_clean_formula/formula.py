"""Maze planning problem, written so that every constraint says one thing once (user, 2026-11-27).

Layer 1, the problem (what is asked):
  variables  per piece: f, g (quintic B-spline), Q = v^2 (quartic, same knots); per junction: x_e (piece i), x_s (i+1)
  objective  T = sum_i int_{x_s}^{x_e} sqrt(1 + f'^2 + g'^2) / sqrt(Q) dx
  rows       limits     at core checkpoints: |w| <= 15, c <= c_max, rotor thrust in [0, T_max] for every heading
             tube       at core checkpoints: inside the assigned rectangle, height in [1.5, 2.5] m
             junction   p, v, a, j equal (12)
             start      lateral offsets f, g at x_a equal START's; Q(x_a) = V_START^2
             goal       lateral offsets f, g at x_b equal GOAL's
  bounds     junction coordinates inside their piece [x_a, x_b] (where the piece is defined)
  One point, one check:
    (A) a junction point is checked by piece i only (piece i+1 drops its first checkpoint);
    (B) START and GOAL are fixed by the end rows, so no tube rows there (checked when building);
    (C) along the chord, the end point is x_a / x_b by construction (checked when building), so the end rows are
        lateral only.
  No speed ceiling (it was mine, not the problem's; user 2026-11-27).

Layer 2, written for the optimiser (does not change the solution set):
  - rows in comparable units (the violation sum and the tolerance then mean the same thing in every row):
      limits divided by their limit (|w|^2 / 15^2, rotor thrust / T_max),
      tube, end offsets: m,
      junction p, v / w0, a / w0^2, j / w0^3 and the start speed row (Q - V0^2) / (2 V0 w0): metres, with
      w0 = 16 1/s, the control law's lateral pole (examples/flat_el_policy, wp = 16): to the law, an error dv at a
      junction weighs like dv / w0 in position;
  - the |w| row squared (|w| has no derivative at 0; the row is never active there); the rotor rows linear in
    thrust, |N| with derivative 0 at N = 0 (a subgradient);
  - Q coefficients >= 0 (B-spline convex hull: Q >= 0 on the whole piece, so sqrt(Q) is defined);
  - variable scale: Q coefficients in units of 100 m^2/s^2 (the solver's steps are taken in scaled variables).
"""
import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
_spec = importlib.util.spec_from_file_location("maze_run", EXP / "2026-11-26_maze_lawplan" / "run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)          # tube, cell path, pieces; puts lawplan / jprob on the path
LP, JP, PC, B, BL = R.LP, R.JP, R.PC, R.B, R.BL
W0 = 16.0                            # control law lateral pole (1/s)
ZLO, ZHI = 1.5, 2.5


class BuildError(RuntimeError):
    pass


def _safe_norm(v):
    """|v| with derivative 0 at v = 0 (a subgradient; the norm has no derivative there)."""
    s = v @ v
    pos = s > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, s, 1.0)), 0.0)


def limits(q1, q2, q3, q4, Q0, Q1, Q2, Q3):
    """physical limits at a point, each >= 0, divided by its limit:
         1 - |w|^2 / 15^2                    (squared: |w| has no derivative at 0; this row is never active there)
         (T_max - m c / 4 - tq) / T_max      most loaded rotor, worst heading
         (m c / 4 - tq) / T_max              least loaded rotor, worst heading
    tq = sqrt2 J |N| / (4 l). c <= c_max = 4 T_max / m follows from the second row (tq >= 0), so it is not a row.
    (lawplan.limits squared the rotor rows; at full collective with zero torque both squared terms are 0 and the
    row's gradient vanishes -- the multipliers on those rows grew x1000 per step. Linear in T_max - m c / 4 here.)"""
    r0, r1, r2, r3 = LP.r_derivs(q1, q2, q3, q4, Q0, Q1, Q2, Q3)
    f = q2 * r0 + q1 * r1 / 2 + jnp.array([0.0, 0, JP.G])
    fx = q3 * r0 + 1.5 * q2 * r1 + 0.5 * q1 * r2
    fxx = q4 * r0 + 2.5 * q3 * r1 + 2 * q2 * r2 + 0.5 * q1 * r3
    s = r0 * fxx + r1 * fx / 2
    ff = f @ f
    c = jnp.sqrt(ff)
    A = jnp.cross(f, fx)
    N = jnp.cross(f, s) * ff - 2 * r0 * A * (f @ fx)
    w2 = r0 * (A @ A) / ff ** 2
    tq = np.sqrt(2) * JP.JXY * _safe_norm(N) / ff ** 2 / (4 * JP.ARM)
    return jnp.array([1 - w2 / JP.WMAX ** 2, (JP.TMAX - JP.MASS * c / 4 - tq) / JP.TMAX, (JP.MASS * c / 4 - tq) / JP.TMAX])


class CleanPlan(LP.Plan):
    def __init__(self, pcs, boxes, start, v_start, goal):
        self.boxes, self.start, self.v_start, self.goal = boxes, np.asarray(start, float), float(v_start), np.asarray(goal, float)
        self._check_ends(pcs)
        super().__init__(pcs, task=True, ends=())
        self._start_rows()
        self._goal_rows()

    # ---- construction checks (not rows) ----
    def _check_ends(self, pcs):
        for pc, pt, x, name in ((pcs[0], self.start, pcs[0].xa, "START"), (pcs[-1], self.goal, pcs[-1].xb, "GOAL")):
            along = float(pc.e1 @ (pt - pc.O))
            if abs(along - x) > 1e-9:
                raise BuildError(f"{name} is {along - x:+.2e} m off the chord end along the chord")
            bx = self.boxes
            inside = (bx[:, 0] <= pt[0]) & (pt[0] <= bx[:, 2]) & (bx[:, 1] <= pt[1]) & (pt[1] <= bx[:, 3])
            if not inside.any() or not (ZLO <= pt[2] <= ZHI):
                raise BuildError(f"{name} is not inside the tube")

    def _assign(self, p, xk):
        F, G = p.pc.f(xk), p.pc.g(xk)
        pos = p.pc.O[None] + xk[:, None] * p.pc.e1 + F[:, None] * p.pc.e2 + G[:, None] * p.pc.e3
        bx = self.boxes
        marg = np.minimum.reduce([pos[:, None, 0] - bx[None, :, 0], pos[:, None, 1] - bx[None, :, 1],
                                  bx[None, :, 2] - pos[:, None, 0], bx[None, :, 3] - pos[:, None, 1]])
        return bx[np.argmax(marg, axis=1)]

    # ---- rows ----
    def _piece(self, i, task):
        p = self.pp[i]
        a0, b0 = p.pc.xc
        nsp = max(1, int(np.sum((np.unique(p.tr) > a0) & (np.unique(p.tr) < b0))) + 1)
        tau_np = np.linspace(0, 1, (LP.NS + 1) * nsp + 1)
        js, je = self.core_start.get(i), self.core_end.get(i)
        if js is not None:
            tau_np = tau_np[1:]                                   # (A) the junction point belongs to piece i-1
        tube = np.ones(len(tau_np), bool)
        if i == 0:
            tube[0] = False                                       # (B) START: fixed by the start rows
        if i == len(self.pp) - 1:
            tube[-1] = False                                      # (B) GOAL: fixed by the goal rows
        tau = jnp.array(tau_np)
        bx = self._assign(p, a0 + tau_np * (b0 - a0))[tube]
        lo, hi = jnp.array(bx[:, :2]), jnp.array(bx[:, 2:])
        sel = jnp.array(np.nonzero(tube)[0])
        n = p.n
        idx = np.r_[np.arange(self.off[i], self.off[i + 1]), [js] if js is not None else [], [je] if je is not None else []].astype(int)

        def g(zz):
            zi = zz[:n]
            xs = zz[n] if js is not None else a0
            xe = zz[n + (js is not None)] if je is not None else b0
            xk = xs + tau * (xe - xs)
            out = jax.vmap(lambda x: self._point(p, zi, x))(xk)
            lim = jax.vmap(limits)(*out[0], *out[1])
            pos = out[2][sel]
            return jnp.concatenate([lim.ravel(), (pos[:, :2] - lo).ravel(), (hi - pos[:, :2]).ravel(),
                                    pos[:, 2] - ZLO, ZHI - pos[:, 2]])
        zt = jnp.array(np.r_[np.zeros(n), [a0] if js is not None else [], [b0] if je is not None else []])
        m = int(np.asarray(jax.jit(g)(zt)).size)
        self._add(idx, g, np.zeros(m), np.full(m, np.inf), "limits+tube")
        self.n_check = getattr(self, "n_check", 0) + len(tau_np)

    def _junction(self, k, i, j):
        a, b = self.pp[i], self.pp[j]
        ga, gb = self.geo_at(a, self.xj0[2 * k]), self.geo_at(b, self.xj0[2 * k + 1])
        na, nb = a.n, b.n
        sc = jnp.array([1.0] * 3 + [W0] * 3 + [W0 ** 2] * 3 + [W0 ** 3] * 3)

        def g(zz):
            qa, Qa, pa = ga(zz[:na], zz[na + nb])
            qb, Qb, pb = gb(zz[na:na + nb], zz[na + nb + 1])
            return jnp.concatenate([pa - pb, LP.state(*qa, *Qa) - LP.state(*qb, *Qb)]) / sc
        idx = np.r_[np.arange(self.off[i], self.off[i + 1]), np.arange(self.off[j], self.off[j + 1]),
                    self.nzc + 2 * k, self.nzc + 2 * k + 1]
        self._add(idx, g, np.zeros(12), np.zeros(12), "junction")

    def _lateral(self, p, x, pt):
        Bf = [jnp.array(JP.brows(p.tf, 5, [x], 0))[0]]
        Bq = jnp.array(JP.brows(p.tr, 4, [x], 0))[0]
        q = pt - p.pc.O
        return Bf[0], Bq, float(p.pc.e2 @ q), float(p.pc.e3 @ q)

    def _start_rows(self):
        p = self.pp[0]
        Bf, Bq, fS, gS = self._lateral(p, p.pc.xa, self.start)
        v0 = self.v_start

        def g(zi):
            cf, cg, cq = p.split(zi)
            return jnp.array([Bf @ cf - fS, Bf @ cg - gS, (Bq @ cq - v0 ** 2) / (2 * v0 * W0)])
        self._add(np.arange(self.off[0], self.off[1]), g, np.zeros(3), np.zeros(3), "start")

    def _goal_rows(self):
        i = len(self.pp) - 1
        p = self.pp[i]
        Bf, _, fG, gG = self._lateral(p, p.pc.xb, self.goal)

        def g(zi):
            cf, cg, _ = p.split(zi)
            return jnp.array([Bf @ cf - fG, Bf @ cg - gG])
        self._add(np.arange(self.off[i], self.off[i + 1]), g, np.zeros(2), np.zeros(2), "goal")

    def bounds_z(self):
        owner = [p for (i, j) in self.juncs for p in (self.pp[i], self.pp[j])]     # x_e of piece i, x_s of piece j
        lo = np.concatenate([np.r_[np.full(2 * p.nf, -np.inf), np.zeros(p.nr)] for p in self.pp] + [[p.pc.xa for p in owner]])
        hi = np.r_[np.full(self.nzc, np.inf), [p.pc.xb for p in owner]]
        return lo, hi

    # ---- start point ----
    def z_from(self, Qfun):
        """f, g from the pieces' own fit (the initial path); Q fitted (least squares) to Qfun(world point) on each piece;
        junction coordinates at the core ends."""
        zs = []
        for p in self.pp:
            xx = np.linspace(p.pc.xa, p.pc.xb, 400)
            pos = p.pc.O[None] + xx[:, None] * p.pc.e1 + p.pc.f(xx)[:, None] * p.pc.e2 + p.pc.g(xx)[:, None] * p.pc.e3
            cq = np.linalg.lstsq(JP.brows(p.tr, 4, xx, 0), Qfun(pos), rcond=None)[0]
            zs.append(np.r_[p.pc.f.c[:p.nf], p.pc.g.c[:p.nf], cq])
        return np.concatenate(zs + [self.xj0])


def rank_check(P, z, tol=1e-5):
    """active rows at z (equalities, inequality rows within tol of a bound in scaled-variable distance, variable bounds)
    and their rank; returns (active, rank, smallest/largest singular value)."""
    lb, ub = P.bounds_g()
    lo, hi = P.bounds_z()
    S = P.scale()
    g = P.cons(z)
    J = P.jac(z) * S[None, :]
    nrm = np.maximum(np.linalg.norm(J, axis=1), 1e-300)
    eq = np.abs(ub - lb) == 0
    # on the bound (within tol on either side); a violated row far from its bound is not "active"
    act = eq | (np.isfinite(ub) & (np.abs(ub - g) / nrm < tol)) | (np.isfinite(lb) & (np.abs(g - lb) / nrm < tol))
    zb = (np.isfinite(hi) & (np.abs(hi - z) / S < tol)) | (np.isfinite(lo) & (np.abs(z - lo) / S < tol))
    A = np.vstack([J[act], np.eye(len(z))[zb]])
    if len(A) == 0:
        return 0, 0, 1.0
    An = A / np.maximum(np.linalg.norm(A, axis=1), 1e-300)[:, None]
    sv = np.linalg.svd(An, compute_uv=False)
    r = int((sv > 1e-8 * sv[0]).sum())
    return An.shape[0], r, float(sv[min(An.shape) - 1] / sv[0])
