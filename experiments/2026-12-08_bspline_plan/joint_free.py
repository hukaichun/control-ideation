"""joint_bs (MODE cut) with more freedom for the path. User (2026-12-08): "能不能給路線更高的自由度？" -> "試試看，不要額外加限制".
Changes from joint_bs:
  - each piece's start and end slide independently along its chord: x runs over [s0, l + s1] (s0, s1 variables, in
    the fit and in the joint optimisation), so a joint can move anywhere in the plane (before: start and end fixed in
    the fit, one slide for the whole piece in the joint optimisation, so a joint was pinned where two lines cross);
  - a piece that fails the fit is cut where its fitted path is closest to the walls (before: largest curvature of the
    dense path, or the middle; that always ended up halving);
  - no other change, no bounds on s0, s1 (only what is needed for a cut to leave two pieces: at least 2 points a side).
Each piece is one polynomial (path degree 4, speed degree 3), written in the Bernstein basis on t in [-1, 1]
(= one-interval B-spline), x = s0 + L (t + 1) / 2, L = l + s1 - s0; x-derivatives are t-derivatives times (2 / L)^d.
The fit uses the dense path every 0.1 m (every 5th point). Problem size (user, 2026-12-08: "我一直搞不懂你怎麼可以讓限制膨脹到那個程度" -> "改掉"): no lifted sample variables
(the 14 derivatives per sample are used directly, not copied into variables with 14 equalities each), each sample
checks only its nearest wall, NS = 8 motor-limit samples per piece (poly_plan._plan's minimum per piece), joints and
pins in x, y only (flat maze).
Then (user: "段長要大於 0、擬合時兩端先固定、檢查點違反才加" -> "照這樣改"): the fit keeps each piece's ends fixed (free
ends let it stretch a piece to 1e7 m); piece length L > 0 in stages B, C (without it the flight time went negative);
motor-limit and wall checkpoints are added only where a dense check (every 5 cm) finds a violation, the worst point
of each piece per round, until none. The flight time (objective) is integrated per piece by 8-point Gauss-Legendre.
Then (user 2026-12-09: "擬合不上不是重點吧 初始路徑本來就不在我們最終的路徑空間" -> OK): cut only at the fold-backs;
the fit is only a start (no clearance test on it); a piece is cut (at its worst wall point, refit from the maze path,
solve again) only when the joint optimisation (stage C) still leaves it closer to a wall than CLEAR. Motor limits are
always checked at the NG Gauss-Legendre nodes the flight time is computed at, plus where the dense check finds a
violation (adding only violated points let speed run free between them and the solve diverged).
Everything else as joint_bs (fail test, stages A, B, C, constraints, starting speed).
    cd experiments/2026-12-08_bspline_plan
    uv run --with casadi --with pyyaml --with scipy --with numba --with matplotlib python joint_free.py [mazes...]
"""
import os
import sys
import time
from math import comb

import casadi as ca
import numpy as np

SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
sys.argv = sys.argv[:1]
import joint_bs as J                                                  # noqa: E402

B, pp = J.B, J.pp
KP, KV = int(os.environ.get("KP", 4)), 3     # path degree (user 2026-12-10: try 5), speed degree
NP, NV = KP + 1, KV + 1


def bern_rows(k, t, nder):
    """Rows d = 0..nder of the t-derivatives of the degree-k Bernstein basis at fixed t (numeric)."""
    pc = dict(nint=1, l=2.0)                     # rows() scales by (2 / l)^d: l = 2 gives plain t-derivatives
    return J.rows(pc, k, t, nder)


def bern_sym(k, t):
    u = (t + 1) / 2
    return ca.vertcat(*[comb(k, i) * u ** i * (1 - u) ** (k - i) for i in range(k + 1)])


class Piece:
    def __init__(self, pc):
        self.pc = pc
        self.f = ca.MX.sym("f", NP)
        self.h = ca.MX.sym("h", NV)
        self.s = ca.MX.sym("s", 2)               # s0 (start along the chord), L (piece length, a variable with
        self.L = self.s[1]                       # bound L > 0: IPOPT keeps bounds at every step, not only at the end)

    def x(self, t):
        return self.s[0] + self.L * (t + 1) / 2

    def pos(self, t, fval):
        pc = self.pc
        return ca.DM(pc["O"]) + self.x(t) * ca.DM(pc["e1"]) + fval * ca.DM(pc["e2"])

    def path_d(self, t, nder):
        """x-derivatives 0..nder of f at fixed t."""
        R = bern_rows(KP, [t], nder)
        return [ca.mtimes(ca.DM(R[d]), self.f) * (2 / self.L) ** d for d in range(nder + 1)]

    def ends(self, t):
        fd = self.path_d(t, 3)
        e1, e2 = ca.DM(self.pc["e1"]), ca.DM(self.pc["e2"])
        return [self.pos(t, fd[0]), e1 + fd[1] * e2, fd[2] * e2, fd[3] * e2]

    def V_d(self, t, nder):
        R = bern_rows(KV, [t], nder)
        return [ca.mtimes(ca.DM(R[d]), self.h) * (2 / self.L) ** d for d in range(nder + 1)]


def joints(ps, beta):
    gs = []
    for i in range(len(ps) - 1):
        gs += [e[:2] for e in J.g3(ps[i].ends(1.0), ps[i + 1].ends(-1.0), beta[3 * i:3 * i + 3])]  # flat: x, y only
    return gs


# ---------------------------------------------------------------- stage A
def fit(pcs, start, goal, x0=None):
    ps = [Piece(pc) for pc in pcs]
    nP = len(ps)
    beta = ca.MX.sym("b", 3 * max(nP - 1, 1))
    Jf = 0
    for p in ps:
        pc = p.pc
        Q = pc["Q"][::5]                                # data every 0.1 m (dense path is every 0.02 m)
        xd = (Q - pc["O"]) @ pc["e1"]
        yd = (Q - pc["O"]) @ pc["e2"]
        n = len(xd)
        Rd = bern_rows(KP, 2 * xd / pc["l"] - 1, 0)[0]   # ends fixed in the fit, so each data point's t is a number
        Jf += ca.sumsqr(ca.mtimes(ca.DM(Rd), p.f) - ca.DM(yd)) / n
        m = 60
        R2 = bern_rows(KP, np.linspace(-1, 1, m), 2)[2]
        Jf += J.W_BEND * ca.sumsqr(ca.mtimes(ca.DM(R2), p.f) * (2 / p.L) ** 2) * p.L / m
    gs = joints(ps, beta)
    # ends fixed: the along-chord part of the pins holds by itself, so pin only the sideways part (else a redundant row)
    gs.append(ca.dot(ps[0].ends(-1.0)[0][:2] - ca.DM(start[:2]), ca.DM(pcs[0]["e2"][:2])))
    gs.append(ca.dot(ps[-1].ends(1.0)[0][:2] - ca.DM(goal[:2]), ca.DM(pcs[-1]["e2"][:2])))
    xv = ca.vertcat(*[ca.vertcat(p.f, p.s) for p in ps], beta)
    S = ca.nlpsol("fitfree", "ipopt", {"x": xv, "f": Jf, "g": ca.vertcat(*gs)},
                  {"ipopt.print_level": 0, "print_time": False, "ipopt.max_iter": 3000})
    if x0 is None:
        x0 = []
        for pc in pcs:
            Q = pc["Q"]
            t = 2 * ((Q - pc["O"]) @ pc["e1"]) / pc["l"] - 1
            x0.append(np.linalg.lstsq(bern_rows(KP, t, 0)[0], (Q - pc["O"]) @ pc["e2"], rcond=None)[0])
            x0.append(np.array([0.0, pc["l"]]))
        x0.append(np.tile([1.0, 0, 0], max(nP - 1, 1)))
        x0 = np.concatenate(x0)
    lbx = np.full(xv.shape[0], -np.inf); ubx = -lbx.copy()
    lbx[nP * (NP + 2)::3] = 0.2
    for i in range(nP):                          # ends fixed in the fit (user, 2026-12-08: free ends let the fit stretch)
        lbx[i * (NP + 2) + NP:i * (NP + 2) + NP + 2] = ubx[i * (NP + 2) + NP:i * (NP + 2) + NP + 2] = [0.0, pcs[i]["l"]]
    sol = S(x0=x0, lbx=lbx, ubx=ubx, lbg=0, ubg=0)
    xs = np.array(sol["x"]).ravel()
    st = S.stats()
    out = []
    for i, pc in enumerate(pcs):
        o = i * (NP + 2)
        out.append(dict(f=xs[o:o + NP], s=xs[o + NP:o + NP + 2]))
    return out, xs[nP * (NP + 2):], st["return_status"], st["iter_count"]


def curve(pc, f, s, n=300):
    t = np.linspace(-1, 1, n)
    L = s[1]
    x = s[0] + L * (t + 1) / 2
    return pc["O"] + np.outer(x, pc["e1"]) + np.outer(bern_rows(KP, t, 0)[0] @ f, pc["e2"])


# ---------------------------------------------------------------- stages B, C
NG = 2 * (KV + 1)       # Gauss-Legendre nodes per piece for the flight-time integral (objective only, not limits)
GLO = np.array([0.25, 2.0 ** 2, -np.inf, 0, 0, 0, 0])
GHI = np.array([B.V_MAX ** 2, np.inf, 1, np.inf, np.inf, np.inf, np.inf])
TOLV = 1e-4             # a dense point violates a motor limit by more than IPOPT's constraint tolerance (constr_viol_tol, default 1e-4; 1e-6 flagged points sitting on a bound)
TOLW = 1e-3             # a dense point is closer to a wall than CLEAR by more than 1 mm
DENSE = 0.05            # dense check every 5 cm
GX, GW = np.polynomial.legendre.leggauss(NG)


def par_(quad):
    return np.array([quad.m, quad.J[0, 0], 0.15, quad.Tmax, quad.Tmin, B.MARGIN, *J.PAR_EXTRA])


def frame(pc, n):
    return np.tile(np.concatenate([pc["e1"], pc["e2"], pc["e3"]])[:, None], (1, n))


def sample_X(p, t):
    """14 x n derivatives at fixed t (symbolic in the piece's variables): f(5), g(5) = 0, V(4)."""
    n = len(t)
    Rp, Rv = bern_rows(KP, t, 4), bern_rows(KV, t, 3)
    sc = 2 / p.L
    F = [ca.mtimes(ca.DM(Rp[d]), p.f) * sc ** d for d in range(5)]
    U = [ca.mtimes(ca.DM(Rv[d]), p.h) * sc ** d for d in range(4)]
    return ca.horzcat(*F, *[ca.MX.zeros(n, 1)] * 5, *U).T, F[0]


def wall_dist(pos, cp):
    """Distance from pos to the nearest wall surface, over all walls (user 2026-12-09: one constraint per checkpoint,
    the optimiser itself picks the nearest wall at every step; walls picked at a round's start went stale when the
    path moved metres in one solve)."""
    A, D = ca.DM(cp[:, 0:2]), ca.DM(cp[:, 2:4] - cp[:, 0:2])
    n = cp.shape[0]
    rel = ca.repmat(pos.T, n, 1) - A
    u = ca.fmin(ca.fmax(ca.sum2(rel * D) / ca.DM(np.maximum((cp[:, 2:4] - cp[:, 0:2]) ** 2 @ [1, 1], 1e-12)), 0), 1)
    w = rel - D * ca.repmat(u, 1, 2)
    return ca.mmin(ca.sqrt(ca.sum2(w * w)) - ca.DM(cp[:, 4]))


def build(pcs, obs, quad, start, goal, tc, wc, fix_path=False, opts=None):
    """tc[i]: t of the checkpoints of piece i; every checkpoint carries all the limits: the motor limits and (path free)
    its nearest wall, wc[i] (user 2026-12-09: "為什麼不把限制式搜集起來一起考慮？"). Objective: flight time by
    Gauss-Legendre per piece. Piece length L > 0."""
    ps = [Piece(pc) for pc in pcs]
    nP = len(ps)
    beta = ca.MX.sym("b", 3 * max(nP - 1, 1))
    gs, lbs, ubs = [], [], []

    def add(e, lo=0.0, hi=0.0):
        gs.append(e); lbs.append(np.broadcast_to(lo, e.shape[0]).astype(float)); ubs.append(np.broadcast_to(hi, e.shape[0]).astype(float))

    cp = B.caps(obs)
    sf = pp._sample_fun()
    par = ca.DM(par_(quad))
    T = 0
    for i, p in enumerate(ps):
        pc = p.pc
        X, _ = sample_X(p, GX)
        _, jS = sf.map(NG)(X, ca.DM(frame(pc, NG)), (p.L / 2) * ca.DM(GW).T, ca.repmat(par, 1, NG))
        T += ca.sum2(jS)
        n = len(tc[i])
        X, _ = sample_X(p, np.array(tc[i]))
        gS, _ = sf.map(n)(X, ca.DM(frame(pc, n)), ca.DM.ones(1, n), ca.repmat(par, 1, n))
        add(ca.vec(gS), np.tile(GLO, n), np.tile(GHI, n))
        for t in ([] if fix_path else tc[i]):
            pos = p.pos(t, ca.dot(ca.DM(bern_rows(KP, [t], 0)[0].ravel()), p.f))
            add(wall_dist(pos[:2], cp), B.CLEAR, np.inf)
    if not fix_path:                                                  # path fixed: its joints and pins are constants
        for e in joints(ps, beta):
            add(e)
    for i in range(nP - 1):
        Va, Vb = ps[i].V_d(1.0, 2), ps[i + 1].V_d(-1.0, 2)
        bb = beta[3 * i:3 * i + 3]
        for e in (Va[0] - Vb[0], Va[1] - bb[0] * Vb[1], Va[2] - bb[0] ** 2 * Vb[2] - bb[1] * Vb[1]):
            add(e)
    if not fix_path:
        add(ps[0].ends(-1.0)[0][:2] - ca.DM(start[:2]))
        add(ps[-1].ends(1.0)[0][:2] - ca.DM(goal[:2]))
    add(ps[0].V_d(-1.0, 0)[0], -0.5 * B.V_START ** 2, -0.5 * B.V_START ** 2)
    xv = ca.vertcat(*[ca.vertcat(p.f, p.h, p.s) for p in ps], beta)
    global LAST
    LAST = (xv, T, ca.vertcat(*gs))                                   # for diagnostics
    S = ca.nlpsol("planfree", "ipopt", {"x": xv, "f": T, "g": ca.vertcat(*gs)},
                  {"ipopt.max_iter": 3000, "ipopt.print_level": int(os.environ.get("PRINT", "0")),
                   "print_time": bool(os.environ.get("PRINT")), "ipopt.mu_strategy": "adaptive", "ipopt.tol": 1e-6,
                   **(opts or {})})
    lo, hi = np.concatenate(lbs), np.concatenate(ubs)
    neq = int(np.sum(lo == hi))
    return S, lo, hi, xv.shape[0], neq, len(lo) - neq


def unpack(z, i):
    o = i * (NP + NV + 2)
    return z[o:o + NP], z[o + NP:o + NP + NV], z[o + NP + NV:o + NP + NV + 2]


def dense(pcs, z, obs, quad, walls=True, zc=None, have=None):
    """Every 5 cm: flight time; per piece the t of the worst point (motor limits and wall each) of every run of
    consecutive violating points (walls=False: motor only, the path is fixed); the worst wall point of each piece.
    zc given (user 2026-12-09): for a wall hit, the new checkpoint is instead the middle of the stretch inside the
    wall."""
    cp = B.caps(obs)
    sf = pp._sample_fun()
    T, nbad, nwall, ntot, clmin, new, wv = 0.0, 0, 0, 0, np.inf, [], []
    for i, pc in enumerate(pcs):
        f, h, s = unpack(z, i)
        L = s[1]
        n = min(max(int(np.ceil(abs(L) / DENSE)), 4), 20000)        # cap: a diverged solve must not exhaust memory
        t = (np.arange(n) + 0.5) / n * 2 - 1
        Rp, Rv = bern_rows(KP, t, 4), bern_rows(KV, t, 3)
        sc = 2 / L
        X = np.vstack([Rp[d] @ f * sc ** d for d in range(5)] + [np.zeros(n)] * 5 + [Rv[d] @ h * sc ** d for d in range(4)])
        g, j = (np.array(y) for y in sf.map(n)(X, frame(pc, n), np.full((1, n), L / n), np.tile(par_(quad)[:, None], (1, n))))
        T += j.sum()
        v = np.maximum(GLO[:, None] - g, g - GHI[:, None]).max(0)
        v[~np.isfinite(v)] = -np.inf
        x = s[0] + L * (t + 1) / 2
        pos = pc["O"] + np.outer(x, pc["e1"]) + np.outer(Rp[0] @ f, pc["e2"])
        cl = (B.seg_dist(pos[:, :2], cp) - cp[None, :, 4]).min(1)
        clmin = min(clmin, cl.min())
        bm, bw = v > TOLV, cl < B.CLEAR - TOLW
        nbad += int(bm.sum()); nwall += int(bw.sum()); ntot += n
        if have is not None and have[i]:                              # the checkpoints themselves: still violated?
            u = np.array(have[i])
            Ru, Rvu = bern_rows(KP, u, 4), bern_rows(KV, u, 3)
            Xu = np.vstack([Ru[d] @ f * sc ** d for d in range(5)] + [np.zeros(len(u))] * 5 +
                           [Rvu[d] @ h * sc ** d for d in range(4)])
            gu = np.array(sf.map(len(u))(Xu, frame(pc, len(u)), np.ones((1, len(u))),
                                         np.tile(par_(quad)[:, None], (1, len(u))))[0])
            vu = np.maximum(GLO[:, None] - gu, gu - GHI[:, None]).max(0)
            vu[~np.isfinite(vu)] = -np.inf
            pu = pc["O"] + np.outer(s[0] + L * (u + 1) / 2, pc["e1"]) + np.outer(Ru[0] @ f, pc["e2"])
            clu = (B.seg_dist(pu[:, :2], cp) - cp[None, :, 4]).min(1)
            badu = (vu > TOLV) | ((clu < B.CLEAR - TOLW) if walls else False)
        k = int(np.argmin(cl))
        wv.append(float(t[k]) if bw[k] else None)
        ts = []
        bad = bm | bw if walls else bm
        e = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
        for r0, r1 in zip(e[::2], e[1::2]):                           # each run of consecutive violating points
            if have is not None and have[i] and np.any((u >= t[r0] - 1 / n) & (u <= t[r1 - 1] + 1 / n) & badu):
                continue                    # a checkpoint here is itself still violated: the optimizer is not done with it
            if bm[r0:r1].any():
                ts.append(float(t[r0 + int(np.argmax(v[r0:r1]))]))
            if walls and bw[r0:r1].any():
                k = r0 + int(np.argmin(cl[r0:r1]))
                if zc is None:
                    ts.append(float(t[k]))
                else:                                                 # middle of the stretch inside the wall
                    m = r0 + np.flatnonzero(bw[r0:r1])
                    ts.append(float(t[m[len(m) // 2]]))
                    if os.environ.get("DIAG"):
                        print(f"      piece {i}: wall hit t {t[m[0]]:+.3f}..{t[m[-1]]:+.3f}, new t {t[m[len(m) // 2]]:+.3f}")
        new.append(ts)
    return T, nbad, nwall, ntot, new, wv, clmin


def solve_adaptive(pcs, z0, obs, quad, start, goal, fix_path, log, name, tc=None):
    """One set of checkpoints, all limits at each. Starts at the NG Gauss-Legendre nodes of the flight-time integral
    (user 2026-12-09: limits and time at the same points), or at tc (stage C starts from stage B's); each round adds
    the worst point of every run of dense violations; repeat until none. A checkpoint's wall is its nearest wall at
    the start of the round."""
    nP = len(pcs)
    tc = [list(x) for x in tc] if tc else [list(GX) for _ in pcs]
    if not fix_path and os.environ.get("SPACING"):                # test: start stage C with evenly spaced checkpoints too
        sp = float(os.environ["SPACING"])
        tc = [sorted(set(x) | set(np.linspace(-1, 1, int(unpack(z0, i)[2][1] / sp) + 1))) for i, x in enumerate(tc)]
    t0 = time.perf_counter()
    its = 0
    zs = z0.copy()                                                # user 2026-12-09: every round restarts from here
    for rnd in range(int(os.environ.get("MAXR", 50))):
        wc = None
        S, lbg, ubg, nx, neq, nin = build(pcs, obs, quad, start, goal, tc, wc, fix_path)
        lbx = np.full(nx, -np.inf); ubx = -lbx.copy()
        lbx[nP * (NP + NV + 2)::3] = 0.2
        lbx[NP + NV + 1:nP * (NP + NV + 2):NP + NV + 2] = 0.0         # piece length L > 0 (a bound, kept at every step)
        if os.environ.get("FIXENDS") and not fix_path:            # diagnostic: path free, piece ends fixed
            for i in range(nP):
                o = i * (NP + NV + 2) + NP + NV
                lbx[o:o + 2] = ubx[o:o + 2] = zs[o:o + 2]
        if fix_path:                                              # speed only
            for i in range(nP):
                o = i * (NP + NV + 2)
                lbx[o:o + NP] = ubx[o:o + NP] = zs[o:o + NP]
                lbx[o + NP + NV:o + NP + NV + 2] = ubx[o + NP + NV:o + NP + NV + 2] = zs[o + NP + NV:o + NP + NV + 2]
            lbx[nP * (NP + NV + 2):] = ubx[nP * (NP + NV + 2):] = z0[nP * (NP + NV + 2):]
        sol = S(x0=zs, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        st = S.stats()
        its += st["iter_count"]
        z0 = np.array(sol["x"]).ravel()
        T, nbad, nwall, ntot, new, wv, clmin = dense(pcs, z0, obs, quad, walls=not fix_path, zc=zs)
        if os.environ.get("DIAG"):
            Ls = [unpack(z0, i)[2][1] for i, pc in enumerate(pcs)]
            print(f"    round {rnd}: {time.perf_counter() - t0:.1f} s, {st['return_status']}, {st['iter_count']} it, T {float(sol['f']):.3f}, "
                  f"L min/max {min(Ls):.3g}/{max(Ls):.3g}, dense motor {nbad} wall {nwall}", flush=True)
        added = sum(map(len, new))
        if os.environ.get("DUMP") and not fix_path:                # diagnostic: every round's solution and checkpoints
            import pickle
            hist = getattr(solve_adaptive, "hist", [])
            hist.append(dict(z=z0.copy(), zs=zs, tc=[list(x) for x in tc], new=[list(x) for x in new], pcs=pcs,
                             obs=obs, status=st["return_status"]))
            solve_adaptive.hist = hist
            with open(os.environ["DUMP"], "wb") as fh:
                pickle.dump(hist, fh)
        for i in range(nP):
            tc[i] += new[i]
        if not added:
            break
    Ls = [unpack(z0, i)[2][1] for i, pc in enumerate(pcs)]
    log(f"  {name}: {st['return_status']}, {rnd + 1} rounds, {its} it in all, {time.perf_counter() - t0:.1f} s | last "
        f"round {nx} variables, {neq} equalities, {nin} inequalities ({sum(map(len, tc))} checkpoints) | plan time "
        f"{T:.3f} s (dense) | dense violations: motor {nbad}/{ntot}, wall {nwall}/{ntot}, clearance {clmin:.3f} m | "
        f"shortest piece {min(Ls):.2f} m{'' if not added else ' | NOT clean after 50 rounds'}")
    return z0, tc, wv, st["return_status"]


def remap_lam(lam, n_old, n_new, nrest):
    """Multipliers of the old constraint rows placed into the new layout (per piece: 7 motor rows per checkpoint, then
    one wall row per checkpoint; new checkpoints are appended to each piece; then the other rows, unchanged)."""
    out, k = [], 0
    for a, b in zip(n_old, n_new):
        out += [lam[k:k + 7 * a], np.zeros(7 * (b - a)), lam[k + 7 * a:k + 8 * a], np.zeros(b - a)]
        k += 8 * a
    out.append(lam[k:k + nrest])
    return np.concatenate(out)


def solve_chunked(pcs, z0, obs, quad, start, goal, log, name, tc, chunk):
    """Stage C, user 2026-12-10: every `chunk` optimizer steps, stop; check the whole path every 5 cm; add a checkpoint
    at the middle of every stretch inside a wall (and at the worst point of every motor-limit stretch) unless a
    checkpoint already lies in that stretch; continue from where it stopped (warm start: same point, multipliers and
    barrier parameter). Done when a chunk ends converged and the check is clean."""
    nP = len(pcs)
    tc = [list(x) for x in tc]
    t0 = time.perf_counter()
    its, lam_g, lam_x, mu = 0, None, None, None
    n_prev = None
    for c in range(int(os.environ.get("MAXC", 500))):           # safety stop only
        opts = {"ipopt.max_iter": chunk}
        if lam_g is not None:
            opts.update({"ipopt.warm_start_init_point": "yes", "ipopt.mu_init": mu})
        S, lbg, ubg, nx, neq, nin = build(pcs, obs, quad, start, goal, tc, None, False, opts)
        lbx = np.full(nx, -np.inf); ubx = -lbx.copy()
        lbx[nP * (NP + NV + 2)::3] = 0.2
        lbx[NP + NV + 1:nP * (NP + NV + 2):NP + NV + 2] = 0.0
        n_now = [len(x) for x in tc]
        kw = {}
        if lam_g is not None:
            nrest = len(lam_g) - 8 * sum(n_prev)
            kw = dict(lam_g0=remap_lam(lam_g, n_prev, n_now, nrest), lam_x0=lam_x)
        sol = S(x0=z0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg, **kw)
        st = S.stats()
        its += st["iter_count"]
        z0 = np.array(sol["x"]).ravel()
        lam_g, lam_x = np.array(sol["lam_g"]).ravel(), np.array(sol["lam_x"]).ravel()
        mu = float(st["iterations"]["mu"][-1]) if st.get("iterations") else 0.1
        n_prev = n_now
        T, nbad, nwall, ntot, new, wv, clmin = dense(pcs, z0, obs, quad, walls=True, zc=z0, have=tc)
        added = sum(map(len, new))
        for i in range(nP):
            tc[i] += new[i]
        if os.environ.get("DIAG"):
            Ls = [unpack(z0, i)[2][1] for i in range(nP)]
            print(f"    chunk {c}: {time.perf_counter() - t0:.1f} s, {st['return_status']}, {its} it, T {float(sol['f']):.3f}, "
                  f"L min/max {min(Ls):.3g}/{max(Ls):.3g}, dense motor {nbad} wall {nwall}, +{added} checkpoints "
                  f"({sum(map(len, tc))})", flush=True)
        Ls = [unpack(z0, i)[2][1] for i in range(nP)]
        if nP > 1 and min(Ls) < DENSE:          # user 2026-12-10: a piece shrinking to ~0 means one piece too many
            ish = int(np.argmin(Ls))
            log(f"  {name}: piece {ish} shrank to {Ls[ish]:.3f} m (< {DENSE} m, the 5 cm check spacing) after {c + 1} "
                f"chunks, {its} it, {time.perf_counter() - t0:.1f} s: remove it")
            return z0, tc, None, f"Piece_Shrunk:{ish}"
        if st["return_status"] == "Solve_Succeeded" and nbad == 0 and nwall == 0:
            break
    log(f"  {name}: {st['return_status']}, {c + 1} chunks of {chunk} steps, {its} it in all, "
        f"{time.perf_counter() - t0:.1f} s | {sum(map(len, tc))} checkpoints | plan time {T:.3f} s (dense) | dense "
        f"violations: motor {nbad}/{ntot}, wall {nwall}/{ntot}, clearance {clmin:.3f} m | shortest piece {min(Ls):.2f} m")
    return z0, tc, wv, st["return_status"]


TIGHT = 0.05            # a tight spot: initial path within 5 cm of CLEAR (the count is the same for 2, 5, 10 cm)


def cut_tight(P, obs):
    """Cutting strategy (user 2026-12-09, exploring): one tight spot per piece. A tight spot is a run of the initial
    path closer to a wall than CLEAR + TIGHT; cut halfway between neighbouring tight spots, then the fold-back cut
    inside each part."""
    cp = B.caps(obs)
    cl = (B.seg_dist(P[:, :2], cp) - cp[None, :, 4]).min(1)
    e = np.flatnonzero(np.diff(np.concatenate([[0], (cl < B.CLEAR + TIGHT).astype(int), [0]])))
    runs = list(zip(e[::2], e[1::2] - 1))
    ends = [0] + [(r[1] + q[0]) // 2 for r, q in zip(runs[:-1], runs[1:])] + [len(P) - 1]
    pcs = []
    for a, b in zip(ends[:-1], ends[1:]):
        pcs += [J.piece(P, a + pc["ab"][0], a + pc["ab"][1]) for pc in J.cut(P[a:b + 1])]
    return pcs, len(runs)


def pos_at(pc, z, i, t):
    f, _, s = unpack(z, i)
    L = s[1]
    return pc["O"] + (s[0] + L * (t + 1) / 2) * pc["e1"] + (bern_rows(KP, [t], 0)[0] @ f)[0] * pc["e2"]


ROUNDS = 30             # at most this many cut-and-resolve rounds per maze


def main():
    PM = J.R.load_mod("pm", "2026-11-24_perfect_maze")
    quad = B.qs.Quad()
    out = []

    def log(s_):
        print(s_, flush=True); out.append(s_)

    for k in SEEDS:
        obs = B.perfect_maze(k)
        P, _ = PM.run_mincurv(obs, lambda *_: None)
        P = B.resample(np.column_stack([P, np.full(len(P), B.Z)]), 0.02)
        start, goal = P[0].copy(), P[-1].copy()
        if os.environ.get("CUT", "tight") == "tight":
            pcs, ntight = cut_tight(P, obs)
            log(f"maze {k}: {ntight} tight spots -> {len(pcs)} pieces (one tight spot each, plus fold-back cuts)")
        else:
            pcs = J.cut(P)
            log(f"maze {k}: {len(pcs)} pieces from the fold-back cuts")
        t0 = time.perf_counter()
        cuts = {}
        for rnd in range(int(os.environ.get("ROUNDS", ROUNDS))):
            res, beta, st, it = fit(pcs, start, goal)
            S0 = np.vstack([curve(pc, r["f"], r["s"], 200) for pc, r in zip(pcs, res)])
            kap = np.abs(B.curvature(S0))
            sig0 = 0.5 * np.minimum(B.V_MAX, np.sqrt(0.5 * quad.A / np.maximum(kap, 1e-3)))
            hs = []
            for i, (pc, r) in enumerate(zip(pcs, res)):
                sg = sig0[200 * i:200 * (i + 1)].copy()
                if i == 0:
                    sg[0] = B.V_START
                hs.append(np.linalg.lstsq(bern_rows(KV, np.linspace(-1, 1, 200), 0)[0], -0.5 * sg ** 2, rcond=None)[0])
            z0 = np.concatenate([np.concatenate([r["f"], h, r["s"]]) for r, h in zip(res, hs)] + [beta])
            log(f" round {rnd}: {len(pcs)} pieces, fit {st} (start only), fitted clearance {B.clearance(S0, obs):.3f} m")
            z0, tc, _, _ = solve_adaptive(pcs, z0, obs, quad, start, goal, True, log, "stage B (speed only, path fixed)")
            if os.environ.get("CHUNK"):
                z0, _, wv, stc = solve_chunked(pcs, z0, obs, quad, start, goal, log,
                                               "stage C (path + speed, ends free, walls, chunked)", tc,
                                               int(os.environ["CHUNK"]))
            else:
                z0, _, wv, stc = solve_adaptive(pcs, z0, obs, quad, start, goal, False, log,
                                                "stage C (path + speed, ends free, walls)", tc)
            if stc.startswith("Piece_Shrunk"):                     # remove the shrunk piece; neighbours meet at it
                ish = int(stc.split(":")[1])
                p_ = pos_at(pcs[ish], z0, ish, 0.0)
                lo_ = pcs[max(ish - 1, 0)]["ab"][0]
                hi_ = pcs[min(ish + 1, len(pcs) - 1)]["ab"][1]
                if ish == 0 or ish == len(pcs) - 1:
                    nb = 1 if ish == 0 else len(pcs) - 2
                    merged = [J.piece(P, lo_, hi_)]
                    keep = [pc for j, pc in enumerate(pcs) if j not in (ish, nb)]
                    pos_ = 0 if ish == 0 else len(keep)
                    new = keep[:pos_] + merged + keep[pos_:]
                else:
                    m = lo_ + int(np.argmin(np.linalg.norm(P[lo_:hi_ + 1, :2] - p_[:2], axis=1)))
                    m = int(np.clip(m, lo_ + 2, hi_ - 2))
                    merged = [J.piece(P, lo_, m), J.piece(P, m, hi_)]
                    new = pcs[:ish - 1] + merged + pcs[ish + 2:]
                folds = [len(J.cut(P[q["ab"][0]:q["ab"][1] + 1])) for q in merged]
                if max(folds) > 1:
                    log(f"  cannot remove piece {ish}: the merged stretch folds back ({folds}); stop")
                    cuts = {0: None}
                    break
                log(f"  removed piece {ish}: {len(pcs)} -> {len(new)} pieces, refit from the maze path")
                pcs = new
                continue
            cuts = {}
            for i, (pc, w) in enumerate(zip(pcs, wv)):
                a_, b_ = pc["ab"]
                if w is None or b_ - a_ < 4:
                    continue
                p_ = pos_at(pc, z0, i, w)                              # worst wall point of the optimised piece
                m = a_ + int(np.argmin(np.linalg.norm(P[a_:b_ + 1, :2] - p_[:2], axis=1)))
                cuts[i] = int(np.clip(m, a_ + 2, b_ - 2))
            if not cuts:
                break
            new = []
            for i, pc in enumerate(pcs):
                new += [J.piece(P, pc["ab"][0], cuts[i]), J.piece(P, cuts[i], pc["ab"][1])] if i in cuts else [pc]
            log(f"  still hits walls in {len(cuts)} piece(s): cut there, refit from the maze path")
            pcs = new
        log(f"  maze {k} done: stage C {stc}, {rnd + 1} rounds, {len(pcs)} pieces, {time.perf_counter() - t0:.1f} s in all"
            f"{'' if not cuts else ' | STILL HITS WALLS'}")
    (J.R.HERE / "results" / "log_joint_free.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
