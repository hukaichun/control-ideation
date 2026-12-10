"""Low-degree path + speed, optimised together, cut only where needed.
User (2026-12-08): low degree ("我想要低次數的"), no arbitrary cutting ("為什麼要亂切一通"), agreed plan:
  1. cut only where it must: a piece is a graph over its chord (phi = height above the chord), so it ends just before
     the path would stop moving forward along the chord (some tangent . e1 <= 0); as few pieces as possible.
  2. each piece: path f(x), g(x) one B-spline of degree 4 (C3 inside, so jerk continuous), speed V(x) degree 3
     (V, V', V'' continuous inside), the speed with the same intervals as the path of its piece. A piece fails when its
     fitted path comes closer to the walls than the original path does (by more than 1 cm, my tolerance: about the fit
     error of the current pipeline). MODE=cut (default; user: "擬合失敗就在曲率最大值(或中間)切斷"): a failing piece
     is cut in two at its largest curvature, in the middle if that leaves a side under 10 % of it (my number), one
     interval per piece. MODE=knots (first version): a failing piece gets one more interval; failed on maze 3 (pieces
     reach 86-88 deg to their chords at the ends).
  3. path and speed optimised together (min time), from a feasible start, with walls:
       variables: f, g, V coefficients, joint betas (G3 as in poly_plan), a slide of each piece along its chord
       constraints: G3 joints, V V' V'' continuous across joints, motor limits at samples every 0.25 m (poly_plan's
         sample function: thrust floor / ceiling at margin 0.9, body rate 15 rad/s x 0.9, torque), every sample at
         least CLEAR (0.5 m) from the walls (walls within 3 m of its start position) and inside the map, start and goal
         pinned, 1 m/s at the start (bench.V_START), speed at most bench.V_MAX
     the maze is flat: g (the vertical part) is held at 0.
  Start of 3: fit (stage A, path only, G3, least squares to the original path + bending 1e-4 as bench.finish), then
  speed only on that path (stage B, = today's two-step result for this basis), then both (stage C) from B.
Original path: the min-curvature path of the perfect mazes (as the reference plans).
    cd experiments/2026-12-08_bspline_plan
    uv run --with casadi --with pyyaml --with scipy --with numba --with matplotlib python joint_bs.py [mazes...]
"""
import sys
import time

import casadi as ca
import numpy as np
from scipy.interpolate import BSpline

SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
sys.argv = sys.argv[:1]
import run as R                                                        # noqa: E402

B, pp = R.B, R.pp
KP, KV = 4, 3                 # B-spline degrees: path, speed
DS = 0.25                     # sample spacing for the motor limits (as bench / _plan)
TOL_CLEAR = 0.01              # knot rule: fitted path may come at most 1 cm closer to the walls than the original
NEAR = 3.0                    # walls checked per sample: within 3 m of the sample's start position
PAR_EXTRA = (15.0, 0.9, 1e-6)
import os                                                              # noqa: E402
W_BEND = float(os.environ.get("W_BEND", "1e-4"))
MODE = os.environ.get("MODE", "cut")              # cut (default, user's rule) or knots (first version)  # fit's bending weight (bench.finish); env W_BEND to try others  # w_max, eta, lam as bench.finish -> _plan


# ---------------------------------------------------------------- pieces
def cut(P):
    """Greedy: each piece as long as every tangent in it has a positive component along its chord."""
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    n, i0, cuts = len(P), 0, [0]
    while i0 < n - 1:
        i1 = i0 + 1
        while i1 + 1 < n:
            ch = P[i1 + 1] - P[i0]
            if np.all(T[i0:i1 + 2] @ (ch / np.linalg.norm(ch)) > 0):
                i1 += 1
            else:
                break
        cuts.append(i1)
        i0 = i1
    return [piece(P, a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def piece(P, a, b):
    Q = P[a:b + 1]
    O, ch = Q[0], Q[-1] - Q[0]
    l = np.linalg.norm(ch)
    e1 = ch / l
    dev = Q - O - np.outer((Q - O) @ e1, e1)
    k = np.argmax(np.linalg.norm(dev, axis=1))
    e2 = dev[k] / np.linalg.norm(dev[k]) if np.linalg.norm(dev[k]) > 1e-6 else np.cross([0, 0, 1.0], e1)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return dict(O=O, e1=e1, e2=e2, e3=e3, l=l, Q=Q, ab=(a, b), nint=1)


def split(P, kap, pc):
    """Cut a piece at its largest curvature; in the middle if that leaves a side under 10 % of the piece."""
    a, b = pc["ab"]
    m = a + int(np.argmax(kap[a:b + 1]))
    if min(m - a, b - m) < 0.1 * (b - a):
        m = (a + b) // 2
    return [piece(P, a, m), piece(P, m, b)]


def basis(k, m):
    kn = np.concatenate([np.full(k, -1.0), np.linspace(-1, 1, m + 1), np.full(k, 1.0)])
    return BSpline(kn, np.eye(m + k), k)


def rows(pc, k, t, nder):
    b = basis(k, pc["nint"])
    t = np.atleast_1d(np.asarray(t, float))
    sc = 2 / pc["l"]
    return [(b(t) if d == 0 else b.derivative(d)(t)) * sc ** d for d in range(nder + 1)]


def nP_(pc):
    return pc["nint"] + KP


def nV_(pc):
    return pc["nint"] + KV


def layout(pcs):
    """Offsets of f, g, h of each piece in z."""
    off, o = [], 0
    for pc in pcs:
        off.append((o, o + nP_(pc), o + 2 * nP_(pc), o + 2 * nP_(pc) + nV_(pc)))
        o += 2 * nP_(pc) + nV_(pc)
    return off, o


def sample_path(pcs, z, off, n=200):
    out = []
    for pc, (of, og, oh, _) in zip(pcs, off):
        t = np.linspace(-1, 1, n)
        R0 = rows(pc, KP, t, 0)[0]
        x = pc["l"] * (t + 1) / 2
        out.append(pc["O"] + np.outer(x + pc.get("sh", 0.0), pc["e1"]) + np.outer(R0 @ z[of:og], pc["e2"])
                   + np.outer(R0 @ z[og:oh], pc["e3"]))
    return out


# ---------------------------------------------------------------- joints (shared by the fit and the full problem)
def ends(pc, zf, zg, tt, sh):
    """World position and x-derivatives 1..3 of the path at t = tt (casadi)."""
    Rp = rows(pc, KP, [tt], 3)
    x_ = pc["l"] * (tt + 1) / 2
    out = []
    for d in range(4):
        base = ca.DM(pc["O"]) + (x_ + sh) * ca.DM(pc["e1"]) if d == 0 else (ca.DM(pc["e1"]) if d == 1 else ca.DM.zeros(3))
        out.append(base + ca.mtimes(ca.DM(Rp[d]), zf) * ca.DM(pc["e2"]) + ca.mtimes(ca.DM(Rp[d]), zg) * ca.DM(pc["e3"]))
    return out


def g3(Pa, Pb, b):
    b1, b2, b3 = b[0], b[1], b[2]
    return [Pa[0] - Pb[0], Pa[1] - b1 * Pb[1], Pa[2] - b1 ** 2 * Pb[2] - b2 * Pb[1],
            Pa[3] - b1 ** 3 * Pb[3] - 3 * b1 * b2 * Pb[2] - b3 * Pb[1]]


# ---------------------------------------------------------------- stage A: fit
def fit(pcs, start, goal):
    nP = len(pcs)
    vs, J, gs = [], 0, []
    zs = []
    for pc in pcs:
        zf, zg = ca.MX.sym("f", nP_(pc)), ca.MX.sym("g", nP_(pc))
        zs.append((zf, zg))
        vs += [zf, zg]
        Q = pc["Q"]
        t = 2 * ((Q - pc["O"]) @ pc["e1"]) / pc["l"] - 1
        R0 = rows(pc, KP, t, 0)[0]
        n = 60
        R2 = rows(pc, KP, np.linspace(-1, 1, n), 2)[2]
        J += ca.sumsqr(ca.mtimes(ca.DM(R0), zf) - ca.DM((Q - pc["O"]) @ pc["e2"])) / len(t)
        J += ca.sumsqr(ca.mtimes(ca.DM(R0), zg) - ca.DM((Q - pc["O"]) @ pc["e3"])) / len(t)
        J += W_BEND * (ca.sumsqr(ca.mtimes(ca.DM(R2), zf)) + ca.sumsqr(ca.mtimes(ca.DM(R2), zg))) * pc["l"] / n
    beta = ca.MX.sym("b", 3 * max(nP - 1, 1))
    for i in range(nP - 1):
        Pa = ends(pcs[i], *zs[i], 1.0, 0.0)
        Pb = ends(pcs[i + 1], *zs[i + 1], -1.0, 0.0)
        gs += g3(Pa, Pb, beta[3 * i:3 * i + 3])
    gs.append(ends(pcs[0], *zs[0], -1.0, 0.0)[0] - ca.DM(start))
    gs.append(ends(pcs[-1], *zs[-1], 1.0, 0.0)[0] - ca.DM(goal))
    x = ca.vertcat(*vs, beta)
    g = ca.vertcat(*gs)
    S = ca.nlpsol("fit", "ipopt", {"x": x, "f": J, "g": g}, {"ipopt.print_level": 0, "print_time": False,
                                                              "ipopt.max_iter": 1000})
    lbx = np.full(x.shape[0], -np.inf); ubx = -lbx.copy()
    o = 0
    for pc in pcs:                                   # flat maze: g = 0
        o += nP_(pc)
        lbx[o:o + nP_(pc)] = ubx[o:o + nP_(pc)] = 0.0
        o += nP_(pc)
    lbx[o::3] = 0.2
    x0 = np.zeros(x.shape[0]); x0[o::3] = 1.0
    sol = S(x0=x0, lbx=lbx, ubx=ubx, lbg=0, ubg=0)
    xs = np.array(sol["x"]).ravel()
    st = S.stats()
    return xs[:o], xs[o:], st["return_status"], st["iter_count"]


def knots(pcs, obs, start, goal, log, P=None, kap=None):
    """Stage A. MODE knots: add an interval to a failing piece; MODE cut (user, 2026-12-08: "擬合失敗就在曲率最大值
    (或中間) 切斷"): cut a failing piece in two (split), one interval per piece. Returns f, g (flat) and betas."""
    t0 = time.perf_counter()
    for rnd in range(60):
        orig = [B.clearance(pc["Q"], obs) for pc in pcs]
        zfg, beta, st, it = fit(pcs, start, goal)
        bad = []
        o = 0
        for i, pc in enumerate(pcs):
            zf = zfg[o:o + nP_(pc)]
            o += 2 * nP_(pc)
            t = np.linspace(-1, 1, 300)
            x = pc["l"] * (t + 1) / 2
            S = pc["O"] + np.outer(x, pc["e1"]) + np.outer(rows(pc, KP, t, 0)[0] @ zf, pc["e2"])
            if B.clearance(S, obs) < min(orig[i], B.CLEAR) - TOL_CLEAR:
                bad.append(i)
        if not bad:
            break
        if rnd == 59:
            break
        if MODE == "cut":
            new = []
            for i, pc in enumerate(pcs):
                new += split(P, kap, pc) if i in bad else [pc]
            pcs[:] = new
        else:
            for i in bad:
                pcs[i]["nint"] += 1
    log(f"  stage A (fit, {MODE}): {st}, {rnd + 1} rounds, {time.perf_counter() - t0:.1f} s, {len(pcs)} pieces, "
        f"intervals {[pc['nint'] for pc in pcs]}{' (rule not met after 60 rounds)' if bad else ''}")
    return zfg, beta


# ---------------------------------------------------------------- stages B, C: speed (+ path)
def build(pcs, obs, quad, start, goal, walls):
    nP = len(pcs)
    off, nz = layout(pcs)
    z = ca.MX.sym("z", nz)
    beta = ca.MX.sym("b", 3 * max(nP - 1, 1))
    sh = ca.MX.sym("sh", nP)
    # samples
    blocks, frames, dxs, xw, N = [], [], [], [], 0
    for i, pc in enumerate(pcs):
        n = max(int(np.ceil(pc["l"] / DS)), 2)
        t = (np.arange(n) + 0.5) / n * 2 - 1
        blocks.append((i, n, rows(pc, KP, t, 4), rows(pc, KV, t, 3), pc["l"] * (t + 1) / 2))
        frames.append(np.tile(np.concatenate([pc["e1"], pc["e2"], pc["e3"]])[:, None], (1, n)))
        dxs.append(np.full(n, pc["l"] / n))
        N += n
    A = np.zeros((14 * N, nz))
    k0 = 0
    for i, n, Rp, Rv, _ in blocks:
        of, og, oh, oe = off[i]
        r = 14 * np.arange(k0, k0 + n)
        for d in range(5):
            A[r + d, of:og] = Rp[d]
            A[r + 5 + d, og:oh] = Rp[d]
        for d in range(4):
            A[r + 10 + d, oh:oe] = Rv[d]
        k0 += n
    frames, dxs = np.hstack(frames), np.concatenate(dxs)
    X = ca.MX.sym("X", 14 * N)
    par = np.array([quad.m, quad.J[0, 0], 0.15, quad.Tmax, quad.Tmin, B.MARGIN, *PAR_EXTRA])
    gS, jS = pp._sample_fun().map(N)(ca.reshape(X, 14, N), ca.DM(frames), ca.DM(dxs).T, ca.repmat(ca.DM(par), 1, N))
    gs = [ca.vec(gS), ca.mtimes(ca.sparsify(ca.DM(A)), z) - X]
    lbs = [np.tile([0.25, 2.0 ** 2, -np.inf, 0, 0, 0, 0], N), np.zeros(14 * N)]
    ubs = [np.tile([B.V_MAX ** 2, np.inf, 1, np.inf, np.inf, np.inf, np.inf], N), np.zeros(14 * N)]

    def add(e, lo=0.0, hi=0.0):
        gs.append(e); lbs.append(np.full(e.shape[0], lo)); ubs.append(np.full(e.shape[0], hi))

    def zfg(i):
        of, og, oh, oe = off[i]
        return z[of:og], z[og:oh], z[oh:oe]

    for i in range(nP - 1):
        fa, ga, ha = zfg(i)
        fb, gb, hb = zfg(i + 1)
        Pa, Pb = ends(pcs[i], fa, ga, 1.0, sh[i]), ends(pcs[i + 1], fb, gb, -1.0, sh[i + 1])
        bb = beta[3 * i:3 * i + 3]
        for e in g3(Pa, Pb, bb):
            add(e)
        Va = [ca.mtimes(ca.DM(R), ha) for R in rows(pcs[i], KV, [1.0], 2)]
        Vb = [ca.mtimes(ca.DM(R), hb) for R in rows(pcs[i + 1], KV, [-1.0], 2)]
        for e in (Va[0] - Vb[0], Va[1] - bb[0] * Vb[1], Va[2] - bb[0] ** 2 * Vb[2] - bb[1] * Vb[1]):
            add(e)
    add(ends(pcs[0], *zfg(0)[:2], -1.0, sh[0])[0] - ca.DM(start))
    add(ends(pcs[-1], *zfg(nP - 1)[:2], 1.0, sh[-1])[0] - ca.DM(goal))
    add(ca.mtimes(ca.DM(rows(pcs[0], KV, [-1.0], 0)[0]), zfg(0)[2]), -0.5 * B.V_START ** 2, -0.5 * B.V_START ** 2)
    nwall = 0
    if walls:
        cp = B.caps(obs)
        k0 = 0
        for i, n, Rp, Rv, x_ in blocks:
            pc = pcs[i]
            for j in range(n):
                q = 14 * (k0 + j)
                p = ca.DM(pc["O"]) + (x_[j] + sh[i]) * ca.DM(pc["e1"]) + X[q] * ca.DM(pc["e2"]) + X[q + 5] * ca.DM(pc["e3"])
                p0 = pc["O"] + x_[j] * pc["e1"] + (Rp[0][j] @ pc["zf"]) * pc["e2"]
                d0 = B.seg_dist(p0[None, :2], cp)[0] - cp[:, 4]
                for c in np.nonzero(d0 < NEAR)[0]:
                    a, b = cp[c, 0:2], cp[c, 2:4]
                    dv = b - a
                    u = ca.fmin(ca.fmax(ca.dot(p[:2] - ca.DM(a), ca.DM(dv)) / max(dv @ dv, 1e-12), 0), 1)
                    w = p[:2] - ca.DM(a) - u * ca.DM(dv)
                    add(ca.dot(w, w), (cp[c, 4] + B.CLEAR) ** 2, np.inf)
                    nwall += 1
                add(p[:2], -np.inf, np.inf)            # placeholder replaced below by map bounds
                lbs[-1] = np.array([B.CLEAR, B.CLEAR]); ubs[-1] = np.array([B.W - B.CLEAR, B.H - B.CLEAR])
            k0 += n
    x = ca.vertcat(z, X, beta, sh)
    nlp = {"x": x, "f": ca.sum2(jS), "g": ca.vertcat(*gs)}
    S = ca.nlpsol("plan", "ipopt", nlp, {"ipopt.max_iter": 3000, "ipopt.print_level": int(os.environ.get("PRINT", "0")), "print_time": bool(os.environ.get("PRINT")),
                                         "ipopt.mu_strategy": "adaptive", "ipopt.tol": 1e-6})
    return S, A, off, nz, N, nwall, np.concatenate(lbs), np.concatenate(ubs)


def solve(S, x0, lbx, ubx, lbg, ubg):
    t0 = time.perf_counter()
    sol = S(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    st = S.stats()
    return np.array(sol["x"]).ravel(), float(sol["f"]), st["return_status"], st["iter_count"], time.perf_counter() - t0


def main():
    PM = R.load_mod("pm", "2026-11-24_perfect_maze")
    quad = B.qs.Quad()
    out = []

    def log(s_):
        print(s_, flush=True); out.append(s_)

    for k in SEEDS:
        obs = B.perfect_maze(k)
        P, _ = PM.run_mincurv(obs, lambda *_: None)
        P = B.resample(np.column_stack([P, np.full(len(P), B.Z)]), 0.02)
        start, goal = P[0].copy(), P[-1].copy()
        pcs = cut(P)
        log(f"maze {k}: {len(pcs)} pieces before fitting (cut only where it would fold back), original path clearance "
            f"{B.clearance(P, obs):.3f} m")
        kap = np.abs(B.curvature(P))
        zfg, beta = knots(pcs, obs, start, goal, log, P, kap)
        off, nz = layout(pcs)
        z0 = np.zeros(nz)
        o = 0
        for i, pc in enumerate(pcs):
            of, og, oh, oe = off[i]
            z0[of:og] = zfg[o:o + nP_(pc)]; z0[og:oh] = zfg[o + nP_(pc):o + 2 * nP_(pc)]
            pc["zf"] = z0[of:og].copy()
            o += 2 * nP_(pc)
        S0 = np.vstack(sample_path(pcs, z0, off))

        # starting speed as bench.finish: from the curvature of the fitted path
        kap = np.abs(B.curvature(S0))
        sig0 = 0.5 * np.minimum(B.V_MAX, np.sqrt(0.5 * quad.A / np.maximum(kap, 1e-3)))
        sp0 = sample_path(pcs, z0, off)
        j0 = 0
        for i, pc in enumerate(pcs):
            of, og, oh, oe = off[i]
            n = len(sp0[i])
            t = np.linspace(-1, 1, n)
            sg = sig0[j0:j0 + n]; j0 += n
            if i == 0:
                sg = np.maximum(sg, 0.0); sg[0] = B.V_START
            z0[oh:oe] = np.linalg.lstsq(rows(pc, KV, t, 0)[0], -0.5 * sg ** 2, rcond=None)[0]
        nP = len(pcs)
        nfree = sum(2 * nP_(pc) // 2 + nV_(pc) for pc in pcs)
        # stage B: speed only (path, betas, slides fixed)
        SB, A, off, nz, N, _, lbg, ubg = build(pcs, obs, quad, start, goal, walls=False)
        nb = 3 * max(nP - 1, 1)
        x0 = np.concatenate([z0, A @ z0, beta if len(beta) == nb else np.tile([1.0, 0, 0], nP - 1), np.zeros(nP)])
        lbx = np.full(len(x0), -np.inf); ubx = -lbx.copy()
        for i in range(nP):
            of, og, oh, oe = off[i]
            lbx[of:oh] = ubx[of:oh] = z0[of:oh]
        lbx[nz + 14 * N:] = ubx[nz + 14 * N:] = x0[nz + 14 * N:]
        xb, fb, stb, itb, tb = solve(SB, x0, lbx, ubx, lbg, ubg)
        log(f"  stage B (speed only, path fixed): {stb}, {itb} it, {tb:.1f} s, plan time {fb:.3f} s")
        # stage C: path + speed, walls, from B
        SC, A, off, nz, N, nwall, lbg, ubg = build(pcs, obs, quad, start, goal, walls=not os.environ.get("NOWALL"))
        lbx = np.full(len(xb), -np.inf); ubx = -lbx.copy()
        for i in range(nP):                             # flat maze: g = 0
            of, og, oh, oe = off[i]
            lbx[og:oh] = ubx[og:oh] = 0.0
        lbx[nz + 14 * N:nz + 14 * N + nb:3] = 0.2
        xc, fc, stc, itc, tc = solve(SC, xb, lbx, ubx, lbg, ubg)
        bc = xc[nz + 14 * N:nz + 14 * N + nb].reshape(-1, 3)
        log(f"  joints: b1 {bc[:, 0].min():.2f}..{bc[:, 0].max():.2f} (start {beta.reshape(-1, 3)[:, 0].min():.2f}.."
            f"{beta.reshape(-1, 3)[:, 0].max():.2f}), |b2| max {np.abs(bc[:, 1]).max():.2f}, |b3| max "
            f"{np.abs(bc[:, 2]).max():.2f}, slide {np.abs(xc[nz + 14 * N + nb:]).max():.2f} m")
        for i, pc in enumerate(pcs):
            pc["sh"] = xc[nz + 14 * N + nb + i]
        Sc = np.vstack(sample_path(pcs, xc[:nz], off))
        log(f"  stage C (path + speed, walls): {stc}, {itc} it, {tc:.1f} s, plan time {fc:.3f} s, clearance "
            f"{B.clearance(Sc, obs):.3f} m, max move from original {np.min(np.linalg.norm(Sc[:, None, :2] - P[None, ::10, :2], axis=2), axis=1).max():.3f} m")
        log(f"  pieces {len(pcs)}, lengths {[round(float(pc['l']), 1) for pc in pcs]} m")
        log(f"  size: {sum(nP_(pc) for pc in pcs)} path + {sum(nV_(pc) for pc in pcs)} speed coefficients, "
            f"{N} samples, {nwall} wall constraints")
        for pc in pcs:
            pc.pop("sh", None)
    (R.HERE / "results" / "log_joint_bs.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
