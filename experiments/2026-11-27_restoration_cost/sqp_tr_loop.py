"""sqp_tr with the restoration as a phase (loop), as in the standard filter SQP; everything else as sqp_tr.
Restoration phase (entered when QP(Delta) has no solution; the current point enters the filter first):
  repeat: LP at z (min sum s, linearised constraints relaxed by s, bounds, |d|_inf <= Delta) -- no Hessian;
          if the LP reaches sum s ~ 0 (the QP at z is compatible) and z is acceptable to the filter: leave;
          else trial z + S d: accept if the violation fell by a factor beta (Delta doubles if the step hit the box),
          otherwise halve Delta.
Every restoration step counts toward max_it, as in sqp_tr (where each restoration is one step).
"""
import time

import numpy as np

from sqp2 import qp, theta


def solve(P, z, max_it=300, tol=1e-8, log=print, delta0=1.0, dmax=10.0, feas_tol=1e-6):
    lb, ub = P.bounds_g()
    lo, hi = P.bounds_z()
    S = P.scale()
    m = len(lb)
    nz = len(z)
    lam = np.zeros(m)
    t0 = time.perf_counter()
    g = P.cons(z)
    T = float(P.T(z))
    filt = []
    beta, sigma = 0.99, 0.1
    D = delta0
    nrest, nphase = 0, 0
    t_feas, it_feas = None, None

    def dominated(th, Tv):
        return any(th >= beta * tf and Tv >= Tf - (1 - beta) * tf for tf, Tf in filt)

    def rest_lp(J, g, bl, bu):
        Hs = np.zeros((nz + m, nz + m))
        Hs[:nz, :nz] = 1e-8 * np.eye(nz)
        c = np.r_[np.zeros(nz), np.ones(m)]
        Ar = np.vstack([np.hstack([J, np.eye(m)]), np.hstack([J, -np.eye(m)]), np.hstack([np.eye(nz), np.zeros((nz, m))]),
                        np.hstack([np.zeros((m, nz)), np.eye(m)])])
        lr = np.r_[lb - g, np.full(m, -np.inf), bl, np.zeros(m)]
        ur = np.r_[np.full(m, np.inf), ub - g, bu, np.full(m, np.inf)]
        dd, _, st = qp(Hs, c, Ar, lr, ur)
        return dd[:nz], float(np.maximum(dd[nz:], 0).sum()), st

    it = 0
    while it < max_it:
        J = P.jac(z) * S[None, :]
        gT = np.asarray(P.gradT(z)) * S
        H = P.hess_lag(z, lam) * np.outer(S, S)
        H = 0.5 * (H + H.T)
        ev, V = np.linalg.eigh(H)
        H = (V * np.maximum(ev, 1e-8 * max(1.0, np.abs(ev).max()))) @ V.T
        bl, bu = np.maximum((lo - z) / S, -D), np.minimum((hi - z) / S, D)
        A = np.vstack([J, np.eye(nz)])
        d, y, st = qp(H, gT, A, np.r_[lb - g, bl], np.r_[ub - g, bu])
        th0 = theta(g, lb, ub)
        it += 1
        if not (st.startswith("Solved") or st.startswith("AlmostSolved")):
            # restoration phase
            nphase += 1
            filt.append((th0, T))
            th = th0
            first = True
            while it < max_it and D > 1e-10:
                if not first:
                    J = P.jac(z) * S[None, :]
                    bl, bu = np.maximum((lo - z) / S, -D), np.minimum((hi - z) / S, D)
                first = False
                dd, sres, _ = rest_lp(J, g, bl, bu)
                nrest += 1
                if sres <= 1e-9 * max(1.0, th) and not dominated(th, T):
                    break                                   # QP at z compatible and z acceptable: leave
                zt = z + S * dd
                gt = P.cons(zt)
                tht, Tt = theta(gt, lb, ub), float(P.T(zt))
                it += 1
                if tht < beta * th:
                    step = np.abs(dd).max()
                    z, g, T, th = zt, gt, Tt, tht
                    if step >= 0.99 * D:
                        D = min(2 * D, dmax)
                else:
                    D = D / 2
                if t_feas is None and th < feas_tol:
                    t_feas, it_feas = time.perf_counter() - t0, it
            continue
        dq = -(gT @ d + 0.5 * d @ H @ d)
        zt = z + S * d
        gt = P.cons(zt)
        tht, Tt = theta(gt, lb, ub), float(P.T(zt))
        ftype = dq > 0 and dq >= th0 ** 2

        def acceptable(tht, Tt):
            dom = dominated(tht, Tt)
            if ftype:
                return (not dom) and (T - Tt >= sigma * dq)
            return (not dom) and (tht < beta * th0 or (Tt < T - (1 - beta) * th0 and tht <= th0))
        ok = acceptable(tht, Tt)
        if not ok:
            d2, y2, st2 = qp(H, gT, A, np.r_[lb - gt + J @ d, bl], np.r_[ub - gt + J @ d, bu])
            if st2.startswith("Solved") or st2.startswith("AlmostSolved"):
                z2 = z + S * d2
                g2 = P.cons(z2)
                th2, T2 = theta(g2, lb, ub), float(P.T(z2))
                if acceptable(th2, T2):
                    zt, gt, tht, Tt, d, y, ok = z2, g2, th2, T2, d2, y2, True
        step = np.abs(d).max()
        if ok:
            if not ftype:
                filt.append((th0, T))
            z, g, T = zt, gt, Tt
            lam = y[:m]
            if step >= 0.99 * D:
                D = min(2 * D, dmax)
        else:
            D = D / 2
        if t_feas is None and theta(g, lb, ub) < feas_tol:
            t_feas, it_feas = time.perf_counter() - t0, it
        if (ok and step < tol and theta(g, lb, ub) < 1e-7) or D < 1e-10:
            break
    return z, dict(it=it, t=time.perf_counter() - t0, T=T, viol=theta(g, lb, ub), restorations=nrest, phases=nphase,
                   t_feas=t_feas, it_feas=it_feas)
