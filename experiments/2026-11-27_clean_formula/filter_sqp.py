"""Line-search filter SQP.

Source: A. Waechter, L. T. Biegler, "On the implementation of an interior-point filter line-search algorithm for
large-scale nonlinear programming", Math. Program. 106 (2006) 25-57 ("WB"). Algorithm A (Sec. 2.5) with the
filter (Sec. 2.3), second-order correction (Sec. 2.4), inertia correction (Sec. 3.1, Algorithm IC), restoration phase
(Sec. 3.3.1) and the parameter values of Sec. 2.5 / 3.1 / 3.3.1. Problem:  min T(z)  s.t.  lb <= g(z) <= ub, lo <= z <= hi.

What is taken over unchanged
  - filter F_0 = {theta >= theta_max}, theta_max = 1e4 max(1, theta(z0)), theta_min = 1e-4 max(1, theta(z0))   (21)
  - acceptance: not in F, and either case I (theta <= theta_min and switching (19)): Armijo (20), or case II: (18)
  - augment F by (22) when (19) or (20) does not hold for the accepted step                                  (A-7)
  - backtracking alpha_{l+1} = alpha_l / 2; restoration when alpha < alpha_min (23)                          (A-5.10)
  - second-order correction only for the first trial step, up to p_max = 4, kappa_soc                       (A-5.5..9)
  - Hessian modification W + delta_w I by Algorithm IC, its constants                                        (Sec. 3.1)
  - restoration: augment F with the current point, then minimise the violation plus zeta/2 |D_R (z - z_R)|^2
    from z_R = z_k until the point is acceptable to F and theta <= kappa_resto theta(z_R)                    (A-9, 3.3.1)
  - termination: optimality error E_0 <= eps_tol = 1e-8 with the scalings s_d, s_c (s_max = 100)             (5), (6)
  - theta = l1 norm of the constraint violation                                                              (Sec. 2.5)
  - constants: gamma_theta = gamma_phi = 1e-5, delta = 1, s_theta = 1.1, s_phi = 2.3, eta_phi = 1e-4, kappa_soc = 0.99,
    p_max = 4, gamma_alpha = 0.05, kappa_resto = 0.9; IC: delta_min = 1e-20, delta_0 = 1e-4, delta_max = 1e40,
    kappa_bar_plus = 100, kappa_plus = 8, kappa_minus = 1/3

What differs, and why (WB is an interior-point method; here the step comes from an SQP subproblem)
  1. Step: the QP  min gradT.d + 1/2 d'(W + delta_w I)d  s.t.  lb <= g + J d <= ub, lo <= z + d <= hi,
     instead of WB's barrier Newton system (13). No barrier parameter, no fraction-to-the-boundary rule: the QP keeps
     the variable bounds and every trial point z + alpha d (0 < alpha <= 1) lies between two points that satisfy them.
     The multipliers move like WB (14b): lambda <- lambda + alpha (y_QP - lambda).
  2. Inertia correction: the QP solver (Clarabel) needs W + delta_w I positive semidefinite, so IC tests
     "Cholesky succeeds" instead of "inertia (n, m, 0)"; delta_c is not used (the QP solver accepts dependent rows).
  3. The QP can have no solution (the linearised constraints do not meet). That is treated like WB's failed step
     computation (Sec. 3.1, IC-6 / A-9): go to the restoration phase. Any other QP status than "Solved" likewise.
  4. Second-order correction for inequality rows: the QP again with each row's model shifted by its observed
     linearisation error, s <- s + g(z_soc) - (g + s + J d_cor); for equality rows this is WB (24)-(27).
  5. Restoration: WB solve (30) with their interior-point method. Here: the same elastic problem
     min sum(s) + zeta/2 |D_R (y - y_R)|^2  s.t.  lb - s <= g(z) <= ub + s, s >= 0, bounds   (y = scaled z)
     by SQP steps whose QP uses the Hessian zeta D_R^2 (the constraint curvature is left out), with Armijo (eta_phi)
     backtracking on the exact objective theta(z) + zeta/2 |D_R(y - y_R)|^2. zeta = sqrt(mu_bar_0) as WB with their
     mu_bar_0 = max(mu_j, |c|_inf); without a barrier parameter mu_bar_0 = |violation(z_R)|_inf.
  6. Not used: the "two accelerating heuristics" of Sec. 3.2 and the KKT-error reduction of Sec. 3.3.2 (WB call them
     heuristics; left out until there is a measured reason).
"""
import time

import numpy as np

from sqp2 import qp

GAM_TH, GAM_PHI, DELTA, S_TH, S_PHI, ETA_PHI = 1e-5, 1e-5, 1.0, 1.1, 2.3, 1e-4
K_SOC, P_MAX, GAM_ALPHA, K_RESTO, S_MAX, EPS_TOL = 0.99, 4, 0.05, 0.9, 100.0, 1e-8
DW_MIN, DW_0, DW_MAX, KBAR_P, K_P, K_M = 1e-20, 1e-4, 1e40, 100.0, 8.0, 1.0 / 3.0


def viol(g, lb, ub):
    return np.maximum(0.0, lb - g) + np.maximum(0.0, g - ub)


class Filter:
    def __init__(self, th_max):
        self.th_max, self.e = th_max, []

    def blocked(self, th, f):
        return th >= self.th_max or any(th >= a and f >= b for a, b in self.e)

    def add(self, th, f):                                     # (22)
        self.e.append(((1 - GAM_TH) * th, f - GAM_PHI * th))


def _chol_ok(M):
    try:
        np.linalg.cholesky(M)
        return True
    except np.linalg.LinAlgError:
        return False


def solve(P, z, max_it=1000, log=print, log_every=25):
    t0 = time.perf_counter()
    lb, ub = P.bounds_g()
    lo, hi = P.bounds_z()
    S = P.scale()
    m, n = len(lb), len(z)
    ineq = np.abs(ub - lb) > 0
    st = dict(it=0, resto_phases=0, resto_steps=0, soc_tried=0, soc_accepted=0, hess_modified=0, dw_max=0.0,
              qp_status={}, filter_size=0, status="max_it", resto_fail="", resto_log=[])
    tm = dict(jac=0.0, hess=0.0, qp=0.0, cons=0.0)

    def cons(zz):
        t = time.perf_counter()
        r = P.cons(zz), float(P.T(zz))
        tm["cons"] += time.perf_counter() - t
        return r

    def solve_qp(*a):
        t = time.perf_counter()
        r = qp(*a)
        tm["qp"] += time.perf_counter() - t
        st["qp_status"][r[2]] = st["qp_status"].get(r[2], 0) + 1
        return r

    g, T = cons(z)
    th = viol(g, lb, ub).sum()
    F = Filter(1e4 * max(1.0, th))
    th_min = 1e-4 * max(1.0, th)
    lam, lamb = np.zeros(m), np.zeros(n)
    dw_last = 0.0

    def opt_error(J, gT):
        """E_0 (5) with mu = 0: stationarity / s_d, feasibility, complementarity / s_c (and wrong-sign multipliers)."""
        stat = np.abs(gT + J.T @ lam + lamb).max()
        sd = max(S_MAX, (np.abs(lam).sum() + np.abs(lamb).sum()) / (m + n)) / S_MAX
        sc = max(S_MAX, (np.abs(lam[ineq]).sum() + np.abs(lamb).sum()) / max(1, ineq.sum() + n)) / S_MAX
        y = z / S
        with np.errstate(invalid="ignore"):
            comp = np.r_[np.where(lam[ineq] > 0, lam[ineq] * (ub - g)[ineq], -lam[ineq] * (g - lb)[ineq]),
                         np.where(lamb > 0, lamb * (hi / S - y), -lamb * (y - lo / S))]
        comp = np.nan_to_num(comp, nan=0.0, posinf=np.inf)          # 0 x inf: a zero multiplier on an absent side
        wrong = np.r_[np.where(np.isinf(ub) & (lam > 0), lam, 0), np.where(np.isinf(lb) & (lam < 0), -lam, 0),
                      np.where(np.isinf(hi) & (lamb > 0), lamb, 0), np.where(np.isinf(lo) & (lamb < 0), -lamb, 0)]
        return max(stat / sd, viol(g, lb, ub).max(initial=0.0), np.abs(comp).max(initial=0.0) / sc,
                   np.abs(wrong).max(initial=0.0)), stat

    def restoration(z, g, T, th):
        """A-9 / Sec. 3.3.1 (difference 5): returns (z, g, T, th, ok)."""
        st["resto_phases"] += 1
        F.add(th, T)
        yR = z / S
        DR2 = np.minimum(1.0, 1.0 / np.maximum(np.abs(yR), 1e-300)) ** 2
        zeta = np.sqrt(viol(g, lb, ub).max())
        thR = th

        def psi(zz, gg):
            return viol(gg, lb, ub).sum() + 0.5 * zeta * (DR2 * (zz / S - yR) ** 2).sum()
        while st["it"] < max_it:
            if not F.blocked(th, T) and th <= K_RESTO * thR:
                return z, g, T, th, True
            st["it"] += 1
            st["resto_steps"] += 1
            st["resto_log"].append((st["it"], th))
            t = time.perf_counter()
            J = P.jac(z) * S[None, :]
            tm["jac"] += time.perf_counter() - t
            Hs = np.zeros((n + m, n + m))
            Hs[:n, :n] = np.diag(zeta * DR2)
            c = np.r_[zeta * DR2 * (z / S - yR), np.ones(m)]
            Ar = np.vstack([np.hstack([J, np.eye(m)]), np.hstack([J, -np.eye(m)]), np.hstack([np.eye(n), np.zeros((n, m))]),
                            np.hstack([np.zeros((m, n)), np.eye(m)])])
            lr = np.r_[lb - g, np.full(m, -np.inf), (lo - z) / S, np.zeros(m)]
            ur = np.r_[np.full(m, np.inf), ub - g, (hi - z) / S, np.full(m, np.inf)]
            x, _, s = solve_qp(Hs, c, Ar, lr, ur)
            if s != "Solved":
                st["resto_fail"] = f"restoration QP {s}"
                return z, g, T, th, False
            d, sl = x[:n], np.maximum(x[n:], 0)
            p0 = psi(z, g)
            pred = p0 - (sl.sum() + 0.5 * zeta * (DR2 * (z / S + d - yR) ** 2).sum())
            if pred <= EPS_TOL * max(1.0, p0):
                st["resto_fail"] = "stationary point of the violation (locally infeasible)"
                return z, g, T, th, False
            a = 1.0
            while True:
                zt = z + a * S * d
                gt, Tt = cons(zt)
                if psi(zt, gt) <= p0 - ETA_PHI * a * pred:
                    break
                a /= 2
                if np.all(zt == z):                             # the step no longer changes z in floating point
                    st["resto_fail"] = "line search: step below floating-point resolution"
                    return z, g, T, th, False
            z, g, T = zt, gt, Tt
            th = viol(g, lb, ub).sum()
        st["resto_fail"] = "iteration limit"
        return z, g, T, th, False

    while st["it"] < max_it:
        t = time.perf_counter()
        J = P.jac(z) * S[None, :]
        tm["jac"] += time.perf_counter() - t
        gT = np.asarray(P.gradT(z)) * S
        E, stat = opt_error(J, gT)
        if E <= EPS_TOL:
            st["status"] = "converged"
            break
        st["it"] += 1
        t = time.perf_counter()
        H = P.hess_lag(z, lam) * np.outer(S, S)
        tm["hess"] += time.perf_counter() - t
        H = 0.5 * (H + H.T)
        # Algorithm IC (difference 2)
        dw = 0.0
        if not _chol_ok(H):
            dw = DW_0 if dw_last == 0 else max(DW_MIN, K_M * dw_last)
            while not _chol_ok(H + dw * np.eye(n)):
                dw = KBAR_P * dw if dw_last == 0 else K_P * dw
                if dw > DW_MAX:
                    break
            if dw <= DW_MAX:
                dw_last = dw
                st["hess_modified"] += 1
                st["dw_max"] = max(st["dw_max"], dw)
        step_ok = dw <= DW_MAX
        if step_ok:
            W = H + dw * np.eye(n)
            A = np.vstack([J, np.eye(n)])
            bl, bu = (lo - z) / S, (hi - z) / S
            d, y, s = solve_qp(W, gT, A, np.r_[lb - g, bl], np.r_[ub - g, bu])
            step_ok = s == "Solved"
        if not step_ok:                                         # difference 3
            z, g, T, th, ok = restoration(z, g, T, th)
            if not ok:
                st["status"] = "restoration: " + st["resto_fail"]
                break
            continue
        gd = float(gT @ d)

        def switching(a):                                       # (19)
            return gd < 0 and a * (-gd) ** S_PHI > DELTA * th ** S_TH

        if gd < 0 and th <= th_min:                             # (23)
            a_min = GAM_ALPHA * min(GAM_TH, GAM_PHI * th / -gd, DELTA * th ** S_TH / (-gd) ** S_PHI)
        elif gd < 0:
            a_min = GAM_ALPHA * min(GAM_TH, GAM_PHI * th / -gd)
        else:
            a_min = GAM_ALPHA * GAM_TH

        def acceptable(zt_th, zt_T, a):
            if F.blocked(zt_th, zt_T):
                return False, False
            if th <= th_min and switching(a):                   # case I: Armijo (20)
                arm = zt_T <= T + ETA_PHI * a * gd
                return arm, arm
            return (zt_th <= (1 - GAM_TH) * th or zt_T <= T - GAM_PHI * th), False   # case II: (18)

        a, l, acc = 1.0, 0, None
        while acc is None:
            zt = z + a * S * d
            gt, Tt = cons(zt)
            tht = viol(gt, lb, ub).sum()
            ok, armijo = acceptable(tht, Tt, a)
            if ok:
                acc = (zt, gt, Tt, tht, a, y, armijo)
                break
            if l == 0 and tht >= th:                           # second-order correction (A-5.5 .. A-5.9)
                st["soc_tried"] += 1
                sh = gt - g - J @ d
                th_old = th
                for p in range(1, P_MAX + 1):
                    dc, yc, s = solve_qp(W, gT, A, np.r_[lb - g - sh, bl], np.r_[ub - g - sh, bu])
                    if s != "Solved":
                        break
                    zs = z + S * dc
                    gs, Ts = cons(zs)
                    ths = viol(gs, lb, ub).sum()
                    if F.blocked(ths, Ts):
                        break
                    if th <= th_min and switching(1.0):
                        arm = Ts <= T + ETA_PHI * gd
                        oks = arm
                    else:
                        oks, arm = ths <= (1 - GAM_TH) * th or Ts <= T - GAM_PHI * th, False
                    if oks:
                        st["soc_accepted"] += 1
                        acc = (zs, gs, Ts, ths, 1.0, yc, arm)
                        break
                    if p == P_MAX or ths > K_SOC * th_old:
                        break
                    sh = sh + gs - (g + sh + J @ dc)
                    th_old = ths
                if acc is not None:
                    break
            a /= 2
            l += 1
            if a < a_min or np.all(z + a * S * d == z):           # the second test: the step no longer changes z in
                break                                           # floating point (alpha_min is 0 when theta = 0)
        if acc is None:
            z, g, T, th, ok = restoration(z, g, T, th)
            if not ok:
                st["status"] = "restoration: " + st["resto_fail"]
                break
            continue
        zt, gt, Tt, tht, a, y, armijo = acc
        if not (switching(a) and armijo):                       # A-7
            F.add(th, T)
        z, g, T, th = zt, gt, Tt, tht
        lam = lam + a * (y[:m] - lam)
        lamb = lamb + a * (y[m:] - lamb)
        if st["it"] % log_every == 0:
            log(f"      it {st['it']:4d}: T {T:.5f}, theta {th:.2e}, E {E:.1e}, alpha {a:.1e}, delta_w {dw:.0e}, "
                f"|lambda| max {np.abs(lam).max():.1e}, {time.perf_counter() - t0:.0f} s")
    t = time.perf_counter()
    J = P.jac(z) * S[None, :]
    E, stat = opt_error(J, np.asarray(P.gradT(z)) * S)
    st.update(z=z, T=T, theta=th, theta_inf=viol(g, lb, ub).max(initial=0.0), E=E, stationarity=stat,
              t=time.perf_counter() - t0, times=tm, filter_size=len(F.e), lam=lam, lamb=lamb)
    return z, st
