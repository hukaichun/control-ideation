"""Maze with the heading as a variable (formula_h.py), solved by IPOPT (CasADi's build, exact Hessian) -- the same
check as ../2026-11-27_clean_formula/ipopt_check.py, which IPOPT passed only with the squared heading-free rotor rows.
Start: as there (path fit, speed from the reference plan without ceiling), heading 0.
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python solve_h.py [maze]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import importlib.util     # noqa: E402
import sys                # noqa: E402
import time               # noqa: E402

import casadi as ca       # noqa: E402
import numpy as np        # noqa: E402

import formula_h as FH    # noqa: E402

FM, R, B = FH.FM, FH.R, FH.B


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


RR = _load("clean_run", FM.HERE / "run.py")
IC = _load("ipopt_check", FM.HERE / "ipopt_check.py")
import filter_sqp         # noqa: E402


def structure(Pl, z0):
    """sparsity, from the row blocks: a block depends only on its own variables (idx). (Not from the values: a core end
    is a variable and can move into another knot span, which reaches other coefficients.) T couples each piece's
    coefficients and core ends."""
    m = sum(len(b["lb"]) for b in Pl.blocks)
    rows, cols, r = [], [], 0
    hr, hc = [], []
    for b in Pl.blocks:
        mb, idx = len(b["lb"]), np.asarray(b["idx"])
        rows.append(np.repeat(np.arange(r, r + mb), len(idx)))
        cols.append(np.tile(idx, mb))
        hr.append(np.repeat(idx, len(idx)))
        hc.append(np.tile(idx, len(idx)))
        r += mb
    for i in range(len(Pl.pp)):
        idx = np.r_[np.arange(Pl.off[i], Pl.off[i + 1]), [Pl.core_start[i]] if i in Pl.core_start else [],
                    [Pl.core_end[i]] if i in Pl.core_end else []].astype(int)
        hr.append(np.repeat(idx, len(idx)))
        hc.append(np.tile(idx, len(idx)))
    Js = ca.Sparsity.triplet(m, Pl.nz, np.concatenate(rows).tolist(), np.concatenate(cols).tolist())
    hr, hc = np.concatenate(hr), np.concatenate(hc)
    up = hr <= hc
    Hs = ca.Sparsity.triplet(Pl.nz, Pl.nz, hr[up].tolist(), hc[up].tolist())
    return Js, Hs


class SFn(ca.Callback):
    """y -> g(y), Jacobian returned on the true sparsity Js."""
    def __init__(self, name, n, m, f, jac, Js):
        ca.Callback.__init__(self)
        self.n, self.m, self.f, self.jf, self.Js = n, m, f, jac, Js
        self.construct(name, {"enable_fd": False})

    def get_n_in(self): return 1
    def get_n_out(self): return 1
    def get_sparsity_in(self, i): return ca.Sparsity.dense(self.n, 1)
    def get_sparsity_out(self, i): return ca.Sparsity.dense(self.m, 1)
    def eval(self, arg): return [ca.DM(self.f(np.array(arg[0]).ravel()))]
    def has_jacobian(self): return True
    def has_jac_sparsity(self, oind, iind): return True
    def get_jac_sparsity(self, oind, iind, symmetric): return self.Js   # without this CasADi assumes a dense Jacobian

    def get_jacobian(self, name, inames, onames, opts):
        n, m, jf, Js = self.n, self.m, self.jf, self.Js
        rr, cc = Js.get_triplet()

        class J(ca.Callback):
            def __init__(self):
                ca.Callback.__init__(self)
                self.construct(name, opts)
            def get_n_in(self): return 2
            def get_n_out(self): return 1
            def get_sparsity_in(self, i): return ca.Sparsity.dense(n, 1) if i == 0 else ca.Sparsity.dense(m, 1)
            def get_sparsity_out(self, i): return Js
            def eval(self, arg):
                Jd = jf(np.array(arg[0]).ravel())
                return [ca.DM(Js, Jd[rr, cc])]
        self._jac = J()
        return self._jac


class SHess(ca.Callback):
    def __init__(self, Pl, S, m, Hs):
        ca.Callback.__init__(self)
        self.Pl, self.S, self.n, self.m, self.Hs = Pl, S, len(S), m, Hs
        self.rr, self.cc = Hs.get_triplet()
        self.construct("hess_lag", {"enable_fd": False})

    def get_n_in(self): return 4
    def get_n_out(self): return 1
    def get_name_in(self, i): return ["x", "p", "lam_f", "lam_g"][i]
    def get_name_out(self, i): return "triu_hess_gamma_x_x"

    def get_sparsity_in(self, i):
        return [ca.Sparsity.dense(self.n, 1), ca.Sparsity(0, 0), ca.Sparsity.dense(1, 1), ca.Sparsity.dense(self.m, 1)][i]

    def get_sparsity_out(self, i): return self.Hs

    def eval(self, arg):
        z = np.array(arg[0]).ravel() * self.S
        lf, lg = float(arg[2]), np.array(arg[3]).ravel()
        HT = np.array(self.Pl.hessT(z))
        H = (self.Pl.hess_lag(z, lg) - HT + lf * HT) * np.outer(self.S, self.S)
        H = 0.5 * (H + H.T)
        return [ca.DM(self.Hs, H[self.rr, self.cc])]


def main(k):
    out = []

    def log(s):
        print(s, flush=True)
        out.append(s)
    caps = B.perfect_maze(k)
    boxes = R.tube(R.cell_path(caps))
    P, Qfun, t_ref, tf_ref = RR.initial(k)
    t0 = time.perf_counter()
    Pl = FH.HeadingPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
    z0 = Pl.z_from(Qfun)
    lb, ub = Pl.bounds_g()
    lo, hi = Pl.bounds_z()
    fix = os.environ.get("PSI_FIX", "free")
    if fix != "free":                       # heading fixed (lo = hi on its coefficients): zero or the path tangent
        prev = None
        for i, p in enumerate(Pl.pp):
            xx = np.linspace(p.pc.xa, p.pc.xb, 400)
            if fix == "zero":
                ps = np.zeros_like(xx)
            else:
                tg = p.pc.e1[None] + p.pc.f(xx, 1)[:, None] * p.pc.e2 + p.pc.g(xx, 1)[:, None] * p.pc.e3
                ps = np.unwrap(np.arctan2(tg[:, 1], tg[:, 0]))
                if prev is not None:                        # same turn count as the previous piece at the cut
                    ps += 2 * np.pi * np.round((prev - ps[0]) / (2 * np.pi))
                prev = ps[-1]
            c = np.linalg.lstsq(FH.JP.brows(p.tf, 5, xx, 0), ps, rcond=None)[0]
            sl = slice(Pl.psi_off[i], Pl.psi_off[i + 1])
            z0[sl], lo[sl], hi[sl] = c, c, c
    S = Pl.scale()
    n, m = len(z0), len(lb)
    Pl.cons(z0); Pl.jac(z0); Pl.hess_lag(z0, np.zeros(m)); Pl.T(z0); Pl.gradT(z0)
    tb = time.perf_counter() - t0
    v0 = filter_sqp.viol(Pl.cons(z0), lb, ub)
    a0, r0, _ = FM.rank_check(Pl, z0)
    log(f"maze {k}, heading {fix}: {len(Pl.pp)} pieces, {n} variables, {m} rows ({int((ub == lb).sum())} equalities) | "
        f"build + compile {tb:.0f} s | start: T {float(Pl.T(z0)):.3f} s, violation sum {v0.sum():.2e} max {v0.max():.2e}, "
        f"active {a0}, rank {r0}")
    fT = IC.Fn("T", n, 1, lambda y: np.array([float(Pl.T(y * S))]), lambda y: (np.asarray(Pl.gradT(y * S)) * S)[None, :])
    sparse = os.environ.get("SPARSE", "1") == "1"
    Js, Hs = structure(Pl, z0)
    if sparse:
        fg = SFn("g", n, m, lambda y: Pl.cons(y * S), lambda y: Pl.jac(y * S) * S[None, :], Js)
    else:
        fg = IC.Fn("g", n, m, lambda y: Pl.cons(y * S), lambda y: Pl.jac(y * S) * S[None, :])
    y = ca.MX.sym("y", n)
    hess = SHess(Pl, S, m, Hs) if sparse else IC.Hess(Pl, S, m)   # keep a reference: CasADi does not own the callback
    solver = ca.nlpsol("s", "ipopt", {"x": y, "f": fT(y), "g": fg(y)},
                       {"ipopt.max_iter": 3000, "ipopt.print_level": 0, "print_time": False, "hess_lag": hess,
                        "ipopt.output_file": str(FH.HERE / "results" / f"ipopt_maze{k}.out"), "ipopt.file_print_level": 5,
                        "ipopt.print_timing_statistics": "yes"})
    t0 = time.perf_counter()
    r = solver(x0=z0 / S, lbx=lo / S, ubx=hi / S, lbg=lb, ubg=ub)
    t = time.perf_counter() - t0
    st = solver.stats()
    z = np.array(r["x"]).ravel() * S
    vv = filter_sqp.viol(Pl.cons(z), lb, ub)
    a1, r1, _ = FM.rank_check(Pl, z)
    T = float(Pl.T(z))
    log(f"   Jacobian structure {Js.nnz()} nonzeros, Hessian upper triangle {Hs.nnz()}; passed {'sparse' if sparse else 'dense'}")
    log(f"   IPOPT (exact Hessian): {st['return_status']} after {st['iter_count']} iterations, {t:.0f} s | T {T:.4f} s "
        f"({100 * (T / t_ref - 1):+.2f}% vs reference plan {t_ref:.3f} s) | violation sum {vv.sum():.1e} max {vv.max():.1e} | "
        f"active {a1}, rank {r1}{' (independent)' if a1 == r1 else ' (DEPENDENT)'}")
    psi = np.concatenate([z[Pl.psi_off[i]:Pl.psi_off[i + 1]] for i in range(len(Pl.pp))])
    tw = {kk: v for kk, v in st.items() if kk.startswith("t_wall_") and v > 0}
    nc = {kk: v for kk, v in st.items() if kk.startswith("n_call_") and v > 0}
    log("   IPOPT time by part (wall s / calls): " + ", ".join(f"{kk[7:]} {tw[kk]:.1f}/{nc.get('n_call_' + kk[7:], '-')}" for kk in tw))
    for nm, f in (("constraints", lambda: Pl.cons(z)), ("Jacobian", lambda: Pl.jac(z)), ("Hessian", lambda: Pl.hess_lag(z, np.zeros(m)))):
        t1 = time.perf_counter()
        for _ in range(5):
            f()
        log(f"   our {nm}: {1000 * (time.perf_counter() - t1) / 5:.0f} ms per call")
    J = Pl.jac(z)
    log(f"   Jacobian {J.shape}, nonzeros {int((J != 0).sum())} of {J.size} ({100 * (J != 0).mean():.1f}%)")
    log(f"   heading coefficients range [{np.degrees(psi.min()):.0f}, {np.degrees(psi.max()):.0f}] deg")
    np.savez(FH.HERE / "results" / f"maze{k}{'' if fix == 'free' else '_' + fix}.npz", z=z, z0=z0, lam_g=np.array(r["lam_g"]).ravel(),
             lam_x=np.array(r["lam_x"]).ravel(), iters=st["iter_count"])
    with open(FH.HERE / "results" / "run.txt", "a") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or [2]:
        main(k)
