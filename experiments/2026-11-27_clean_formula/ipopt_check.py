"""Check only (not part of the optimiser): IPOPT (CasADi's build) on the clean formula, same start as run.py, to tell
the formula's problems from my optimiser's (user, 2026-11-27: "之前跑 IPOPT 沒你說的那麼糟糕啊" -> "ok").
Our JAX functions enter as CasADi callbacks with their Jacobians; the exact Hessian of the Lagrangian enters through the
hess_lag option (HESS=exact, default); HESS=lbfgs uses IPOPT's limited-memory quasi-Newton Hessian instead. Variables scaled as in filter_sqp.
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python ipopt_check.py [maze]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys            # noqa: E402
import time           # noqa: E402

import casadi as ca   # noqa: E402
import numpy as np    # noqa: E402

import formula as FM  # noqa: E402  (first: puts the solver directory on the path)
import filter_sqp     # noqa: E402
import importlib.util  # noqa: E402

_sp = importlib.util.spec_from_file_location("clean_run", FM.HERE / "run.py")   # this directory's run.py (another
RR = importlib.util.module_from_spec(_sp)                                        # run.py is on the path)
_sp.loader.exec_module(RR)

R, B = FM.R, FM.B


class Fn(ca.Callback):
    """y -> f(y) (dense), with a Jacobian callback."""
    def __init__(self, name, n, m, f, jac=None):
        ca.Callback.__init__(self)
        self.n, self.m, self.f, self.jf = n, m, f, jac
        self.construct(name, {"enable_fd": False})

    def get_n_in(self): return 1
    def get_n_out(self): return 1
    def get_sparsity_in(self, i): return ca.Sparsity.dense(self.n, 1)
    def get_sparsity_out(self, i): return ca.Sparsity.dense(self.m, 1)
    def eval(self, arg): return [ca.DM(self.f(np.array(arg[0]).ravel()))]
    def has_jacobian(self): return self.jf is not None

    def get_jacobian(self, name, inames, onames, opts):
        n, m, jf = self.n, self.m, self.jf

        class J(ca.Callback):
            def __init__(self):
                ca.Callback.__init__(self)
                self.construct(name, opts)
            def get_n_in(self): return 2
            def get_n_out(self): return 1
            def get_sparsity_in(self, i): return ca.Sparsity.dense(n, 1) if i == 0 else ca.Sparsity.dense(m, 1)
            def get_sparsity_out(self, i): return ca.Sparsity.dense(m, n)
            def eval(self, arg): return [ca.DM(jf(np.array(arg[0]).ravel()))]
        self._jac = J()
        return self._jac


class Hess(ca.Callback):
    """(y, p, lam_f, lam_g) -> upper triangle of lam_f * hess T + sum lam_g hess g (scaled variables)."""
    def __init__(self, Pl, S, m):
        ca.Callback.__init__(self)
        self.Pl, self.S, self.n, self.m = Pl, S, len(S), m
        self.construct("hess_lag", {"enable_fd": False})

    def get_n_in(self): return 4
    def get_n_out(self): return 1
    def get_name_in(self, i): return ["x", "p", "lam_f", "lam_g"][i]
    def get_name_out(self, i): return "triu_hess_gamma_x_x"

    def get_sparsity_in(self, i):
        return [ca.Sparsity.dense(self.n, 1), ca.Sparsity(0, 0), ca.Sparsity.dense(1, 1), ca.Sparsity.dense(self.m, 1)][i]

    def get_sparsity_out(self, i): return ca.Sparsity.upper(self.n)

    def eval(self, arg):
        z = np.array(arg[0]).ravel() * self.S
        lf, lg = float(arg[2]), np.array(arg[3]).ravel()
        HT = np.array(self.Pl.hessT(z))
        H = (self.Pl.hess_lag(z, lg) - HT + lf * HT) * np.outer(self.S, self.S)
        H = 0.5 * (H + H.T)
        return [ca.DM(ca.triu(ca.DM(H)))]


def _squared_limits(*a):
    """diagnostic only (LIMITS=squared): lawplan.limits (rotor rows squared, plus c <= c_max), scaled as before"""
    return FM.LP.limits(*a) / FM.jnp.array([FM.JP.WMAX ** 2, FM.JP.CMAX, FM.JP.TMAX ** 2, FM.JP.TMAX ** 2])


def main(k):
    if os.environ.get("LIMITS") == "squared":
        FM.limits = _squared_limits
    caps = B.perfect_maze(k)
    boxes = R.tube(R.cell_path(caps))
    P, Qfun, t_ref, _ = RR.initial(k)
    Pl = FM.CleanPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
    z0 = Pl.z0(3.0) if os.environ.get("START") == "const3" else Pl.z_from(Qfun)
    S = Pl.scale()
    lb, ub = Pl.bounds_g()
    lo, hi = Pl.bounds_z()
    n, m = len(z0), len(lb)
    fT = Fn("T", n, 1, lambda y: np.array([float(Pl.T(y * S))]), lambda y: (np.asarray(Pl.gradT(y * S)) * S)[None, :])
    fg = Fn("g", n, m, lambda y: Pl.cons(y * S), lambda y: Pl.jac(y * S) * S[None, :])
    y = ca.MX.sym("y", n)
    nlp = {"x": y, "f": fT(y), "g": fg(y)}
    exact = os.environ.get("HESS", "exact") == "exact"
    opts = {"ipopt.max_iter": 3000, "ipopt.print_level": 0, "print_time": False}
    if exact:
        opts["hess_lag"] = Hess(Pl, S, m)
    else:
        opts["ipopt.hessian_approximation"] = "limited-memory"
    solver = ca.nlpsol("s", "ipopt", nlp, opts)
    t0 = time.perf_counter()
    r = solver(x0=z0 / S, lbx=lo / S, ubx=hi / S, lbg=lb, ubg=ub)
    t = time.perf_counter() - t0
    stt = solver.stats()
    z = np.array(r["x"]).ravel() * S
    g = Pl.cons(z)
    vv = filter_sqp.viol(g, lb, ub)
    a, rk, _ = FM.rank_check(Pl, z)
    line = (f"maze {k}, IPOPT ({'exact' if exact else 'limited-memory'} Hessian), start {os.environ.get('START', 'reference speed')}, "
            f"limits {os.environ.get('LIMITS', 'linear rotor rows')}: {stt['return_status']} after "
            f"{stt['iter_count']} iterations, {t:.0f} s | T {float(Pl.T(z)):.4f} s ({100 * (float(Pl.T(z)) / t_ref - 1):+.2f}% vs "
            f"reference plan {t_ref:.3f} s) | violation sum {vv.sum():.1e} max {vv.max():.1e} | active rows {a}, rank {rk}")
    print(line, flush=True)
    with open(FM.HERE / "results" / "ipopt_check.txt", "a") as fh:
        fh.write(line + "\n")
    np.savez(FM.HERE / "results" / f"ipopt_maze{k}_{os.environ.get('START', 'ref')}_{os.environ.get('LIMITS', 'linear')}.npz", z=z)


if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or [2]:
        main(k)
