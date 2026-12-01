"""Where the SQP time goes, and what a looped restoration changes (user, 2026-11-27: "針對這點進行評估").
Same maze problems as ../2026-11-26_maze_lawplan (height [1.5, 2.5] m), same start z0(3.0), max 300 steps.
Each call of the solver's parts is timed: Jacobian, Hessian of the Lagrangian, eigen-decomposition (convexify),
constraint / T evaluation, the step QP, the restoration LP.
  A = sqp_tr (restoration: one step, then back), B = sqp_tr_loop (restoration: a phase, no Hessian inside).

    cd experiments/2026-11-27_restoration_cost
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python prof.py [mazes...]
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importlib.util     # noqa: E402

import numpy as np        # noqa: E402

# the maze script, loaded as "maze_run" (another directory on the path has its own run.py, imported by fly.py)
_spec = importlib.util.spec_from_file_location("maze_run", HERE.parent / "2026-11-26_maze_lawplan" / "run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
import sqp_tr             # noqa: E402
import sqp_tr_loop        # noqa: E402

B = R.B
TM = defaultdict(float)
NC = defaultdict(int)


def timed(name, f):
    def g(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        TM[name] += time.perf_counter() - t
        NC[name] += 1
        return r
    return g


class Timed:
    def __init__(self, P):
        self.P = P
        for n in ("jac", "hess_lag", "cons", "T", "gradT"):
            setattr(self, n, timed(n, getattr(P, n)))

    def __getattr__(self, n):
        return getattr(self.P, n)


def main(seeds):
    out = []

    def log(s):
        print(s, flush=True)
        out.append(s)
    nz_box = {}
    qp0 = sqp_tr.qp

    def qp(H, c, A, l, u):
        name = "restoration LP" if A.shape[1] > nz_box["n"] else "step QP"
        return timed(name, qp0)(H, c, A, l, u)
    sqp_tr.qp = sqp_tr_loop.qp = qp
    np.linalg.eigh = timed("eigh", np.linalg.eigh)
    log(f"SQP cost by part; mazes of ../2026-11-26_maze_lawplan, height [{R.ZLO}, {R.ZHI}] m, max {R.MAXIT} steps")
    for k in seeds:
        boxes = R.tube(R.cell_path(B.perfect_maze(k)))     # first: it sets START / GOAL for maze k
        P, t_ref, _, _ = R.initial_path(k)
        Pl = R.MazePlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
        z0 = Pl.z0(3.0)
        lb, _ = Pl.bounds_g()
        Pl.cons(z0); Pl.jac(z0); Pl.hess_lag(z0, np.zeros(len(lb))); Pl.T(z0); Pl.gradT(z0)
        nz_box["n"] = Pl.nz
        log(f"maze {k}: {Pl.nz} variables, {len(lb)} constraints, min-curvature reference {t_ref:.3f} s")
        for tag, mod in (("A one-step restoration", sqp_tr), ("B restoration phase", sqp_tr_loop)):
            TM.clear()
            NC.clear()
            z, info = mod.solve(Timed(Pl), z0.copy(), max_it=R.MAXIT, log=lambda s: None)
            tot = info["t"]
            parts = ", ".join(f"{n} {TM[n]:.1f} s / {NC[n]} calls ({1000 * TM[n] / max(NC[n], 1):.0f} ms)"
                              for n in ("jac", "hess_lag", "eigh", "step QP", "restoration LP", "cons", "T", "gradT"))
            rest = tot - sum(TM.values())
            feas = f"first feasible {info['it_feas']} steps / {info['t_feas']:.1f} s" if info["t_feas"] is not None else "first feasible never"
            ph = f", {info['phases']} phases" if "phases" in info else ""
            log(f"  {tag}: {info['it']} steps, {tot:.1f} s, violation {info['viol']:.1e}, T {info['T']:.3f} s "
                f"({100 * (info['T'] / t_ref - 1):+.1f}%), {feas}, restoration steps {info['restorations']}{ph}")
            log(f"     {parts}, rest {rest:.1f} s")
        (HERE / "results" / "prof.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2, 1, 4])
