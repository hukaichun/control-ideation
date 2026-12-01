"""Five perfect mazes with the clean formula (formula.py) and the line-search filter SQP (filter_sqp.py).
Start point: the pieces' fit of the minimum-curvature path, Q fitted to the reference speed plan without the speed
ceiling (ref.py). One BLAS thread (execution setting only: 8 threads fought with JAX, ../2026-11-27_restoration_cost).
At the start and at the end: violation, active rows and their rank; at the end: status, optimality error E_0.
    cd experiments/2026-11-27_clean_formula
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python run.py [mazes]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys            # noqa: E402
import time           # noqa: E402

import numpy as np    # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import formula as FM  # noqa: E402
import filter_sqp     # noqa: E402

R, B, BL = FM.R, FM.B, FM.BL
HERE = FM.HERE
MAXIT = int(os.environ.get("MAXIT", 1000))


def initial(k):
    d = np.load(HERE / "results" / f"ref_maze{k}.npz", allow_pickle=True)
    P, V = BL.sample_spec(list(d["spec"]))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.r_[np.arange(0, s[-1], 0.01), s[-1]]
    P = np.column_stack([np.interp(u, s, P[:, c]) for c in range(3)])
    Q = -2 * np.interp(u, s, V)                       # the back end's potential h: Q = v^2 = -2 h
    sd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    e0, e1 = np.r_[B.START, B.Z] - P[0], np.r_[B.GOAL, B.Z] - P[-1]
    P = P + np.outer(1 - BL.smooth_step(sd / R.END_FADE), e0) + np.outer(1 - BL.smooth_step((sd[-1] - sd) / R.END_FADE), e1)
    tree = cKDTree(P)
    return P, (lambda X: Q[tree.query(X)[1]]), float(d["time"]), float(d["t_fly"])


def main(seeds):
    out = []

    def log(s):
        print(s, flush=True)
        out.append(s)
    log(f"clean formula + line-search filter SQP (Waechter-Biegler 2006), no speed ceiling, V_START {B.V_START} m/s, "
        f"height [{FM.ZLO}, {FM.ZHI}] m, max {MAXIT} iterations")
    for k in seeds:
        caps = B.perfect_maze(k)
        boxes = R.tube(R.cell_path(caps))
        P, Qfun, t_ref, tf_ref = initial(k)
        t0 = time.perf_counter()
        try:
            Pl = FM.CleanPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
        except FM.BuildError as e:
            log(f"maze {k}: build check failed: {e}")
            continue
        z0 = Pl.z_from(Qfun)
        lb, ub = Pl.bounds_g()
        Pl.cons(z0); Pl.jac(z0); Pl.hess_lag(z0, np.zeros(len(lb))); Pl.T(z0); Pl.gradT(z0)
        tb = time.perf_counter() - t0
        g0 = Pl.cons(z0)
        v0 = filter_sqp.viol(g0, lb, ub)
        a0, r0, s0 = FM.rank_check(Pl, z0)
        neq = int((ub == lb).sum())
        log(f"maze {k}: {len(Pl.pp)} pieces, {Pl.nz} variables, {len(lb)} rows ({neq} equalities), {Pl.n_check} checkpoints | "
            f"build + compile {tb:.0f} s | reference (min curvature, no ceiling): plan {t_ref:.3f} s, flown {tf_ref:.3f} s")
        log(f"   start: T {float(Pl.T(z0)):.3f} s, violation sum {v0.sum():.2e} max {v0.max():.2e}, "
            f"active rows {a0}, rank {r0}{' (independent)' if a0 == r0 else ' (DEPENDENT)'}")
        z, st = filter_sqp.solve(Pl, z0.copy(), max_it=MAXIT, log=log)
        a1, r1, s1 = FM.rank_check(Pl, z)
        g = Pl.cons(z)
        vv = filter_sqp.viol(g, lb, ub)
        worst = {}
        o = 0
        for b in Pl.blocks:
            mm = len(b["lb"])
            worst[b["name"]] = max(worst.get(b["name"], 0.0), float(vv[o:o + mm].max(initial=0.0)))
            o += mm
        log(f"   end: {st['status']} after {st['it']} iterations, {st['t']:.0f} s | T {st['T']:.4f} s "
            f"({100 * (st['T'] / t_ref - 1):+.2f}% vs reference plan) | violation sum {st['theta']:.1e} max {st['theta_inf']:.1e} "
            f"| optimality error E0 {st['E']:.1e} | active rows {a1}, rank {r1}{' (independent)' if a1 == r1 else ' (DEPENDENT)'}")
        log(f"   worst violation by block: " + ", ".join(f"{n} {v:.1e}" for n, v in worst.items()))
        log(f"   solver: restoration phases {st['resto_phases']} ({st['resto_steps']} steps), SOC {st['soc_accepted']}/{st['soc_tried']}, "
            f"Hessian modified {st['hess_modified']} times (delta_w max {st['dw_max']:.0e}), QP status {st['qp_status']}, "
            f"filter entries {st['filter_size']} | time: QP {st['times']['qp']:.0f} s, Jacobian {st['times']['jac']:.0f} s, "
            f"Hessian {st['times']['hess']:.0f} s, constraints {st['times']['cons']:.0f} s")
        np.savez(HERE / "results" / f"maze{k}.npz", z=z, z0=z0, P0=P, boxes=boxes)
        if st["status"] == "converged":
            c = R.check(Pl, z, caps)
            log(f"   check, 10x the checkpoints: |w| max {c['wmax']:.2f} [15], rotor thrust max {c['umax']:.3f} N "
                f"[{FM.JP.TMAX:.3f}], min {c['umin']:.3f} N, speed max {c['vmax']:.1f} m/s, height [{c['zr'][0]:.2f}, {c['zr'][1]:.2f}] m, "
                f"distance to the walls {c['clear']:.3f} m")
            r = R.fly(Pl, z, st["T"])
            if r["ok"]:
                log(f"   flight: goal line at {r['t']:.3f} s ({r['miss']:.2f} m from the goal), |phi| max {r['phi']:.3f} m, "
                    f"motor saturation {100 * r['sat']:.1f}%, max |w| {r['wmax']:.1f}")
            else:
                log(f"   flight: did not reach the goal")
        (HERE / "results" / "run.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4])
