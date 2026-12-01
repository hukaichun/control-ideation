"""Is the maze-1 spread (T +6.0% .. -0.8% over four runs) the problem's or the solver's?
(user, 2026-11-27: "我需要先知道不穩定是問題造成的還是你實作造成的")
Same problem as ../2026-11-26_maze_lawplan maze 1 (height [1.5, 2.5] m), same solver sqp_tr (unchanged),
start z0(3.0) and the same start nudged by 1e-9 (relative, two seeds); up to MAXIT steps instead of 300.
One BLAS thread so that a run is reproducible (rounding then depends on the start only).
At each end point: did it converge (why it stopped), violation by block, and the optimality conditions
(KKT): multipliers by least squares with the right signs on the active rows, stationarity residual, and whether the
active rows are independent (rank).
    cd experiments/2026-11-27_stability
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python run.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import importlib.util     # noqa: E402
import sys                # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np        # noqa: E402
from scipy.optimize import lsq_linear  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("maze_run", HERE.parent / "2026-11-26_maze_lawplan" / "run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
import sqp_tr             # noqa: E402
from sqp2 import theta    # noqa: E402

B = R.B
K = int(os.environ.get("MAZE", 1))
MAXIT = int(os.environ.get("MAXIT", 1000))


def kkt(Pl, z):
    lb, ub = Pl.bounds_g()
    lo, hi = Pl.bounds_z()
    S = Pl.scale()
    g = Pl.cons(z)
    J = Pl.jac(z) * S[None, :]
    gT = np.asarray(Pl.gradT(z)) * S
    nrm = np.maximum(np.linalg.norm(J, axis=1), 1e-12)
    tol = 1e-5                                            # distance to the bound in scaled variable units
    eq = np.abs(ub - lb) < 1e-12
    au = ~eq & np.isfinite(ub) & ((ub - g) / nrm < tol)
    al = ~eq & np.isfinite(lb) & ((g - lb) / nrm < tol)
    zu = np.isfinite(hi) & ((hi - z) / S < tol)
    zl = np.isfinite(lo) & ((z - lo) / S < tol)
    rows = [J[eq], J[au], J[al], np.eye(len(z))[zu], np.eye(len(z))[zl]]
    A = np.vstack(rows)
    n = [r.shape[0] for r in rows]
    lo_y = np.r_[np.full(n[0], -np.inf), np.zeros(n[1]), np.full(n[2], -np.inf), np.zeros(n[3]), np.full(n[4], -np.inf)]
    hi_y = np.r_[np.full(n[0], np.inf), np.full(n[1], np.inf), np.zeros(n[2]), np.full(n[3], np.inf), np.zeros(n[4])]
    # gT + A' y = 0, y >= 0 on upper-active rows, <= 0 on lower-active rows
    r = lsq_linear(A.T, -gT, bounds=(lo_y, hi_y))
    res = np.linalg.norm(A.T @ r.x + gT) / np.linalg.norm(gT)
    sv = np.linalg.svd(A / np.maximum(np.linalg.norm(A, axis=1), 1e-12)[:, None], compute_uv=False)
    rank = int((sv > 1e-8 * sv[0]).sum())
    viol = {}
    o = 0
    for b in Pl.blocks:
        m = len(b["lb"])
        v = np.maximum(0, b["lb"] - g[o:o + m]) + np.maximum(0, g[o:o + m] - b["ub"])
        if v.max() > 1e-9:
            viol[b["name"]] = max(viol.get(b["name"], 0), float(v.max()))
        o += m
    return dict(active=int(A.shape[0]), nz=len(z), n_eq=n[0], rank=rank, smin=float(sv[-1] / sv[0]), stat=float(res),
                viol=theta(g, lb, ub), worst=sorted(viol.items(), key=lambda t: -t[1])[:4])


def main():
    out = []

    def log(s):
        print(s, flush=True)
        out.append(s)
    boxes = R.tube(R.cell_path(B.perfect_maze(K)))
    P, t_ref, _, _ = R.initial_path(K)
    Pl = R.MazePlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
    z0 = Pl.z0(3.0)
    lb, ub = Pl.bounds_g()
    log(f"maze {K}: {Pl.nz} variables, {len(lb)} constraints ({int((np.abs(ub - lb) < 1e-12).sum())} equalities), "
        f"min-curvature {t_ref:.3f} s; sqp_tr unchanged, up to {MAXIT} steps, 1 BLAS thread")
    k0 = kkt(Pl, z0)
    log(f"start z0(3.0): violation {k0['viol']:.2e}, worst {k0['worst']}")
    runs = [("start", z0)] + [(f"nudged 1e-9 seed {s}", z0 * (1 + 1e-9 * np.random.default_rng(s).standard_normal(len(z0))))
                              for s in (1, 2)]
    for tag, zs in runs:
        tr = []
        z, info = sqp_tr.solve(Pl, zs.copy(), max_it=MAXIT, log=tr.append)
        last = [s for s in tr if "Delta" in s][-1]
        k = kkt(Pl, z)
        log(f"{tag}: {info['it']} steps, {info['t']:.0f} s, T {info['T']:.4f} s ({100 * (info['T'] / t_ref - 1):+.2f}%), "
            f"violation {info['viol']:.1e}, restorations {info['restorations']}, first feasible "
            + (f"{info['it_feas']} steps" if info["it_feas"] else "never"))
        log(f"   last log line: {last.strip()}")
        log(f"   KKT: active rows {k['active']} ({k['n_eq']} equalities) for {k['nz']} variables, rank {k['rank']}, "
            f"smallest/largest singular value {k['smin']:.1e}, stationarity residual {k['stat']:.1e} (0 = optimal), "
            f"worst violations {k['worst']}")
        np.savez(HERE / "results" / f"maze{K}_{tag.split()[0]}{tag.split()[-1] if 'seed' in tag else ''}.npz", z=z, trace=np.array(tr))
        (HERE / "results" / f"maze{K}.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
