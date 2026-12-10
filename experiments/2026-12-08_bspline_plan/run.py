"""Does the optimiser find the optimum, and how fast: Chebyshev pieces (now) vs B-spline pieces.
User (2026-12-08): "把規劃那一段改成 4 次 b spline，我想知道最佳化會不會變簡單" / "我只關心 optimizer 能不能找到 optimal，多快找到".

Same back end as experiments/common/bench.finish (fly=False): min-curvature path of the perfect mazes ->
pieces_from (<= 60 deg, <= 6 m) -> smooth_path (G3 fit, w_bend 1e-4) -> _plan speed only (IPOPT, motor limits).
Only the basis of each piece changes, same number of coefficients (my choice, so the variable count is equal):
  path f, g : Chebyshev degree 7 (8 coeff.)  ->  clamped uniform B-spline degree 4, 4 intervals (8 coeff.), C3 inside
  speed V   : Chebyshev degree 8 (9 coeff.)  ->  clamped uniform B-spline degree 3, 6 intervals (9 coeff.), C2 inside
Joints between pieces unchanged (G3, V V' V'' continuous). Done by swapping poly_plan.cheb_rows and poly_plan.C
(dispatch on degree 7 / 8 or coefficient count 8 / 9), poly_plan.py itself unchanged.
Third variant "low" (user, 2026-12-08, "重跑": fewer parameters): one polynomial per piece, path degree 4 (5 coeff.),
speed V degree 3 (4 coeff.), by setting poly_plan.DEG_P, DEG_V. _plan's minimum samples per piece is 2 x (DEG_V + 1), so
short pieces also get fewer samples (8 instead of 18); the sample count is logged.
Starts: the back end's starting speed (x 1), and x 0.6, x 1.5 of it, to see whether the solver ends at the same lap time.
    cd experiments/2026-12-08_bspline_plan
    uv run --with casadi --with pyyaml --with scipy --with numba --with matplotlib python run.py [mazes...]
"""
import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as CH
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "common"))
import bench as B                                                       # noqa: E402

pp = B.pp
SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
STARTS = (1.0, 0.6, 1.5)
CHEB_ROWS = pp.cheb_rows


def _knots(k, n_int):
    return np.concatenate([np.full(k, -1.0), np.linspace(-1, 1, n_int + 1), np.full(k, 1.0)])


SPL = {7: (4, 4), 8: (3, 6)}                    # Chebyshev degree -> (B-spline degree, intervals); same coefficient count
BAS = {d: BSpline(_knots(k, m), np.eye(k + m), k) for d, (k, m) in SPL.items()}
BY_N = {8: BAS[7], 9: BAS[8]}


def bs_rows(t, deg, nder, scale):
    t = np.atleast_1d(np.asarray(t, float))
    b = BAS[deg]
    return [(b(t) if d == 0 else b.derivative(d)(t)) * scale ** d for d in range(nder + 1)]


class Shim:
    """Stands in for numpy.polynomial.chebyshev inside poly_plan."""
    @staticmethod
    def chebfit(t, y, deg):
        A = BAS[deg](np.asarray(t, float))
        return np.linalg.lstsq(A, y, rcond=None)[0]

    @staticmethod
    def chebval(t, c):
        c = np.asarray(c)
        return BY_N[len(c)](np.asarray(t, float)) @ c

    chebder = staticmethod(CH.chebder)


def use(basis):
    pp.DEG_P, pp.DEG_V = (4, 3) if basis == "low" else (7, 8)
    if basis in ("cheb", "low"):
        pp.cheb_rows, pp.C = CHEB_ROWS, CH
    else:
        pp.cheb_rows, pp.C = bs_rows, Shim


def load_mod(name, d):
    argv, sys.argv = sys.argv, sys.argv[:1]
    spec = importlib.util.spec_from_file_location(name, EXP / d / "run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.argv = argv
    return m


def plan(P, quad, start):
    """bench.finish up to the speed plan, returning the solver's numbers."""
    P = np.column_stack([P, np.full(len(P), B.Z)]) if P.shape[1] == 2 else P
    P = B.resample(P, 0.02)
    t0 = time.perf_counter()
    pcs, _ = pp.pieces_from(P, np.zeros((0, 3)), closed=False)
    zp, bp = pp.smooth_path(pcs, [], np.zeros((0, 3)), 0.0, w_fit=1.0, w_bend=1e-4, closed=False)
    t_fit = time.perf_counter() - t0
    fit = dict(pp.SMOOTH_STATS)
    S0 = pp.sample(pp.spec_of(pcs, zp), 300)
    fit_err = float(cKDTree(P[:, :2]).query(S0[:, :2])[0].max())
    sl = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(sl)])
    kap = np.abs(B.curvature(S0))[cKDTree(S0[:, :2]).query(P[:, :2])[1]]
    sig0 = start * 0.5 * np.minimum(B.V_MAX, np.sqrt(0.5 * quad.A / np.maximum(kap, 1e-3)))
    motor = dict(m=quad.m, Ix=quad.J[0, 0], l=0.15, Tmax=quad.Tmax, Tmin=quad.Tmin, margin=B.MARGIN)
    r = pp._plan(pcs, [], np.zeros((0, 3)), types.SimpleNamespace(length=s[-1] + 1.0), P, s, motor,
                 lambda q: np.interp(q, s, sig0), 0.25, 0.0, 1e-6, 15.0, 0.9, 2.0, 1000, 1e-6, zp, bp,
                 fix_path=True, closed=False, v_max=B.V_MAX, v_start=B.V_START)
    N = sum(max(int(np.ceil(pc["l"] / 0.25)), 2 * (pp.DEG_V + 1)) for pc in pcs)
    return dict(N=N, nfree=len(pcs) * (pp.DEG_V + 1), pieces=len(pcs), fit_status=fit["status"], fit_iters=fit.get("iters"), t_fit=t_fit, fit_err=fit_err,
                status=r["status"], iters=r["iters"], t_build=r["t_build"], t_solve=r["t_solve"], lap=r["lap"])


def main():
    PM = load_mod("pm", "2026-11-24_perfect_maze")
    quad = B.qs.Quad()
    out = []

    def log(s_):
        print(s_, flush=True); out.append(s_)

    log("basis | start | path fit: status, iters, s, max fit err m | speed: status, iters, build s, solve s, plan time s")
    for seed in SEEDS:
        obs = B.perfect_maze(seed)
        P, _ = PM.run_mincurv(obs, lambda *_: None)
        log(f"maze {seed}")
        for basis in ("cheb", "bspline", "low"):
            use(basis)
            for st in STARTS:
                try:
                    r = plan(P, quad, st)
                except Exception as e:
                    log(f"  {basis:7s} x{st:<3g} failed: {type(e).__name__}: {e}")
                    continue
                log(f"  {basis:7s} x{st:<3g} | fit {r['fit_status']}, {r['fit_iters']} it, {r['t_fit']:.1f} s, "
                    f"{r['fit_err']:.3f} | speed {r['status']}, {r['iters']} it, {r['t_build']:.1f} s, "
                    f"{r['t_solve']:.1f} s, {r['lap']:.3f} s ({r['pieces']} pieces, {r['nfree']} speed coeff., {r['N']} samples)")
    use("cheb")
    (HERE / "results" / "log.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
