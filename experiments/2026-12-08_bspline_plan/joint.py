"""Speed plan with the path free too (poly_plan._plan fix_path=False), current Chebyshev pieces (degree 7 / 8).
User (2026-12-08): "排速度的時候為什麼不能移動接點？" -> "你試一下".
Note: _plan has no wall constraints; with the path free nothing keeps it out of the walls (gates only, none here).
Clearance and the largest distance from the original path are therefore logged.
Per maze: (1) fixed path (as the back end), (2) path free, cold start (same start as (1)),
(3) path free, warm start from the solution of (1).
    cd experiments/2026-12-08_bspline_plan
    uv run --with casadi --with pyyaml --with scipy --with numba --with matplotlib python joint.py [mazes...]
"""
import sys
import time
import types

import numpy as np
from scipy.spatial import cKDTree

SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
sys.argv = sys.argv[:1]
import run as R                                                       # noqa: E402

B, pp = R.B, R.pp


def solve(pcs, P, s, sig0, quad, z0, b0, fix):
    motor = dict(m=quad.m, Ix=quad.J[0, 0], l=0.15, Tmax=quad.Tmax, Tmin=quad.Tmin, margin=B.MARGIN)
    return pp._plan(pcs, [], np.zeros((0, 3)), types.SimpleNamespace(length=s[-1] + 1.0), P, s, motor,
                    lambda q: np.interp(q, s, sig0), 0.25, 0.0, 1e-6, 15.0, 0.9, 2.0, 1000, 1e-6, z0, b0,
                    fix_path=fix, closed=False, v_max=B.V_MAX, v_start=B.V_START)


def main():
    R.use("cheb")
    PM = R.load_mod("pm", "2026-11-24_perfect_maze")
    quad = B.qs.Quad()
    out = []

    def log(x):
        print(x, flush=True); out.append(x)

    log("case | status, iters, solve s | plan time s | clearance m (required 0.50) | max distance from original path m")
    for k in SEEDS:
        obs = B.perfect_maze(k)
        P, _ = PM.run_mincurv(obs, lambda *_: None)
        P = B.resample(np.column_stack([P, np.full(len(P), B.Z)]), 0.02)
        pcs, _ = pp.pieces_from(P, np.zeros((0, 3)), closed=False)
        zp, bp = pp.smooth_path(pcs, [], np.zeros((0, 3)), 0.0, w_fit=1.0, w_bend=1e-4, closed=False)
        S0 = pp.sample(pp.spec_of(pcs, zp), 300)
        sl = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(sl)])
        kap = np.abs(B.curvature(S0))[cKDTree(S0[:, :2]).query(P[:, :2])[1]]
        sig0 = 0.5 * np.minimum(B.V_MAX, np.sqrt(0.5 * quad.A / np.maximum(kap, 1e-3)))
        tree = cKDTree(P[:, :2])
        log(f"maze {k}")
        r1 = solve(pcs, P, s, sig0, quad, zp, bp, True)
        cases = [("fixed path", r1),
                 ("free, cold start", solve(pcs, P, s, sig0, quad, zp, bp, False)),
                 ("free, warm start", solve(pcs, P, s, sig0, quad, r1["zall"], r1["beta"], False))]
        for nm, r in cases:
            S = pp.sample(r["spec"], 300)
            log(f"  {nm:17s} | {r['status']}, {r['iters']} it, {r['t_solve']:.1f} s | {r['lap']:.3f} | "
                f"{B.clearance(S, obs):.3f} | {tree.query(S[:, :2])[0].max():.3f}")
    (R.HERE / "results" / "log_joint.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
