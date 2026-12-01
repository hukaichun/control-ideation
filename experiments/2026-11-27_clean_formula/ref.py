"""Reference: minimum-curvature path + the shared back end's speed plan, as ../2026-11-24_perfect_maze, but without
the 15 m/s speed ceiling (user, 2026-11-27: the ceiling was mine; "看到速度過快代表的是迷宮沒設計好").
Only change: the speed plan gets v_max = inf (no ceiling row). bench.finish also uses V_MAX in its starting guess
(sig0 = 0.5 min(V_MAX, sqrt(0.5 A / max(kappa, 1e-3)))); with V_MAX = inf the guess is ~58 m/s on straights and IPOPT's
restoration fails. The guess is not part of the problem, so it keeps V_MAX = 15 (as before); finish() is copied
below with only v_max changed.
V_START = 1 m/s kept (user: for now it only serves to test the optimiser).
    cd experiments/2026-11-27_clean_formula
    uv run --with casadi --with pyyaml --with scipy --with numba --with matplotlib python ref.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
argv, sys.argv = sys.argv, sys.argv[:1]
spec = importlib.util.spec_from_file_location("pm", HERE.parent / "2026-11-24_perfect_maze" / "run.py")
PM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PM)
sys.argv = argv
B = PM.B
import types                     # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402


def finish(P, pil, quad):
    """bench.finish (speed plan and flight) with v_max = inf in the problem; the starting guess as before."""
    P = B.resample(np.column_stack([P, np.full(len(P), B.Z)]) if P.shape[1] == 2 else P, 0.02)
    pcs, _ = B.pp.pieces_from(P, np.zeros((0, 3)), closed=False)
    zp, bp = B.pp.smooth_path(pcs, [], np.zeros((0, 3)), 0.0, w_fit=1.0, w_bend=1e-4, closed=False)
    S0 = B.pp.sample(B.pp.spec_of(pcs, zp), 300)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    kap = np.abs(B.curvature(S0))[cKDTree(S0[:, :2]).query(P[:, :2])[1]]
    sig0 = 0.5 * np.minimum(15.0, np.sqrt(0.5 * quad.A / np.maximum(kap, 1e-3)))      # starting guess only
    motor = dict(m=quad.m, Ix=quad.J[0, 0], l=0.15, Tmax=quad.Tmax, Tmin=quad.Tmin, margin=B.MARGIN)
    r = B.pp._plan(pcs, [], np.zeros((0, 3)), types.SimpleNamespace(length=s[-1] + 1.0), P, s, motor,
                   lambda q: np.interp(q, s, sig0), 0.25, 0.0, 1e-6, 15.0, 0.9, 2.0, 1000, 1e-6, zp, bp,
                   fix_path=True, closed=False, v_max=np.inf, v_start=B.V_START)
    spec, tt = r["spec"], r["lap"]
    S = np.vstack([B.pp.sample(spec, 300), B.pp.point(spec[-1], spec[-1]["l"])])
    out = dict(spec=spec, time=tt, status=r["status"], S=S)
    if not r["status"].startswith("Solve_Succeeded"):
        return out
    pol = B.fe.PolyELPolicy(spec, wp=16, wH=12)
    lg = B.fe.fly(quad, pol, *B.pp.state_at(spec[0], 0.0), 1.3 * tt, mode="B")
    beyond = np.nonzero((lg[:, 4:6] - B.GOAL) @ spec[-1]["e1"][:2] >= 0)[0]
    if len(beyond):
        F = lg[:beyond[0] + 1]
        out.update(t_fly=float(F[-1, 0]), flown=F[:, [0, 4, 5, 6]], sat=float(F[:, 8].mean()), wmax=float(F[:, 7].max()),
                   clear_fly=B.clearance(F[:, 4:7], pil))
    return out

out = []


def log(s):
    print(s, flush=True)
    out.append(s)


quad = B.qs.Quad()
for k in [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]:
    obs = B.perfect_maze(k)
    log(f"maze {k}:")
    P, _ = PM.run_mincurv(obs, log)
    res = finish(P, obs, quad)
    log(f"  speed plan: {res['status']}")
    v = np.linalg.norm(np.diff(res["flown"][:, 1:4], axis=0), axis=1) / np.diff(res["flown"][:, 0]) if "flown" in res else None
    log(f"  plan {res['time']:.3f} s, flown {res.get('t_fly', float('nan')):.3f} s, top flown speed "
        f"{v.max() if v is not None else float('nan'):.1f} m/s")
    np.savez(HERE / "results" / f"ref_maze{k}.npz", spec=np.array(res["spec"], dtype=object), time=res["time"],
             t_fly=res.get("t_fly", np.nan), S=res["S"])
(HERE / "results" / "ref.txt").write_text("\n".join(out) + "\n")
