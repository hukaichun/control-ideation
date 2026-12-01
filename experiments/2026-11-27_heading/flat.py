"""Is the problem flat along the heading at the solution? (user, 2026-11-27: "航向不加限制收斂比較慢？" -> check)
At IPOPT's solution with its multipliers: active rows (|multiplier| > 1e-8 or equality), the null space Z of their
Jacobian (scaled variables), the reduced Hessian Z' H Z of the Lagrangian; for its smallest eigenvalues, the share of
the eigenvector that lies on heading coefficients.
    ADAPT=1 uv run ... python flat.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np        # noqa: E402
import solve_h as SH      # noqa: E402

FH, R, B, RR = SH.FH, SH.R, SH.B, SH.RR
k = 2
boxes = R.tube(R.cell_path(B.perfect_maze(k)))
P, Qfun, *_ = RR.initial(k)
Pl = FH.HeadingPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
d = np.load(FH.HERE / "results" / f"maze{k}.npz")
z, lam, lamx = d["z"], d["lam_g"], d["lam_x"]
S = Pl.scale()
lb, ub = Pl.bounds_g()
J = Pl.jac(z) * S[None, :]
HT = np.array(Pl.hessT(z))
H = (Pl.hess_lag(z, lam)) * np.outer(S, S)
H = 0.5 * (H + H.T)
act = (np.abs(lam) > 1e-8) | (ub == lb)
A = np.vstack([J[act], np.eye(len(z))[np.abs(lamx) > 1e-8]])
u, s, vt = np.linalg.svd(A)
r = int((s > 1e-8 * s[0]).sum())
Z = vt[r:].T
ev, V = np.linalg.eigh(Z.T @ H @ Z)
psi = np.zeros(len(z), bool)
psi[Pl.psi_off[0]:Pl.psi_off[-1]] = True
W = Z @ V                                   # eigenvectors in variable space
share = (W[psi] ** 2).sum(0) / (W ** 2).sum(0)
print(f"maze {k} solution after {int(d['iters'])} IPOPT iterations: {len(z)} variables ({psi.sum()} heading), "
      f"active rows with multiplier {int(act.sum())}, their rank {r}, free directions {Z.shape[1]}")
print(f"reduced Hessian eigenvalues: min {ev.min():.2e}, max {ev.max():.2e}")
for i in np.argsort(ev)[:12]:
    print(f"  eigenvalue {ev[i]:+.2e}  heading share {100 * share[i]:5.1f}%")
small = ev < 1e-6 * ev.max()
print(f"directions with eigenvalue < 1e-6 x max: {int(small.sum())}, of which mostly heading (>50%): {int((small & (share > 0.5)).sum())}")
