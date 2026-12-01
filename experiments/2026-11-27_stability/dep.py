"""Which active rows are linearly dependent at the maze-1 end point (nudged seed 2)? Left null space of the active rows."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.argv = ["x"]
import run as S   # this directory's run.py (builds nothing at import)
R, B = S.R, S.B
boxes = R.tube(R.cell_path(B.perfect_maze(1)))
P, *_ = R.initial_path(1)
Pl = R.MazePlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
z = np.load(HERE / "results" / "maze1_nudged2.npz")["z"]
lb, ub = Pl.bounds_g(); lo, hi = Pl.bounds_z(); Sc = Pl.scale()
g = Pl.cons(z); J = Pl.jac(z) * Sc[None, :]
names = []
for bi, b in enumerate(Pl.blocks):
    names += [f"{b['name']}#{bi}[{r}]" for r in range(len(b["lb"]))]
names = np.array(names)
nrm = np.maximum(np.linalg.norm(J, axis=1), 1e-12)
eq = np.abs(ub - lb) < 1e-12
act = eq | (np.isfinite(ub) & ((ub - g) / nrm < 1e-5)) | (np.isfinite(lb) & ((g - lb) / nrm < 1e-5))
zb = (np.isfinite(hi) & ((hi - z) / Sc < 1e-5)) | (np.isfinite(lo) & ((z - lo) / Sc < 1e-5))
A = np.vstack([J[act], np.eye(len(z))[zb]])
an = np.r_[names[act], [f"var bound z[{i}]" for i in np.where(zb)[0]]]
An = A / np.maximum(np.linalg.norm(A, axis=1), 1e-12)[:, None]
U, s, Vt = np.linalg.svd(An.T, full_matrices=True)
r = int((s > 1e-8 * s[0]).sum())
N = U.T  # not used
# left null space of An (rows dependent): null space of An.T
_, s2, Vt2 = np.linalg.svd(An.T)
null = Vt2[r:]
print(f"active {An.shape[0]}, rank {r}, dependent combinations {null.shape[0]}")
print("blocks:", sorted({b['name'] for b in Pl.blocks}))
for k, v in enumerate(null):
    idx = np.argsort(-np.abs(v))[:8]
    print(f"combination {k}: " + ", ".join(f"{an[i]} {v[i]:+.2f}" for i in idx if abs(v[i]) > 0.05))
