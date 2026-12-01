"""Variables that nothing depends on at the maze-1 end point (nudged seed 2): zero column in J, gradT and the Hessian."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.argv = ["x"]
import run as S
R, B = S.R, S.B
boxes = R.tube(R.cell_path(B.perfect_maze(1)))
P, *_ = R.initial_path(1)
Pl = R.MazePlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
z = np.load(HERE / "results" / "maze1_nudged2.npz")["z"]
lb, _ = Pl.bounds_g()
J = Pl.jac(z); gT = np.asarray(Pl.gradT(z)); H = Pl.hess_lag(z, np.zeros(len(lb)))
dead = (np.abs(J).max(0) < 1e-12) & (np.abs(gT) < 1e-12) & (np.abs(H).max(0) < 1e-12)
print("variables", Pl.nz, "with no effect on any constraint or T:", int(dead.sum()))
for i, p in enumerate(Pl.pp):
    o = Pl.off[i]; nf, nr = p.nf, p.nr
    d = dead[o:Pl.off[i + 1]]
    print(f"piece {i}: f {d[:nf].sum()}/{nf}, g {d[nf:2*nf].sum()}/{nf}, Q {d[2*nf:].sum()}/{nr}, piece [{p.pc.xa:.2f}, {p.pc.xb:.2f}], core {p.pc.xc[0]:.2f}..{p.pc.xc[1]:.2f}")
print("PC.D =", R.PC.D, " checkpoints per span NS =", R.LP.NS)
