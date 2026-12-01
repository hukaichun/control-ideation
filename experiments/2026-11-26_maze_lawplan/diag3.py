import numpy as np, sys
import run as R
k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
caps = R.B.perfect_maze(k); boxes = R.tube(R.cell_path(caps)); P = R.initial_path(k)[0]
Pl = R.MazePlan(R.build_pieces(P), boxes, np.r_[R.B.START, R.B.Z], R.B.V_START, np.r_[R.B.GOAL, R.B.Z])
z = np.load(R.HERE / "results" / f"maze{k}.npz")["z"]
c = R.check(Pl, z, caps)
print({kk: v for kk, v in c.items() if kk != "POS"})
