"""Which active rows are dependent at the maze-2 start of the heading formula (left null space of the active rows)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np        # noqa: E402
import solve_h as SH      # noqa: E402

FH, FM, R, B, RR = SH.FH, SH.FM, SH.R, SH.B, SH.RR
k = 2
boxes = R.tube(R.cell_path(B.perfect_maze(k)))     # first: sets START / GOAL
P, Qfun, *_ = RR.initial(k)
Pl = FH.HeadingPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
z = np.load(FH.HERE / "results" / "maze2.npz")["z"] if os.environ.get("AT") == "end" else Pl.z_from(Qfun)
lb, ub = Pl.bounds_g(); lo, hi = Pl.bounds_z(); S = Pl.scale()
g = Pl.cons(z); J = Pl.jac(z) * S[None, :]
names = []
for bi, b in enumerate(Pl.blocks):
    names += [f"{b['name']}#{bi}[{r}]" for r in range(len(b["lb"]))]
names = np.array(names)
nrm = np.maximum(np.linalg.norm(J, axis=1), 1e-300)
eq = ub == lb
act = eq | (np.isfinite(ub) & (np.abs(ub - g) / nrm < 1e-5)) | (np.isfinite(lb) & (np.abs(g - lb) / nrm < 1e-5))
zb = (np.isfinite(hi) & (np.abs(hi - z) / S < 1e-5)) | (np.isfinite(lo) & (np.abs(z - lo) / S < 1e-5))
A = np.vstack([J[act], np.eye(len(z))[zb]])
an = np.r_[names[act], [f"bound z[{i}]" for i in np.where(zb)[0]]]
An = A / np.maximum(np.linalg.norm(A, axis=1), 1e-300)[:, None]
U, s, Vt = np.linalg.svd(An.T)
r = int((s > 1e-8 * s[0]).sum())
print(f"active {len(An)}, rank {r}; zero-gradient active rows: {[an[i] for i in np.where(np.linalg.norm(A, axis=1) < 1e-12)[0]]}")
_, s2, V2 = np.linalg.svd(An.T)
for v in V2[r:]:
    idx = np.argsort(-np.abs(v))[:6]
    print("  combination: " + ", ".join(f"{an[i]} {v[i]:+.2f}" for i in idx if abs(v[i]) > 0.05))
# per block and kind: how many active rows (rotor rows: per checkpoint 1 tilt + 4 upper + 4 lower, then tube)
from collections import Counter
cnt = Counter(n.split("#")[0] for n in an)
print("active rows by block:", dict(cnt), "| variables:", len(z))
o = 0
for bi, b in enumerate(Pl.blocks):
    m = len(b["lb"])
    if b["name"] == "limits+tube":
        a = act[o:o + m]
        p = Pl.pp[bi]
        K = int(round((m + 0) / 1))  # placeholder
        # rows: K tilt, 4K upper, 4K lower, then tube; K from the first part: total = 9K + tube
        print(f"  piece {bi}: active rows {int(a.sum())} of {m}")
    o += m
