"""Which constraints stay violated (maze k, saved z)."""
import sys
import numpy as np
import run as R
k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
caps = R.B.perfect_maze(k)
boxes = R.tube(R.cell_path(caps))
P = R.initial_path(k)[0]
Pl = R.MazePlan(R.build_pieces(P), boxes, np.r_[R.B.START, R.B.Z], R.B.V_START, np.r_[R.B.GOAL, R.B.Z])
z = np.load(R.HERE / "results" / f"maze{k}.npz")["z"]
print("boxes", np.round(boxes, 2))
lo, hi = Pl.bounds_z()
print("bound viol", float(np.max(np.r_[lo - z, z - hi, 0])))
for bi, b in enumerate(Pl.blocks):
    g = np.asarray(b["g"](R.jnp.array(z[b["idx"]])))
    v = np.maximum(b["lb"] - g, 0) + np.maximum(g - b["ub"], 0)
    if v.max() > 1e-7:
        i = int(np.argmax(v))
        print(bi, b["name"], "rows", len(g), "max viol %.3e at row %d" % (v.max(), i), "n viol", int((v > 1e-7).sum()))
import jax.numpy as jnp
for i, p in enumerate(Pl.pp):
    xs, xe = R.core_range(Pl, z, i)
    x = np.linspace(xs, xe, 6000)
    q, Qd, pos = Pl.geo(p, x)(jnp.array(z[Pl.off[i]:Pl.off[i + 1]]))
    ph = np.asarray(R.LP.VPHYS(*q, *Qd))
    j = int(np.argmax(ph[:, 1]))
    kn = np.unique(p.tr)
    print(f"piece {i}: core x [{xs:.3f}, {xe:.3f}] (piece [{p.pc.xa:.3f}, {p.pc.xb:.3f}]), torque ratio max {ph[j,1]:.2f} at x {x[j]:.3f}, "
          f"|w| max {ph[:,0].max():.2f} at x {x[np.argmax(ph[:,0])]:.3f}, Q there {float(np.asarray(Qd[0])[j]):.2f}, nearest knot {kn[np.argmin(abs(kn-x[j]))]:.3f}, pos {np.round(np.asarray(pos)[j],2)}")
    bad = ph[:, 1] > 1.0
    if bad.any():
        print("   ratio > 1 on x", x[bad].min(), "..", x[bad].max())
