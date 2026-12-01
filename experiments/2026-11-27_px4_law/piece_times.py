"""Time each piece's law is in charge (its core), T_i = int_core sqrt(m)/sqrt(Q) dx, from the maze plans of
../2026-11-26_maze_lawplan (no-height run, results/noz). Also the core length and mean speed.
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python piece_times.py
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("ZLO", "-100")
os.environ.setdefault("ZHI", "100")                 # the noz plans had no height rows
spec = importlib.util.spec_from_file_location("maze_run", HERE.parent / "2026-11-26_maze_lawplan" / "run.py")
R = importlib.util.module_from_spec(spec)
argv, sys.argv = sys.argv, sys.argv[:1]
spec.loader.exec_module(R)
sys.argv = argv
B = R.B
out = []
for k in (0, 1, 2, 3, 4):
    caps = B.perfect_maze(k)
    boxes = R.tube(R.cell_path(caps))
    P, *_ = R.initial_path(k)
    Pl = R.MazePlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
    z = np.load(HERE.parent / "2026-11-26_maze_lawplan" / "results" / "noz" / f"maze{k}.npz")["z"]
    rows = []
    for i, p in enumerate(Pl.pp):
        zi = z[Pl.off[i]:Pl.off[i + 1]]
        xs, xe = R.core_range(Pl, z, i)
        Ti = float(Pl.F_time(p, zi, xe) - Pl.F_time(p, zi, xs))
        L = float(np.sum(np.linalg.norm(np.diff(np.array([Pl._point(p, zi, x)[2] for x in np.linspace(xs, xe, 200)]), axis=0), axis=1)))
        rows.append((Ti, L))
    T = np.array([r[0] for r in rows])
    line = (f"maze {k}: {len(rows)} pieces, total {T.sum():.3f} s | per piece (s): " + ", ".join(f"{t:.2f}" for t in T)
            + f" | shortest {T.min():.2f} s, longest {T.max():.2f} s | lengths (m): " + ", ".join(f"{r[1]:.1f}" for r in rows))
    print(line, flush=True)
    out.append(line)
(HERE / "piece_times.txt").write_text("\n".join(out) + "\n")
