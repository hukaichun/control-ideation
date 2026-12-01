"""Top view of flown dodges (results/dodge_V<V>_d<d>_A<A>.npy, flight logs: columns 4..6 position). Output results/dodge.png.
    uv run --with numpy --with matplotlib python plot_dodge.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R, YOFF = 0.5, 0.1
cases = [(8, 6), (12, 4), (12, 12)]
fig, ax = plt.subplots(len(cases), 1, figsize=(12, 9), facecolor="#fcfcfb")
for a, (V, d) in zip(ax, cases):
    th = np.linspace(0, 2 * np.pi, 100)
    a.fill(d + R * np.cos(th), YOFF + R * np.sin(th), color="#c3c2b7", label="obstacle (r 0.5 m)")
    a.axhline(0, color="#8a8a85", ls="--", lw=1, label="nominal path")
    for A, col in ((1, "#2a78d6"), (3, "#eb6834")):
        lg = np.load(os.path.join(HERE, "results", f"dodge_V{V}_d{d}_A{A}.npy"))
        a.plot(lg[:, 4], lg[:, 5], color=col, lw=2, label=f"dodge planned to {A} m past it, then the nominal law")
        a.axvline(d + A, color=col, lw=0.8, ls=":")
    a.set_title(f"V {V} m/s, obstacle appears {d} m ahead (dotted: hand-over point)", fontsize=10)
    a.set_aspect("equal"); a.set_xlim(-0.5, d + 3 + 4 * V * 0.25); a.grid(color="#e4e3dd"); a.set_facecolor("#fcfcfb")
    a.set_ylabel("y (m)")
    a.legend(frameon=False, fontsize=8, loc="lower right")
ax[-1].set_xlabel("x (m)")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "results", "dodge.png"), dpi=120)
