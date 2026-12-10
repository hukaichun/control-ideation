"""Diagnostic plot for the wall-hit checkpoint rule (user 2026-12-09: add a checkpoint at the middle of each stretch
inside a wall, restart from the same start). Reads the per-round dump of joint_free.py (DUMP=...) and draws the piece
that got the most added checkpoints: left, the last round with its checkpoints; right, that piece in every round."""
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[:1]
import joint_free as F  # noqa: E402

B = F.B
hist = pickle.load(open(src, "rb"))
nP = len(hist[0]["pcs"])
added = [sum(len(h["new"][i]) for h in hist) for i in range(nP)]
ip = int(np.argmax(added))
cp = B.caps(hist[0]["obs"])


def curve(h, i, n=400):
    return np.array([F.pos_at(h["pcs"][i], h["z"], i, t)[:2] for t in np.linspace(-1, 1, n)])


def capsule(ax, c, r, **kw):
    a, b = c[0:2], c[2:4]
    d = b - a
    ang = np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 1e-9 else 0.0
    th1 = np.linspace(ang + np.pi / 2, ang + 3 * np.pi / 2, 30)
    th2 = th1 + np.pi
    P = np.vstack([a + r * np.c_[np.cos(th1), np.sin(th1)], b + r * np.c_[np.cos(th2), np.sin(th2)]])
    ax.fill(P[:, 0], P[:, 1], **kw)


def is_wall(p):
    return (B.seg_dist(np.atleast_2d(p)[:, :2], cp) - cp[:, 4]).min(1) < B.CLEAR - F.TOLW


def walls(ax):
    for c in cp:
        capsule(ax, c, c[4] + B.CLEAR, color="#f2c9c9", lw=0, zorder=0)   # where the drone centre must not go
        capsule(ax, c, c[4], color="#555555", lw=0, zorder=1)              # the wall


fig, axs = plt.subplots(1, 2, figsize=(16, 8))
last = hist[-1]
ax = axs[0]
walls(ax)
for i in range(nP):
    P = curve(last, i)
    ax.plot(P[:, 0], P[:, 1], lw=2.5 if i == ip else 1.2, color="C0" if i == ip else "#888888", zorder=3)
tc = last["tc"][ip]
n0 = len(F.GX)
Q = np.array([F.pos_at(last["pcs"][ip], last["z"], ip, t)[:2] for t in tc])
ax.scatter(Q[:n0, 0], Q[:n0, 1], s=14, color="black", zorder=4, label=f"starting checkpoints ({n0})")
Qa = Q[n0:]
Qw = np.array([F.pos_at(h["pcs"][ip], h["z"], ip, t)[:2] for h in hist for t in h["new"][ip]
               if is_wall(F.pos_at(h["pcs"][ip], h["z"], ip, t))])
nw = len(Qw)
ax.scatter(Qa[:, 0], Qa[:, 1], s=14, color="red", zorder=4,
           label=f"added checkpoints ({len(Qa)}: {nw} for wall hits, the rest for motor limits)")
ax.set_title(f"maze 2, round {len(hist) - 1} ({last['status']}): piece {ip} (blue) and its checkpoints")
ax.legend(loc="upper right")
ax.set_aspect("equal")

ax = axs[1]
walls(ax)
cm = plt.get_cmap("viridis")
for k, h in enumerate(hist):
    P = curve(h, ip)
    ax.plot(P[:, 0], P[:, 1], lw=1, color=cm(k / max(len(hist) - 1, 1)), zorder=3)
    Q = np.array([F.pos_at(h["pcs"][ip], h["z"], ip, t) for t in h["new"][ip]]).reshape(-1, 3)
    Q = Q[is_wall(Q)] if len(Q) else Q
    if len(Q):
        ax.scatter(Q[:, 0], Q[:, 1], s=16, color=cm(k / max(len(hist) - 1, 1)), edgecolor="black", lw=0.5, zorder=4)
P = np.vstack([curve(h, ip) for h in hist])
lo, hi = P.min(0) - 1.0, P.max(0) + 1.0
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, len(hist) - 1))
fig.colorbar(sm, ax=ax, label="round")
ax.set_title(f"piece {ip} in every round; dots: that round's wall hit\n(a checkpoint is added there for the next round)")
ax.set_aspect("equal")
for a in axs:
    a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
fig.tight_layout()
fig.savefig(out, dpi=110)
print("added checkpoints per piece:", added, "-> piece", ip)
