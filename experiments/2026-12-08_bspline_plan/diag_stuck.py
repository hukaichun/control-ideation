"""Why does a free-end solve run 3000 steps without stopping? Re-run one round from the per-round dump (DUMP=... of
joint_free.py) with the same start and checkpoints, and print the optimizer's own trace and the piece lengths."""
import pickle
import sys

import numpy as np

src, rnd = sys.argv[1], int(sys.argv[2])
sys.argv = sys.argv[:1]
import joint_free as F  # noqa: E402

B = F.B
h = pickle.load(open(src, "rb"))[rnd]
pcs, obs, zs = h["pcs"], h["obs"], h["zs"]
quad = B.qs.Quad()
nP = len(pcs)
start = F.pos_at(pcs[0], zs, 0, -1.0)
goal = F.pos_at(pcs[-1], zs, nP - 1, 1.0)
tc = [list(x) for x in h["tc"]]


def run(max_iter):
    S, lbg, ubg, nx, neq, nin = F.build(pcs, obs, quad, start, goal, tc, None, False, {"ipopt.max_iter": max_iter})
    lbx = np.full(nx, -np.inf); ubx = -lbx.copy()
    lbx[nP * (F.NP + F.NV + 2)::3] = 0.2
    lbx[F.NP + F.NV + 1:nP * (F.NP + F.NV + 2):F.NP + F.NV + 2] = 0.0
    sol = S(x0=zs, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    return np.array(sol["x"]).ravel(), S.stats(), float(sol["f"])


z, st, f = run(400)
it = st["iterations"]
print(f"round {rnd}: {st['return_status']}, {st['iter_count']} steps, {sum(map(len, tc))} checkpoints")
print(" step   flight time   constraint error   optimality error   barrier mu   step taken (0..1)")
for k in list(range(0, 50, 5)) + list(range(50, len(it["obj"]), 100)) + [len(it["obj"]) - 1]:
    print(f" {k:5d}   {it['obj'][k]:10.4f}   {it['inf_pr'][k]:14.2e}   {it['inf_du'][k]:14.2e}   {it['mu'][k]:9.1e}   "
          f"{it['alpha_pr'][k]:8.2e}")
a = np.array(it["alpha_pr"][1:])
print(f"step taken: median {np.median(a):.2e}, share of steps < 0.01: {(a < 0.01).mean():.2f}")
for m in ():
    z, st, f = run(m)
    Ls = [F.unpack(z, i)[2] for i in range(nP)]
    print(f" after {m:4d} steps: flight time {f:.3f}, pieces (shift, length):",
          " ".join(f"({s[0]:+.2f}, {s[1]:.3f})" for s in Ls))

for m in (240, 260, 280, 300, 320, 340):
    z, st, f = run(m)
    T, nbad, nwall, ntot, new, wv, clmin = F.dense(pcs, z, obs, quad)
    Ls = [F.unpack(z, i)[2][1] for i in range(nP)]
    it = st["iterations"]
    print(f" step {m}: flight {f:.3f}, piece lengths {' '.join(f'{L:.3f}' for L in Ls)}, constraint error "
          f"{it['inf_pr'][-1]:.1e}, optimality error {it['inf_du'][-1]:.1e} | 5 cm check: wall {nwall}, motor {nbad}, "
          f"clearance {clmin:.3f}")
