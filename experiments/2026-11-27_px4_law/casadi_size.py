"""How big and how fast is the control law as CasADi-generated C (user, 2026-11-27: "我懷疑 CasADi 到底行不行 ...
用 CasADi 對我們來說似乎太臃腫 ... 你比較一下").
Two ways to write one piece's law w(p, v, a, j) with fe._el_w (the law flown in the maze runs):
  (1) as flown (dodge.QPiece): f, g, Q as B-splines with their coefficients baked in, spans chained by if_else;
  (2) parametric: one span's polynomials, coefficients as inputs (what a "formula + parameters" firmware needs).
Reports CasADi's instruction count and work size, the generated C size, the compiled object size (gcc -O2), and the
time per call in C.
    uv run --with casadi --with numpy --with scipy --with pyyaml --with numba --with matplotlib python casadi_size.py
"""
import os
import subprocess
import sys
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.interpolate import make_lsq_spline

HERE = Path(__file__).resolve().parent
OUT = HERE / "casadi_size"
sys.path.insert(0, str(HERE.parents[1] / "examples"))
sys.path.insert(0, str(HERE.parent / "2026-11-24_blended_bspline_pieces"))
import flat_el_policy as fe   # noqa: E402

argv, sys.argv = sys.argv, sys.argv[:1]
import importlib.util         # noqa: E402
_s = importlib.util.spec_from_file_location("bl", HERE.parent / "2026-11-24_blended_bspline_pieces" / "run.py")
BL = importlib.util.module_from_spec(_s)
_s.loader.exec_module(BL)
sys.argv = argv
WP, WH = 16.0, 12.0
NSPAN = 8

rng = np.random.default_rng(0)
x = np.linspace(0, 16, 400)
kn = np.r_[[0.0] * 6, np.linspace(0, 16, NSPAN + 1)[1:-1], [16.0] * 6]
f = make_lsq_spline(x, 0.5 * np.sin(0.3 * x), kn, 5)
g = make_lsq_spline(x, 0.05 * np.cos(0.2 * x), kn, 5)
knq = np.r_[[0.0] * 5, np.linspace(0, 16, NSPAN + 1)[1:-1], [16.0] * 5]
Qs = make_lsq_spline(x, 100 + 20 * np.sin(0.25 * x), knq, 4)
O, e1, e2, e3 = np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
p, v, a, j = (ca.SX.sym(nm, 3) for nm in "pvaj")
qq = p - ca.DM(O)
xx = ca.dot(ca.DM(e1), qq)

# (1) as flown
phi1 = ca.vertcat(ca.dot(ca.DM(e2), qq) - BL.spline_expr(f, xx), ca.dot(ca.DM(e3), qq) - BL.spline_expr(g, xx))
w1, _ = fe._el_w(p, v, a, j, phi1, -0.5 * BL.spline_expr(Qs, xx), 0.0, WP, WH)
F1 = ca.Function("law_baked", [p, v, a, j], [w1])

# (2) parametric, one span: x0, f (6), g (6), Q (5) coefficients, frame (O, e1, e2, e3), H*
x0 = ca.SX.sym("x0")
cf, cg, cq = ca.SX.sym("cf", 6), ca.SX.sym("cg", 6), ca.SX.sym("cq", 5)
Os, E1, E2, E3, Hs = ca.SX.sym("O", 3), ca.SX.sym("e1", 3), ca.SX.sym("e2", 3), ca.SX.sym("e3", 3), ca.SX.sym("Hs")
qs = p - Os
xs = ca.dot(E1, qs)
u = xs - x0


def poly(c, u):
    e = 0
    for k in range(c.numel() - 1, -1, -1):
        e = e * u + c[k]
    return e


phi2 = ca.vertcat(ca.dot(E2, qs) - poly(cf, u), ca.dot(E3, qs) - poly(cg, u))
w2, _ = fe._el_w(p, v, a, j, phi2, -0.5 * poly(cq, u), Hs, WP, WH)
F2 = ca.Function("law_param", [p, v, a, j, x0, cf, cg, cq, Os, E1, E2, E3, Hs], [w2])

bench = r'''
#include <stdio.h>
#include <time.h>
#include "%(name)s.h"
int main(void) {
  casadi_real in[64] = {0}; const casadi_real *arg[16]; casadi_real out[3]; casadi_real *res[1] = {out};
  casadi_int iw[64]; static casadi_real w[200000];
  for (int k = 0; k < 64; k++) in[k] = 0.1 + 0.01 * k;
  %(args)s
  struct timespec t0, t1; volatile double sink = 0; int N = 20000;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  for (int i = 0; i < N; i++) { in[0] = 1.0 + 1e-6 * i; %(name)s(arg, res, iw, w, 0); sink += out[0]; }
  clock_gettime(CLOCK_MONOTONIC, &t1);
  printf("%%.2f\n", ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / N / 1000.0);
  return 0;
}
'''
for F, sizes in ((F1, [3, 3, 3, 3]), (F2, [3, 3, 3, 3, 1, 6, 6, 5, 3, 3, 3, 3, 1])):
    name = F.name()
    os.chdir(OUT)
    F.generate(f"{name}.c", {"with_header": True})
    off, lines = 0, []
    for k, s in enumerate(sizes):
        lines.append(f"arg[{k}] = in + {off};")
        off += s
    if name == "law_param":                       # a sane frame: e1, e2, e3 = unit axes
        lines.append("in[33]=1;in[34]=0;in[35]=0;in[36]=0;in[37]=1;in[38]=0;in[39]=0;in[40]=0;in[41]=1;in[21]=100;")
    (OUT / f"bench_{name}.c").write_text(bench % dict(name=name, args="\n  ".join(lines)))
    subprocess.run(["gcc", "-O2", "-c", f"{name}.c", "-o", f"{name}.o"], check=True)
    subprocess.run(["gcc", "-O2", f"bench_{name}.c", f"{name}.c", "-o", f"bench_{name}", "-lm"], check=True)
    us = subprocess.run([f"./bench_{name}"], capture_output=True, text=True).stdout.strip()
    obj = subprocess.run(["size", f"{name}.o"], capture_output=True, text=True).stdout.splitlines()[-1].split()
    print(f"{name}: instructions {F.n_instructions()}, work vector {F.sz_w()} doubles | C source "
          f"{os.path.getsize(f'{name}.c') / 1024:.0f} KiB | object text {int(obj[0]) / 1024:.0f} KiB, data {int(obj[1])} B | "
          f"{us} us per call (x86, gcc -O2)")
