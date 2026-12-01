"""Model check: at the maze-2 start, per core checkpoint of piece 0,
  (1) tilt rate^2 from the heading model == the heading-free formula (lawplan.limits' w2);
  (2) max over headings psi of the most loaded rotor == the heading-free worst case m c/4 + sqrt2 Jxy |N| / (4 l)
      (up to the yaw torque and gyroscopic terms the old formula left out).
    ADAPT=1 uv run --with casadi --with jax --with numpy --with scipy --with clarabel --with pyyaml --with numba --with matplotlib python check_model.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import importlib.util     # noqa: E402

import jax                # noqa: E402
import jax.numpy as jnp   # noqa: E402
import numpy as np        # noqa: E402

import formula_h as FH    # noqa: E402

FM, R, B, LP, JP = FH.FM, FH.R, FH.B, FH.LP, FH.JP
sp = importlib.util.spec_from_file_location("clean_run", FM.HERE / "run.py")
RR = importlib.util.module_from_spec(sp)
sp.loader.exec_module(RR)
k = 2
boxes = R.tube(R.cell_path(B.perfect_maze(k)))
P, Qfun, *_ = RR.initial(k)
Pl = FH.HeadingPlan(R.build_pieces(P), boxes, np.r_[B.START, B.Z], B.V_START, np.r_[B.GOAL, B.Z])
z = Pl.z_from(Qfun)
p = Pl.pp[0]
zi = jnp.array(z[Pl.off[0]:Pl.off[1]])
xs = np.linspace(p.pc.xc[0] + 0.3, p.pc.xc[1] - 0.3, 12)
psis = np.linspace(0, 2 * np.pi, 73)[:-1]
for x in xs:
    out = Pl._point(p, zi, x)
    old = LP.limits(*out[0], *out[1])
    w2_old = JP.WMAX ** 2 - float(old[0])
    tq_old = np.sqrt(max(float((JP.MASS * 0) ** 2), 0))
    # old worst-case most loaded rotor: m c/4 + tq ; from row 3: (Tmax - m c/4)^2 - tq^2  and row 2: c
    c = JP.CMAX - float(old[1])
    tq = np.sqrt(max((JP.TMAX - JP.MASS * c / 4) ** 2 - float(old[2]), 0.0))
    umax_old = JP.MASS * c / 4 + tq
    best, w2_new = -np.inf, None
    for ps in psis:
        rotors, _ = FH.kinematics(Pl, p, zi, jnp.array(np.r_[ps, np.zeros(p.nf - 1)] @ np.eye(p.nf)) * 0 + ps * jnp.ones(p.nf))
        u, w2 = rotors(x)
        best = max(best, float(u.max()))
        w2_new = float(w2)
    print(f"x {x:6.2f}: tilt rate^2 old {w2_old:9.4f} new {w2_new:9.4f} | most loaded rotor: worst-heading formula {umax_old:.4f} N, "
          f"max over 72 headings {best:.4f} N, difference {best - umax_old:+.4f} N")
