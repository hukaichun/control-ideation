"""The clean maze formula (../2026-11-27_clean_formula/formula.py) with the heading psi(x) as a variable, no limit on it
(user, 2026-11-27: "額外做一個把航向放進去的最佳化規劃 但航向不做限制").

Why: with the heading unknown, the rotor limit had to hold for every heading, |N| appears, and at full collective with
zero torque that row has a corner (linear form) or a vanishing gradient (squared form). With psi known, each rotor's
thrust is a smooth function and gets its own rows.

Added variables  psi_i: quintic B-spline per piece on the piece's own knots (the f, g basis), in rad, world frame.
Model (the simulator's, examples/quad_sim.py, constants from quad.yaml):
    thrust direction  z_b = f / |f|, f = a + g e_z;  x_c = (cos psi, sin psi, 0);  y_b = z_b x x_c / |.|;  x_b = y_b x z_b
    body rates        omega = vee(R' dR/dt),  domega/dt;   dt = dx / xdot, xdot = sqrt(Q / m)
    torque            tau = J domega + omega x J omega        (J = diag(Jxy, Jxy, Jz))
    rotor thrusts     u = Mx^-1 [m |f|, tau]                   (Mx: the simulator's mixer, arm l, torque_coeff c)
Rows per core checkpoint (replacing the 3 heading-free limit rows):
    1 - (omega_x^2 + omega_y^2) / 15^2   (the same quantity as before: the tilt rate does not depend on psi)
    (T_max - u_k) / T_max >= 0,  u_k / T_max >= 0,  k = 1..4
Junction rows added: psi, psi_dot / w0, psi_ddot / w0^2 equal (rad; a heading cannot jump, and the rotor thrusts need
psi_ddot to be continuous). No row on psi at the ends, no bound on psi or its rates.
Not used: quad.yaml's omega_max_z = 0.3 rad/s (a heading-rate limit; the user said no limit on the heading).
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-27_clean_formula"))
import formula as FM      # noqa: E402

LP, JP, R, B = FM.LP, FM.JP, FM.R, FM.B
_q = yaml.safe_load((JP.ROOT / "third_party/rpg_time_optimal/quads/quad.yaml").read_text())
JZ = float(np.array(_q["inertia"], float)[2, 2])
JM = jnp.array(np.diag([JP.JXY, JP.JXY, JZ]))
_l, _c = float(_q["arm_length"]), float(_q["torque_coeff"])
MXINV = jnp.array(np.linalg.inv(np.array([[1, 1, 1, 1], [_l, -_l, -_l, _l], [-_l, -_l, _l, _l], [_c, -_c, _c, -_c]], float)))
EZ = jnp.array([0.0, 0.0, 1.0])


def spl(sp_, c, x, d, deg=5):
    """d-th x-derivative of a spline (coefficients c, Taylor rows per span sp_['Rf'] or ['Rq']) at a variable x."""
    rows = sp_["Rf"] if deg == 5 else sp_["Rq"]
    k = jnp.clip(jnp.searchsorted(sp_["t"], x, side="right") - 1, 0, sp_["S"] - 1)
    u = x - sp_["t"][k]
    return sum((rows[d + m][k] @ c) * u ** m / JP.FACT[m] for m in range(deg + 1 - d))


def kinematics(plan, p, zi, cpsi):
    """functions of x on piece p: rotor thrusts u (4), tilt rate^2, heading state (psi, psi_dot, psi_ddot)."""
    sp_ = plan.spans(p)
    cf, cg, cq = p.split(zi)
    E = jnp.array(p.E)

    def q(x, d):
        return (d == 1) * E[0] + spl(sp_, cf, x, d) * E[1] + spl(sp_, cg, x, d) * E[2]

    def r0(x):                                       # (dx/dt)^2 = Q / m
        q1 = q(x, 1)
        return spl(sp_, cq, x, 0, 4) / (q1 @ q1)

    def xdot(x):
        return jnp.sqrt(r0(x))

    def fvec(x):                                     # a + g e_z, a = q'' xdot^2 + q' xddot, xddot = r0' / 2
        return q(x, 2) * r0(x) + q(x, 1) * jax.grad(r0)(x) / 2 + JP.G * EZ

    def rot(x):
        f = fvec(x)
        zb = f / jnp.sqrt(f @ f)
        ps = spl(sp_, cpsi, x, 0)
        xc = jnp.array([jnp.cos(ps), jnp.sin(ps), 0.0])
        yb = jnp.cross(zb, xc)
        yb = yb / jnp.sqrt(yb @ yb)
        return jnp.stack([jnp.cross(yb, zb), yb, zb], axis=1)

    def omega(x):
        W = rot(x).T @ jax.jacfwd(rot)(x)
        return jnp.array([W[2, 1], W[0, 2], W[1, 0]]) * xdot(x)

    def rotors(x):
        w = omega(x)
        dw = jax.jacfwd(omega)(x) * xdot(x)
        tau = JM @ dw + jnp.cross(w, JM @ w)
        f = fvec(x)
        u = MXINV @ jnp.concatenate([jnp.array([JP.MASS * jnp.sqrt(f @ f)]), tau])
        return u, w[0] ** 2 + w[1] ** 2

    def psidot(x):
        return spl(sp_, cpsi, x, 1) * xdot(x)

    def heading(x):
        return jnp.array([spl(sp_, cpsi, x, 0), psidot(x), jax.grad(psidot)(x) * xdot(x)])
    return rotors, heading


class HeadingPlan(FM.CleanPlan):
    def _psi_layout(self):
        if not hasattr(self, "psi_off"):
            base = self.nz                                    # LP.Plan has set nz = path/speed + junction coordinates
            self.psi_off = base + np.cumsum([0] + [p.nf for p in self.pp])
            self.nz = int(self.psi_off[-1])

    def _piece(self, i, task):
        self._psi_layout()
        p = self.pp[i]
        a0, b0 = p.pc.xc
        nsp = max(1, int(np.sum((np.unique(p.tr) > a0) & (np.unique(p.tr) < b0))) + 1)
        tau_np = np.linspace(0, 1, (LP.NS + 1) * nsp + 1)
        js, je = self.core_start.get(i), self.core_end.get(i)
        if js is not None:
            tau_np = tau_np[1:]
        tube = np.ones(len(tau_np), bool)
        if i == 0:
            tube[0] = False
        if i == len(self.pp) - 1:
            tube[-1] = False
        tau = jnp.array(tau_np)
        bx = self._assign(p, a0 + tau_np * (b0 - a0))[tube]
        lo, hi = jnp.array(bx[:, :2]), jnp.array(bx[:, 2:])
        sel = jnp.array(np.nonzero(tube)[0])
        n = p.n
        npsi = p.nf
        idx = np.r_[np.arange(self.off[i], self.off[i + 1]), [js] if js is not None else [], [je] if je is not None else [],
                    np.arange(self.psi_off[i], self.psi_off[i + 1])].astype(int)
        nj = (js is not None) + (je is not None)

        def g(zz):
            zi, cpsi = zz[:n], zz[n + nj:n + nj + npsi]
            xs = zz[n] if js is not None else a0
            xe = zz[n + (js is not None)] if je is not None else b0
            xk = xs + tau * (xe - xs)
            rotors, _ = kinematics(self, p, zi, cpsi)
            u, w2 = jax.vmap(rotors)(xk)
            pos = jax.vmap(lambda x: self._point(p, zi, x)[2])(xk)[sel]
            return jnp.concatenate([(1 - w2 / JP.WMAX ** 2), ((JP.TMAX - u) / JP.TMAX).ravel(), (u / JP.TMAX).ravel(),
                                    (pos[:, :2] - lo).ravel(), (hi - pos[:, :2]).ravel(), pos[:, 2] - FM.ZLO, FM.ZHI - pos[:, 2]])
        zt = jnp.array(np.r_[self._ref_coeffs(p), [a0] if js is not None else [], [b0] if je is not None else [], np.zeros(npsi)])
        m = int(np.asarray(jax.jit(g)(zt)).size)
        self._add(idx, g, np.zeros(m), np.full(m, np.inf), "limits+tube")
        self.n_check = getattr(self, "n_check", 0) + len(tau_np)

    def _ref_coeffs(self, p):
        """any coefficients with Q > 0 (only to size the row block at build time)"""
        return np.r_[p.pc.f.c[:p.nf], p.pc.g.c[:p.nf], np.full(p.nr, 100.0)]

    def _junction(self, k, i, j):
        super()._junction(k, i, j)
        a, b = self.pp[i], self.pp[j]
        na, nb = a.n, b.n
        sc = jnp.array([1.0, FM.W0, FM.W0 ** 2])

        def g(zz):
            za, zb_ = zz[:na], zz[na:na + nb]
            xe, xs = zz[na + nb], zz[na + nb + 1]
            pa, pb = zz[na + nb + 2:na + nb + 2 + a.nf], zz[na + nb + 2 + a.nf:]
            _, ha = kinematics(self, a, za, pa)
            _, hb = kinematics(self, b, zb_, pb)
            return (ha(xe) - hb(xs)) / sc
        idx = np.r_[np.arange(self.off[i], self.off[i + 1]), np.arange(self.off[j], self.off[j + 1]),
                    self.nzc + 2 * k, self.nzc + 2 * k + 1,
                    np.arange(self.psi_off[i], self.psi_off[i + 1]), np.arange(self.psi_off[j], self.psi_off[j + 1])]
        self._add(idx, g, np.zeros(3), np.zeros(3), "heading junction")

    def scale(self):
        return np.r_[super().scale(), np.ones(self.nz - len(super().scale()))]

    def bounds_z(self):
        lo, hi = super().bounds_z()
        k = self.nz - len(lo)
        return np.r_[lo, np.full(k, -np.inf)], np.r_[hi, np.full(k, np.inf)]

    def z_from(self, Qfun):
        z = super().z_from(Qfun)
        return np.r_[z, np.zeros(self.nz - len(z))]            # heading 0 (world x) everywhere to start
