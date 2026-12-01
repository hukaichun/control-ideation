"""Numerical check of omega_z for two body-frame conventions (finite differences of R(t) on a smooth test
trajectory) and of the derived closed form for x_c-based frame (derivation.md, step 3).
    uv run --with numpy python check_omega_z.py
"""
import numpy as np
g = 9.81; e3 = np.array([0, 0, 1.0])
# a smooth test trajectory p(t), psi(t)
def p(t): return np.array([3*np.sin(1.3*t), 2*np.cos(0.7*t) + t, 0.5*np.sin(2.1*t)])
def psi(t): return 0.8*np.sin(0.9*t) + 0.3*t
def d(f, t, k, h=1e-3):
    if k == 0: return f(t)
    return (d(f, t + h, k - 1, h) - d(f, t - h, k - 1, h)) / (2*h)
def frame_mine(t):          # x_c = (cos psi, sin psi, 0); y_b = z_b x x_c / |.|; x_b = y_b x z_b
    a = d(p, t, 2); tt = a + g*e3; zb = tt/np.linalg.norm(tt)
    xc = np.array([np.cos(psi(t)), np.sin(psi(t)), 0]); yb = np.cross(zb, xc); yb /= np.linalg.norm(yb)
    return np.stack([np.cross(yb, zb), yb, zb], 1)
def frame_mellinger(t):     # y_c = (-sin psi, cos psi, 0); x_b = y_c x z_b / |.|; y_b = z_b x x_b
    a = d(p, t, 2); tt = a + g*e3; zb = tt/np.linalg.norm(tt)
    yc = np.array([-np.sin(psi(t)), np.cos(psi(t)), 0]); xb = np.cross(yc, zb); xb /= np.linalg.norm(xb)
    return np.stack([xb, np.cross(zb, xb), zb], 1)
for name, F in (("mine (x_c)", frame_mine), ("Mellinger (y_c)", frame_mellinger)):
    for t in (0.3, 1.1, 2.0):
        h = 1e-4
        Rd = (F(t + h) - F(t - h)) / (2*h)
        W = F(t).T @ Rd
        wz = W[1, 0]
        zb = F(t)[:, 2]
        psid = (psi(t + h) - psi(t - h)) / (2*h)
        print(f"{name:16s} t={t}: omega_z (numeric) {wz:+.6f} | psi_dot*(e3.z_b) {psid * (e3 @ zb):+.6f}")
print("derived formula, my frame:")
for t in (0.3, 1.1, 2.0):
    h = 1e-4
    R = frame_mine(t); Rd = (frame_mine(t + h) - frame_mine(t - h)) / (2*h)
    wz_num = (R.T @ Rd)[1, 0]
    xb, yb, zb = R[:, 0], R[:, 1], R[:, 2]
    s = psi(t); psid = (psi(t + h) - psi(t - h)) / (2*h)
    xc = np.array([np.cos(s), np.sin(s), 0]); yc = np.array([-np.sin(s), np.cos(s), 0])
    a = d(p, t, 2); j = d(p, t, 3); c = np.linalg.norm(a + g*e3)
    zbd = (j - (zb @ j) * zb) / c                       # z_b_dot = (j - c_dot z_b) / c
    u = np.sqrt(1 - (zb @ xc) ** 2)
    wz = (psid * (yb @ yc) - (zb @ xc) * (yb @ zbd)) / u
    print(f"  t={t}: numeric {wz_num:+.6f} | derived {wz:+.6f}")
