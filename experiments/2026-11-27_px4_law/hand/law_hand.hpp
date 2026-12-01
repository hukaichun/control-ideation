// Hand-written control law w = snap for one knot span, same law as examples/flat_el_policy.py::_el_w with
//   phi = (e2.(p-O) - f(x), e3.(p-O) - g(x)),  x = e1.(p-O),  V = -Q(x)/2,  L, Q as in derivation.md section 5.
// Inputs as CasADi's law_param: p, v, a, j (world), x0 (span start), f (6), g (6), Q (5) coefficients in u = x - x0,
// frame O, e1, e2, e3, H*.  Output: w (world).
//
// Method: rotate to the chord frame q = (x, y, h). Time derivatives along the flight (d/dt L_v, d^2/dt^2 L_a, phi''',
// mu') come from truncated Taylor series in time (5 coefficients) with snap = 0; the snap term of d^2/dt^2 L_a is
// M s, M = sum_i grad(phi_i) grad(phi_i)^T + v_hat v_hat^T. L_p, L_v are written out by hand.
#pragma once
#include <cmath>

namespace hand {

template <typename T>
struct S {                       // truncated Taylor series in time: c[k] = f^(k)(0) / k!
	static constexpr int K = 5;
	T c[K];
};

template <typename T> inline S<T> cst(T a) { S<T> r{}; r.c[0] = a; return r; }
template <typename T> inline S<T> add(const S<T> &a, const S<T> &b) { S<T> r; for (int k = 0; k < S<T>::K; k++) r.c[k] = a.c[k] + b.c[k]; return r; }
template <typename T> inline S<T> sub(const S<T> &a, const S<T> &b) { S<T> r; for (int k = 0; k < S<T>::K; k++) r.c[k] = a.c[k] - b.c[k]; return r; }
template <typename T> inline S<T> scl(const S<T> &a, T s) { S<T> r; for (int k = 0; k < S<T>::K; k++) r.c[k] = a.c[k] * s; return r; }
template <typename T> inline S<T> mul(const S<T> &a, const S<T> &b)
{
	S<T> r{};
	for (int k = 0; k < S<T>::K; k++) for (int i = 0; i <= k; i++) r.c[k] += a.c[i] * b.c[k - i];
	return r;
}
template <typename T> inline S<T> der(const S<T> &a)      // d/dt
{
	S<T> r{};
	for (int k = 0; k < S<T>::K - 1; k++) r.c[k] = (k + 1) * a.c[k + 1];
	return r;
}
template <typename T> inline S<T> inv(const S<T> &a)      // 1 / a
{
	S<T> r{};
	r.c[0] = T(1) / a.c[0];
	for (int k = 1; k < S<T>::K; k++) {
		T s = 0;
		for (int i = 1; i <= k; i++) s += a.c[i] * r.c[k - i];
		r.c[k] = -s * r.c[0];
	}
	return r;
}
template <typename T> inline S<T> sqrt_(const S<T> &a)    // sqrt(a)
{
	S<T> r{};
	r.c[0] = std::sqrt(a.c[0]);
	for (int k = 1; k < S<T>::K; k++) {
		T s = a.c[k];
		for (int i = 1; i < k; i++) s -= r.c[i] * r.c[k - i];
		r.c[k] = s / (2 * r.c[0]);
	}
	return r;
}
// polynomial P(u) = sum_k c[k] u^k (n coefficients) and its d-th u-derivative, evaluated on a series u(t)
template <typename T> inline S<T> poly(const T *c, int n, int d, const S<T> &u)
{
	S<T> r{};
	for (int k = n - 1; k >= d; k--) {
		T ck = c[k];
		for (int m = 0; m < d; m++) ck *= T(k - m);
		r = mul(r, u);
		r.c[0] += ck;
	}
	return r;
}

template <typename T>
inline void law(const T *p, const T *v, const T *a, const T *j, T x0, const T *cf, const T *cg, const T *cq,
		const T *O, const T *e1, const T *e2, const T *e3, T Hs, T wp, T wH, T *w)
{
	const T *E[3] = {e1, e2, e3};
	S<T> q[3];                                              // chord-frame position series, snap = 0
	T qd[3], qdd[3];
	for (int r = 0; r < 3; r++) {
		T P = 0, V = 0, A = 0, J = 0;
		for (int c = 0; c < 3; c++) { P += E[r][c] * (p[c] - O[c]); V += E[r][c] * v[c]; A += E[r][c] * a[c]; J += E[r][c] * j[c]; }
		q[r] = S<T>{{P, V, A / 2, J / 6, 0}};
		qd[r] = V; qdd[r] = A;
	}
	const S<T> u = sub(q[0], cst(x0));
	const T *cfg[2] = {cf, cg};
	// phi_i, its time derivatives, and F_i^(k)(x(t)) as series
	S<T> phi[2], ph1[2], ph2[2], F1[2], F2[2], F3[2];
	for (int i = 0; i < 2; i++) {
		phi[i] = sub(q[i + 1], poly(cfg[i], 6, 0, u));
		ph1[i] = der(phi[i]); ph2[i] = der(ph1[i]);
		F1[i] = poly(cfg[i], 6, 1, u); F2[i] = poly(cfg[i], 6, 2, u); F3[i] = poly(cfg[i], 6, 3, u);
	}
	// V = -Q/2 and its x-derivatives on x(t)
	const S<T> V0 = scl(poly(cq, 5, 0, u), T(-0.5)), V1 = scl(poly(cq, 5, 1, u), T(-0.5)), V2 = scl(poly(cq, 5, 2, u), T(-0.5));
	// velocity, acceleration series and |v|
	S<T> vs[3], as[3];
	for (int r = 0; r < 3; r++) { vs[r] = der(q[r]); as[r] = der(vs[r]); }
	const S<T> v2 = add(add(mul(vs[0], vs[0]), mul(vs[1], vs[1])), mul(vs[2], vs[2]));
	const S<T> sp = sqrt_(v2), isp = inv(sp);
	// mu = (v.a + V' xdot) / |v|
	const S<T> va = add(add(mul(vs[0], as[0]), mul(vs[1], as[1])), mul(vs[2], as[2]));
	const S<T> mu = mul(add(va, mul(V1, vs[0])), isp);
	const S<T> mu1 = der(mu);
	// grad phi_i = e_{i+1} - F_i' e_x (chord frame), as series (x-component only varies)
	// L_a = sum_i phi_i'' grad phi_i + mu v_hat ; d^2/dt^2 L_a at snap = 0: 2 * c[2]
	S<T> La[3];
	for (int r = 0; r < 3; r++) La[r] = mul(mu, mul(vs[r], isp));
	for (int i = 0; i < 2; i++) {
		La[0] = sub(La[0], mul(ph2[i], F1[i]));
		La[i + 1] = add(La[i + 1], ph2[i]);
	}
	// L_v = sum_i [A_i dA_i/dv - 6 wp^2 B_i grad phi_i] + mu dmu/dv
	//   dA_i/dv = -2 F_i'' xdot e_x ; dmu/dv = (a + V' e_x)/|v| - mu v/|v|^2
	S<T> Lv[3];
	for (int r = 0; r < 3; r++) {
		S<T> dmu = mul(as[r], isp);
		if (r == 0) dmu = add(dmu, mul(V1, isp));
		dmu = sub(dmu, mul(mu, mul(vs[r], mul(isp, isp))));
		Lv[r] = mul(mu, dmu);
	}
	for (int i = 0; i < 2; i++) {
		const T k6 = 6 * wp * wp;
		Lv[0] = sub(Lv[0], scl(mul(mul(ph2[i], F2[i]), vs[0]), T(2)));
		Lv[0] = add(Lv[0], scl(mul(ph1[i], F1[i]), k6));
		Lv[i + 1] = sub(Lv[i + 1], scl(ph1[i], k6));
	}
	// values at t = 0
	T Lp[3] = {0, 0, 0}, Qg[3] = {0, 0, 0}, M[3][3] = {{0}}, rhs[3];
	const T vn = sp.c[0], ivn = 1 / vn, mu0 = mu.c[0], xd = qd[0];
	// L_p = sum_i [A_i dA_i/dq - 6wp^2 B_i dB_i/dq + wp^4 C_i grad phi_i] + mu dmu/dq
	//   dA_i/dq = -(F_i''' xdot^2 + F_i'' xddot) e_x ; dB_i/dq = -F_i'' xdot e_x ; dmu/dq = V'' xdot/|v| e_x
	Lp[0] += mu0 * V2.c[0] * xd * ivn;
	for (int i = 0; i < 2; i++) {
		const T A = ph2[i].c[0], Bv = ph1[i].c[0], C = phi[i].c[0];
		Lp[0] += -A * (F3[i].c[0] * xd * xd + F2[i].c[0] * qdd[0]) + 6 * wp * wp * Bv * F2[i].c[0] * xd
			 - wp * wp * wp * wp * C * F1[i].c[0];
		Lp[i + 1] += wp * wp * wp * wp * C;
	}
	// Q (phi part): grad phi_i^T (-4 wp phi''' - 4 wp^3 phi'); phi''' is c[1] of the phi'' series
	for (int i = 0; i < 2; i++) {
		const T s = -4 * wp * ph2[i].c[1] - 4 * wp * wp * wp * ph1[i].c[0];
		Qg[0] += -F1[i].c[0] * s;
		Qg[i + 1] += s;
	}
	// Q (energy part): v_hat (-3 wH mu' - (3 wH^2 - V_tt) mu - wH^3 (H - H*)/|v|), V_tt = V'' (v_x/|v|)^2
	const T H = T(0.5) * v2.c[0] + V0.c[0];
	const T Vtt = V2.c[0] * xd * xd * ivn * ivn;
	const T QH = -3 * wH * mu1.c[0] - (3 * wH * wH - Vtt) * mu0 - wH * wH * wH * (H - Hs) * ivn;
	for (int r = 0; r < 3; r++) Qg[r] += qd[r] * ivn * QH;
	// M = sum_i grad phi_i grad phi_i^T + v_hat v_hat^T
	for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) M[r][c] = qd[r] * qd[c] * ivn * ivn;
	for (int i = 0; i < 2; i++) {
		const T g[3] = {-F1[i].c[0], T(i == 0), T(i == 1)};
		for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) M[r][c] += g[r] * g[c];
	}
	// w = M^-1 [Q - L_p + dL_v/dt - (d^2 L_a/dt^2)_{s=0}]
	for (int r = 0; r < 3; r++) rhs[r] = Qg[r] - Lp[r] + Lv[r].c[1] - 2 * La[r].c[2];
	// solve 3x3 (Cramer)
	const T d = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
		    + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
	T wl[3];
	for (int k = 0; k < 3; k++) {
		T Mk[3][3];
		for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Mk[r][c] = (c == k) ? rhs[r] : M[r][c];
		wl[k] = (Mk[0][0] * (Mk[1][1] * Mk[2][2] - Mk[1][2] * Mk[2][1]) - Mk[0][1] * (Mk[1][0] * Mk[2][2] - Mk[1][2] * Mk[2][0])
			 + Mk[0][2] * (Mk[1][0] * Mk[2][1] - Mk[1][1] * Mk[2][0])) / d;
	}
	for (int c = 0; c < 3; c++) w[c] = E[0][c] * wl[0] + E[1][c] * wl[1] + E[2][c] * wl[2];
}

}  // namespace hand
