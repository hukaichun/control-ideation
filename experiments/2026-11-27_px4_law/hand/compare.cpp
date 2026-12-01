// Hand-written law vs CasADi's law_param on random inputs: agreement and time per call.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
extern "C" {
#include "../casadi_size/law_param.h"
}
#include "law_hand.hpp"

int main()
{
	std::mt19937 rng(1);
	std::uniform_real_distribution<double> U(-1, 1);
	const int N = 2000;
	static double in[N][42];
	double maxrel = 0, maxabs = 0, wmax = 0;
	static double rels[N], conds[N];
	for (int n = 0; n < N; n++) {
		double *x = in[n];
		for (int k = 0; k < 42; k++) x[k] = U(rng);
		// random rotation for e1, e2, e3 (Gram-Schmidt)
		double a[3] = {U(rng), U(rng), U(rng)}, b[3] = {U(rng), U(rng), U(rng)};
		double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
		for (double &c : a) c /= na;
		double ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		for (int c = 0; c < 3; c++) b[c] -= ab * a[c];
		double nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
		for (double &c : b) c /= nb;
		double cc[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
		for (int c = 0; c < 3; c++) { x[33 + c] = a[c]; x[36 + c] = b[c]; x[39 + c] = cc[c]; }
		// layout: p 0, v 3, a 6, j 9, x0 12, cf 13, cg 19, cq 25, O 30, e1 33, e2 36, e3 39, Hs 42 -> 43 values
		for (int c = 0; c < 3; c++) { x[0 + c] *= 5; x[3 + c] *= 10; x[6 + c] *= 20; x[9 + c] *= 100; }
		x[25] = 150 + 50 * U(rng);                              // Q > 0 around the speeds above
		for (int k = 13; k < 25; k++) x[k] *= 0.1;
	}
	double out_c[3], out_h[3];
	casadi_int iw[64];
	static double wk[4096];
	auto run_c = [&](const double *x, double Hs, double *w) {
		const double *arg[13] = {x, x + 3, x + 6, x + 9, x + 12, x + 13, x + 19, x + 25, x + 30, x + 33, x + 36, x + 39, &Hs};
		double *res[1] = {w};
		law_param(arg, res, iw, wk, 0);
	};
	for (int n = 0; n < N; n++) {
		const double *x = in[n];
		const double Hs = 0.5 * U(rng);
		run_c(x, Hs, out_c);
		hand::law<double>(x, x + 3, x + 6, x + 9, x[12], x + 13, x + 19, x + 25, x + 30, x + 33, x + 36, x + 39, Hs, 16.0, 12.0, out_h);
		double rn = 0;
		for (int c = 0; c < 3; c++) rn = std::fmax(rn, std::fabs(out_c[c] - out_h[c]) / std::fmax(1.0, std::fabs(out_c[c])));
		rels[n] = rn;
		{   // conditioning of M = sum grad phi_i grad phi_i^T + vhat vhat^T: det / (trace/3)^3
			const double *e1 = x + 33, *e2 = x + 36, *e3 = x + 39, *O = x + 30, *p = x, *v = x + 3;
			double xx = 0; for (int c = 0; c < 3; c++) xx += e1[c] * (p[c] - O[c]);
			double uu = xx - x[12], F1[2] = {0, 0};
			for (int i = 0; i < 2; i++) for (int k = 5; k >= 1; k--) F1[i] = F1[i] * uu + k * x[13 + 6 * i + k];
			double vn = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), M[3][3] = {{0}};
			const double *ei[2] = {e2, e3};
			for (int i = 0; i < 2; i++) { double g[3]; for (int c = 0; c < 3; c++) g[c] = ei[i][c] - F1[i] * e1[c];
				for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) M[r][c] += g[r] * g[c]; }
			for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) M[r][c] += v[r] * v[c] / (vn * vn);
			double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
			double tr = M[0][0] + M[1][1] + M[2][2];
			conds[n] = det / std::pow(tr / 3, 3);
		}
		if (n < 3) printf("case %d: casadi [%.6e %.6e %.6e] hand [%.6e %.6e %.6e]\n", n, out_c[0], out_c[1], out_c[2], out_h[0], out_h[1], out_h[2]);
		for (int c = 0; c < 3; c++) {
			double d = std::fabs(out_c[c] - out_h[c]);
			maxabs = std::fmax(maxabs, d);
			maxrel = std::fmax(maxrel, d / std::fmax(1.0, std::fabs(out_c[c])));
			wmax = std::fmax(wmax, std::fabs(out_c[c]));
		}
	}
	int ok9 = 0, ok6 = 0;
	for (int n = 0; n < N; n++) { ok9 += rels[n] < 1e-9; ok6 += rels[n] < 1e-6; }
	double worst_good_cond = 1;
	int bad = 0, bad_wellcond = 0;
	for (int n = 0; n < N; n++) if (rels[n] >= 1e-6) { bad++; if (conds[n] > 1e-3) bad_wellcond++; }
	double wc_max = 0; int wc_n = 0;
	for (int n = 0; n < N; n++) if (conds[n] > 1e-3) { wc_n++; wc_max = std::fmax(wc_max, rels[n]); }
	printf("well-conditioned cases (det(M)/(tr/3)^3 > 1e-3): %d, max relative diff %.2e\n", wc_n, wc_max);
	printf("disagreeing cases (rel >= 1e-6): %d, of which with det(M)/(tr/3)^3 > 1e-3: %d\n", bad, bad_wellcond);
	(void)worst_good_cond;
	printf("cases with relative diff < 1e-9: %d / %d, < 1e-6: %d / %d\n", ok9, N, ok6, N);
	printf("agreement over %d random inputs: max |diff| %.3e, max relative %.3e (|w| up to %.3e)\n", N, maxabs, maxrel, wmax);
	volatile double sink = 0;
	const int R = 200;
	auto t0 = std::chrono::steady_clock::now();
	for (int r = 0; r < R; r++) for (int n = 0; n < N; n++) { run_c(in[n], 0.1, out_c); sink += out_c[0]; }
	auto t1 = std::chrono::steady_clock::now();
	for (int r = 0; r < R; r++) for (int n = 0; n < N; n++) {
		const double *x = in[n];
		hand::law<double>(x, x + 3, x + 6, x + 9, x[12], x + 13, x + 19, x + 25, x + 30, x + 33, x + 36, x + 39, 0.1, 16.0, 12.0, out_h);
		sink += out_h[0];
	}
	auto t2 = std::chrono::steady_clock::now();
	float xf[42], wf[3];
	auto t3 = std::chrono::steady_clock::now();
	for (int r = 0; r < R; r++) for (int n = 0; n < N; n++) {
		for (int k = 0; k < 42; k++) xf[k] = (float)in[n][k];
		hand::law<float>(xf, xf + 3, xf + 6, xf + 9, xf[12], xf + 13, xf + 19, xf + 25, xf + 30, xf + 33, xf + 36, xf + 39, 0.1f, 16.0f, 12.0f, wf);
		sink += wf[0];
	}
	auto t4 = std::chrono::steady_clock::now();
	auto us = [&](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count() / (R * N); };
	printf("time per call (x86, -O2): CasADi %.3f us, hand double %.3f us, hand float %.3f us\n", us(t0, t1), us(t1, t2), us(t3, t4));
	return 0;
}
