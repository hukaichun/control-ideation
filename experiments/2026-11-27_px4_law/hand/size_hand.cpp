#include "law_hand.hpp"
void law_d(const double *x, double Hs, double *w) { hand::law<double>(x, x + 3, x + 6, x + 9, x[12], x + 13, x + 19, x + 25, x + 30, x + 33, x + 36, x + 39, Hs, 16.0, 12.0, w); }
void law_f(const float *x, float Hs, float *w) { hand::law<float>(x, x + 3, x + 6, x + 9, x[12], x + 13, x + 19, x + 25, x + 30, x + 33, x + 36, x + 39, Hs, 16.0f, 12.0f, w); }
