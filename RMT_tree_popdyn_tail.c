/* Fraction of eigenvalues above 1 on the infinite c-regular tree (c = 3), by population dynamics,
   for the thresholds of the tree at finite N (N f(1) = 1). Same estimator as
   processing_data/tree_thresholds_vs_N.py and RMT_infinite_tree.fraction:

     kind UG : link weight X = u v if u, v > 0 (else 0), u, v ~ N(-mu, sigma^2)
     kind P  : link weight X = a b if a b > 0 (else 0), a, b ~ N(mu, sigma^2)

   Population of M cavity variables D (float), initialised at 1, SWEEPS parallel sweeps of
   D <- 1 - sum_{k=1}^{c-1} X_k / D_k. Then each sample is
     v = theta(sum_{k=1}^{c} X_k / D_k - 1) - (c/2) b,
     b = [D1 > 0, D2 > 0, X > D1 D2] - [D1 < 0, D2 < 0, X > D1 D2],
   with fresh X and D's drawn uniformly from the population; f = E[v].

   Usage:  RMT_tree_popdyn_tail.out SHARES_FILE OUTFILE SEED ROUNDS
     SHARES_FILE : lines  point_id kind mu sigma M n_share  (the shares of this task)
     OUTFILE     : created (the program stops if it exists); lines
                     # point <id> <kind> <mu> <sigma> <M> <sweeps> <seed> <n_share> <build seconds>
                     <id> <round> <n> <sum 2v> <sum (2v)^2> <node events> <links +> <links -> <seconds>
                   one data line per point and round, written and flushed at the end of the chunk.
   Each task runs ROUNDS rounds; in each round every point gets n_share / ROUNDS samples, so that a
   partial output contains all the points with the same fraction of their samples.

   Compile:  gcc -O3 -o RMT_tree_popdyn_tail.out RMT_tree_popdyn_tail.c -lm
   (without -march=native: on the laptop that flag makes the program 2-3 times slower).            */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define C_DEG 3
#define SWEEPS 30
#define MAXP 64

/* xoshiro256** */
typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nxt(rng_t *r) {
  uint64_t *s = r->s; const uint64_t res = rotl(s[1] * 5, 7) * 9; const uint64_t t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return res; }
static uint64_t splitmix(uint64_t *x) { uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static void seed_rng(rng_t *r, uint64_t seed) { for (int i = 0; i < 4; i++) r->s[i] = splitmix(&seed); }
static inline double unif(rng_t *r) { return ((nxt(r) >> 11) + 0.5) * 0x1.0p-53; }
static inline uint64_t idx(rng_t *r, uint64_t M) { return (uint64_t)(((unsigned __int128)nxt(r) * M) >> 64); }

/* ziggurat (Marsaglia and Tsang 2000), 128 layers */
static int32_t kn[128]; static double wn[128], fn[128];
static void zig_setup(void) {
  double m1 = 2147483648.0, dn = 3.442619855899, tn = dn, vn = 9.91256303526217e-3, q = vn / exp(-.5 * dn * dn);
  kn[0] = (int32_t)((dn / q) * m1); kn[1] = 0; wn[0] = q / m1; wn[127] = dn / m1; fn[0] = 1.; fn[127] = exp(-.5 * dn * dn);
  for (int i = 126; i >= 1; i--) { dn = sqrt(-2. * log(vn / dn + exp(-.5 * dn * dn))); kn[i + 1] = (int32_t)((dn / tn) * m1);
    tn = dn; fn[i] = exp(-.5 * dn * dn); wn[i] = dn / m1; } }
static double nfix(rng_t *r, int32_t hz, int iz) {
  const double rr = 3.442619855899;
  for (;;) { double x = hz * wn[iz];
    if (iz == 0) { double y; do { x = -log(unif(r)) / rr; y = -log(unif(r)); } while (y + y < x * x); return hz > 0 ? rr + x : -rr - x; }
    if (fn[iz] + unif(r) * (fn[iz - 1] - fn[iz]) < exp(-.5 * x * x)) return x;
    hz = (int32_t)(nxt(r) >> 32); iz = hz & 127; if (abs(hz) < kn[iz]) return hz * wn[iz]; } }
static inline double gauss(rng_t *r) { int32_t hz = (int32_t)(nxt(r) >> 32); int iz = hz & 127;
  return (abs(hz) < kn[iz]) ? hz * wn[iz] : nfix(r, hz, iz); }

typedef struct { int id, ug; double mu, sg; uint64_t M, n_share; float *D; rng_t r; } point_t;

static inline double X(point_t *p) {
  rng_t *r = &p->r;
  if (p->ug) { double u = -p->mu + p->sg * gauss(r); if (u <= 0) return 0; double v = -p->mu + p->sg * gauss(r); return v > 0 ? u * v : 0; }
  double a = p->mu + p->sg * gauss(r), b = p->mu + p->sg * gauss(r), x = a * b; return x > 0 ? x : 0; }

static void build(point_t *p) {
  uint64_t M = p->M; float *D = malloc(M * sizeof(float)), *E = malloc(M * sizeof(float));
  if (!D || !E) { fprintf(stderr, "out of memory (M = %llu)\n", (unsigned long long)M); exit(1); }
  for (uint64_t i = 0; i < M; i++) D[i] = 1.f;
  for (int sw = 0; sw < SWEEPS; sw++) {
    for (uint64_t i = 0; i < M; i++) { double a = 0;
      for (int k = 0; k < C_DEG - 1; k++) { double x = X(p); if (x > 0) a += x / D[idx(&p->r, M)]; }
      E[i] = (float)(1 - a); }
    float *T = D; D = E; E = T; }
  free(E); p->D = D; }

int main(int argc, char **argv) {
  if (argc != 5) { fprintf(stderr, "usage: %s SHARES_FILE OUTFILE SEED ROUNDS\n", argv[0]); return 1; }
  zig_setup();
  uint64_t seed0 = strtoull(argv[3], NULL, 10); int R = atoi(argv[4]);
  FILE *fi = fopen(argv[1], "r"); if (!fi) { perror(argv[1]); return 1; }
  FILE *fo = fopen(argv[2], "wx"); if (!fo) { perror(argv[2]); return 1; }
  point_t P[MAXP]; int np = 0; char kind[8]; double M, n;   /* M and n_share may be written as 5e6 */
  while (np < MAXP && fscanf(fi, "%d %7s %lf %lf %lf %lf", &P[np].id, kind, &P[np].mu, &P[np].sg, &M, &n) == 6) {
    P[np].ug = (kind[0] == 'U'); P[np].M = (uint64_t)M; P[np].n_share = (uint64_t)n; np++; }
  fclose(fi);
  if (np == 0) { fprintf(stderr, "no points in %s\n", argv[1]); return 1; }
  for (int i = 0; i < np; i++) {
    uint64_t sd = seed0 * 1000003ULL + (uint64_t)P[i].id; seed_rng(&P[i].r, sd);
    clock_t t0 = clock(); build(&P[i]);
    fprintf(fo, "# point %d %s %.6f %.6f %llu %d %llu %llu %.1f\n", P[i].id, P[i].ug ? "UG" : "P", P[i].mu, P[i].sg,
            (unsigned long long)P[i].M, SWEEPS, (unsigned long long)sd, (unsigned long long)P[i].n_share,
            (double)(clock() - t0) / CLOCKS_PER_SEC);
    fflush(fo); }
  for (int rd = 1; rd <= R; rd++) {
    for (int i = 0; i < np; i++) {
      point_t *p = &P[i]; uint64_t M = p->M; float *D = p->D;
      uint64_t n = p->n_share / R + ((uint64_t)rd <= p->n_share % R ? 1 : 0);
      int64_t S = 0, Q = 0, na = 0, bp = 0, bn = 0; clock_t t0 = clock();
      for (uint64_t j = 0; j < n; j++) {
        double a = 0; for (int k = 0; k < C_DEG; k++) { double x = X(p); if (x > 0) a += x / D[idx(&p->r, M)]; }
        int v2 = (a > 1) ? 2 : 0; na += (a > 1);
        double x = X(p);
        if (x > 0) { double d1 = D[idx(&p->r, M)], d2 = D[idx(&p->r, M)];
          if (x > d1 * d2) { if (d1 > 0 && d2 > 0) { v2 -= C_DEG; bp++; } else if (d1 < 0 && d2 < 0) { v2 += C_DEG; bn++; } } }
        S += v2; Q += (int64_t)v2 * v2; }
      fprintf(fo, "%d %d %llu %lld %lld %lld %lld %lld %.1f\n", p->id, rd, (unsigned long long)n, (long long)S, (long long)Q,
              (long long)na, (long long)bp, (long long)bn, (double)(clock() - t0) / CLOCKS_PER_SEC);
      fflush(fo); } }
  fclose(fo);
  return 0; }
