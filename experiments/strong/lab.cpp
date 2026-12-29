// Research trainer for the "strong GBDT" track (experiments only, not shipped).
//
// One translation unit holding a full histogram GBDT with every candidate
// lever behind a flag, so arms differ by parameters and nothing else. Rows are
// ordered train | valid | test; everything data-dependent (bins, scaling,
// projections, leaf fits) is computed from the train block only. Valid drives
// early stopping, test labels are never read here.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
using std::vector;
typedef uint8_t u8;
enum {
//@ENUM@
  P_COUNT
};
static const int NB = 256;      // histogram stride
static const int MISS = 255;    // missing bin
static const double INF = std::numeric_limits<double>::infinity();

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x1234567) { for (int i = 0; i < 4; i++) next(); }
  uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
  double u() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  int below(int n) { return (int)(u() * n); }
  double normal() { double a = u(), b = u(); if (a < 1e-300) a = 1e-300; return std::sqrt(-2 * std::log(a)) * std::cos(6.283185307179586 * b); }
};
struct Cell { double g, h, n; };
struct Split { double gain = -1; int f = -1, bin = -1; bool nan_left = true, cat = false, exact = false; double thr = 0; uint64_t mask[4] = {0, 0, 0, 0}; int wide = -1, sk = -1; double sb[2] = {0, 0}, sm[2] = {0, 0}; };
struct Node { int l = -1, r = -1, start = 0, len = 0, ostart = 0, olen = 0, depth = 0, parent = -1, hist = -1, leaf = -1; double G = 0, H = 0, v = 0, o = 0; Split s; };

// Inverse normal CDF (Acklam's rational approximation).
static double probit(double p) {
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00}, b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01},
    c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00}, e[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
  if (p < 0.02425) { double q = std::sqrt(-2 * std::log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((e[0] * q + e[1]) * q + e[2]) * q + e[3]) * q + 1); }
  if (p > 1 - 0.02425) return -probit(1 - p);
  double q = p - 0.5, r = q * q; return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}
static inline bool go_left(const Split& s, u8 b) {
  if (s.cat) { if (b == MISS) return s.nan_left; return (s.mask[b >> 6] >> (b & 63)) & 1; }
  if (b == MISS) return s.nan_left;
  return b <= s.bin;
}
// In-place Cholesky solve of (A + diag(lam)) x = r; optionally returns the inverse.
static bool chol(vector<double>& L, int d) {
  for (int j = 0; j < d; j++) {
    double* Lj = &L[j * d];
    double s = Lj[j];
    for (int k = 0; k < j; k++) s -= Lj[k] * Lj[k];
    if (!(s > 1e-12)) return false;
    double dj = std::sqrt(s); Lj[j] = dj;
    for (int i = j + 1; i < d; i++) {
      double* Li = &L[i * d]; double t = Li[j];
      for (int k = 0; k < j; k++) t -= Li[k] * Lj[k];
      Li[j] = t / dj;
    }
  }
  return true;
}
static void chol_solve(const vector<double>& L, int d, const double* r, double* x) {
  for (int i = 0; i < d; i++) { double t = r[i]; for (int k = 0; k < i; k++) t -= L[i * d + k] * x[k]; x[i] = t / L[i * d + i]; }
  for (int i = d - 1; i >= 0; i--) { double t = x[i]; for (int k = i + 1; k < d; k++) t -= L[k * d + i] * x[k]; x[i] = t / L[i * d + i]; }
}

struct Lab {
  const double* p; int N, ntr, nva, nte, d, K, task;
  Rng rng, extra; Lab(uint64_t s) : rng(s), extra(s ^ 0xd1b54a32d192ed03ULL) {}
  int sum_f = -1, dir_f = -1; double counts[6] = {};
  vector<int> wide_cols, sizes; vector<vector<int>> codes;
  vector<vector<u8>> sets;  // one variable-length membership table per selected level
  int M = 0, MC = 0, D = 0;                       // projections, total columns
  vector<u8> bins;                        // (D, N) column-major
  vector<int> nb; vector<char> iscat;     // bins per column
  vector<vector<double>> ctr;             // bin centres (standardised) for linear-aware gain
  vector<int> num; vector<float> S;       // standardised numeric columns (dn, N)
  int dn = 0;
  vector<float> Pj;                       // projection values (M, N), standardised on train
  vector<float> Rw;                       // raw numeric columns, NaN -> train mean (dn, N)
  vector<int> cats;                       // raw categorical columns
  int nperm = 1;                          // permutations behind the columns made from the target
  vector<double> imp;                     // accumulated gain per raw feature
  vector<vector<int>> pjf; vector<double> pgain, pline, lvar;  // sources and accumulated gain of each projection
  vector<int> idx, tmp; vector<double> g, h, wt;
  vector<vector<Cell>> pool; vector<int> freeh;
  vector<int> cols; vector<int> colpos;   // active columns of this tree
  vector<Node> T; double s2 = 1;          // null-gain scale
  vector<int> prev_leaf;
  vector<char> skipc; bool masked = false;  // columns left out of the current level (shared and own splits)
  vector<float> Sb;                       // numeric columns as rank scores of their bins (linear rounds only)
  vector<int> oidx, otmp;                 // training rows outside the sample, ordered by node (honest splits)
  double nask = 0, nrefused = 0;          // splits judged on those rows, and those refused
  double nlev = 0, nown = 0;              // nodes that could leave the shared split, and those that did
  bool warm = false;                      // current round is a root-linear warm-up
  vector<double> lw;                      // weight of each node in the score of a symmetric level
  vector<double> pv;                      // parameters of the current round (a tree shape may override some)
  double P(int i) const { return pv[i]; }
  double LSC() const { return warm ? 1 : p[LIN_SCALE]; }
  double LSE() const { return warm ? 1 : p[LIN_SELECT]; }

  int alloc() { if (freeh.empty()) { pool.emplace_back(); freeh.push_back((int)pool.size() - 1); } int i = freeh.back(); freeh.pop_back(); pool[i].resize(cols.size() * NB); return i; }
  void build(Node& nd) {
    nd.hist = alloc(); Cell* H0 = pool[nd.hist].data();
    std::memset((void*)H0, 0, sizeof(Cell) * cols.size() * NB);
    const int* ix = &idx[nd.start]; int m = nd.len;
    static thread_local vector<double> gg, hh; gg.resize(m); hh.resize(m);
    for (int i = 0; i < m; i++) { gg[i] = g[ix[i]]; hh[i] = h[ix[i]]; }
    for (size_t c = 0; c < cols.size(); c++) {
      Cell* Hc = H0 + c * NB; const u8* b = &bins[(size_t)cols[c] * N];
      for (int i = 0; i < m; i++) { Cell& q = Hc[b[ix[i]]]; q.g += gg[i]; q.h += hh[i]; q.n += 1; }
    }
  }
  void subtract(Node& big, const Node& par, const Node& small) {
    big.hist = alloc(); Cell* a = pool[big.hist].data(); const Cell* b = pool[par.hist].data(); const Cell* c = pool[small.hist].data();
    size_t m = cols.size() * NB; double* x = (double*)a; const double* y = (const double*)b; const double* z = (const double*)c;
    for (size_t i = 0; i < m * 3; i++) x[i] = y[i] - z[i];
  }
  void release(Node& nd) { if (nd.hist >= 0) { freeh.push_back(nd.hist); nd.hist = -1; } }
  const double* Xr = nullptr;             // raw feature values, row-major
  double val(int f, int r) const { return f < d ? Xr[(size_t)r * d + f] : (double)Pj[(size_t)(f - d) * N + r]; }
  bool left(const Split& s, int r) const {
    if (s.wide >= 0) return sets[s.wide][codes[s.f][r]];
    u8 b = bins[(size_t)s.f * N + r]; return s.exact && b != MISS ? val(s.f, r) <= s.thr : go_left(s, b); }
  // Put a numeric cut inside the empty gap between the training rows of the given nodes (one node, or a
  // whole symmetric level), optionally after searching the two bins around it for the best exact cut.
  void refine(const vector<int>& Q, Split& s) {
    if (P(THR_PLACE) <= 0 || s.f < 0 || s.cat || (s.f >= d + M)) return;
    size_t c = std::find(cols.begin(), cols.end(), s.f) - cols.begin(); int lo = s.bin, hi = -1; const int k = nb[s.f]; const double l2 = P(L2);
    for (int b = lo + 1; b < k && hi < 0; b++) for (int i : Q) if (pool[T[i].hist][c * NB + b].n > 0) { hi = b; break; }
    for (int b = lo; b >= 0; b--) { bool any = false; for (int i : Q) any |= pool[T[i].hist][c * NB + b].n > 0; if (any) { lo = b; break; } if (b == 0) return; }
    if (hi < 0) return;                    // only missing rows on the other side
    struct W { double v; int r, q; }; vector<W> w; const u8* B = &bins[(size_t)s.f * N];
    for (size_t j = 0; j < Q.size(); j++) { const Node& nd = T[Q[j]]; for (int i = 0; i < nd.len; i++) { int r = idx[nd.start + i]; if (B[r] == lo || B[r] == hi) w.push_back({val(s.f, r), r, (int)j}); } }
    std::stable_sort(w.begin(), w.end(), [](const W& a, const W& b) { return a.v < b.v; });
    int cut = -1;
    if (P(THR_EXACT) > 0) {
      vector<double> gl(Q.size(), 0.0), hl(Q.size(), 0.0), nl(Q.size(), 0.0); double tot = 0, bg = -1; const bool one = Q.size() == 1;
      auto part2 = [&](size_t j) { return part(gl[j], hl[j], l2) + part(T[Q[j]].G - gl[j], T[Q[j]].H - hl[j], l2); };
      for (size_t j = 0; j < Q.size(); j++) { const Cell* q = &pool[T[Q[j]].hist][c * NB]; for (int b = 0; b < lo; b++) { gl[j] += q[b].g; hl[j] += q[b].h; nl[j] += q[b].n; } if (s.nan_left) { gl[j] += q[MISS].g; hl[j] += q[MISS].h; nl[j] += q[MISS].n; } tot += part2(j); }
      for (size_t i = 0; i + 1 < w.size(); i++) { size_t j = w[i].q; tot -= part2(j); gl[j] += g[w[i].r]; hl[j] += h[w[i].r]; nl[j] += 1; tot += part2(j);
        if (!(w[i + 1].v > w[i].v)) continue; if (one && (nl[0] < P(MIN_DATA) || T[Q[0]].len - nl[0] < P(MIN_DATA))) continue; if (tot > bg) { bg = tot; cut = (int)i; } }
    } else for (size_t i = 0; i + 1 < w.size(); i++) if (B[w[i].r] == lo && B[w[i + 1].r] == hi) cut = (int)i;
    if (cut < 0) return;
    double a = w[cut].v, b = w[cut + 1].v, u = P(THR_PLACE) == 1 ? 0.5 : P(THR_PLACE) == 2 ? rng.u() : 0.0;
    s.thr = a + u * (b - a); if (!(s.thr < b)) s.thr = a; s.exact = true;
  }
  // Gain a useless column reaches by luck: J nodes share the cut, in units of the residual variance.
  static double chance(int k, int J, bool cat, int levels) { double v = J + 1.7 * std::sqrt(std::max(std::log(std::max(k, 2) / 2.0), 0.0) * J); return cat ? std::max(v, 0.64 * levels) : v; }
  // Best gain of a free search over C noise columns in a node of n rows (fit to a one-node simulation).
  static double claim(int C, int n) { return -1.56 + 1.92 * std::log((double)std::max(C, 1)) + 3.39 * std::log(std::log((double)std::max(n, 4))); }
  double node_noise(const Node& nd) const { double q = 0; for (int j = 0; j < nd.len; j++) { int r = idx[nd.start + j]; q += g[r] * g[r] / std::max(h[r], 1e-12); } return std::max(q - nd.G * nd.G / std::max(nd.H, 1e-12), 0.0) / std::max(nd.len - 1, 1); }
  double pooled_noise(const Node& nd) const { return (node_noise(nd) * std::max(nd.len - 1, 0) + 20 * s2) / (std::max(nd.len - 1, 0) + 20); }
  static double part(double G, double H, double l2) { return H > 1e-9 ? G * G / (H + l2) : 0; }  // an empty side adds nothing
  double sc(double G, double H) const { return G * G / (H + P(L2)); }

  void search(Node& nd) {
    nd.s = Split(); if (nd.len < 2 * P(MIN_DATA)) return;
    if (P(MAX_DEPTH) > 0 && nd.depth >= P(MAX_DEPTH)) return;
    const Cell* H0 = pool[nd.hist].data();
    const double msl = P(MIN_DATA), mh = P(MIN_HESS), l2 = P(L2), n = nd.len, G = nd.G, H = nd.H;
    double base = sc(G, H), best = 1e-12; double cn = P(COLSAMPLE_NODE);
    const double gl = P(GAIN_LINEAR), l2l = P(GAIN_L2); const bool lin = gl > 0;
    const double fee = P(GAIN_CHARGE) > 0 ? P(GAIN_CHARGE) * node_noise(nd) : 0;
    for (size_t c = 0; c < cols.size(); c++) {
      if (masked) { if (skipc[c]) continue; } else if (cn < 1 && rng.u() >= cn) continue;
      int f = cols[c], k = nb[f]; const Cell* q = H0 + c * NB; if (k < 1) continue;
      double noise = P(RANDOM_STRENGTH) > 0 ? P(RANDOM_STRENGTH) * s2 * rng.normal() : 0;
      if (f >= d) noise -= P(OB_PENALTY) * s2;
      const Cell& ms = q[MISS]; bool has = ms.n > 0;
      if (fee > 0) { int occ = 0, lv = 0; for (int b = 0; b < k; b++) { occ += q[b].n > 0; lv += q[b].n >= min_group(f); } noise -= fee * chance(occ, 1, as_set(f), lv); }
      if (as_set(f)) { find_cat(nd, q, f, k, base, noise, best); continue; }
      int modes = (P(NAN_LEARN) > 0 && has) ? 2 : 1;
      double Sx = 0, Sxx = 0, Sgx = 0, pbase = base; const double* x = nullptr;
      if (lin && f < (int)ctr.size() && !ctr[f].empty()) {
        x = ctr[f].data();
        for (int b = 0; b < k; b++) { Sx += q[b].h * x[b]; Sxx += q[b].h * x[b] * x[b]; Sgx += q[b].g * x[b]; }
        double A = Sxx - Sx * Sx / H, r = Sgx - G * Sx / H; pbase = base + gl * r * r / (std::max(A, 0.0) + l2l);
      }
      for (int md = 0; md < modes; md++) {
        double cg = md ? 0 : ms.g, ch = md ? 0 : ms.h, ct = md ? 0 : ms.n, cx = 0, cxx = 0, cgx = 0;
        int last = md ? k : k - 1; const int only = (P(EXTRA_TREES) > 0 && last > 0) ? rng.below(last) : -1;
        for (int b = 0; b < last; b++) {
          cg += q[b].g; ch += q[b].h; ct += q[b].n;
          if (x) { cx += q[b].h * x[b]; cxx += q[b].h * x[b] * x[b]; cgx += q[b].g * x[b]; }
          if (only >= 0 ? b != only : q[b].n == 0) continue;
          double rn = n - ct; if (ct < msl) continue; if (rn < msl) break;
          double rh = H - ch; if (ch < mh || rh < mh) continue;
          double rg = G - cg, gain = cg * cg / (ch + l2) + rg * rg / (rh + l2);
          if (x) {
            double A = cxx - cx * cx / ch, r = cgx - cg * cx / ch; gain += gl * r * r / (std::max(A, 0.0) + l2l);
            double rx = Sx - cx; A = Sxx - cxx - rx * rx / rh; r = Sgx - cgx - rg * rx / rh; gain += gl * r * r / (std::max(A, 0.0) + l2l);
          }
          gain += noise - pbase;
          if (gain > best) {
            best = gain; Split s; s.gain = gain; s.f = f; s.bin = b;
            s.nan_left = has ? (md == 0) : (P(NAN_LEARN) > 0 ? ct >= rn : true); nd.s = s;
          }
        }
      }
    }
  }
  // Second-order loss decrease of a split on the training rows the tree did not sample, per unit of step;
  // ``honest`` is the step at which the leaf values are judged (1 = as if applied in full).
  double oob_gain(const Node& nd, const Split& s) const {
    double gl = 0, hl = 0, l2 = P(L2);
    if (s.wide >= 0) {
      for (int j = 0; j < nd.len; j++) { int r = idx[nd.start + j]; if (left(s, r)) { gl += g[r]; hl += h[r]; } }
    } else {
      size_t c = std::find(cols.begin(), cols.end(), s.f) - cols.begin(); const Cell* q = &pool[nd.hist][c * NB];
      for (int b = 0; b < NB; b++) if (go_left(s, (u8)b)) { gl += q[b].g; hl += q[b].h; }
    }
    auto w = [&](double G, double H) { return H > 1e-9 ? -G / (H + l2) : 0.0; }; const double w0 = w(nd.G, nd.H), wl = w(gl, hl), wr = w(nd.G - gl, nd.H - hl); double out = 0;
    const double at = P(HONEST) > 0 ? P(HONEST) : 1.0; for (int j = 0; j < nd.olen; j++) { int r = oidx[nd.ostart + j]; double v = left(s, r) ? wl : wr; out += g[r] * (w0 - v) + 0.5 * at * h[r] * (w0 * w0 - v * v); }
    return out;
  }
  // The best split of each of the k best columns competes on the rows outside the sample.
  void search_honest(Node& nd, int k) {
    const size_t C = cols.size(); vector<Split> cand; skipc.assign(C, 1); masked = true;
    for (size_t c = 0; c < C; c++) { if (P(COLSAMPLE_NODE) < 1 && rng.u() >= P(COLSAMPLE_NODE)) continue; skipc[c] = 0; search(nd); skipc[c] = 1; if (nd.s.f >= 0) cand.push_back(nd.s); }
    masked = false; std::stable_sort(cand.begin(), cand.end(), [](const Split& a, const Split& b) { return a.gain > b.gain; }); if ((int)cand.size() > k) cand.resize(k);
    nd.s = Split(); double best = -INF; for (const Split& s : cand) { double o = oob_gain(nd, s); if (o > best) { best = o; nd.s = s; } }
  }
  void find(Node& nd) {
    if (P(HONEST) > 0 && P(HONEST_TOPK) > 1 && !masked && !warm) search_honest(nd, (int)P(HONEST_TOPK)); else search(nd);
    if (P(HONEST) > 0 && !(P(HONEST_PRUNE) > 0) && nd.s.f >= 0 && !warm) { nask++; if (!(oob_gain(nd, nd.s) > 0)) { nrefused++; nd.s = Split(); } }
    if (P(MIN_EVIDENCE) > 0 && nd.s.f >= 0 && nd.s.gain < P(MIN_EVIDENCE) * node_noise(nd) * std::max(claim((int)cols.size(), nd.len), 1.0)) nd.s = Split();
  }
  // A category is 1, 2 if levels with few rows may enter a set too, 3 if nothing speaks for its levels and its codes are cut like a number.
  // 4 + p is a number made from the target with permutation p: neither pairs nor lines use it, and only every nperm-th tree sees it.
  bool as_set(int f) const { return iscat[f] && iscat[f] != 3; }
  double min_group(int f) const { return iscat[f] == 2 ? 1.0 : std::max(1.0, P(CAT_MIN_GROUP)); }
  void find_cat(Node& nd, const Cell* q, int f, int k, double base, double noise, double& best) {
    int pr[NB], m = 0; double mg = min_group(f), cs = P(CAT_SMOOTH), l2 = P(L2) + P(CAT_L2);
    for (int b = 0; b < k; b++) if (q[b].n >= mg) pr[m++] = b;
    bool both = P(MISS_ALONE) > 0 && q[MISS].n > 0;
    if (m < 2 && !both) return;
    std::stable_sort(pr, pr + m, [&](int a, int b) { return q[a].g / (q[a].h + cs) < q[b].g / (q[b].h + cs); });
    const Cell& ms = q[MISS]; double msl = P(MIN_DATA), mh = P(MIN_HESS);
    for (int md = 0; md <= both; md++) for (int dir = 0; dir < 2; dir++) {
      int lim = std::min(both ? m : m - 1, (int)P(CAT_MAX)); double cg = md ? 0 : ms.g, ch = md ? 0 : ms.h, ct = md ? 0 : ms.n; uint64_t mk[4] = {};
      for (int c = both && !md && !dir ? -1 : 0; c < lim; c++) {
        if (c >= 0) { int b = dir ? pr[m - 1 - c] : pr[c]; cg += q[b].g; ch += q[b].h; ct += q[b].n; mk[b >> 6] |= 1ULL << (b & 63); }
        double rn = nd.len - ct, rh = nd.H - ch; if (ct < msl || rn < msl || ch < mh || rh < mh) continue;
        double rg = nd.G - cg, gain = cg * cg / (ch + l2) + rg * rg / (rh + l2) - base + noise;
        if (gain > best) { best = gain; Split s; s.gain = gain; s.f = f; s.cat = true; s.nan_left = !md; std::memcpy(s.mask, mk, sizeof mk); nd.s = s; }
      }
    }
  }
  void split(int i) {  // apply nodes[i].s, create children (histograms not built)
    Split s = T[i].s; int st = T[i].start, len = T[i].len, a = 0, c = 0;
    Node L, R; L.depth = R.depth = T[i].depth + 1; L.parent = R.parent = i;
    for (int j = 0; j < len; j++) { int r = idx[st + j]; if (left(s, r)) { idx[st + a++] = r; L.G += g[r]; L.H += h[r]; } else { tmp[c++] = r; R.G += g[r]; R.H += h[r]; } }
    std::memcpy(&idx[st + a], tmp.data(), sizeof(int) * c);
    L.start = st; L.len = a; R.start = st + a; R.len = c;
    if (T[i].olen > 0) { int os = T[i].ostart, u = 0, w = 0; for (int j = 0; j < T[i].olen; j++) { int r = oidx[os + j]; if (left(s, r)) oidx[os + u++] = r; else otmp[w++] = r; } std::memcpy(&oidx[os + u], otmp.data(), sizeof(int) * w); L.ostart = os; L.olen = u; R.ostart = os + u; R.olen = w;
      auto val = [&](const Node& q) { return q.H > 1e-9 ? -q.G / (q.H + P(L2)) : 0.0; }; const double w0 = val(T[i]), wl = val(L), wr = val(R);
      for (int j = 0; j < T[i].olen; j++) { int r = oidx[os + j]; double v = j < u ? wl : wr; T[i].o += g[r] * (w0 - v) + 0.5 * P(HONEST) * h[r] * (w0 * w0 - v * v); } }
    T[i].l = (int)T.size(); T[i].r = T[i].l + 1; T.push_back(L); T.push_back(R);
    credit(s, s.gain);
  }
  void credit(const Split& s, double v) { if (s.f < d) imp[s.f] += v; else { pgain[s.f - d] += v; for (int q : pjf[s.f - d]) imp[q] += v / pjf[s.f - d].size(); } }
  // Cut every branch whose splits together do not lower the loss on the rows outside the sample.
  void prune() {
    if (!(P(HONEST) > 0 && P(HONEST_PRUNE) > 0) || warm) return;
    vector<double> v(T.size(), 0.0); vector<char> keep(T.size(), 0), seen(T.size(), 0); vector<Node> U(1, T[0]); vector<int> from(1, 0);
    for (int i = (int)T.size() - 1; i >= 0; i--) if (T[i].l >= 0) { double t = T[i].o + v[T[i].l] + v[T[i].r]; if (t > 0) { v[i] = t; keep[i] = 1; } }
    for (size_t j = 0; j < from.size(); j++) { int i = from[j]; U[j].l = U[j].r = -1; if (!keep[i]) continue; seen[i] = 1;
      for (int c : {T[i].l, T[i].r}) { Node q = T[c]; q.parent = (int)j; (c == T[i].l ? U[j].l : U[j].r) = (int)U.size(); U.push_back(q); from.push_back(c); } }
    for (size_t i = 0; i < T.size(); i++) if (T[i].l >= 0) { nask++; if (!seen[i]) { nrefused++; credit(T[i].s, -T[i].s.gain); } }
    T.swap(U);
  }
  void child_hists(int i) {
    int l = T[i].l, r = T[i].r; int sm = T[l].len <= T[r].len ? l : r, bg = sm == l ? r : l;
    build(T[sm]); subtract(T[bg], T[i], T[sm]); release(T[i]);
  }
  // A line inside a node: if the best straight effect among the node's columns beats what a search of that size finds in
  // noise (BIC) and carries LINE_PURE of the column's whole effect there, it is removed from the node's gradients before
  // the split search, so splits are only spent on what is not straight. All sums come from the node's histogram.
  struct Line { int f; double b, mu; int kind = 0; bool step = false; /* added at LINE_STEP instead of the learning rate */ int lo = 0, hi = MISS - 1; /* flat outside these bins */ }; vector<vector<Line>> lines; double nline = 0;
  // SLOPE_SPLIT: after a line is taken out, a region with another slope has mean zero on both sides of any cut and is invisible
  // to the constant gain. Each node therefore scans one column x (its residual spreads away from the mean, or it carries the
  // node's line); every cut also scores the change of x's slope, summed over the level and charged once, and hands both slopes on.
  vector<int> act; vector<vector<double>> xh, xt; double nslope = 0, nssplit = 0;
  double xk(int f, int r) const { const u8 b = bins[(size_t)f * N + r]; return b == MISS ? 0.0 : ctr[f][b]; }
  static double slope_gain(double G, double H, double sx, double sxx, double sgx, double l2, double* b = nullptr, double* mu = nullptr) {
    if (!(H > 1e-9)) return 0; const double A = sxx - sx * sx / H, r = sgx - G * sx / H; if (!(A > 1e-6 * H)) return 0; if (b) { *b = -r / (A + l2); *mu = sx / H; } return r * r / (A + l2); }
  void build_x(int i) {  // per column and bin: sums of g*x, h*x, h*x*x, x being the active column of the node
    const Node& nd = T[i]; const int k = act[i], m = nd.len; vector<double>& X3 = xh[i]; X3.assign(cols.size() * NB * 3, 0.0); vector<double> gx(m), hx(m), hxx(m); double t[3] = {0, 0, 0};
    for (int j = 0; j < m; j++) { const int r = idx[nd.start + j]; const double x = xk(k, r); gx[j] = g[r] * x; hx[j] = h[r] * x; hxx[j] = h[r] * x * x; t[0] += gx[j]; t[1] += hx[j]; t[2] += hxx[j]; }
    for (size_t c = 0; c < cols.size(); c++) { double* q = &X3[c * NB * 3]; const u8* b = &bins[(size_t)cols[c] * N]; for (int j = 0; j < m; j++) { double* u = q + 3 * b[idx[nd.start + j]]; u[0] += gx[j]; u[1] += hx[j]; u[2] += hxx[j]; } }
    xt[i] = {t[0], t[1], t[2], slope_gain(nd.G, nd.H, t[1], t[2], t[0], P(L2))};
  }
  void slope_scan(int i, size_t c, bool miss_left, int last, double* out) const {
    const Node& nd = T[i]; const Cell* q = &pool[nd.hist][c * NB]; const double* x3 = &xh[i][c * NB * 3]; const double l2 = P(L2), smin = P(SLOPE_MIN); const double* t = xt[i].data();
    double cg = 0, ch = 0, cn = 0, cgx = 0, cx = 0, cxx = 0; if (miss_left) { cg = q[MISS].g; ch = q[MISS].h; cn = q[MISS].n; cgx = x3[3 * MISS]; cx = x3[3 * MISS + 1]; cxx = x3[3 * MISS + 2]; }
    for (int b = 0; b < last; b++) { cg += q[b].g; ch += q[b].h; cn += q[b].n; cgx += x3[3 * b]; cx += x3[3 * b + 1]; cxx += x3[3 * b + 2]; if (cn < smin || nd.len - cn < smin) continue;
      out[b] += slope_gain(cg, ch, cx, cxx, cgx, l2) + slope_gain(nd.G - cg, nd.H - ch, t[1] - cx, t[2] - cxx, t[0] - cgx, l2) - t[3]; }
  }
  void slope_children(int i, size_t c, Split& s) const {  // the slopes the two sides get, shrunk by their evidence
    const Node& nd = T[i]; const Cell* q = &pool[nd.hist][c * NB]; const double* x3 = &xh[i][c * NB * 3]; const double l2 = P(L2), smin = P(SLOPE_MIN); const double* t = xt[i].data(); double cg = 0, ch = 0, cn = 0, cgx = 0, cx = 0, cxx = 0;
    for (int b = 0; b < NB; b++) if (go_left(s, (u8)b)) { cg += q[b].g; ch += q[b].h; cn += q[b].n; cgx += x3[3 * b]; cx += x3[3 * b + 1]; cxx += x3[3 * b + 2]; }
    if (cn < smin || nd.len - cn < smin) return; double b0 = 0, m0 = 0, b1 = 0, m1 = 0;
    const double sl = slope_gain(cg, ch, cx, cxx, cgx, l2, &b0, &m0) + slope_gain(nd.G - cg, nd.H - ch, t[1] - cx, t[2] - cxx, t[0] - cgx, l2, &b1, &m1) - t[3]; const double f = sl > 0 ? std::max(0.0, 1 - pooled_noise(nd) / sl) : 0.0;
    s.sk = act[i]; s.sb[0] = f * b0; s.sm[0] = m0; s.sb[1] = f * b1; s.sm[1] = m1;
  }
  void give_slopes(int i, bool rebuild) {
    const Split s = T[i].s; if (s.sk < 0) return; if (lines.size() < T.size()) lines.resize(T.size()); if (act.size() < T.size()) act.resize(T.size(), -1);
    for (int side = 0; side < 2; side++) { const int c = side ? T[i].r : T[i].l; act[c] = s.sk; if (s.sb[side] == 0) continue; Node& nd = T[c]; const Line a{s.sk, s.sb[side], s.sm[side]}; lines[c].push_back(a); nslope++; nd.G = 0;
      for (int j = 0; j < nd.len; j++) { const int r = idx[nd.start + j]; g[r] += h[r] * line_x(a, r); nd.G += g[r]; } if (rebuild) { release(nd); build(nd); } }
  }
  // SLOPE_DRAW: with classes the spread of the residual follows from its mean, so pick_trend sees nothing. A tree without a candidate
  // then works with one column, drawn half by importance and half evenly (1 = classes only, 2 = every task).
  int drawn_x = -2;
  int draw_x() {
    vector<int> c; double t = 0; for (int f : cols) if (f < d && !iscat[f] && !ctr[f].empty() && nb[f] >= 3) { c.push_back(f); t += imp[f]; } if (c.empty()) return -1;
    t = std::max(t, 1e-12); double u = 2 * t * rng.u(); for (int f : c) { u -= imp[f] + t / c.size(); if (u < 0) return f; } return c.back();
  }
  int pick_trend(int i) const {  // a column whose spread of the residual grows away from its mean takes part in a product
    const Node& nd = T[i]; const int n = nd.len; if (n < 60) return -1; vector<double> e(n), u(n); double em = 0, ev = 0; for (int j = 0; j < n; j++) { const int r = idx[nd.start + j]; e[j] = g[r] * g[r] / std::max(h[r], 1e-12); em += e[j]; } em /= n; for (double& v : e) { v -= em; ev += v * v; }
    int pick = -1; double bz = 3.0;
    for (int f : cols) { if (f >= d || iscat[f] || ctr[f].empty() || nb[f] < 3) continue; double m = 0, q = 0, se = 0, ss = 0; for (int j = 0; j < n; j++) { u[j] = xk(f, idx[nd.start + j]); m += u[j]; } m /= n;
      for (int j = 0; j < n; j++) { u[j] = (u[j] - m) * (u[j] - m); q += u[j]; } q /= n; for (int j = 0; j < n; j++) { se += (u[j] - q) * e[j]; ss += (u[j] - q) * (u[j] - q); }
      const double z = se / std::sqrt(std::max(ss * ev, 1e-300)) * std::sqrt((double)n); if (z > bz) { bz = z; pick = f; } }
    return pick;
  }
  vector<vector<double>> rkc;  // normal score of each bin's rank: bounded, and the right scale when an effect is straight in the log
  void rank_centres() {
    rkc.assign(d, {}); for (int f = 0; f < d; f++) { if (iscat[f] || ctr[f].empty()) continue; const int k = nb[f]; const u8* B = &bins[(size_t)f * N]; vector<double> c(k, 0.0); double nn = 0, cum = 0; for (int i = 0; i < ntr; i++) if (B[i] != MISS) { c[B[i]]++; nn++; }
      rkc[f].assign(k, 0.0); for (int b = 0; b < k; b++) { rkc[f][b] = nn > 0 ? probit(std::min(std::max((cum + c[b] / 2) / nn, 0.5 / nn), 1 - 0.5 / nn)) : 0; cum += c[b]; } }
  }
  // Classes: the gradient of a row whose score has moved by shf[r] since the round began. The probability of its class before
  // that, p0[r], is enough, also with several classes, because the other scores stand still.
  vector<double> p0, shf, yk, ht; double cgr = 1, che = 1; bool exact = false, flat = false;
  void exact_row(int r) { const double q = 1 / (1 + (1 - p0[r]) / p0[r] * std::exp(-shf[r])); g[r] = (q - yk[r]) * cgr; (flat ? ht : h)[r] = std::max(q * (1 - q) * che, 1e-6); }
  void take_out(Node& nd, const Line& a) {  // a full line inside a node, with true second derivatives or exact gradients
    const bool ex = exact && P(GLM_EXACT) > 1; nd.G = nd.H = 0;
    for (int j = 0; j < nd.len; j++) { const int r = idx[nd.start + j]; const double e = line_x(a, r); if (ex) { shf[r] += e; exact_row(r); } else g[r] += (flat ? ht[r] : h[r]) * e; nd.G += g[r]; nd.H += h[r]; }
    release(nd); build(nd);
  }
  double line_x(const Line& a, int r) const { u8 b = bins[(size_t)a.f * N + r]; if (b != MISS) b = (u8)std::min(std::max((int)b, a.lo), a.hi); return a.b * ((b == MISS ? 0.0 : a.kind ? rkc[a.f][b] : ctr[a.f][b]) - a.mu); }
  void take_lines(int i) {
    if (!(P(NODE_LINE) > 0) || warm) return; if (lines.size() < T.size()) lines.resize(T.size()); if (act.size() < T.size()) act.resize(T.size(), -1); if (act[i] < 0 && T[i].parent >= 0) act[i] = act[T[i].parent];
    if (P(LINE_DEPTH) >= 0 && T[i].depth > P(LINE_DEPTH)) return; const int kinds = P(LINE_RANK) > 0 ? 2 : 1; if (kinds > 1 && rkc.empty()) rank_centres();
    for (int t = 0; t < (int)P(NODE_LINE); t++) {
      Node& nd = T[i]; if (nd.len < 20 || !(nd.H > 0)) return; const Cell* H0 = pool[nd.hist].data(); double best = 0; Line a{-1, 0, 0}; int seen = 0, at = 0;
      for (size_t c = 0; c < cols.size(); c++) { const int f = cols[c]; if (f >= d || iscat[f] || ctr[f].empty() || nb[f] < 3) continue; seen++; const Cell* q = H0 + c * NB;
        for (int kind = 0; kind < kinds; kind++) { const vector<double>& X = kind ? rkc[f] : ctr[f]; double sx = 0, sxx = 0, r = 0; for (int b = 0; b < nb[f]; b++) { const double x = X[b]; sx += q[b].h * x; sxx += q[b].h * x * x; r += q[b].g * x; }
          const double A = sxx - sx * sx / nd.H; r -= nd.G * sx / nd.H; if (!(A > 1e-6 * nd.H * (P(LINE_SCALE) > 0 ? 1e-3 : 1))) continue; const double pen = P(LINE_SCALE) > 0 ? P(L2) * A / nd.H : P(L2), v = r * r / (A + pen); if (v > best) { best = v; a = {f, -r / (A + pen), sx / nd.H, kind}; at = (int)c; } } }
      // LINE_STEP prices a line by where it is sought (columns and nodes of its depth); the root, asked once per tree, is cheapest.
      const double noise = pooled_noise(nd), price = noise * (2 * std::log((double)std::max(seen, 1)) + (P(LINE_STEP) > 0 ? 4 * nd.depth * std::log(2.0) : std::log((double)nd.len))); if (a.f < 0 || !(best > price)) return;
      { const Cell* q = H0 + (size_t)at * NB; const int k = nb[a.f], w = std::min(k, 8); double gg[9] = {0}, hh[9] = {0}, all = -nd.G * nd.G / nd.H; int on = 0; for (int b = 0; b < k; b++) { gg[b * w / k] += q[b].g; hh[b * w / k] += q[b].h; } gg[8] = q[MISS].g; hh[8] = q[MISS].h;
        for (int b = 0; b < 9; b++) if (hh[b] > 1e-9) { all += gg[b] * gg[b] / hh[b]; on++; } if (best - noise < P(LINE_PURE) * (all - (on - 1) * noise)) return; }
      if (P(LINE_VETO) > 0) {  // one cut of the same column explains more: a step, not a line
        const Cell* q = H0 + (size_t)at * NB; const double l2 = P(L2); double cg = q[MISS].g, ch = q[MISS].h, cut = 0; for (int b = 0; b + 1 < nb[a.f]; b++) { cg += q[b].g; ch += q[b].h; if (ch < 1e-9 || nd.H - ch < 1e-9) continue; const double rg = nd.G - cg; cut = std::max(cut, cg * cg / (ch + l2) + rg * rg / (nd.H - ch + l2)); }
        if (best < cut - nd.G * nd.G / (nd.H + l2) - 2 * noise) return; }
      if (P(LINE_STEP) > 0) a.step = true, a.b *= std::max(0.0, 1 - std::max(price, noise) / best);  // a real step, as large as its evidence
      if (P(LINE_CLIP) > 0) { const Cell* q = H0 + (size_t)at * NB; a.lo = MISS; a.hi = 0; for (int b = 0; b < nb[a.f]; b++) if (q[b].n > 0) { a.lo = std::min(a.lo, b); a.hi = b; } }
      act[i] = a.f;
      lines[i].push_back(a); nline++; imp[a.f] += best;
      if (flat || (exact && P(GLM_EXACT) > 1)) { take_out(nd, a); continue; }
      nd.G = 0; for (int j = 0; j < nd.len; j++) { const int r = idx[nd.start + j]; g[r] += h[r] * line_x(a, r); nd.G += g[r]; } release(nd); build(nd);
      if (P(OB_HONEST) > 0 || !wide_cols.empty()) for (int j = 0; j < nd.olen; j++) { const int r = oidx[nd.ostart + j]; g[r] += h[r] * line_x(a, r); }  // the held-out rows judge what the line leaves
    }
  }
  void add_lines(vector<double>& out, const vector<int>& leaf_of, double rate) {
    if (!(P(NODE_LINE) > 0) || warm) return; vector<vector<Line>> path(T.size()); for (size_t i = 0; i < T.size(); i++) if (T[i].l < 0) for (int j = (int)i; j >= 0; j = T[j].parent) if (j < (int)lines.size()) path[T[i].leaf].insert(path[T[i].leaf].end(), lines[j].begin(), lines[j].end());
    const double w = P(LINE_STEP) > 0 ? P(LINE_STEP) / rate : 1.0; for (int i = 0; i < N; i++) for (const Line& a : path[leaf_of[i]]) out[i] += (a.step ? w : 1.0) * line_x(a, i);
  }
  void grow(int m) {
    sets.clear(); lines.clear(); act.clear(); xh.clear(); xt.clear(); drawn_x = -2;
    T.clear(); T.reserve(2 * (int)P(NUM_LEAVES) + 600); Node R; R.len = m; for (int j = 0; j < m; j++) { R.G += g[idx[j]]; R.H += h[idx[j]]; }
    if (P(HONEST) > 0 || P(OB_HONEST) > 0 || !wide_cols.empty()) R.olen = (int)oidx.size();
    T.push_back(R); build(T[0]);
    if (P(SYMMETRIC) > 0 && !warm) { grow_sym(); return; }
    take_lines(0); find(T[0]); int leaves = 1; int cap = warm ? 1 : (int)P(NUM_LEAVES); vector<int> live(1, 0);
    while (leaves < cap) {
      int bi = -1; double bg = 0; for (size_t j = 0; j < live.size(); j++) if (T[live[j]].s.gain > bg) { bg = T[live[j]].s.gain; bi = (int)j; }
      if (bi < 0) break;
      int i = live[bi]; refine(vector<int>(1, i), T[i].s); split(i); leaves++; int l = T[i].l, r = T[i].r; live[bi] = l; live.push_back(r);
      if (leaves >= cap) { release(T[i]); break; }
      child_hists(i); take_lines(l); take_lines(r); find(T[l]); find(T[r]);
    }
    for (auto& nd : T) release(nd);
  }
  double pairs_ahead = 0;  // running held-out gain of the best pair split over the best split of a plain column
  double nsd = 0, top = 0;  // noise on the root of a cut's score, and the best noisy root of the level so far
  // One category subset for a whole level: categories ordered by their gradient summed over its nodes. With SYM_CAT = 2 also by
  // the gradients of the node that they divide best, and by the contrast that the best subset so far makes in every node.
  void sym_find_cat(const vector<int>& lev, size_t c, int f, int k, double base, double noise, double& best, Split& bs) {
    Cell t[NB]; std::memset((void*)t, 0, sizeof t); for (int i : lev) { const Cell* q = &pool[T[i].hist][c * NB]; for (int b = 0; b < k; b++) { t[b].g += q[b].g; t[b].h += q[b].h; t[b].n += q[b].n; } }
    int pr[NB], m = 0; double mg = min_group(f), cs = P(CAT_SMOOTH), l2 = P(L2) + P(CAT_L2); for (int b = 0; b < k; b++) if (t[b].n >= mg) pr[m++] = b;
    // The empty mask separates missing alone, then try each nonempty mask in both directions.
    bool both = false; if (P(MISS_ALONE) > 0) for (int i : lev) both |= pool[T[i].hist][c * NB + MISS].n > 0;
    if (m < 1 && !both) return;
    std::stable_sort(pr, pr + m, [&](int a, int b) { return t[a].g / (t[a].h + cs) < t[b].g / (t[b].h + cs); });
    double lb = -INF; Split ls;
    auto scan = [&]() { for (int md = 0; md <= both; md++) for (int dir = 0; dir < 2; dir++) {
      int lim = std::min(m, (int)P(CAT_MAX)), start = both && !md && !dir ? -1 : 0; double buf[NB + 1] = {}, *ac = buf + 1;
      for (size_t a = 0; a < lev.size(); a++) { const int i = lev[a]; const double wn = lw[a]; const Cell* q = &pool[T[i].hist][c * NB]; double cg = md ? 0 : q[MISS].g, ch = md ? 0 : q[MISS].h;
        for (int j = start; j < lim; j++) { if (j >= 0) { int b = dir ? pr[m - 1 - j] : pr[j]; cg += q[b].g; ch += q[b].h; } const double t_ = part(cg, ch, l2) + part(T[i].G - cg, T[i].H - ch, l2); if (P(SYM_NORM) > 0) ac[j] += wn * t_; else ac[j] += t_; } }
      for (int j = start; j < lim; j++) { double gain = ac[j] - base + noise; if (gain > lb) { lb = gain; ls = Split(); ls.gain = gain; ls.f = f; ls.cat = true; ls.nan_left = !md; for (int a = 0; a <= j; a++) { int b = dir ? pr[m - 1 - a] : pr[a]; ls.mask[b >> 6] |= 1ULL << (b & 63); } } }
    } };
    scan();
    if (P(SYM_CAT) > 1 && m > 3 && lev.size() > 1) {
      const size_t A = lev.size(); vector<double> u(A, 0.0); double key[NB];
      auto cell = [&](size_t a, int b) -> const Cell& { return pool[T[lev[a]].hist][c * NB + b]; }; auto mean = [&](size_t a) { const Node& q = T[lev[a]]; return q.H > 0 ? q.G / q.H : 0.0; };
      auto order = [&]() { double w = 0; for (double x : u) w += x * x; w /= A; if (!(w > 0)) return false;
        for (int j = 0; j < m; j++) { const int b = pr[j]; double x = 0, v = cs * w; for (size_t a = 0; a < A; a++) if (u[a] != 0) { const Cell& q = cell(a, b); x += u[a] * (q.g - q.h * mean(a)); v += u[a] * u[a] * q.h; } key[b] = v > 0 ? x / v : 0; }
        std::stable_sort(pr, pr + m, [&](int a, int b) { return key[a] < key[b]; }); return true; };
      auto contrast = [&]() { for (size_t a = 0; a < A; a++) { const Node& nd = T[lev[a]]; const Cell& q = cell(a, MISS); double G_ = ls.nan_left ? q.g : 0, H_ = ls.nan_left ? q.h : 0; for (int b = 0; b < k; b++) if (ls.mask[b >> 6] >> (b & 63) & 1) { G_ += cell(a, b).g; H_ += cell(a, b).h; }
          u[a] = H_ > 1e-9 && nd.H - H_ > 1e-9 ? G_ / (H_ + l2) - (nd.G - G_) / (nd.H - H_ + l2) : 0; } };
      if (ls.f >= 0) { contrast(); if (order()) scan(); }
      size_t at = 0; double most = -1; for (size_t a = 0; a < A; a++) { double v = 0; for (int j = 0; j < m; j++) { const Cell& q = cell(a, pr[j]); const double x = q.g - q.h * mean(a); v += x * x / (q.h + cs); } if (v > most) { most = v; at = a; } }
      std::fill(u.begin(), u.end(), 0.0); u[at] = 1; if (order()) scan(); contrast(); if (order()) scan();
    }
    take_best(ls, lb, base, best, bs);
  }
  // The best cut of a column against the best of the level so far; with SCORE_NOISE the noisy roots of the scores decide.
  void take_best(const Split& s, double gain, double base, double& best, Split& bs) {
    if (nsd > 0) { if (!(gain > 1e-12)) return; const double t = std::sqrt(gain + base) + nsd * rng.normal(); if (!(t > top)) return; top = t; } else if (!(gain > best)) return;
    best = gain; bs = s;
  }
  // Replace the shared split of a node by its own best one when that gains more than the search costs.
  // The price is the gain that a free search over C columns finds in pure noise, less what the shared
  // search of K nodes already claims; both fits come from a simulation of one node.
  void own_split(int i, int K_, int C, const Split& shared, Split& use) {
    Node& nd = T[i]; double save = pv[MIN_DATA], deep = pv[MAX_DEPTH]; pv[MIN_DATA] = P(DEV_MIN); pv[MAX_DEPTH] = -1; masked = true; find(nd); masked = false; pv[MIN_DATA] = save; pv[MAX_DEPTH] = deep;
    if (nd.len >= 2 * P(DEV_MIN)) nlev++;
    if (nd.s.f < 0) return;
    double q = 0, l2 = P(L2), sh = 0; for (int j = 0; j < nd.len; j++) { int r = idx[nd.start + j]; q += g[r] * g[r] / std::max(h[r], 1e-12); }
    size_t c = std::find(cols.begin(), cols.end(), shared.f) - cols.begin(); const Cell* H0 = &pool[nd.hist][c * NB]; double cg = 0, ch = 0; for (int b = 0; b < NB; b++) if (go_left(shared, (u8)b)) { cg += H0[b].g; ch += H0[b].h; }
    sh = part(cg, ch, l2) + part(nd.G - cg, nd.H - ch, l2) - sc(nd.G, nd.H);
    double noise = (q - nd.G * nd.G / nd.H + 20 * s2) / (nd.len - 1 + 20);
    double price = P(DEV_PRICE) * noise * std::max(claim(C, nd.len) - 1, 0.0) * (1 - std::pow((double)K_, -0.7));
    if (nd.s.gain - sh > price) { refine(vector<int>(1, i), nd.s); use = nd.s; nown++; }
  }
  // Sweep whole levels in pooled residual order. Update only the nodes touched by each level.
  void wide_split(const vector<int>& lev, double base, Split& bs) {
    const Split ordinary = bs; double threshold = -1;
    for (int f : wide_cols) {
      const int k = sizes[f]; vector<Cell> total(k), prefix(lev.size());
      vector<int> first(k, -1), next(T[0].len), node(T[0].len), order;
      for (int j = 0; j < (int)lev.size(); j++) { const Node& nd = T[lev[j]];
        for (int a = nd.start; a < nd.start + nd.len; a++) {
          int r = idx[a], b = codes[f][r]; node[a] = j; next[a] = first[b]; first[b] = a;
          total[b].g += g[r]; total[b].h += h[r]; total[b].n++;
        }
      }
      vector<double> key(k);
      for (int b = 0; b < k; b++) if (first[b] >= 0) { order.push_back(b); key[b] = -total[b].g / (total[b].h + P(CAT_SMOOTH)); }
      std::sort(order.begin(), order.end(), [&](int a, int b) { return key[a] != key[b] ? key[a] < key[b] : a < b; });
      double l2 = P(L2) + P(CAT_L2), gain = -base; vector<double> score(lev.size());
      for (size_t j = 0; j < lev.size(); j++) { const Node& nd = T[lev[j]]; gain += score[j] = lw[j] * part(nd.G, nd.H, l2); }
      double best = std::max(1e-12, bs.gain); int cut = 0, rows = 0, chosen = 0;
      for (int t = 0; t + 1 < (int)order.size(); t++) {
        for (int a = first[order[t]]; a >= 0; a = next[a]) {
          int j = node[a], r = idx[a]; const Node& nd = T[lev[j]]; Cell& z = prefix[j]; z.g += g[r]; z.h += h[r]; rows++;
          double v = lw[j] * (part(z.g, z.h, l2) + part(nd.G - z.g, nd.H - z.h, l2));
          gain += v - score[j]; score[j] = v;
        }
        if (gain > best) { best = gain; cut = t + 1; chosen = rows; }
      }
      if (!cut) continue;
      if (threshold < 0) { threshold = 0; if (ordinary.f >= 0) for (int i : lev) threshold += oob_gain(T[i], ordinary); threshold = std::max(0.0, threshold); }
      Split s; s.f = f; s.cat = true; s.gain = best; s.wide = (int)sets.size();
      sets.emplace_back(k, 2 * chosen >= T[0].len);
      for (int t = 0; t < (int)order.size(); t++) sets.back()[order[t]] = t < cut;
      double o = 0; for (int i : lev) o += oob_gain(T[i], s);
      if (o > threshold) bs = s; else sets.pop_back();
    }
  }

  // Whiten by the Cholesky factor of sum A + I, solve the symmetric 2x2 problem, then map back.
  void direction(const vector<int>& lev, int f) {
    cols.back() = f; nb[f] = 0; vector<int> pairs;
    for (int m = 0; m < M; m++) if (pjf[m].size() == 2 && !iscat[pjf[m][1]]) pairs.push_back(m);
    if (pairs.empty()) return;
    const bool control = P(DIR_LEARN) == 2;
    if (control) pairs = {pairs[extra.below((int)pairs.size())]};
    double best = -1, wx = 0, wy = 0; const float *x = nullptr, *y = nullptr;
    auto column = [&](int a) { return &S[(std::lower_bound(num.begin(), num.end(), a) - num.begin()) * N]; };
    for (int m : pairs) {
      const float *u = column(pjf[m][0]), *v = column(pjf[m][1]);
      double a = 1, b = 0, c = 1, p = 0, q = 0, t = 0;
      if (!control) for (int i : lev) {
        const Node& nd = T[i]; if (!(nd.H > 0)) continue;
        double sx = 0, sy = 0, rx = 0, ry = 0;
        for (int j = nd.start; j < nd.start + nd.len; j++) {
          int r = idx[j]; double X = u[r], Y = v[r], hx = h[r] * X, hy = h[r] * Y;
          sx += hx; sy += hy; rx += g[r] * X; ry += g[r] * Y;
          a += hx * X; b += hx * Y; c += hy * Y;
        }
        double mx = sx / nd.H, my = sy / nd.H; a -= sx * mx; b -= sx * my; c -= sy * my;
        rx -= mx * nd.G; ry -= my * nd.G; double w = 1 / (nd.H + 1);
        p += w * rx * rx; q += w * rx * ry; t += w * ry * ry;
      }
      double l = std::sqrt(a), z = b / a, h2 = std::sqrt(c - z * b);
      double A = p / a, B = (q - z * p) / (l * h2), C = (t - 2 * z * q + z * z * p) / (h2 * h2);
      double ratio = 0.5 * (A + C + std::hypot(A - C, 2 * B));
      if (ratio > best) {
        double angle = control ? 6.283185307179586 * extra.u() : 0.5 * std::atan2(2 * B, A - C);
        best = ratio; wy = std::sin(angle) / h2; wx = std::cos(angle) / l - z * wy;
        x = u; y = v; pjf[f - d] = pjf[m];
      }
    }
    if (!x) return;
    vector<float> v(N); for (int r = 0; r < N; r++) v[r] = wx * x[r] + wy * y[r];
    bin_projection(f - d, v.data(), T[0].len);
    // Reuse one histogram slot, keeping earlier levels' bins intact for prediction.
    for (int i : lev) { Node& nd = T[i]; Cell* dest = &pool[nd.hist][(cols.size() - 1) * NB]; std::fill(dest, dest + NB, Cell{});
      for (int j = nd.start; j < nd.start + nd.len; j++) { int r = idx[j]; Cell& cell = dest[bins[(size_t)f * N + r]]; cell.g += g[r]; cell.h += h[r]; cell.n++; } }
  }
  void grow_sym() {
    vector<int> lev(1, 0); int dep = (int)P(MAX_DEPTH); double l2 = P(L2);
    vector<double> acc(NB), own_(NB, 0.0), sacc(NB, 0.0); const bool norm = P(SYM_NORM) > 0, scat = P(SYM_CAT) > 0, own = P(DEV_PRICE) >= 0;
    for (int L = 0; L < dep; L++) {
      for (int i : lev) take_lines(i);
      if (dir_f >= 0) direction(lev, dir_f + L);
      int nact = 0; double sfee = 0; if (P(SLOPE_SPLIT) > 0 && P(NODE_LINE) > 0 && !warm) { if (xh.size() < T.size()) { xh.resize(T.size()); xt.resize(T.size()); } if (act.size() < T.size()) act.resize(T.size(), -1); double rows = 0;
        for (int i : lev) { if (T[i].len < 2 * P(SLOPE_MIN) || !(T[i].H > 0)) continue; const int t_ = pick_trend(i); if (t_ >= 0) act[i] = t_; if (act[i] < 0 && P(SLOPE_DRAW) > (task == 0 ? 1 : 0)) { if (drawn_x == -2) drawn_x = draw_x(); act[i] = drawn_x; } if (act[i] < 0) continue; build_x(i); nact++; sfee += pooled_noise(T[i]) * T[i].len; rows += T[i].len; }
        sfee *= P(SLOPE_FEE) / std::max(rows, 1.0); }
      skipc.assign(cols.size(), 1); int scanned = 0;
      double fee = 0; int busy = 0; if (P(GAIN_CHARGE) > 0) { double rows = 0; for (int i : lev) { busy += T[i].len > 1; fee += node_noise(T[i]) * T[i].len; rows += T[i].len; } fee *= P(GAIN_CHARGE) / std::max(rows, 1.0); }
      double best = 1e-12; Split bs, plain; bool seen_pair = false; double base = 0; top = -INF; vector<char> occ(NB, 0); lw.assign(lev.size(), 1.0); if (norm) for (size_t j = 0; j < lev.size(); j++) lw[j] = s2 / std::max(pooled_noise(T[lev[j]]), 1e-12);
      for (size_t j = 0; j < lev.size(); j++) { const Node& q = T[lev[j]]; const double t = q.H > 0 ? sc(q.G, q.H) : 0; if (norm) base += lw[j] * t; else base += t; }
      for (size_t c = 0; c < cols.size(); c++) {
        int f = cols[c], k = nb[f]; if (k < 2 && !(k == 1)) continue; if (P(COLSAMPLE_NODE) < 1 && rng.u() >= P(COLSAMPLE_NODE)) continue;
        if (f >= d && !seen_pair) { plain = bs; seen_pair = true; }
        skipc[c] = 0; scanned++;
        double noise = P(RANDOM_STRENGTH) > 0 ? P(RANDOM_STRENGTH) * s2 * rng.normal() : 0; if (f >= d) noise -= P(OB_PENALTY) * s2;
        if (fee > 0) { int occ = 0, lv = 0; for (int b = 0; b < k; b++) { double t = 0; for (int i : lev) t += pool[T[i].hist][c * NB + b].n; occ += t > 0; lv += t >= min_group(f); } noise -= fee * chance(occ, std::max(busy, 1), scat && as_set(f), lv); }
        if (scat && as_set(f)) { sym_find_cat(lev, c, f, k, base, noise, best, bs); continue; }
        bool has = false; for (int i : lev) has |= pool[T[i].hist][c * NB + MISS].n > 0;
        for (int md = 0; md < ((has && P(NAN_LEARN) > 0) ? 2 : 1); md++) {
          int last = md ? k : k - 1; std::fill(acc.begin(), acc.end(), 0.0);
          for (size_t a = 0; a < lev.size(); a++) { const int i = lev[a]; const double wn = lw[a]; const Cell* q = &pool[T[i].hist][c * NB]; double cg = md ? 0 : q[MISS].g, ch = md ? 0 : q[MISS].h;
            for (int b = 0; b < last; b++) { cg += q[b].g; ch += q[b].h; double rg = T[i].G - cg, rh = T[i].H - ch; (norm ? own_ : acc)[b] += cg * cg / (ch + l2) + rg * rg / (std::max(rh, 0.0) + l2); }
            if (norm) for (int b = 0; b < last; b++) { acc[b] += wn * own_[b]; own_[b] = 0; } }
          if (nact > 0) { std::fill(sacc.begin(), sacc.end(), 0.0); for (int i : lev) if (i < (int)xh.size() && !xh[i].empty()) slope_scan(i, c, md == 0, last, sacc.data()); }
          if (nsd > 0) {  // every cut draws its own noise; a bin without rows only repeats the cut before it
            std::fill(occ.begin(), occ.end(), 0); for (int i : lev) { const Cell* q = &pool[T[i].hist][c * NB]; for (int b = 0; b < last; b++) occ[b] |= q[b].n > 0; }
            for (int b = 0; b < last; b++) if (occ[b]) { Split s; s.f = f; s.bin = b; s.nan_left = md == 0; s.gain = acc[b] - base + noise; take_best(s, s.gain, base, best, bs); }
            continue; }
          for (int b = 0; b < last; b++) { const double sl = nact > 0 ? std::max(sacc[b] - sfee * chance(k, nact, false, 0), 0.0) : 0.0; double gain = acc[b] - base + noise + (P(SLOPE_SPLIT) == 1 ? sl : 0.0); if (gain > best) { best = gain; bs = Split(); bs.gain = gain; bs.f = f; bs.bin = b; bs.nan_left = md == 0; bs.sk = sl > 0 ? 1 : -1; } }
        }
      }
      // A pair column offers many more cuts than a plain one, so its gain in the sample flatters it. The rows this tree did not
      // sample compare the best split of either kind: for this level (1), or by a running sum over levels and rounds (2).
      if (P(OB_HONEST) > 0 && bs.f >= d && plain.f >= 0) { double o = 0; for (int i : lev) o += oob_gain(T[i], bs) - oob_gain(T[i], plain); pairs_ahead = 0.99 * pairs_ahead + o;
        nask++; if (!((P(OB_HONEST) > 1 ? pairs_ahead : o) > 0)) { nrefused++; bs = plain; } }
      if (!wide_cols.empty() && T[0].olen) wide_split(lev, base, bs);
      if (bs.f < 0) break;
      if (P(HONEST) > 0 && !(P(HONEST_PRUNE) > 0)) { double o = 0; for (int i : lev) o += oob_gain(T[i], bs); nask++; if (!(o > 0)) { nrefused++; break; } }
      counts[0]++;
      if (bs.wide >= 0) counts[3]++;
      else if (bs.cat && P(MISS_ALONE) > 0) {
        if (!(bs.mask[0] | bs.mask[1] | bs.mask[2] | bs.mask[3])) counts[1]++;
        else if (!bs.nan_left) counts[2]++;
      } else if (dir_f >= 0 && bs.f >= dir_f) counts[4]++;
      else if (bs.f == sum_f) counts[5]++;
      const bool slopes = bs.sk > 0; bs.sk = -1; refine(lev, bs); vector<Split> use(lev.size(), bs); for (auto& s : use) s.gain = bs.gain / lev.size();
      if (slopes) { nssplit++; const size_t c = std::find(cols.begin(), cols.end(), bs.f) - cols.begin(); for (size_t j = 0; j < lev.size(); j++) if (lev[j] < (int)xh.size() && !xh[lev[j]].empty()) slope_children(lev[j], c, use[j]); }
      if (own && lev.size() > 1) for (size_t j = 0; j < lev.size(); j++) own_split(lev[j], (int)lev.size(), scanned, bs, use[j]);
      vector<int> nx; for (size_t j = 0; j < lev.size(); j++) { int i = lev[j]; T[i].s = use[j]; split(i); nx.push_back(T[i].l); nx.push_back(T[i].r); }
      const bool last_lines = L + 1 == dep && P(LEAF_LINE) > 0; if (L + 1 < dep || last_lines) for (int i : lev) child_hists(i);
      for (int i : lev) { give_slopes(i, L + 1 < dep); if (i < (int)xh.size()) vector<double>().swap(xh[i]); }
      lev.swap(nx); if (last_lines) for (int i : lev) take_lines(i);
    }
    for (auto& nd : T) release(nd);
  }

  // Approximate quantile bins through a fine uniform grid over the central 99% range (train rows only).
  void bin_projection(int m, float* v, int drawn = 0) {
    static const int GC = 2048; const int B = std::min(254, (int)P(MAX_BINS)); vector<float> q; const int rows = drawn ? drawn : ntr;
    int step = std::max(1, rows / 1024);
    for (int i = (drawn ? extra : rng).below(step); i < rows; i += step) q.push_back(v[drawn ? idx[i] : i]);
    std::sort(q.begin(), q.end()); float lo = q[(size_t)(0.005 * (q.size() - 1))], hi = q[(size_t)(0.995 * (q.size() - 1))];
    u8* b = &bins[(size_t)(d + m) * N]; if (!(hi > lo) || !std::isfinite(hi - lo)) { lo = q.front(); hi = q.back(); }
    if (!(hi > lo) || !std::isfinite(hi - lo)) { std::fill(b, b + N, (u8)0); nb[d + m] = 0; std::fill(v, v + N, 0.f); return; }
    float sc_ = (GC - 1) / (hi - lo); vector<int> cell(N), cnt(GC, 0);
    for (int i = 0; i < N; i++) { float c = (v[i] - lo) * sc_; cell[i] = c > 0 ? (c < GC - 1 ? (int)c : GC - 1) : 0; }
    for (int i = 0; i < rows; i++) cnt[cell[drawn ? idx[i] : i]]++;
    vector<u8> lut(GC); double per = (double)rows / B, acc = 0; int cur = 0; for (int c = 0; c < GC; c++) { lut[c] = (u8)cur; acc += cnt[c]; if (acc >= (cur + 1) * per && cur < B - 1 && cnt[c]) cur = std::min(B - 1, std::max(cur + 1, (int)(acc / per))); }
    if (P(OB_EDGES) > 0 && *std::max_element(cnt.begin(), cnt.end()) > 4 * per) {  // too many rows in one cell of the equal-width grid
      vector<float> t; for (int c = 1; c < B; c++) t.push_back(q[(size_t)((double)c / B * (q.size() - 1))]); t.erase(std::unique(t.begin(), t.end()), t.end());
      std::fill(cnt.begin(), cnt.end(), 0); for (int i = 0; i < N; i++) { cell[i] = (int)(std::lower_bound(t.begin(), t.end(), v[i]) - t.begin()); if (!drawn && i < ntr) cnt[cell[i]]++; }
      if (drawn) for (int i = 0; i < drawn; i++) cnt[cell[idx[i]]]++;
      int id = 0; for (int c = 0; c < GC; c++) { if (c > 0 && cnt[c] > 0) id++; lut[c] = (u8)std::min(id, B - 1); }
    }
    // Compact the codes so that every bin id below nb is reachable.
    int used = -1, last = -1; for (int c = 0; c < GC; c++) { if (lut[c] != last) { last = lut[c]; used++; } lut[c] = (u8)used; }
    nb[d + m] = used + 1; for (int i = 0; i < N; i++) b[i] = lut[cell[i]];
    if (drawn) return;
    // Standardise and clip the values that linear leaves may read.
    double mu = 0, sd = 0; for (int i = 0; i < ntr; i++) mu += std::min(std::max(v[i], lo), hi); mu /= ntr; for (int i = 0; i < ntr; i++) { double t = std::min(std::max(v[i], lo), hi) - mu; sd += t * t; } sd = std::sqrt(sd / ntr); if (!(sd > 0)) sd = 1;
    for (int i = 0; i < N; i++) v[i] = (float)((std::min(std::max(v[i], lo), hi) - mu) / sd);
  }
  // Random category pairs, coded by train frequency; rare pairs share the missing bin.
  void make_cat_crosses() {
    for (int m = 0; m < MC; m++) {
      int a = cats[rng.below((int)cats.size())], c = a, guard = 0; while (c == a && guard++ < 50) c = cats[rng.below((int)cats.size())];
      const u8 *x = &bins[(size_t)a * N], *t = &bins[(size_t)c * N]; vector<int> cnt(NB * NB, 0); for (int i = 0; i < ntr; i++) cnt[x[i] * NB + t[i]]++;
      vector<int> key; for (int q = 0; q < NB * NB; q++) if (cnt[q] >= std::max(1.0, P(CAT_MIN_GROUP) / 4)) key.push_back(q);
      std::stable_sort(key.begin(), key.end(), [&](int p1, int p2) { return cnt[p1] > cnt[p2]; }); if (key.size() > 250) key.resize(250);
      vector<u8> code(NB * NB, (u8)MISS); for (size_t q = 0; q < key.size(); q++) code[key[q]] = (u8)q;
      int f = d + M + m; u8* b = &bins[(size_t)f * N]; for (int i = 0; i < N; i++) b[i] = code[x[i] * NB + t[i]];
      iscat[f] = 1; nb[f] = (int)key.size(); pjf[M + m] = {a, c};
    }
  }
  void make_projections() {
    int nn = dn; if (!M || nn < 2) return; const int ref = ntr;
    double tot = 0; vector<double> cw(nn); for (int j = 0; j < nn; j++) { cw[j] = P(OB_IMP) > 0 ? imp[num[j]] : 1.0; tot += cw[j]; }
    for (int j = 0; j < nn; j++) cw[j] = tot > 0 ? 0.5 / nn + 0.5 * cw[j] / tot : 1.0 / nn;
    for (int j = 1; j < nn; j++) cw[j] += cw[j - 1];
    // Lines use a pair up before the tree is grown, so it earns nothing by splits; OB_LINES is the part of the pool kept for such pairs.
    double bar = INF, lbar = INF; const int lkeep = (int)(P(OB_LINES) * M), keep = std::max((int)(P(OB_KEEP) * M) - lkeep, 0);
    if (lkeep > 0) { vector<double> o(pline.begin(), pline.begin() + M); std::nth_element(o.begin(), o.begin() + (lkeep - 1), o.end(), [](double a, double b) { return a > b; }); lbar = std::max(o[lkeep - 1], 1e-300); }
    if (keep > 0) { vector<double> o(pgain.begin(), pgain.begin() + M); std::nth_element(o.begin(), o.begin() + (keep - 1), o.end(), [](double a, double b) { return a > b; }); bar = std::max(o[keep - 1], 1e-300); }
    for (int m = 0; m < M; m++) {
      const double dc = P(OB_DECAY); if (pgain[m] >= bar || (pline[m] >= lbar && pline[m] * pline[m] >= P(OB_Z) * P(OB_Z) * lvar[m])) { pgain[m] *= dc; pline[m] *= dc; lvar[m] *= dc * dc; continue; }
      pgain[m] = pline[m] = lvar[m] = 0; int z = 2; while (z < (int)P(OB_NNZ) && rng.u() < 0.5) z++; z = std::min(z, nn);
      vector<int> fs; int guard = 0; while ((int)fs.size() < z && guard++ < 200) { double u = rng.u() * cw[nn - 1]; int j = (int)(std::lower_bound(cw.begin(), cw.end(), u) - cw.begin()); if (j >= nn) j = nn - 1; if (std::find(fs.begin(), fs.end(), j) == fs.end()) fs.push_back(j); }
      z = (int)fs.size(); vector<double> w(z);
      if (P(OB_WEIGHTS) == 0) for (auto& v : w) v = rng.u() < 0.5 ? -1 : 1;
      else for (auto& v : w) v = 2 * rng.u() - 1;
      if (P(OB_WEIGHTS) >= 2) {  // least-squares direction on the rows of one previous leaf (or a random subsample)
        vector<double> A(z * z, 0.0), r(z, 0.0), sm(z, 0.0); double H = 0, G = 0; int pick = prev_leaf.empty() ? -1 : prev_leaf[rng.below(ref)]; int cnt = 0;
        for (int pass = 0; pass < 2 && cnt < 30; pass++) {
          std::fill(A.begin(), A.end(), 0.0); std::fill(r.begin(), r.end(), 0.0); std::fill(sm.begin(), sm.end(), 0.0); H = G = 0; cnt = 0;
          for (int i = 0; i < ref; i++) { if (wt[i] <= 0) continue; if (pass == 0 && (pick < 0 || prev_leaf[i] != pick)) continue; if (pass == 1 && (i & 3) != (m & 3)) continue; cnt++; H += h[i]; G += g[i];
            for (int a = 0; a < z; a++) { double za = S[(size_t)fs[a] * N + i]; sm[a] += h[i] * za; r[a] -= g[i] * za; for (int b = 0; b <= a; b++) A[a * z + b] += h[i] * za * S[(size_t)fs[b] * N + i]; } }
        }
        if (H > 0) { for (int a = 0; a < z; a++) { r[a] += G * sm[a] / H; for (int b = 0; b <= a; b++) A[a * z + b] -= sm[a] * sm[b] / H; A[a * z + a] += 0.01 * H + 1e-9; }
          if (chol(A, z)) { vector<double> x(z); chol_solve(A, z, r.data(), x.data()); double mx = 0; for (double v : x) mx = std::max(mx, std::fabs(v)); if (mx > 0) for (int a = 0; a < z; a++) w[a] = x[a] / mx; } }
      }
      float* v = &Pj[(size_t)m * N]; std::fill(v, v + N, 0.f);
      int op = 0, ops = (int)P(OB_OPS); if (z >= 2) { if (ops == 1) op = rng.below(4); else if (ops == 2) op = 1 + rng.below(2); else if (ops == 3) op = 2 + rng.below(2); if (P(OB_GROUP) > 0 && !cats.empty() && rng.u() < P(OB_GROUP)) op = 4; }
      int gc = -1;
      if (op == 0) for (int a = 0; a < z; a++) { const float* s = &S[(size_t)fs[a] * N]; float wa = (float)w[a]; for (int i = 0; i < N; i++) v[i] += wa * s[i]; }
      else { const float *x = &Rw[(size_t)fs[0] * N], *t = &Rw[(size_t)fs[1] * N];
        if (op == 1) for (int i = 0; i < N; i++) v[i] = x[i] - t[i]; else if (op == 2) for (int i = 0; i < N; i++) v[i] = x[i] * t[i];
        else if (op == 3) for (int i = 0; i < N; i++) v[i] = std::fabs(t[i]) > 1e-12f ? x[i] / t[i] : 0.f;
        else { gc = cats[rng.below((int)cats.size())]; const u8* cb = &bins[(size_t)gc * N]; double sum[NB] = {0}, cn[NB] = {0}, all = 0; for (int i = 0; i < ntr; i++) { sum[cb[i]] += x[i]; cn[cb[i]] += 1; all += x[i]; } all /= ntr;
          for (int c = 0; c < NB; c++) sum[c] = (sum[c] + 5 * all) / (cn[c] + 5); for (int i = 0; i < N; i++) v[i] = x[i] - (float)sum[cb[i]]; }
        fs.resize(op == 4 ? 1 : 2); }
      bin_projection(m, v);
      if (P(OB_NAN) > 0) for (int a : fs) { const u8* pb = &bins[(size_t)num[a] * N]; u8* b = &bins[(size_t)(d + m) * N]; for (int i = 0; i < N; i++) if (pb[i] == MISS) b[i] = MISS; }
      pjf[m].clear(); for (int a : fs) pjf[m].push_back(num[a]); if (gc >= 0) pjf[m].push_back(gc);
    }
  }

  // Ridge leaf over the listed representation columns; writes per-row outputs.
  void fit_leaf_linear(const Node& nd, const vector<int>& fs, double shrink_mean, vector<double>& out, const vector<int>& leaf_of, const vector<int>& rows_other, const vector<int>& more, double wmore) {
    int z = (int)fs.size(), n = nd.len; const int* ix = &idx[nd.start]; double G = nd.G, H = nd.H; const int nin = n; vector<int> all;
    if (!more.empty()) { all.assign(ix, ix + n); all.insert(all.end(), more.begin(), more.end()); ix = all.data(); n = (int)all.size(); for (int q : more) { G += wmore * g[q]; H += wmore * h[q]; } }
    auto col = [&](int f) { return f < dn ? &(warm && !Sb.empty() ? Sb : S)[(size_t)f * N] : &Pj[(size_t)(f - dn) * N]; };
    vector<const float*> C(z); for (int a = 0; a < z; a++) C[a] = col(fs[a]);
    vector<double> A(z * z, 0.0), r(z, 0.0), mu(z, 0.0), lo(z, INF), hi(z, -INF), sd(z, 1.0); double tt = 0;
    vector<double> row(z);
    for (int i = 0; i < n; i++) { int q = ix[i]; double sw = i < nin ? 1.0 : wmore, hi_ = sw * h[q], gi = sw * g[q]; tt += gi * gi / std::max(hi_, 1e-12);
      for (int a = 0; a < z; a++) { double v = C[a][q]; row[a] = v; mu[a] += hi_ * v; r[a] -= gi * v; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; }
      for (int a = 0; a < z; a++) { double t = hi_ * row[a]; double* Aa = &A[a * z]; for (int b = 0; b <= a; b++) Aa[b] += t * row[b]; } }
    double tm = -G / H; tt -= G * G / H;
    for (int a = 0; a < z; a++) { r[a] -= tm * mu[a]; mu[a] /= H; for (int b = 0; b <= a; b++) A[a * z + b] -= H * mu[a] * mu[b]; }
    // Within-leaf scaling makes the penalty comparable across columns.
    if (LSC() > 0) { for (int a = 0; a < z; a++) { double v = A[a * z + a] / H; sd[a] = v > 1e-10 ? std::sqrt(v) : 0; }
      for (int a = 0; a < z; a++) { double ia = sd[a] > 0 ? 1 / sd[a] : 0; r[a] *= ia; for (int b = 0; b <= a; b++) A[a * z + b] *= ia * (sd[b] > 0 ? 1 / sd[b] : 0); if (sd[a] == 0) A[a * z + a] = 0; } }
    vector<double> w(z, 0.0), bestw(z, 0.0), L; double lam = P(L2_LIN), bestlam = -1; bool ok = false;
    if (LSE() > 0) {  // choose the penalty (or the constant) by generalised cross-validation
      double en = n; double bestc = tt / en / std::pow(1 - 1 / en, 2) ; bestc *= (1 - P(LIN_MARGIN));
      static const double mult[5] = {0.01, 0.1, 1, 10, 100}; double unit = LSC() > 0 ? H / n : 1.0;
      for (double m : mult) { double l = lam * m * unit * (LSC() > 0 ? z : 1); L = A; for (int a = 0; a < z; a++) L[a * z + a] += l + 1e-9; if (!chol(L, z)) continue; chol_solve(L, z, r.data(), w.data());
        double wr = 0, wAw = 0; for (int a = 0; a < z; a++) { wr += w[a] * r[a]; double t = 0; for (int b = 0; b < z; b++) t += (b <= a ? A[a * z + b] : A[b * z + a]) * w[b]; wAw += w[a] * t; }
        // trace((A+l)^-1) = ||L^-1||_F^2
        double tr = 0; vector<double> e(z); for (int c = 0; c < z; c++) { for (int i = c; i < z; i++) { double t = i == c ? 1.0 : 0.0; for (int k = c; k < i; k++) t -= L[i * z + k] * e[k]; e[i] = t / L[i * z + i]; tr += e[i] * e[i]; } }
        double df = 1 + z - (l + 1e-9) * tr; if (df >= en - 1) continue; double c = (tt - 2 * wr + wAw) / en / std::pow(1 - df / en, 2);
        if (c < bestc) { bestc = c; bestw = w; bestlam = l; ok = true; } }
      w = bestw;
    } else { L = A; for (int a = 0; a < z; a++) L[a * z + a] += lam + 1e-9; ok = chol(L, z); if (ok) chol_solve(L, z, r.data(), w.data()); bestlam = lam; }
    if (!ok) std::fill(w.begin(), w.end(), 0.0);
    double lr = P(LIN_SHRINK); vector<double> wr(z); double b0 = shrink_mean; for (int a = 0; a < z; a++) { wr[a] = lr * w[a] * (LSC() > 0 ? (sd[a] > 0 ? 1 / sd[a] : 0) : 1); b0 -= wr[a] * mu[a]; }
    int id = nd.leaf; 
    for (int i = 0; i < n; i++) { int q = ix[i]; double v = b0; for (int a = 0; a < z; a++) v += wr[a] * C[a][q]; out[q] = v; }
    if (P(LOO) > 0) loo_linear(nd, C, mu, sd, A, bestlam, ok, out);
    for (int q : rows_other) if (leaf_of[q] == id) { double v = b0; for (int a = 0; a < z; a++) v += wr[a] * std::min(std::max((double)C[a][q], lo[a]), hi[a]); out[q] = v; }
  }
  void loo_linear(const Node& nd, const vector<const float*>& C, const vector<double>& mu, const vector<double>& sd, const vector<double>& A, double lam, bool ok, vector<double>& out) {
    int z = (int)C.size(), n = nd.len; const int* ix = &idx[nd.start]; vector<double> L = A; bool good = ok; if (good) { for (int a = 0; a < z; a++) L[a * z + a] += lam + 1e-9; good = chol(L, z); }
    vector<double> e(z); for (int i = 0; i < n; i++) { int q = ix[i]; double lev = 1 / (nd.H + P(L2)); if (good) for (int a = 0; a < z; a++) { double t = (C[a][q] - mu[a]) * (LSC() > 0 ? (sd[a] > 0 ? 1 / sd[a] : 0) : 1); for (int k = 0; k < a; k++) t -= L[a * z + k] * e[k]; e[a] = t / L[a * z + a]; lev += e[a] * e[a]; }
      lev = std::min(lev * h[q], 0.95); double t = -g[q] / std::max(h[q], 1e-12); double loo = t - (t - out[q]) / (1 - lev); out[q] += P(LOO) * (loo - out[q]); }
  }

  // Limit the pull of outliers on the structure of a regression tree; leaf values still use the true gradients.
  void clip_gradients(int cnt) {
    vector<double> a(cnt); double mean = 0; for (int i = 0; i < cnt; i++) { a[i] = std::fabs(g[idx[i]]); mean += a[i] / cnt; }
    std::nth_element(a.begin(), a.begin() + cnt / 2, a.end()); const double lim = P(CLIP) * std::max(a[cnt / 2] / 0.6745, 0.5 * mean); for (double& v : g) v = std::min(std::max(v, -lim), lim);
  }
  // Boost again on random old trees: their leaf values are recomputed on today's gradients, no split is searched.
  int recycle(vector<vector<double>>& F, const vector<vector<uint16_t>>& old, const vector<int>& oldn, int KK, double lr, const double* y, double ymu, double ysd) {
    const int have = (int)old.size() / KK - (int)P(RECYCLE_LAG); if (have <= 0) return 0;
    for (int r = 0; r < (int)P(RECYCLE); r++) { const int t = rng.below(have);
      for (int k = 0; k < KK; k++) { const vector<uint16_t>& lf = old[(size_t)t * KK + k]; vector<double> G(oldn[(size_t)t * KK + k], 0.0), H(G);
        for (int i = 0; i < ntr; i++) { if (P(SUBSAMPLE) < 1 && rng.u() >= P(SUBSAMPLE)) continue; double q, gi, hi;
          if (task == 0) { gi = F[0][i] - (y[i] - ymu) / ysd; hi = 1; } else if (task == 1) { q = 1 / (1 + std::exp(-F[0][i])); gi = q - y[i]; hi = std::max(q * (1 - q), 1e-6); }
          else { double mx = -INF, s = 0; for (int c = 0; c < K; c++) mx = std::max(mx, F[c][i]); for (int c = 0; c < K; c++) s += std::exp(F[c][i] - mx); q = std::exp(F[k][i] - mx) / s; const double c = (double)K / (K - 1); gi = (q - ((int)y[i] == k)) * c; hi = std::max(q * (1 - q) * c, 1e-6); }
          G[lf[i]] += gi; H[lf[i]] += hi; }
        for (size_t l = 0; l < G.size(); l++) G[l] = H[l] > 0 ? -lr * G[l] / (H[l] + P(L2)) : 0; for (int i = 0; i < N; i++) F[k][i] += G[lf[i]]; } }
    return (int)P(RECYCLE);
  }
  // Bend a grown tree. Every numeric node routes a row to the left with share sigmoid((cut - bin) / width); a few damped
  // Gauss-Newton steps move the cut and the width of each node, leaf values follow in closed form. A width near zero is
  // today's hard split, a very large one makes the node vanish, so the shape of the tree itself is learned.
  vector<float> sW, sU, slut; vector<double> sc_, sl_; vector<char> bend; double nbend = 0, nsharp = 0, ngone = 0, nsoft = 0, ntree = 0, crh = 0, crs = 0;
  void share(int j) {
    const Split& s = T[j].s; float* q = &slut[(size_t)j * NB]; if (!bend[j]) { for (int b = 0; b < NB; b++) q[b] = go_left(s, (u8)b) ? 1.f : 0.f; return; }
    const double w = std::exp(-sl_[j]); for (int b = 0; b < NB; b++) q[b] = (float)(1 / (1 + std::exp(-(sc_[j] - b) * w))); q[MISS] = s.nan_left ? 1.f : 0.f;
  }
  void spread(const int* rows, int n) {  // weight of every row in every node
    std::fill(sW.begin(), sW.begin() + n, 1.f);
    for (size_t j = 0; j < T.size(); j++) if (T[j].l >= 0) { const float *w = &sW[j * n], *q = &slut[j * NB]; float *a = &sW[(size_t)T[j].l * n], *c = &sW[(size_t)T[j].r * n]; const u8* B = &bins[(size_t)T[j].s.f * N];
      for (int i = 0; i < n; i++) { a[i] = w[i] * q[B[rows ? rows[i] : i]]; c[i] = w[i] - a[i]; } }
  }
  // A row belongs to several leaves, so their values are solved together: a few conjugate-gradient steps from the
  // leaf-wise solution (stopping early also keeps nearly equal leaves from drifting apart).
  void joint_leaves(int cnt, vector<double>& v, double l2) {
    const int I = (int)P(SOFT_CG); if (I < 1) return; vector<int> lf; for (int j = 0; j < (int)T.size(); j++) if (T[j].l < 0) lf.push_back(j); const int L = (int)lf.size();
    vector<double> t(cnt), D(L, l2), r(L), z(L), p_(L), q(L);
    auto fwd = [&](auto val) { std::fill(t.begin(), t.end(), 0.0); for (int a = 0; a < L; a++) { const float* w = &sW[(size_t)lf[a] * cnt]; const double x = val(a); for (int i = 0; i < cnt; i++) t[i] += w[i] * x; } };
    fwd([&](int a) { return v[lf[a]]; }); for (int i = 0; i < cnt; i++) t[i] = g[idx[i]] + h[idx[i]] * t[i];
    double rz = 0; for (int a = 0; a < L; a++) { const float* w = &sW[(size_t)lf[a] * cnt]; double s = 0, d2 = 0; for (int i = 0; i < cnt; i++) { s += w[i] * t[i]; d2 += w[i] * w[i] * h[idx[i]]; } D[a] += d2; r[a] = -s - l2 * v[lf[a]]; p_[a] = z[a] = r[a] / D[a]; rz += r[a] * z[a]; }
    for (int k = 0; k < I && rz > 1e-14; k++) {
      fwd([&](int a) { return p_[a]; }); for (int i = 0; i < cnt; i++) t[i] *= h[idx[i]]; double pq = 0;
      for (int a = 0; a < L; a++) { const float* w = &sW[(size_t)lf[a] * cnt]; double s = 0; for (int i = 0; i < cnt; i++) s += w[i] * t[i]; q[a] = s + l2 * p_[a]; pq += p_[a] * q[a]; }
      if (!(pq > 0)) break; const double al = rz / pq; double rn = 0; for (int a = 0; a < L; a++) { v[lf[a]] += al * p_[a]; r[a] -= al * q[a]; z[a] = r[a] / D[a]; rn += r[a] * z[a]; }
      const double be = rn / rz; rz = rn; for (int a = 0; a < L; a++) p_[a] = z[a] + be * p_[a]; }
  }
  void bend_tree(int cnt, vector<double>& out, const vector<int>& other) {
    const int m = (int)T.size(), K_ = (int)P(SOFT_TUNE); if (m < 3) return; const double l2 = P(L2);
    slut.resize((size_t)m * NB); sc_.assign(m, 0); sl_.assign(m, 0); bend.assign(m, 0); sW.resize((size_t)m * N); sU.resize((size_t)m * cnt); vector<double> v(m, 0.0), o(cnt), start(m, 0.0);
    for (int j = 0; j < m; j++) if (T[j].l >= 0) { const Split& s = T[j].s; const int k = nb[s.f]; bend[j] = !s.cat && !iscat[s.f] && k >= 8; sc_[j] = s.bin + 0.5; sl_[j] = start[j] = std::log(std::max(P(SOFT) * k, 0.15)); share(j); }
    for (int t = 0; ; t++) {
      spread(idx.data(), cnt);
      for (int j = 0; j < m; j++) if (T[j].l < 0) { const float* w = &sW[(size_t)j * cnt]; double G = 0, H = 0; for (int i = 0; i < cnt; i++) { G += w[i] * g[idx[i]]; H += w[i] * h[idx[i]]; } v[j] = H > 1e-9 ? -G / (H + l2) : 0; }
      joint_leaves(cnt, v, l2);
      if (t == K_) break;
      for (int j = m - 1; j >= 0; j--) { float* u = &sU[(size_t)j * cnt]; if (T[j].l < 0) { std::fill(u, u + cnt, (float)v[j]); continue; }
        const float *a = &sU[(size_t)T[j].l * cnt], *c = &sU[(size_t)T[j].r * cnt], *q = &slut[(size_t)j * NB]; const u8* B = &bins[(size_t)T[j].s.f * N]; for (int i = 0; i < cnt; i++) u[i] = c[i] + q[B[idx[i]]] * (a[i] - c[i]); }
      for (int i = 0; i < cnt; i++) o[i] = g[idx[i]] + h[idx[i]] * sU[i];
      for (int j = 0; j < m; j++) if (T[j].l >= 0 && bend[j]) {
        double A[NB] = {0}, C[NB] = {0}; const float *a = &sU[(size_t)T[j].l * cnt], *c = &sU[(size_t)T[j].r * cnt], *w = &sW[(size_t)j * cnt]; const u8* B = &bins[(size_t)T[j].s.f * N];
        for (int i = 0; i < cnt; i++) { const double q = w[i] * (a[i] - c[i]); const u8 b = B[idx[i]]; A[b] += o[i] * q; C[b] += h[idx[i]] * q * q; }
        const double wd = std::exp(sl_[j]); double g1 = 0, g2 = 0, h11 = 0, h12 = 0, h22 = 0; const int k = nb[T[j].s.f];
        for (int b = 0; b < k; b++) { const double q = slut[(size_t)j * NB + b], d = q * (1 - q), z = (sc_[j] - b) / wd, d1 = d, d2 = -z * d; g1 += A[b] * d1; g2 += A[b] * d2; h11 += C[b] * d1 * d1; h12 += C[b] * d1 * d2; h22 += C[b] * d2 * d2; }
        h11 = h11 * 1.1 + l2 * s2 + 1e-12; h22 = h22 * 1.1 + l2 * s2 + 1e-12; g2 += l2 * s2 * (sl_[j] - start[j]);  // the cut moves in units of the width
        const double det = h11 * h22 - h12 * h12; if (!(det > 0)) continue; const double e1 = -(h22 * g1 - h12 * g2) / det, e2 = -(h11 * g2 - h12 * g1) / det;
        sc_[j] = std::min(std::max(sc_[j] + 0.5 * wd * std::min(std::max(e1, -2.0), 2.0), 0.0), (double)k); sl_[j] = std::min(std::max(sl_[j] + 0.5 * std::min(std::max(e2, -1.5), 1.5), std::log(0.15)), std::log(2.0 * k)); }
      for (int j = 0; j < m; j++) if (T[j].l >= 0 && bend[j]) share(j);
    }
    spread(nullptr, N); vector<double> soft(N, 0.0); for (int j = 0; j < m; j++) if (T[j].l < 0) { const float* w = &sW[(size_t)j * N]; for (int i = 0; i < N; i++) soft[i] += w[i] * v[j]; }
    ntree++; bool use = true;
    if (P(SOFT_AUTO) > 0) {  // the rows outside the sample keep a running score of the hard and the bent version
      crh *= 0.97; crs *= 0.97; for (int q : other) { if (q >= ntr) break; crh += g[q] * out[q] + 0.5 * h[q] * out[q] * out[q]; crs += g[q] * soft[q] + 0.5 * h[q] * soft[q] * soft[q]; } use = crs < crh; }
    if (!use) return;
    nsoft++; out.swap(soft); for (int j = 0; j < m; j++) if (T[j].l >= 0 && bend[j]) { nbend++; nsharp += sl_[j] < std::log(0.5); ngone += sl_[j] > std::log(0.5 * nb[T[j].s.f]); }
  }
  // Step of a linear round: the share of the fit that lowers the loss most on rows it did not see.
  double shift_loss(const vector<vector<double>>& F, int k, const vector<double>& out, double a, const vector<int>& rows, const double* y, double ymu, double ysd) const {
    double s = 0;
    for (int q : rows) { if (q >= ntr) break; double f = F[k][q] + a * out[q];
      if (task == 0) { double e = f - (y[q] - ymu) / ysd; s += e * e; } else if (task == 1) s += std::log1p(std::exp(-std::fabs(f))) + (f > 0 ? (1 - y[q]) * f : -y[q] * f);
      else { double mx = f, t = 0; for (int c = 0; c < K; c++) if (c != k) mx = std::max(mx, F[c][q]); for (int c = 0; c < K; c++) t += std::exp((c == k ? f : F[c][q]) - mx); int c = (int)y[q]; s -= (c == k ? f : F[c][q]) - mx - std::log(t); } }
    return s;
  }
  double linear_step(const vector<vector<double>>& F, int k, const vector<double>& out, const vector<int>& rows, const double* y, double ymu, double ysd) const {
    static const double step[5] = {0, 0.125, 0.25, 0.5, 1}; double best = INF, pick = 1;
    for (double a : step) { double s = 0;
      for (int q : rows) { if (q >= ntr) break; double f = F[k][q] + a * out[q];
        if (task == 0) { double e = f - (y[q] - ymu) / ysd; s += e * e; } else if (task == 1) s += std::log1p(std::exp(-std::fabs(f))) + (f > 0 ? (1 - y[q]) * f : -y[q] * f);
        else { double mx = f, t = 0; for (int c = 0; c < K; c++) if (c != k) mx = std::max(mx, F[c][q]); for (int c = 0; c < K; c++) t += std::exp((c == k ? f : F[c][q]) - mx); int c = (int)y[q]; s -= (c == k ? f : F[c][q]) - mx - std::log(t); } }
      if (s < best) { best = s; pick = a; } }
    return pick;
  }

  // Component-wise linear boosting next to the trees. Before a tree is grown, the single column whose straight line lowers
  // the loss most gets a small step, up to GLM times; the tree then only sees what is left. A line is a function of the
  // column's bin (mean standardised value, or rank score), so trees can take back any part of it. The step is kept only if
  // the full line also lowers the loss on the training rows outside the sample. With GLM_PURE the line must also carry that
  // share of everything the column explains on its own (eight groups of its bins, less what they explain by luck):
  // a bent or stepped effect is left to the trees. With GLM_FULL the tree is grown on what remains after the whole line,
  // not only after the small step that is added to the model, so it never chases a straight effect.
  vector<float> Zb; double nglm = 0, aglm = 0;
  void glm_basis() {
    const int two = P(GLM_RANK) > 0 ? 2 : 1; Zb.assign((size_t)two * dn * N, 0.f);
    for (int j = 0; j < dn; j++) { const int f = num[j], k = nb[f]; const u8* B = &bins[(size_t)f * N]; vector<double> c(k, 0.0), r(k, 0.0); double nn = 0, cum = 0; for (int i = 0; i < ntr; i++) if (B[i] != MISS) { c[B[i]]++; nn++; }
      for (int b = 0; b < k; b++) { r[b] = nn > 0 ? probit(std::min(std::max((cum + c[b] / 2) / nn, 0.5 / nn), 1 - 0.5 / nn)) : 0; cum += c[b]; }
      for (int i = 0; i < N; i++) if (B[i] != MISS) { Zb[(size_t)j * N + i] = (float)std::min(std::max(ctr[f][B[i]], -5.0), 5.0); if (two > 1) Zb[(size_t)(dn + j) * N + i] = (float)r[B[i]]; } }
  }
  void glm_round(vector<double>& Fk, int cnt, const vector<int>& other, double rate) {
    vector<double> sum(sum_f >= 0 ? N : 0); vector<int> sources;
    const int base = (int)(Zb.size() / N), cand = base + (P(GLM_PAIRS) > 0 ? M : 0); const double l2 = P(L2); double H = 0; for (int i = 0; i < cnt; i++) H += h[idx[i]];
    vector<double> mu(cand), A(cand); vector<char> out(cand, 0); auto col = [&](int c) { return c < base ? &Zb[(size_t)c * N] : &Pj[(size_t)(c - base) * N]; }; auto cut = [](float x) { return std::min(std::max((double)x, -5.0), 5.0); };
    for (int c = 0; c < cand; c++) { const float* z = col(c); double a = 0, q = 0; for (int i = 0; i < cnt; i++) { const double x = cut(z[idx[i]]), w = h[idx[i]]; a += w * x; q += w * x * x; } mu[c] = a / H; A[c] = q - a * a / H; if (!(A[c] > 1e-6 * H)) out[c] = 1; }
    vector<int> live(cand); std::iota(live.begin(), live.end(), 0); vector<double> score(cand, 0.0);  // the first step looks at all columns, later ones at its best 32
    for (int s = 0; s < (int)P(GLM); s++) {
      double best = 0, slope = 0; int pick = -1; double G = 0; for (int i = 0; i < cnt; i++) G += g[idx[i]];
      for (int c : live) { if (out[c]) continue; const float* z = col(c); double r = 0; for (int i = 0; i < cnt; i++) r += g[idx[i]] * cut(z[idx[i]]); r -= G * mu[c]; const double v = score[c] = r * r / (A[c] + l2); if (v > best) { best = v; pick = c; slope = -r / (A[c] + l2); } }
      if (s == 0 && cand > 32) { std::partial_sort(live.begin(), live.begin() + 32, live.end(), [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); }); live.resize(32); }
      if (pick < 0 || (P(GLM_PRICE) > 0 && best < P(GLM_PRICE) * s2 * 2 * std::log((double)std::max(cand, 2)))) break; const float* z = col(pick); nglm++;
      if (P(GLM_PURE) > 0) { const int f = pick < base ? num[pick % dn] : d + pick - base, k = std::max(nb[f], 1), w = std::min(k, 8); const u8* B = &bins[(size_t)f * N]; double gg[9] = {0}, hh[9] = {0}, all = -G * G / H; int on = 0;
        for (int i = 0; i < cnt; i++) { const u8 b = B[idx[i]]; const int q = b == MISS ? 8 : b * w / k; gg[q] += g[idx[i]]; hh[q] += h[idx[i]]; } for (int q = 0; q < 9; q++) if (hh[q] > 1e-9) { all += gg[q] * gg[q] / hh[q]; on++; }
        if (best - s2 < P(GLM_PURE) * (all - (on - 1) * s2)) { out[pick] = 1; continue; } }
      double t = 0, tv = 0; for (int q : other) { if (q >= ntr) break; const double e = slope * (cut(z[q]) - mu[pick]), u = g[q] * e + 0.5 * h[q] * e * e; t += u; tv += u * u; } if (!(t < 0)) { out[pick] = 1; continue; }
      // Accumulate accepted unshrunk lines, counting rank and pair inputs by original column.
      if (sum_f >= 0) {
        if (pick < base) sources.push_back(num[pick % dn]);
        else for (int f : pjf[pick - base]) if (std::binary_search(num.begin(), num.end(), f)) sources.push_back(f);
        double b = P(LINE_SUM) == 2 && extra.u() < 0.5 ? -slope : slope;
        for (int i = 0; i < N; i++) sum[i] += b * (cut(z[i]) - mu[pick]);
      }
      if (pick >= base) pline[pick - base] -= t, lvar[pick - base] += tv;  // gain of the full line on the rows outside the sample
      if (P(GLM_IMP) > 0) { if (pick < base) imp[num[pick % dn]] += best; else for (int q : pjf[pick - base]) imp[q] += best / pjf[pick - base].size(); }
      if (exact) { const double u = P(GLM_FULL) > 0 ? slope : rate * slope; for (int i = 0; i < ntr; i++) shf[i] += u * (cut(z[i]) - mu[pick]); }
      aglm++; for (int i = 0; i < N; i++) { const double e = rate * slope * (cut(z[i]) - mu[pick]); Fk[i] += e; if (i < ntr) g[i] += h[i] * (P(GLM_FULL) > 0 ? e / rate : e); } }
    if (sum_f >= 0) {
      std::sort(sources.begin(), sources.end()); sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
      if (sources.size() >= 3) { vector<float> v(sum.begin(), sum.end()); pjf[sum_f - d] = sources;
        bin_projection(sum_f - d, v.data(), cnt); if (nb[sum_f]) cols.push_back(sum_f); }
    }
    if (exact) for (int i = 0; i < ntr; i++) exact_row(i);
  }
  // One-column curves and category levels in the linear rounds. Same loop as glm_round, but a column offers besides its line
  //   GLM_HINGE hinges max(0, r - c) on its rank score r, knots at the quantiles: singly (GLM_CURVE 0), or line plus all
  //   hinges as one ridge step that competes with the plain line (1) or replaces it (2);
  //   GLM_CAT: the mean of the gradient per level of a categorical column, shrunk by CAT_SMOOTH rows.
  // Candidates are ranked by gain minus GLM_FEE noise units per effective parameter. Everything is a table over the bins of
  // a column, so trees can undo any part of it; rows without a value get no effect. GLM_PURE asks the whole curve for its
  // share, GLM_CUT > 0 refuses a curve that one cut of the column beats (that many noise units are the price of the search).
  static const int QC = 12; vector<double> Cb; vector<int> qn; double ncur = 0, ncat = 0;
  // Line (bin mean, clipped), rank score and hinges of column f per bin, into V; returns how many there are.
  int curve_table(int f, const vector<double>& mean, double* V) {
    const int k = nb[f], Q = 2 + (k >= 4 ? std::min({(int)P(GLM_HINGE), QC - 2, k - 2}) : 0); const u8* B = &bins[(size_t)f * N]; vector<double> c(k, 0.0); double nn = 0, cum = 0; for (int i = 0; i < ntr; i++) if (B[i] != MISS) { c[B[i]]++; nn++; }
    for (int b = 0; b < k; b++) { const double r = nn > 0 ? probit(std::min(std::max((cum + c[b] / 2) / nn, 0.5 / nn), 1 - 0.5 / nn)) : 0; cum += c[b]; V[b] = std::min(std::max(mean[b], -5.0), 5.0); V[NB + b] = r; for (int q = 2; q < Q; q++) V[q * NB + b] = std::max(0.0, r - knot[Q][q]); } return Q;
  }
  double knot[QC + 1][QC]; vector<double> duel;  // per class and column: loss of its curves, of the best cut and of 8 steps on rows outside the samples so far
  void curve_round(vector<double>& Fk, int cnt, const vector<int>& other, double rate, int cls) {
    const int nc = P(GLM_CAT) > 0 ? (int)cats.size() : 0, np = P(GLM_PAIRS) > 0 ? M : 0, cand = dn + nc + np, mode = (int)P(GLM_CURVE); const double l2 = P(L2), fee = P(GLM_FEE) * s2; const bool pc = P(GLM_PAIRS) > 1; const int own = dn + nc; auto table = [&](int c) { return &Cb[(size_t)(c < dn ? c : c - nc) * QC * NB]; };
    if (Cb.empty()) { for (int Q = 3; Q <= QC; Q++) for (int q = 2; q < Q; q++) knot[Q][q] = probit((q - 1.0) / (Q - 1.0)); Cb.assign((size_t)(dn + (pc ? M : 0)) * QC * NB, 0.0); qn.assign(dn + M, 0); for (int j = 0; j < dn; j++) qn[j] = curve_table(num[j], ctr[num[j]], table(j)); }
    if (pc) for (int m = 0; m < np; m++) { const int f = d + m, k = nb[f]; if (k < 2) continue; vector<double> t(k, 0.0), c(k, 0.0); const u8* B = &bins[(size_t)f * N]; const float* z = &Pj[(size_t)m * N]; for (int i = 0; i < ntr; i++) if (B[i] != MISS) { t[B[i]] += z[i]; c[B[i]]++; } for (int b = 0; b < k; b++) if (c[b] > 0) t[b] /= c[b]; qn[dn + m] = curve_table(f, t, table(own + m)); }
    struct Col { double H = 0; vector<double> hb, mu, A, L, lam; double edf = 0; bool dead = false; }; vector<Col> C(cand); double H = 0; for (int i = 0; i < cnt; i++) H += h[idx[i]]; const double unit = H / cnt;
    auto cut = [](float x) { return std::min(std::max((double)x, -5.0), 5.0); }; auto field = [&](int c) { return c < dn ? num[c] : c < dn + nc ? cats[c - dn] : d + c - dn - nc; };
    for (int c = 0; c < cand; c++) { Col& a = C[c]; const int f = field(c), k = nb[f]; if (k < 2) { a.dead = true; continue; } const u8* B = &bins[(size_t)f * N];
      if (c >= own && !pc) { const float* z = &Pj[(size_t)(c - dn - nc) * N]; double s = 0, q = 0; for (int i = 0; i < cnt; i++) { const double x = cut(z[idx[i]]), w = h[idx[i]]; s += w * x; q += w * x * x; } a.H = H; a.mu = {s / H}; a.A = {q - s * s / H}; a.dead = !(a.A[0] > 1e-6 * H); continue; }
      a.hb.assign(NB, 0.0); for (int i = 0; i < cnt; i++) a.hb[B[idx[i]]] += h[idx[i]]; for (int b = 0; b < k; b++) a.H += a.hb[b]; if (!(a.H > 1e-6 * H)) { a.dead = true; continue; }
      if (c >= dn && c < own) { const double sm = P(CAT_SMOOTH) * unit; for (int b = 0; b < k; b++) a.edf += a.hb[b] / (a.hb[b] + sm); a.edf = std::max(a.edf - 1, 0.5); continue; }
      const int Q = qn[c < dn ? c : c - nc]; const double* V = table(c); a.mu.assign(Q, 0.0); a.A.assign(Q * Q, 0.0);
      for (int q = 0; q < Q; q++) { for (int b = 0; b < k; b++) a.mu[q] += a.hb[b] * V[q * NB + b]; a.mu[q] /= a.H; for (int p2 = 0; p2 <= q; p2++) { double t = 0; for (int b = 0; b < k; b++) t += a.hb[b] * V[q * NB + b] * V[p2 * NB + b]; a.A[q * Q + p2] = a.A[p2 * Q + q] = t - a.H * a.mu[q] * a.mu[p2]; } }
      a.dead = !(a.A[Q + 1] > 1e-6 * H);
      if (Q > 2 && !a.dead) { const int z = Q - 1; a.L.assign(z * z, 0.0); for (int q = 0; q < z; q++) { for (int p2 = 0; p2 <= q; p2++) a.L[q * z + p2] = a.A[(q + 1) * Q + p2 + 1]; a.L[q * z + q] += l2 + (q > 0 ? P(GLM_BEND) * a.H : 0.0) + 1e-9 * a.H; }
        if (!chol(a.L, z)) a.L.clear(); else { vector<double> e(z), x(z); for (int q = 0; q < z; q++) { for (int p2 = 0; p2 < z; p2++) e[p2] = a.A[(p2 + 1) * Q + q + 1]; chol_solve(a.L, z, e.data(), x.data()); a.edf += x[q]; } } } }
    vector<int> live(cand); std::iota(live.begin(), live.end(), 0); vector<double> score(cand, -INF), gb(NB), eff(NB), ge(NB), w(QC), r(QC);
    for (int s = 0; s < (int)P(GLM); s++) {
      double best = 0, gain = 0, df = 1, slope = 0; int pick = -1, kind = 0; double G = 0; for (int i = 0; i < cnt; i++) G += g[idx[i]]; double curve = 0, one = 0;
      for (int c : live) { Col& a = C[c]; if (a.dead) continue; const int f = field(c), k = nb[f]; score[c] = -INF; auto take = [&](double v, double e, int kd) { const double q = v - fee * e; score[c] = std::max(score[c], q); if (q > best) { best = q; gain = v; df = e; pick = c; kind = kd; return true; } return false; };
        if (c >= own && !pc) { const float* z = &Pj[(size_t)(c - dn - nc) * N]; double t = 0; for (int i = 0; i < cnt; i++) t += g[idx[i]] * cut(z[idx[i]]); t -= G * a.mu[0]; if (take(t * t / (a.A[0] + l2), 1, 0)) slope = -t / (a.A[0] + l2); continue; }
        const u8* B = &bins[(size_t)f * N]; std::fill(gb.begin(), gb.end(), 0.0); for (int i = 0; i < cnt; i++) gb[B[idx[i]]] += g[idx[i]]; double Gc = 0; for (int b = 0; b < k; b++) Gc += gb[b];
        if (c >= dn && c < own) { const double sm = P(CAT_SMOOTH) * unit; double v = 0; for (int b = 0; b < k; b++) { const double t = gb[b] - a.hb[b] * Gc / a.H; v += t * t / (a.hb[b] + sm); } if (take(v, a.edf, 0)) { std::fill(eff.begin(), eff.end(), 0.0); for (int b = 0; b < k; b++) eff[b] = -(gb[b] - a.hb[b] * Gc / a.H) / (a.hb[b] + sm); ge = gb; } continue; }
        const int Q = qn[c < dn ? c : c - nc]; const double* V = table(c); for (int q = 0; q < Q; q++) { r[q] = -Gc * a.mu[q]; for (int b = 0; b < k; b++) r[q] += gb[b] * V[q * NB + b]; }
        double cg = 0; if (!a.L.empty()) { chol_solve(a.L, Q - 1, &r[1], &w[1]); for (int q = 1; q < Q; q++) cg += r[q] * w[q]; } bool won = false;
        const bool block = mode > 0 && !a.L.empty(); if (block && take(cg, a.edf, 1)) { won = true; std::fill(eff.begin(), eff.end(), 0.0); for (int b = 0; b < k; b++) for (int q = 1; q < Q; q++) eff[b] -= w[q] * (V[q * NB + b] - a.mu[q]); }
        if (!block || mode == 1) for (int q = 0; q < (mode > 0 ? 2 : Q); q++) { if (q == 1 && (c >= dn || !(P(GLM_RANK) > 0))) continue; const double A = a.A[q * Q + q]; if (!(A > 1e-6 * H)) continue; if (take(r[q] * r[q] / (A + l2), 1, q > 1)) { won = true; std::fill(eff.begin(), eff.end(), 0.0); for (int b = 0; b < k; b++) eff[b] = -r[q] / (A + l2) * (V[q * NB + b] - a.mu[q]); } }
        if (won) { ge = gb; curve = std::max(cg - a.edf * s2, gain - df * s2); one = 0; if (P(GLM_CUT) > 0) { double x = 0, y = 0; for (int b = 0; b + 1 < k; b++) { x += gb[b]; y += a.hb[b]; if (y < 1e-9 || a.H - y < 1e-9) continue; one = std::max(one, x * x / (y + l2) + (Gc - x) * (Gc - x) / (a.H - y + l2)); } one -= Gc * Gc / (a.H + l2); } } }
      if (s == 0 && cand > 32) { std::partial_sort(live.begin(), live.begin() + 32, live.end(), [&](int a, int b) { return score[a] > score[b] || (score[a] == score[b] && a < b); }); live.resize(32); }
      if (pick < 0) break; nglm++; const int f = field(pick), k = nb[f]; const u8* B = &bins[(size_t)f * N]; const bool pair = pick >= own && !pc, iscurve = pick < dn || pick >= own; if (pair) curve = gain - s2; const double pure = !pair && kind && P(GLM_BENT) > 0 ? P(GLM_BENT) : P(GLM_PURE);
      if (pure > 0 && (pair || iscurve)) { const int wd = std::min(k, 8); double gg[9] = {0}, hh[9] = {0}; double all = 0, gs = 0, hs = 0; int on = 0; if (pair) for (int i = 0; i < cnt; i++) { const u8 b = B[idx[i]]; const int q = b == MISS ? 8 : b * wd / k; gg[q] += g[idx[i]]; hh[q] += h[idx[i]]; } else for (int b = 0; b < k; b++) { gg[b * wd / k] += ge[b]; hh[b * wd / k] += C[pick].hb[b]; }
        for (int q = 0; q < 9; q++) if (hh[q] > 1e-9) { all += gg[q] * gg[q] / hh[q]; gs += gg[q]; hs += hh[q]; on++; } all -= gs * gs / hs; if (curve < pure * (all - (on - 1) * s2)) { C[pick].dead = true; continue; } }
      if (!pair && iscurve && P(GLM_CUT) > 0 && curve < one - P(GLM_CUT) * s2) { C[pick].dead = true; continue; }
      const float* z = pair ? &Pj[(size_t)(pick - own) * N] : nullptr; eff[MISS] = 0; auto val = [&](int q) { return pair ? slope * (cut(z[q]) - C[pick].mu[0]) : eff[B[q]]; };
      double t = 0, tv = 0; for (int q : other) { if (q >= ntr) break; const double e = val(q), u = g[q] * e + 0.5 * h[q] * e * e; t += u; tv += u * u; }
      if (iscurve && kind && P(GLM_DUEL) > 0) {  // the same rows judge what trees would do with this column: one cut, or steps
        if (duel.empty()) duel.assign((size_t)std::max(1, K) * D * 3, 0.0); double* u = &duel[((size_t)cls * D + f) * 3]; const Col& a = C[pick]; double Gc = 0, x = 0, y = 0, top = -1; int at = 0; for (int b = 0; b < k; b++) Gc += ge[b];
        for (int b = 0; b + 1 < k; b++) { x += ge[b]; y += a.hb[b]; if (y < 1e-9 || a.H - y < 1e-9) continue; const double v = x * x / (y + l2) + (Gc - x) * (Gc - x) / (a.H - y + l2); if (v > top) { top = v; at = b; } }
        const int wd = std::min(k, 8); double g2[2] = {0, 0}, h2[2] = {0, 0}, g8[8] = {0}, h8[8] = {0}; for (int b = 0; b < k; b++) { const double r1 = ge[b] - a.hb[b] * Gc / a.H; g2[b > at] += r1; h2[b > at] += a.hb[b]; g8[b * wd / k] += r1; h8[b * wd / k] += a.hb[b]; }
        double tc = 0, tg = 0; for (int q : other) { if (q >= ntr) break; const int b = B[q]; if (b == MISS) continue; const double e = -g2[b > at] / (h2[b > at] + l2), v = -g8[b * wd / k] / (h8[b * wd / k] + l2); tc += g[q] * e + 0.5 * h[q] * e * e; tg += g[q] * v + 0.5 * h[q] * v * v; }
        for (int q = 0; q < 3; q++) u[q] = P(GLM_DUEL) * u[q] + (q == 0 ? t : q == 1 ? tc : tg); if (u[0] > std::min(u[1], u[2])) { C[pick].dead = true; continue; } }
      if (!(t < 0)) { C[pick].dead = true; continue; }
      if (pick >= own) pline[pick - own] -= t, lvar[pick - own] += tv; aglm++; ncur += iscurve && kind; ncat += !iscurve; for (int i = 0; i < N; i++) { const double e = val(i); Fk[i] += rate * e; if (i < ntr) g[i] += h[i] * (P(GLM_FULL) > 0 ? e : rate * e); } }
  }
  // One ridge over all columns (bounded, a function of the bins), its penalty chosen on the training rows outside the sample; 0 = no line.
  void joint_round(vector<double>& Fk, int cnt, const vector<int>& other, double rate) {
    const int zz = (int)(Zb.size() / N); vector<int> U(zz); std::iota(U.begin(), U.end(), 0);
    if (zz > 64) {  // keep the 64 columns with the largest effect of their own; the Gram matrix would cost too much otherwise
      vector<double> ef(zz, 0.0); for (int a = 0; a < zz; a++) { const float* x = &Zb[(size_t)a * N]; double Gs = 0, Hs = 0, sx = 0, sxx = 0, sg = 0; for (int i = 0; i < cnt; i++) { const int q = idx[i]; Gs += g[q]; Hs += h[q]; sx += h[q] * x[q]; sxx += h[q] * x[q] * x[q]; sg += g[q] * x[q]; } const double A1 = sxx - sx * sx / Hs, r1 = sg - Gs * sx / Hs; ef[a] = A1 > 1e-6 * Hs ? r1 * r1 / A1 : 0; }
      std::partial_sort(U.begin(), U.begin() + 64, U.end(), [&](int a, int b) { return ef[a] > ef[b] || (ef[a] == ef[b] && a < b); }); U.resize(64); std::sort(U.begin(), U.end()); }
    const int z = (int)U.size(); double G = 0, H = 0; vector<double> mu(z, 0.0), sd(z, 0.0), r(z, 0.0), A((size_t)z * z, 0.0), row(z);
    for (int i = 0; i < cnt; i++) { const int q = idx[i]; const double w = h[q]; G += g[q]; H += w; for (int a = 0; a < z; a++) { row[a] = Zb[(size_t)U[a] * N + q]; mu[a] += w * row[a]; r[a] -= g[q] * row[a]; } for (int a = 0; a < z; a++) { const double t = w * row[a]; for (int b = 0; b <= a; b++) A[(size_t)a * z + b] += t * row[b]; } }
    for (int a = 0; a < z; a++) { r[a] += G * mu[a] / H; mu[a] /= H; } for (int a = 0; a < z; a++) for (int b = 0; b <= a; b++) A[(size_t)a * z + b] -= H * mu[a] * mu[b];
    for (int a = 0; a < z; a++) { const double v = A[(size_t)a * z + a] / H; sd[a] = v > 1e-10 ? std::sqrt(v) : 0; }
    for (int a = 0; a < z; a++) { const double ia = sd[a] > 0 ? 1 / sd[a] : 0; r[a] *= ia; for (int b = 0; b <= a; b++) A[(size_t)a * z + b] *= ia * (sd[b] > 0 ? 1 / sd[b] : 0); }
    static const double mult[6] = {0.001, 0.01, 0.1, 1, 10, 100}; vector<double> bw; vector<char> off(z, 0); vector<double> e(cnt);
    auto line = [&](const vector<double>& c, int q) { double t = 0; for (int a = 0; a < z; a++) if (!off[a] && sd[a] > 0) t += c[a] / sd[a] * (Zb[(size_t)U[a] * N + q] - mu[a]); return t; };
    for (int pass = 0; pass < (P(GLM_JOINT) > 1 ? 4 : 1); pass++) {
      double best = 0; bw.clear(); vector<double> w(z), rr = r, L; for (int a = 0; a < z; a++) if (off[a]) rr[a] = 0;
      for (double m : mult) { L = A; for (int a = 0; a < z; a++) { if (off[a]) { for (int b = 0; b < a; b++) L[(size_t)a * z + b] = 0; for (int b = a; b < z; b++) L[(size_t)b * z + a] = 0; L[(size_t)a * z + a] = H; } L[(size_t)a * z + a] += 0.1 * m * H + 1e-9; } if (!chol(L, z)) continue; chol_solve(L, z, rr.data(), w.data());
        double t = 0; for (int q : other) { if (q >= ntr) break; const double v = line(w, q); t += g[q] * v + 0.5 * h[q] * v * v; } if (t < best) { best = t; bw = w; } }
      if (bw.empty() || P(GLM_JOINT) < 2) break;
      // The straightness test on what a column adds next to the others: refuse it if the bent part of that is real and more than 15%.
      double nv = 0; for (int i = 0; i < cnt; i++) { const int q = idx[i]; e[i] = g[q] + h[q] * line(bw, q); nv += e[i] * e[i] / h[q]; } nv /= std::max(cnt - 1, 1); int bad = 0;
      for (int a = 0; a < z; a++) { if (off[a] || !(sd[a] > 0)) continue; const int f = num[U[a] % dn], k = std::max(nb[f], 1), wd = std::min(k, 8); const u8* B = &bins[(size_t)f * N]; double gg[9] = {0}, hh[9] = {0}, gz[9] = {0}, S0 = 0, rl = 0; int on = 0;
        for (int i = 0; i < cnt; i++) { const int q = idx[i], b = B[q] == MISS ? 8 : B[q] * wd / k; const double x = Zb[(size_t)U[a] * N + q] - mu[a], v = e[i] - h[q] * bw[a] / sd[a] * x; gg[b] += v; hh[b] += h[q]; gz[b] += h[q] * x; S0 += v; rl += v * x; }
        double all = -S0 * S0 / H, lz = 0, lg = 0; for (int b = 0; b < 9; b++) if (hh[b] > 1e-9) { all += gg[b] * gg[b] / hh[b]; lz += gz[b] * gz[b] / hh[b]; lg += gg[b] * gz[b] / hh[b]; on++; }  // line and total both seen through the groups
        const double lin = lz > 1e-9 * H ? lg * lg / lz : 0, bent = all - lin, df = std::max(on - 2, 0); if (df > 0 && bent > nv * (df + 3 * std::sqrt(2 * df)) && lin < P(LINE_PURE) * (all - (on - 1) * nv)) { off[a] = 1; bad++; } }
      if (!bad) break;
    }
    nglm++; if (bw.empty()) return; aglm++;
    for (int i = 0; i < N; i++) { const double v = line(bw, i); Fk[i] += rate * v; if (i < ntr) g[i] += h[i] * (P(GLM_FULL) > 0 ? v : rate * v); }
  }
  // Pick the tree shape of a round and set its parameters. The first 30 rounds are uniform.
  int draw_shape(int mode, int it, const double* sig, const double* en) {
    double w[3], tot = 0, fl = P(MIX_FLOOR); const int S3 = 3;
    for (int s = 0; s < S3; s++) { double pos = std::max(sig[s], 0.0), e = std::max(en[s], 1e-300); w[s] = mode == 2 ? pos / e * (pos / e) : pos * pos / e; tot += w[s]; }
    double u = rng.u(); int pick = S3 - 1;
    for (int s = 0; s < S3 - 1; s++) { double q = (mode == 1 || it < 30 || !(tot > 0)) ? 1.0 / S3 : fl + (1 - S3 * fl) * w[s] / tot; if (u < q) { pick = s; break; } u -= q; }
    pv.assign(p, p + P_COUNT);
    if (pick == 0) { pv[SYMMETRIC] = 1; pv[MAX_DEPTH] = 6; pv[MIN_DATA] = 1; pv[LEAF] = 0; pv[COLSAMPLE_TREE] = 1; pv[COLSAMPLE_NODE] = 0.8; }
    if (pick == 2) pv[NUM_LEAVES] = 8;
    return pick;
  }

  const double* init = nullptr;           // optional starting scores (K, N), regression in units of the target
  int fit(const double* X, const double* y, const u8* cat, double* best_out, double* curve, double* info, double* imp_out) {
    pv.assign(p, p + P_COUNT); Xr = X;
    int B = std::min(254, (int)P(MAX_BINS)); M = (int)P(OB_NUM); if (P(OB_NUM) < 0) M = -1;
    for (int f = 0; f < d; f++) if (!cat[f]) num.push_back(f);
    dn = (int)num.size(); if (M < 0) M = (int)std::ceil(-P(OB_NUM) * dn); M = dn >= 2 ? std::min(M, 400) : 0;
    for (int f = 0; f < d; f++) { if (cat[f] && cat[f] < 4) cats.push_back(f); nperm = std::max(nperm, (int)cat[f] - 3); } MC = cats.size() >= 2 ? (int)P(OB_CATS) : 0; D = d + M + MC;
    int slots = D;
    if (P(LINE_SUM) > 0 && dn >= 3) sum_f = slots++;
    if (P(DIR_LEARN) > 0 && M && P(MAX_DEPTH) > 0) { dir_f = slots; slots += (int)P(MAX_DEPTH); }
    if (P(CAT_ALL) > 0) { codes.resize(d); sizes.resize(d); }
    bins.assign((size_t)slots * N, 0); nb.assign(slots, 0); iscat.assign(slots, 0); imp.assign(d, 0.0); ctr.assign(d, {}); pjf.assign(slots - d, {}); pgain.assign(slots - d, -1.0); pline.assign(M + MC, 0.0); lvar.assign(M + MC, 0.0); S.assign((size_t)dn * N, 0.f); Rw.assign(M ? (size_t)dn * N : 0, 0.f); Pj.assign((size_t)M * N, 0.f);
    vector<double> v; 
    for (int f = 0; f < d; f++) {
      if (cat[f] && cat[f] < 4) { double mx = -1; for (int i = 0; i < ntr; i++) { double x = X[(size_t)i * d + f]; if (x == x) mx = std::max(mx, x); }
        // Keep every original code, with a separate missing id and an unseen id.
        if (P(CAT_ALL) > 0 && mx >= 249) {
          wide_cols.push_back(f); iscat[f] = 1; codes[f].resize(N);
          vector<double> keys; for (int r = 0; r < ntr; r++) { double x = X[(size_t)r * d + f]; if (x == x) keys.push_back(x); }
          std::sort(keys.begin(), keys.end()); keys.erase(std::unique(keys.begin(), keys.end()), keys.end()); sizes[f] = (int)keys.size() + 2;
          for (int r = 0; r < N; r++) { double x = X[(size_t)r * d + f]; if (x != x) continue;
            auto it = std::lower_bound(keys.begin(), keys.end(), x); codes[f][r] = it != keys.end() && *it == x ? 2 + int(it - keys.begin()) : 1; }
          continue;
        }
        if (mx + 1 <= 250) { iscat[f] = (char)cat[f]; nb[f] = (int)mx + 1; for (int i = 0; i < N; i++) { double x = X[(size_t)i * d + f]; bins[(size_t)f * N + i] = (x == x && x <= mx) ? (u8)x : MISS; } continue; } }
      v.clear(); for (int i = 0; i < ntr; i++) { double x = X[(size_t)i * d + f]; if (x == x) v.push_back(x); }
      std::sort(v.begin(), v.end()); vector<double> u(v); u.erase(std::unique(u.begin(), u.end()), u.end()); vector<double> t;
      if ((int)u.size() <= B) for (size_t i = 0; i + 1 < u.size(); i++) t.push_back((u[i] + u[i + 1]) / 2);
      else { for (int q = 1; q < B; q++) { double pos = (double)q / B * (v.size() - 1); size_t a = (size_t)pos; t.push_back(v[a] + (pos - a) * (v[std::min(a + 1, v.size() - 1)] - v[a])); } t.erase(std::unique(t.begin(), t.end()), t.end()); }
      nb[f] = (int)t.size() + 1; for (int i = 0; i < N; i++) { double x = X[(size_t)i * d + f]; bins[(size_t)f * N + i] = x == x ? (u8)(std::lower_bound(t.begin(), t.end(), x) - t.begin()) : MISS; }
    }
    for (int j = 0; j < dn; j++) {
      int f = num[j]; float* s = &S[(size_t)j * N]; double m = 0, q = 0; int c = 0; for (int i = 0; i < ntr; i++) { double x = X[(size_t)i * d + f]; if (x == x) { m += x; c++; } } m /= std::max(c, 1);
      for (int i = 0; i < ntr; i++) { double x = X[(size_t)i * d + f]; if (x == x) q += (x - m) * (x - m); } q = std::sqrt(q / std::max(c, 1)); if (!(q > 1e-12)) q = 1;
      if (M) for (int i = 0; i < N; i++) { double x = X[(size_t)i * d + f]; Rw[(size_t)j * N + i] = (float)(x == x ? x : m); }
      double cl = P(Z_CLIP) > 0 ? P(Z_CLIP) : INF; for (int i = 0; i < N; i++) { double x = X[(size_t)i * d + f]; double t = x == x ? (x - m) / q : 0; s[i] = (float)std::min(std::max(t, -cl), cl); }
      if (P(Z_RANK) > 0) { vector<float> so; for (int i = 0; i < ntr; i++) { double x = X[(size_t)i * d + f]; if (x == x) so.push_back((float)x); } std::sort(so.begin(), so.end()); double nn = so.size();
        for (int i = 0; i < N; i++) { double x = X[(size_t)i * d + f]; if (x != x || nn < 2) { s[i] = 0; continue; } double lo_ = std::lower_bound(so.begin(), so.end(), (float)x) - so.begin(), hi_ = std::upper_bound(so.begin(), so.end(), (float)x) - so.begin();
          double u = std::min(std::max((lo_ + hi_) / 2 / nn, 0.5 / nn), 1 - 0.5 / nn); s[i] = (float)probit(u); } }
      vector<double> cs(nb[f], 0.0), cn(nb[f], 0.0); for (int i = 0; i < ntr; i++) { u8 b = bins[(size_t)f * N + i]; if (b != MISS) { cs[b] += s[i]; cn[b]++; } } ctr[f].resize(nb[f]); for (int b = 0; b < nb[f]; b++) ctr[f][b] = cn[b] ? cs[b] / cn[b] : 0;
      if (P(LIN_BINNED) > 0) {  // bounded, and a function of the bin alone, so trees can undo any part of a linear round
        if (j == 0) Sb.assign((size_t)dn * N, 0.f); double nn = 0, cum = 0; for (double t : cn) nn += t; vector<double> sco(nb[f], 0.0);
        for (int b = 0; b < nb[f]; b++) { if (nn > 0) sco[b] = probit(std::min(std::max((cum + cn[b] / 2) / nn, 0.5 / nn), 1 - 0.5 / nn)); cum += cn[b]; }
        for (int i = 0; i < N; i++) { u8 b = bins[(size_t)f * N + i]; if (b != MISS) Sb[(size_t)j * N + i] = (float)sco[b]; }
      }
    }
    int KK = std::max(1, K); vector<vector<double>> F(KK, vector<double>(N)); double ysd = 1, ymu = 0;
    if (task == 0) { for (int i = 0; i < ntr; i++) ymu += y[i]; ymu /= ntr; double q = 0; for (int i = 0; i < ntr; i++) q += (y[i] - ymu) * (y[i] - ymu); ysd = std::sqrt(q / ntr); if (!(ysd > 0)) ysd = 1; }
    else if (task == 1) { double m = 0; for (int i = 0; i < ntr; i++) m += y[i]; m /= ntr; m = std::min(std::max(m, 1e-6), 1 - 1e-6); std::fill(F[0].begin(), F[0].end(), std::log(m / (1 - m))); }
    else { vector<double> c(KK, 1e-3); for (int i = 0; i < ntr; i++) c[(int)y[i]]++; for (int k = 0; k < KK; k++) std::fill(F[k].begin(), F[k].end(), std::log(c[k] / ntr)); }
    const bool race = init && P(SM_RACE) > 0; double nsm = 0;  // the smooth score competes with the tree of every round instead of being the start
    vector<vector<double>> head; double kept = 1;  // what the starting scores add to the class prior, and the part of it still in F
    if (init) { head.assign(KK, vector<double>(N)); for (int k = 0; k < KK; k++) for (int i = 0; i < N; i++) { double x = init[(size_t)k * N + i]; x = task == 0 ? (x - ymu) / ysd : x; head[k][i] = x - F[k][i]; if (!race) F[k][i] = x; } }
    idx.resize(ntr); tmp.resize(ntr); g.resize(ntr); h.resize(ntr); wt.assign(ntr, 1.0); vector<int> perm(ntr); std::iota(perm.begin(), perm.end(), 0);
    vector<double> out(N); vector<int> leaf_of(N); vector<vector<double>> pr(KK, vector<double>(task == 2 ? ntr : 0)); vector<int> other; vector<char> inbag(N, 0);
    double best = INF; int bestr = 0, since = 0, R = (int)P(ROUNDS), rounds = 0, m = ntr; double nleaves = 0, nob = 0, nsp = 0;
    int ref = std::max(1, (int)P(OB_REFRESH));
    const int mix = (int)P(MIX); const double keepw = std::pow(0.5, 1 / std::max(1.0, P(MIX_HALFLIFE)));
    int shape = 1, drawn[3] = {0, 0, 0}; double sg_[3] = {0, 0, 0}, en_[3] = {0, 0, 0};
    // How a round moves the model: look-ahead (momentum), averaging of the iterates, decay, lower rates after a stall, old trees again.
    const double mom = P(MOMENTUM), avg = P(AVG); double rate = 1; int stalls = 0; vector<vector<double>> Fp, Fa, Fb; if (mom > 0) Fp = F; if (avg > 0) Fa = F; if (P(ANNEAL) > 0) Fb = F;
    vector<double> F0(KK), hstart(KK, 1.0); int ntrees = 0; for (int k = 0; k < KK; k++) F0[k] = F[k][0];
    vector<vector<uint16_t>> old; vector<int> oldn; double nrec = 0;
    int lgap = (int)P(LIN_EVERY), lnext = 0; double nlin = 0;  // interleaved linear rounds: the gap doubles after a useless one
    for (int it = 0; it < R; it++) {
      rounds = it + 1;
      if (mom > 0) for (int k = 0; k < KK; k++) for (int i = 0; i < N; i++) { double x = F[k][i]; F[k][i] += mom * (x - Fp[k][i]); Fp[k][i] = x; }
      if (P(RECYCLE) > 0) nrec += recycle(F, old, oldn, KK, rate * P(LR), y, ymu, ysd);
      if (task == 2) for (int i = 0; i < ntr; i++) { double mx = -INF, s = 0; for (int k = 0; k < KK; k++) mx = std::max(mx, F[k][i]); for (int k = 0; k < KK; k++) s += pr[k][i] = std::exp(F[k][i] - mx); for (int k = 0; k < KK; k++) pr[k][i] /= s; }
      // row sampling: without replacement, or Bayesian bootstrap weights
      if (P(SUBSAMPLE) < 1) { m = std::max(2, (int)(P(SUBSAMPLE) * ntr)); for (int i = 0; i < m; i++) std::swap(perm[i], perm[i + rng.below(ntr - i)]); std::fill(wt.begin(), wt.end(), 0.0); for (int i = 0; i < m; i++) wt[perm[i]] = 1; }
      if (P(BAG_TEMP) > 0) { m = ntr; for (int i = 0; i < ntr; i++) wt[i] = std::pow(-std::log(std::max(rng.u(), 1e-12)), P(BAG_TEMP)); }
      warm = (it < (int)P(WARM_LINEAR) || (lgap > 0 && it == lnext)) && dn > 0; double moved = 0;
      if (mix > 0) { shape = draw_shape(mix, it, sg_, en_); drawn[shape]++; sg_[shape] *= keepw; en_[shape] *= keepw; }
      for (int k = 0; k < KK; k++) {
        double sg = 0, sh = 0;
        for (int i = 0; i < ntr; i++) { double gi, hi;
          if (task == 0) { gi = F[0][i] - (y[i] - ymu) / ysd; hi = 1; } else if (task == 1) { double q = 1 / (1 + std::exp(-F[0][i])); gi = q - y[i]; hi = std::max(q * (1 - q), 1e-6); } else { double q = pr[k][i]; double c = (double)KK / (KK - 1); gi = (q - ((int)y[i] == k)) * (P(MC_STEP) > 0 ? 1.0 : c); hi = std::max(q * (1 - q) * c, 1e-6); }
          if (P(BAG_TEMP) > 0) { gi *= wt[i]; hi *= wt[i]; } g[i] = gi; h[i] = hi; sg += gi * gi / std::max(hi, 1e-12); sh += 1; }
        s2 = sg / sh; if (P(RS_DECAY) > 0) s2 *= 1.0 / (1 + it * P(LR) * P(RS_DECAY));
        { const double left = std::exp(std::log((double)ntr) - it * P(LR)); nsd = P(SCORE_NOISE) * std::sqrt(s2) * left / (1 + left); }
        exact = P(GLM_EXACT) > 0 && task > 0 && !warm; flat = false;
        if (exact) { p0.resize(ntr); yk.resize(ntr); shf.assign(ntr, 0.0); che = task == 2 ? (double)KK / (KK - 1) : 1; cgr = P(MC_STEP) > 0 ? 1 : che;
          for (int i = 0; i < ntr; i++) { p0[i] = std::min(std::max(task == 1 ? 1 / (1 + std::exp(-F[0][i])) : pr[k][i], 1e-12), 1 - 1e-12); yk[i] = task == 1 ? y[i] : (double)((int)y[i] == k); } }
        if (it % ref == 0 && shape == 1) { if (M) make_projections(); if (MC) make_cat_crosses(); }
        auto mine = [&](int f) { return cat[f] < 4 || ntrees % nperm == cat[f] - 4; };
        cols.clear(); double ct = P(COLSAMPLE_TREE); for (int f = 0; f < d; f++) if (nb[f] >= 1 && mine(f) && (ct >= 1 || rng.u() < ct)) cols.push_back(f); if (cols.empty() && !wide_cols.empty()) cols.push_back(wide_cols.front()); while (cols.empty()) { const int f = rng.below(d); if (mine(f)) cols.push_back(f); } if (shape == 1) for (int f = d; f < D; f++) if (nb[f] > 0) cols.push_back(f);
        int cnt = 0; if (P(SUBSAMPLE) < 1 && !(P(BAG_TEMP) > 0)) { for (int i = 0; i < ntr; i++) if (wt[i] > 0) idx[cnt++] = i; } else for (int i = 0; i < ntr; i++) idx[cnt++] = i;
        const double wo = P(LEAF_OOB); std::fill(inbag.begin(), inbag.end(), 0); for (int i = 0; i < cnt; i++) inbag[idx[i]] = 1; other.clear(); for (int i = 0; i < N; i++) if (!inbag[i]) other.push_back(i);
        if (P(HONEST) > 0 || P(OB_HONEST) > 0 || !wide_cols.empty()) { oidx.clear(); for (int q : other) { if (q >= ntr) break; oidx.push_back(q); } otmp.resize(oidx.size()); }
        if (P(GLM) > 0 && !warm && (P(GLM_HINGE) > 0 || P(GLM_CAT) > 0)) curve_round(F[k], cnt, other, rate * P(GLM_RATE), k);
        else if (P(GLM) > 0 && !warm && dn > 0) { if (Zb.empty()) glm_basis(); glm_round(F[k], cnt, other, rate * P(GLM_RATE)); }
        if (P(GLM_JOINT) > 0 && !warm && dn > 0) { if (Zb.empty()) glm_basis(); joint_round(F[k], cnt, other, rate * P(GLM_RATE)); }
        // The ridge is a number of rows; second derivatives fall as the model grows sure, and so must the ridge, until the tree is added.
        const double l2_all = pv[L2], smooth_all = pv[CAT_SMOOTH]; if (P(L2_ROWS) > 0 && task > 0) { double t = 0; for (int i = 0; i < ntr; i++) t += h[i]; if (it == 0) hstart[k] = P(L2_ROWS) > 1 ? 0.25 * ntr : t; const double q = std::min(std::max(t / hstart[k], 1.0 / 64), 1.0); pv[L2] *= q; pv[CAT_SMOOTH] *= q; }
        vector<double> gs; if (P(TREND) > 0 && dn) { gs = g; detrend(cnt); } else if (P(CLIP) > 0 && task == 0 && !warm) { gs = g; clip_gradients(cnt); }
        if (P(FLAT_HESS) > 0 && task > 0 && !warm) { double m_ = 0; for (int i = 0; i < cnt; i++) m_ += h[idx[i]]; ht = h; flat = true; std::fill(h.begin(), h.end(), m_ / std::max(cnt, 1)); }
        if (dir_f >= 0 && !warm) cols.push_back(dir_f);
        grow(cnt); prune();
        if (flat) { h.swap(ht); flat = false; for (auto& nd : T) { nd.H = 0; for (int i = 0; i < nd.len; i++) nd.H += h[idx[nd.start + i]]; } }
        if (!gs.empty()) { g = gs; for (auto& nd : T) { nd.G = 0; for (int i = 0; i < nd.len; i++) nd.G += g[idx[nd.start + i]]; } }
        // node values with optional smoothing towards the parent
        double ps = warm ? 0 : P(PATH_SMOOTH); int nl = 0; for (size_t i = 0; i < T.size(); i++) { Node& nd = T[i]; double raw = nd.H > 0 ? -nd.G / (nd.H + P(L2)) : 0; if (P(LEAF_CLIP) > 0 && task > 0) raw = std::min(std::max(raw, -P(LEAF_CLIP)), P(LEAF_CLIP)); if (P(LEAF_SNR) > 0 && !warm && nd.l < 0 && nd.H > 0) { double t2 = nd.G * nd.G / nd.H; raw *= t2 / std::max(t2 + P(LEAF_SNR) * pooled_noise(nd), 1e-300); } if (ps > 0 && nd.parent >= 0) { double a = nd.len / (nd.len + ps); raw = a * raw + (1 - a) * T[nd.parent].v; } nd.v = raw; if (nd.l < 0) nd.leaf = nl++; else { nsp++; if (nd.s.f >= d) nob++; } }
        nleaves += nl;
        for (Node& nd : T) if (nd.l < 0) for (int i = 0; i < nd.len; i++) leaf_of[idx[nd.start + i]] = nd.leaf;
        vector<double> lv(nl); for (Node& nd : T) if (nd.l < 0) lv[nd.leaf] = nd.v;
        for (int q : other) { int i = 0; while (T[i].l >= 0) i = left(T[i].s, q) ? T[i].l : T[i].r; leaf_of[q] = T[i].leaf; }
        vector<vector<int>> extra(wo > 0 ? nl : 0);  // training rows outside the sample, by leaf
        if (wo > 0) { vector<double> go(nl, 0.0), ho(nl, 0.0); for (int q : other) { if (q >= ntr) break; int l = leaf_of[q]; go[l] += g[q]; ho[l] += h[q]; extra[l].push_back(q); }
          for (Node& nd : T) if (nd.l < 0) { int l = nd.leaf; double H = nd.H + wo * ho[l]; nd.v = lv[l] = H > 0 ? -(nd.G + wo * go[l]) / (H + P(L2)) : 0; } }
        for (int i = 0; i < N; i++) out[i] = lv[leaf_of[i]];
        int lm = warm ? 1 : (int)P(LEAF);
        for (Node& nd : T) if (nd.l < 0 && nd.len > 0) {
          if (lm == 0) { if (P(LOO) > 0) for (int i = 0; i < nd.len; i++) { int q = idx[nd.start + i]; double hh = nd.H - h[q] + P(L2); if (hh > 1e-9) out[q] += P(LOO) * (-(nd.G - g[q]) / hh - out[q]); } continue; }
          vector<int> fs; if (lm == 1) { if (dn <= 64 || warm) { fs.resize(dn); std::iota(fs.begin(), fs.end(), 0); } }
          if (lm >= 2 || (lm == 1 && dn > 64 && !warm)) for (int i = nd.parent; i >= 0; i = T[i].parent) { int f = T[i].s.f, j = -1; if (f >= d) { if (f < d + M) j = dn + (f - d); } else if (!cat[f]) j = (int)(std::lower_bound(num.begin(), num.end(), f) - num.begin()); if (j >= 0 && std::find(fs.begin(), fs.end(), j) == fs.end() && (int)fs.size() < (int)P(LIN_MAX_FEATS)) fs.push_back(j); }
          if (fs.empty() || nd.len < std::max((double)P(MIN_LINEAR), P(LIN_ROWS_PER_COEF) * fs.size() + 2)) { if (P(LOO) > 0) for (int i = 0; i < nd.len; i++) { int q = idx[nd.start + i]; double hh = nd.H - h[q] + P(L2); if (hh > 1e-9) out[q] += P(LOO) * (-(nd.G - g[q]) / hh - out[q]); } continue; }
          static const vector<int> none; fit_leaf_linear(nd, fs, nd.v, out, leaf_of, other, wo > 0 ? extra[nd.leaf] : none, wo);
        }
        add_lines(out, leaf_of, rate * P(LR));
        if (P(SOFT) > 0 && !warm) bend_tree(cnt, out, other);
        // Honest credit of this shape: signal and energy of the tree on training rows it did not use.
        if (mix > 0) for (int q : other) { if (q >= ntr) break; sg_[shape] -= g[q] * out[q]; en_[shape] += h[q] * out[q] * out[q]; }
        if (race && !warm) {  // one line on the cross-fitted smooth score against the tree, judged on training rows outside the sample
          const vector<double>& u = head[k]; double sg = 0, sh = 0;
          for (int i = 0; i < cnt; i++) { const int q = idx[i]; double gi, hi;
            if (task == 0) { gi = F[0][q] - (y[q] - ymu) / ysd; hi = 1; }
            else if (task == 1) { const double pq = 1 / (1 + std::exp(-F[0][q])); gi = pq - y[q]; hi = std::max(pq * (1 - pq), 1e-6); }
            else { double mx = -INF, t = 0; for (int c = 0; c < KK; c++) mx = std::max(mx, F[c][q]); for (int c = 0; c < KK; c++) t += std::exp(F[c][q] - mx); const double pq = std::exp(F[k][q] - mx) / t; gi = pq - ((int)y[q] == k); hi = std::max(pq * (1 - pq), 1e-6); }
            sg += gi * u[q]; sh += hi * u[q] * u[q]; }
          const double sa = -sg / (sh + P(L2)), rt = rate * P(LR); vector<double> st(N); for (int i = 0; i < N; i++) st[i] = sa * u[i];
          const double l0 = shift_loss(F, k, st, 0.0, other, y, ymu, ysd), ls = shift_loss(F, k, st, rt * P(SM_RATE), other, y, ymu, ysd), lt = shift_loss(F, k, out, rt, other, y, ymu, ysd);
          if (l0 - ls > (1 + P(SM_EDGE)) * std::max(l0 - lt, 0.0)) { for (int i = 0; i < N; i++) out[i] = P(SM_RATE) * st[i]; nsm++; }
        }
        double lr = !warm ? rate * P(LR) : it < (int)P(WARM_LINEAR) ? 1.0 : P(LIN_RATE); vector<double>& Fk = F[k]; if (warm && P(LIN_STEP) > 0) lr *= linear_step(F, k, out, other, y, ymu, ysd); if (warm) moved += lr; for (int i = 0; i < N; i++) Fk[i] += lr * out[i];
        pv[L2] = l2_all; pv[CAT_SMOOTH] = smooth_all;
        prev_leaf.assign(leaf_of.begin(), leaf_of.begin() + ntr);
        if (P(RECYCLE) > 0) { old.emplace_back(leaf_of.begin(), leaf_of.end()); oldn.push_back(nl); }
      }
      ntrees += !warm;
      if (warm) { nlin += moved > 0; if (lgap > 0) { if (!(moved > 0)) lgap = std::min(lgap * 2, R); lnext = it + lgap; } }
      if (init && P(GEN_FADE) > 0) { const double off = kept * P(GEN_FADE); kept -= off; for (int k = 0; k < KK; k++) for (int i = 0; i < N; i++) F[k][i] -= off * head[k][i]; }
      if (P(DECAY) > 0) for (int k = 0; k < KK; k++) for (int i = 0; i < N; i++) F[k][i] -= rate * P(LR) * P(DECAY) * (F[k][i] - F0[k]);
      if (avg > 0) { const double w = (avg + 1) / (it + 1 + avg); for (int k = 0; k < KK; k++) for (int i = ntr; i < N; i++) Fa[k][i] += w * (F[k][i] - Fa[k][i]); Fa.swap(F); }  // F is judged below, then swapped back
      double s = 0; for (int i = ntr; i < ntr + nva; i++) {
        if (task == 0) { double e = F[0][i] * ysd + ymu - y[i]; s += e * e; } else if (task == 1) { double z = F[0][i]; s += std::log1p(std::exp(-std::fabs(z))) + (z > 0 ? (1 - y[i]) * z : -y[i] * z); }
        else { double mx = -INF, t = 0; for (int k = 0; k < KK; k++) mx = std::max(mx, F[k][i]); for (int k = 0; k < KK; k++) t += std::exp(F[k][i] - mx); s -= F[(int)y[i]][i] - mx - std::log(t); } }
      s /= nva; if (task == 0) s = std::sqrt(s); curve[it] = s;
      if (P(KEEP_LAST) > 0 || s < best) { best = s; bestr = it + 1; since = 0; for (int k = 0; k < KK; k++) for (int i = ntr; i < N; i++) best_out[(size_t)k * (nva + nte) + i - ntr] = task == 0 ? F[k][i] * ysd + ymu : F[k][i]; if (P(ANNEAL) > 0) Fb = F; }
      else if (++since >= P(PATIENCE)) { if (!(P(ANNEAL) > 0) || stalls >= (int)P(ANNEAL_TIMES)) break; F = Fb; rate *= P(ANNEAL); stalls++; since = 0; }
      if (avg > 0) Fa.swap(F);
    }
    std::copy(counts, counts + 6, info + 22);
    info[0] = best; info[1] = bestr; info[2] = rounds; info[3] = nleaves / (rounds * KK); info[4] = nsp > 0 ? nob / nsp : 0; for (int s = 0; s < 3; s++) info[5 + s] = (double)drawn[s] / rounds; info[8] = nlev > 0 ? nown / nlev : 0; info[9] = nlin; info[10] = nask > 0 ? nrefused / nask : 0; info[11] = stalls; info[12] = ntree > 0 ? nsoft / ntree : 0; info[13] = nbend > 0 ? nsharp / nbend : 0; info[14] = nbend > 0 ? ngone / nbend : 0; info[15] = nglm > 0 ? aglm / nglm : 0; info[16] = nline / (rounds * KK); info[17] = nslope / (rounds * KK); info[18] = nssplit / (rounds * KK); info[19] = aglm > 0 ? ncur / aglm : 0; info[20] = aglm > 0 ? ncat / aglm : 0; info[21] = nsm / (rounds * KK); for (int f = 0; f < d; f++) imp_out[f] = imp[f]; return 0;
  }
  // Remove the global ridge trend from the gradients used for growth only.
  void detrend(int cnt) {
    int z = std::min(dn, 64); vector<double> A(z * z, 0.0), r(z, 0.0), mu(z, 0.0), row(z), w(z); double G = 0, H = 0; for (int i = 0; i < cnt; i++) { int q = idx[i]; G += g[q]; H += h[q]; for (int a = 0; a < z; a++) { row[a] = S[(size_t)a * N + q]; mu[a] += h[q] * row[a]; r[a] -= g[q] * row[a]; } for (int a = 0; a < z; a++) { double t = h[q] * row[a]; for (int b = 0; b <= a; b++) A[a * z + b] += t * row[b]; } }
    double tm = -G / H; for (int a = 0; a < z; a++) { r[a] -= tm * mu[a]; mu[a] /= H; } for (int a = 0; a < z; a++) { for (int b = 0; b <= a; b++) A[a * z + b] -= H * mu[a] * mu[b]; A[a * z + a] += 0.01 * H + 1e-9; }
    if (!chol(A, z)) return; chol_solve(A, z, r.data(), w.data()); for (int i = 0; i < cnt; i++) { int q = idx[i]; double t = tm; for (int a = 0; a < z; a++) t += w[a] * (S[(size_t)a * N + q] - mu[a]); g[q] += h[q] * t * P(TREND); }
  }
};
// A row read as a sequence: every column is generated from the columns before it, once per class. The generator of a
// column is a small tree on the earlier columns whose leaves hold class-conditional distributions; a row's score for
// class k is the sum over columns of log p(k | leaf, value) - log p(k | leaf), which is the class part of log p(value | leaf, k).
// A regression column contributes mean(target | leaf, value) - mean(target | leaf), the same chain under squared loss.
// A split is scored by a mixture of two likelihoods: of the column given the class (generates well) and of the class
// given the column (separates well); ``disc`` is the weight of the second.
struct Gen {
  const u8* code; const int* V; const u8* cat; const int* y; const double* t = nullptr; int N, d, K, depth, cand; double price, m, disc = 0; Rng rng; vector<double> L; vector<double> prior;
  Gen(uint64_t s) : rng(s) {}
  struct Nd { int f = -1, c = 0, l = -1, r = -1; vector<double> s, rare, e; };  // s: (V, K) class scores, rare: log p(value | leaf), e: (V) shift of the mean
  vector<Nd> T; vector<int> ix, buf, cnt; int target = 0; const int* par = nullptr; int npar = 0;
  const u8* col(int f) const { return code + (size_t)f * N; }
  bool goes_left(int f, int c, u8 v) const { return cat[f] ? v == c : v <= c; }
  double ll(const int* t, int v) const { double s = 0; for (int k = 0; k < K; k++) { int n = 0; for (int a = 0; a < v; a++) { s += L[t[k * v + a]]; n += t[k * v + a]; } s -= L[n]; } if (disc <= 0) return s;
    double q = 0; int all = 0; for (int a = 0; a < v; a++) { int n = 0; for (int k = 0; k < K; k++) { q += L[t[k * v + a]]; n += t[k * v + a]; } q -= L[n]; all += n; } for (int k = 0; k < K; k++) { int n = 0; for (int a = 0; a < v; a++) n += t[k * v + a]; q -= L[n]; } return (1 - disc) * s + disc * (q + L[all]); }
  int grow(int a, int b, int dep, int parent) {
    const int v = V[target], n = b - a, id = (int)T.size(); T.emplace_back(); const u8* B = col(target); vector<int> t(K * v, 0); for (int i = a; i < b; i++) t[y[ix[i]] * v + B[ix[i]]]++;
    vector<double> pk(K), s(v * K), rare(v); vector<int> nv(v, 0); double df = 0;
    for (int k = 0; k < K; k++) { int nk = 0, on = 0; for (int q = 0; q < v; q++) { nk += t[k * v + q]; on += t[k * v + q] > 0; nv[q] += t[k * v + q]; } pk[k] = (nk + prior[k]) / (n + 1.0); df += std::max(on - 1, 0); }
    { int on = 0; for (int q = 0; q < v; q++) on += nv[q] > 0; df = (1 - disc) * df + disc * std::max(on - 1, 0) * (K - 1); }
    for (int q = 0; q < v; q++) { double z = 0; rare[q] = std::log((nv[q] + 0.5) / (n + 0.5 * v)); for (int k = 0; k < K; k++) { s[q * K + k] = pk[k] * (parent >= 0 ? std::exp(T[parent].s[q * K + k]) : 1.0); z += s[q * K + k]; }
      for (int k = 0; k < K; k++) s[q * K + k] = std::log((t[k * v + q] + m * s[q * K + k] / z) / (nv[q] + m) / pk[k]); }
    if (this->t) { vector<double> e(v, 0.0); double mu = 0; for (int i = a; i < b; i++) { const double x = this->t[ix[i]]; mu += x; e[B[ix[i]]] += x; } mu /= n;
      for (int q = 0; q < v; q++) e[q] = (e[q] - nv[q] * mu + m * (parent >= 0 ? T[parent].e[q] : 0.0)) / (nv[q] + m); T[id].e = e; }
    T[id].s = s; T[id].rare = rare; if (dep >= depth || npar == 0 || n < 40) return id;
    const double base = ll(t.data(), v); double best = 0; int bf = -1, bc = 0; const int tries = std::min(npar, cand); vector<int> left(K * v), right(K * v);
    for (int e = 0; e < tries; e++) {
      const int f = par[npar <= cand ? e : rng.below(npar)], w = V[f]; const u8* A = col(f); cnt.assign((size_t)w * K * v, 0); for (int i = a; i < b; i++) cnt[((size_t)A[ix[i]] * K + y[ix[i]]) * v + B[ix[i]]]++;
      std::fill(left.begin(), left.end(), 0); const double fee = price * (0.5 * df * std::log((double)n) + std::log((double)tries * w));
      for (int c = 0; c + (cat[f] ? 0 : 1) < w; c++) {
        const int* q = &cnt[(size_t)c * K * v]; int nl = 0; for (int z = 0; z < K * v; z++) { left[z] = (cat[f] ? 0 : left[z]) + q[z]; right[z] = t[z] - left[z]; nl += left[z]; }
        if (nl < 10 || n - nl < 10) continue; const double gain = ll(left.data(), v) + ll(right.data(), v) - base - fee; if (gain > best) { best = gain; bf = f; bc = c; } } }
    if (bf < 0) return id;
    const u8* A = col(bf); int l = a, r = 0; for (int i = a; i < b; i++) { if (goes_left(bf, bc, A[ix[i]])) ix[l++] = ix[i]; else buf[r++] = ix[i]; } std::copy(buf.begin(), buf.begin() + r, ix.begin() + l);
    T[id].f = bf; T[id].c = bc; int x = grow(a, l, dep + 1, id); T[id].l = x; x = grow(l, b, dep + 1, id); T[id].r = x; return id;
  }
};
// Contribution of every column to every row, (C, d, R) with C = K classes, or 1 for two classes (log odds) and for
// regression, and log p(row) without the class. Training rows are scored by the model that did not see their fold. The
// other rows appear once per fold model, R = ntr + folds * (N - ntr), so that every score a tree ever meets comes from
// one fold model; the caller averages the predictions. Returns the mean leaves per tree.
extern "C" double lab_gen(const u8* code, const int* V, const u8* cat, const int* y, const int* fold, int ntr, int N, int d, int K, int folds, int depth, int orders, int cand, double price, double m, double seed, const double* t, double disc, float* out, double* rare) {
  Gen G((uint64_t)seed + 77); G.code = code; G.V = V; G.cat = cat; G.y = y; G.N = N; G.d = d; G.K = K; G.depth = depth; G.cand = cand; G.price = price; G.m = m; G.t = t; G.disc = disc; const int C = t || K == 2 ? 1 : K; G.buf.resize(ntr); G.L.assign(ntr + 1, 0.0); for (int i = 2; i <= ntr; i++) G.L[i] = i * std::log((double)i);
  const int R = ntr + folds * (N - ntr); std::fill(out, out + (size_t)R * C * d, 0.f); std::fill(rare, rare + R, 0.0); if (depth < 1) orders = 1; vector<vector<int>> P(orders, vector<int>(d)); double leaves = 0, trees = 0;
  for (int o = 0; o < orders; o++) { if (o % 2) { P[o].assign(P[o - 1].rbegin(), P[o - 1].rend()); continue; } std::iota(P[o].begin(), P[o].end(), 0); for (int i = d - 1; i > 0; i--) std::swap(P[o][i], P[o][G.rng.below(i + 1)]); }
  for (int q = 0; q < folds; q++) {
    vector<int> fit, see; for (int i = 0; i < ntr; i++) (fold[i] == q ? see : fit).push_back(i); const int own = (int)see.size(); for (int i = ntr; i < N; i++) see.push_back(i);
    G.prior.assign(K, 0.0); for (int i : fit) G.prior[y[i]] += 1; for (double& p : G.prior) p = (p + 1) / (fit.size() + K);
    for (int o = 0; o < orders; o++) for (int e = 0; e < d; e++) {
      const int j = P[o][e]; G.target = j; G.par = P[o].data(); G.npar = e; G.T.clear(); G.ix = fit; G.grow(0, (int)fit.size(), 0, -1); trees++; for (auto& t : G.T) leaves += t.f < 0; const u8* B = code + (size_t)j * N;
      for (size_t i = 0; i < see.size(); i++) { const int r = see[i], to = (int)i < own ? r : r + q * (N - ntr); const double w = 1.0 / orders; int t = 0; while (G.T[t].f >= 0) t = G.goes_left(G.T[t].f, G.T[t].c, code[(size_t)G.T[t].f * N + r]) ? G.T[t].l : G.T[t].r;
        const double* z = &G.T[t].s[B[r] * K]; for (int k = 0; k < C; k++) out[((size_t)k * d + j) * R + to] += (float)(w * (G.t ? G.T[t].e[B[r]] : C == 1 ? z[1] - z[0] : z[k])); rare[to] += w * G.T[t].rare[B[r]]; } }
  }
  return leaves / trees;
}
extern "C" int lab_fit(const double* X, const double* y, const u8* cat, int ntr, int nva, int nte, int d, int K, int task, const double* p, double* best_out, double* curve, double* info, double* imp_out, const double* init) {
  Lab L((uint64_t)p[SEED] + 1); L.init = init; L.p = p; L.ntr = ntr; L.nva = nva; L.nte = nte; L.N = ntr + nva + nte; L.d = d; L.K = K; L.task = task; return L.fit(X, y, cat, best_out, curve, info, imp_out);
}
