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
struct Split { double gain = -1; int f = -1, bin = -1; bool nan_left = true, cat = false; uint64_t mask[4] = {0, 0, 0, 0}; };
struct Node { int l = -1, r = -1, start = 0, len = 0, depth = 0, parent = -1, hist = -1, leaf = -1; double G = 0, H = 0, v = 0; Split s; };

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
  Rng rng; Lab(uint64_t s) : rng(s) {}
  int M = 0, MC = 0, D = 0;                       // projections, total columns
  vector<u8> bins;                        // (D, N) column-major
  vector<int> nb; vector<char> iscat;     // bins per column
  vector<vector<double>> ctr;             // bin centres (standardised) for linear-aware gain
  vector<int> num; vector<float> S;       // standardised numeric columns (dn, N)
  int dn = 0;
  vector<float> Pj;                       // projection values (M, N), standardised on train
  vector<float> Rw;                       // raw numeric columns, NaN -> train mean (dn, N)
  vector<int> cats;                       // raw categorical columns
  vector<double> imp;                     // accumulated gain per raw feature
  vector<vector<int>> pjf; vector<double> pgain;  // sources and accumulated gain of each projection
  vector<int> idx, tmp; vector<double> g, h, wt;
  vector<vector<Cell>> pool; vector<int> freeh;
  vector<int> cols; vector<int> colpos;   // active columns of this tree
  vector<Node> T; double s2 = 1;          // null-gain scale
  vector<int> prev_leaf;
  bool warm = false;                      // current round is a root-linear warm-up
  double P(int i) const { return p[i]; }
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
  double sc(double G, double H) const { return G * G / (H + P(L2)); }

  void find(Node& nd) {
    nd.s = Split(); if (nd.len < 2 * P(MIN_DATA)) return;
    if (P(MAX_DEPTH) > 0 && nd.depth >= P(MAX_DEPTH)) return;
    const Cell* H0 = pool[nd.hist].data();
    const double msl = P(MIN_DATA), mh = P(MIN_HESS), l2 = P(L2), n = nd.len, G = nd.G, H = nd.H;
    double base = sc(G, H), best = 1e-12; double cn = P(COLSAMPLE_NODE);
    const double gl = P(GAIN_LINEAR), l2l = P(GAIN_L2); const bool lin = gl > 0;
    for (size_t c = 0; c < cols.size(); c++) {
      if (cn < 1 && rng.u() >= cn) continue;
      int f = cols[c], k = nb[f]; const Cell* q = H0 + c * NB; if (k < 1) continue;
      double noise = P(RANDOM_STRENGTH) > 0 ? P(RANDOM_STRENGTH) * s2 * rng.normal() : 0;
      if (f >= d) noise -= P(OB_PENALTY) * s2;
      const Cell& ms = q[MISS]; bool has = ms.n > 0;
      if (iscat[f]) { find_cat(nd, q, f, k, base, noise, best); continue; }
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
  void find_cat(Node& nd, const Cell* q, int f, int k, double base, double noise, double& best) {
    int pr[NB], m = 0; double mg = std::max(1.0, P(CAT_MIN_GROUP)), cs = P(CAT_SMOOTH), l2 = P(L2) + P(CAT_L2);
    for (int b = 0; b < k; b++) if (q[b].n >= mg) pr[m++] = b;
    if (m < 2) return;
    std::stable_sort(pr, pr + m, [&](int a, int b) { return q[a].g / (q[a].h + cs) < q[b].g / (q[b].h + cs); });
    const Cell& ms = q[MISS]; double msl = P(MIN_DATA), mh = P(MIN_HESS);
    for (int dir = 0; dir < 2; dir++) {
      int lim = std::min(m - 1, (int)P(CAT_MAX)); double cg = ms.g, ch = ms.h, ct = ms.n; uint64_t mk[4] = {0, 0, 0, 0};
      for (int c = 0; c < lim; c++) {
        int b = dir ? pr[m - 1 - c] : pr[c]; cg += q[b].g; ch += q[b].h; ct += q[b].n; mk[b >> 6] |= 1ULL << (b & 63);
        double rn = nd.len - ct, rh = nd.H - ch; if (ct < msl || rn < msl || ch < mh || rh < mh) continue;
        double rg = nd.G - cg, gain = cg * cg / (ch + l2) + rg * rg / (rh + l2) - base + noise;
        if (gain > best) { best = gain; Split s; s.gain = gain; s.f = f; s.cat = true; s.nan_left = true; std::memcpy(s.mask, mk, sizeof mk); nd.s = s; }
      }
    }
  }
  void split(int i) {  // apply nodes[i].s, create children (histograms not built)
    Split s = T[i].s; const u8* b = &bins[(size_t)s.f * N]; int st = T[i].start, len = T[i].len, a = 0, c = 0;
    Node L, R; L.depth = R.depth = T[i].depth + 1; L.parent = R.parent = i;
    for (int j = 0; j < len; j++) { int r = idx[st + j]; if (go_left(s, b[r])) { idx[st + a++] = r; L.G += g[r]; L.H += h[r]; } else { tmp[c++] = r; R.G += g[r]; R.H += h[r]; } }
    std::memcpy(&idx[st + a], tmp.data(), sizeof(int) * c);
    L.start = st; L.len = a; R.start = st + a; R.len = c;
    T[i].l = (int)T.size(); T[i].r = T[i].l + 1; T.push_back(L); T.push_back(R);
    if (s.f < d) imp[s.f] += s.gain; else { pgain[s.f - d] += s.gain; for (int q : pjf[s.f - d]) imp[q] += s.gain / pjf[s.f - d].size(); }
  }
  void child_hists(int i) {
    int l = T[i].l, r = T[i].r; int sm = T[l].len <= T[r].len ? l : r, bg = sm == l ? r : l;
    build(T[sm]); subtract(T[bg], T[i], T[sm]); release(T[i]);
  }
  void grow(int m) {
    T.clear(); T.reserve(2 * (int)P(NUM_LEAVES) + 600); Node R; R.len = m; for (int j = 0; j < m; j++) { R.G += g[idx[j]]; R.H += h[idx[j]]; }
    T.push_back(R); build(T[0]);
    if (P(SYMMETRIC) > 0 && !warm) { grow_sym(); return; }
    find(T[0]); int leaves = 1; int cap = warm ? 1 : (int)P(NUM_LEAVES); vector<int> live(1, 0);
    while (leaves < cap) {
      int bi = -1; double bg = 0; for (size_t j = 0; j < live.size(); j++) if (T[live[j]].s.gain > bg) { bg = T[live[j]].s.gain; bi = (int)j; }
      if (bi < 0) break;
      int i = live[bi]; split(i); leaves++; int l = T[i].l, r = T[i].r; live[bi] = l; live.push_back(r);
      if (leaves >= cap) { release(T[i]); break; }
      child_hists(i); find(T[l]); find(T[r]);
    }
    for (auto& nd : T) release(nd);
  }
  void grow_sym() {
    vector<int> lev(1, 0); int dep = (int)P(MAX_DEPTH); double l2 = P(L2);
    vector<double> acc(NB);
    for (int L = 0; L < dep; L++) {
      double best = 1e-12; Split bs; double base = 0; for (int i : lev) base += T[i].H > 0 ? sc(T[i].G, T[i].H) : 0;
      for (size_t c = 0; c < cols.size(); c++) {
        int f = cols[c], k = nb[f]; if (k < 2 && !(k == 1)) continue; if (P(COLSAMPLE_NODE) < 1 && rng.u() >= P(COLSAMPLE_NODE)) continue;
        double noise = P(RANDOM_STRENGTH) > 0 ? P(RANDOM_STRENGTH) * s2 * rng.normal() : 0; if (f >= d) noise -= P(OB_PENALTY) * s2;
        bool has = false; for (int i : lev) has |= pool[T[i].hist][c * NB + MISS].n > 0;
        for (int md = 0; md < ((has && P(NAN_LEARN) > 0) ? 2 : 1); md++) {
          int last = md ? k : k - 1; std::fill(acc.begin(), acc.end(), 0.0);
          for (int i : lev) { const Cell* q = &pool[T[i].hist][c * NB]; double cg = md ? 0 : q[MISS].g, ch = md ? 0 : q[MISS].h;
            for (int b = 0; b < last; b++) { cg += q[b].g; ch += q[b].h; double rg = T[i].G - cg, rh = T[i].H - ch; acc[b] += cg * cg / (ch + l2) + rg * rg / (std::max(rh, 0.0) + l2); } }
          for (int b = 0; b < last; b++) { double gain = acc[b] - base + noise; if (gain > best) { best = gain; bs = Split(); bs.gain = gain; bs.f = f; bs.bin = b; bs.nan_left = md == 0; } }
        }
      }
      if (bs.f < 0) break;
      vector<int> nx; for (int i : lev) { T[i].s = bs; T[i].s.gain = bs.gain / lev.size(); split(i); nx.push_back(T[i].l); nx.push_back(T[i].r); }
      if (L + 1 < dep) for (int i : lev) child_hists(i);
      lev.swap(nx);
    }
    for (auto& nd : T) release(nd);
  }

  // Approximate quantile bins through a fine uniform grid over the central 99% range (train rows only).
  void bin_projection(int m, float* v) {
    static const int GC = 2048; const int B = std::min(254, (int)P(MAX_BINS)); vector<float> q; int step = std::max(1, ntr / 1024);
    for (int i = rng.below(step); i < ntr; i += step) q.push_back(v[i]);
    std::sort(q.begin(), q.end()); float lo = q[(size_t)(0.005 * (q.size() - 1))], hi = q[(size_t)(0.995 * (q.size() - 1))];
    u8* b = &bins[(size_t)(d + m) * N]; if (!(hi > lo) || !std::isfinite(hi - lo)) { lo = q.front(); hi = q.back(); }
    if (!(hi > lo) || !std::isfinite(hi - lo)) { std::fill(b, b + N, (u8)0); nb[d + m] = 0; std::fill(v, v + N, 0.f); return; }
    float sc_ = (GC - 1) / (hi - lo); vector<int> cell(N), cnt(GC, 0);
    for (int i = 0; i < N; i++) { float c = (v[i] - lo) * sc_; cell[i] = c > 0 ? (c < GC - 1 ? (int)c : GC - 1) : 0; }
    for (int i = 0; i < ntr; i++) cnt[cell[i]]++;
    vector<u8> lut(GC); double per = (double)ntr / B, acc = 0; int cur = 0; for (int c = 0; c < GC; c++) { lut[c] = (u8)cur; acc += cnt[c]; if (acc >= (cur + 1) * per && cur < B - 1 && cnt[c]) cur = std::min(B - 1, std::max(cur + 1, (int)(acc / per))); }
    // Compact the codes so that every bin id below nb is reachable.
    int used = -1, last = -1; for (int c = 0; c < GC; c++) { if (lut[c] != last) { last = lut[c]; used++; } lut[c] = (u8)used; }
    nb[d + m] = used + 1; for (int i = 0; i < N; i++) b[i] = lut[cell[i]];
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
    double bar = INF; int keep = (int)(P(OB_KEEP) * M);
    if (keep > 0) { vector<double> o(pgain.begin(), pgain.begin() + M); std::nth_element(o.begin(), o.begin() + (keep - 1), o.end(), [](double a, double b) { return a > b; }); bar = std::max(o[keep - 1], 1e-300); }
    for (int m = 0; m < M; m++) {
      if (pgain[m] >= bar) { pgain[m] *= P(OB_DECAY); continue; }
      pgain[m] = 0; int z = 2; while (z < (int)P(OB_NNZ) && rng.u() < 0.5) z++; z = std::min(z, nn);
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
      pjf[m].clear(); for (int a : fs) pjf[m].push_back(num[a]); if (gc >= 0) pjf[m].push_back(gc);
    }
  }

  // Ridge leaf over the listed representation columns; writes per-row outputs.
  void fit_leaf_linear(const Node& nd, const vector<int>& fs, double shrink_mean, vector<double>& out, const vector<int>& leaf_of, const vector<int>& rows_other) {
    int z = (int)fs.size(), n = nd.len; const int* ix = &idx[nd.start]; double G = nd.G, H = nd.H;
    auto col = [&](int f) { return f < dn ? &S[(size_t)f * N] : &Pj[(size_t)(f - dn) * N]; };
    vector<const float*> C(z); for (int a = 0; a < z; a++) C[a] = col(fs[a]);
    vector<double> A(z * z, 0.0), r(z, 0.0), mu(z, 0.0), lo(z, INF), hi(z, -INF), sd(z, 1.0); double tt = 0;
    vector<double> row(z);
    for (int i = 0; i < n; i++) { int q = ix[i]; double hi_ = h[q], gi = g[q]; tt += gi * gi / std::max(hi_, 1e-12);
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

  int fit(const double* X, const double* y, const u8* cat, double* best_out, double* curve, double* info, double* imp_out) {
    int B = std::min(254, (int)P(MAX_BINS)); M = (int)P(OB_NUM); if (P(OB_NUM) < 0) M = -1;
    for (int f = 0; f < d; f++) if (!cat[f]) num.push_back(f);
    dn = (int)num.size(); if (M < 0) M = (int)std::ceil(-P(OB_NUM) * dn); M = dn >= 2 ? std::min(M, 400) : 0;
    for (int f = 0; f < d; f++) if (cat[f]) cats.push_back(f); MC = cats.size() >= 2 ? (int)P(OB_CATS) : 0; D = d + M + MC;
    bins.assign((size_t)D * N, 0); nb.assign(D, 0); iscat.assign(D, 0); imp.assign(d, 0.0); ctr.assign(d, {}); pjf.assign(M + MC, {}); pgain.assign(M + MC, -1.0); S.assign((size_t)dn * N, 0.f); Rw.assign(M ? (size_t)dn * N : 0, 0.f); Pj.assign((size_t)M * N, 0.f);
    vector<double> v; 
    for (int f = 0; f < d; f++) {
      if (cat[f]) { double mx = -1; for (int i = 0; i < ntr; i++) { double x = X[(size_t)i * d + f]; if (x == x) mx = std::max(mx, x); } if (mx + 1 <= 250) { iscat[f] = 1; nb[f] = (int)mx + 1; for (int i = 0; i < N; i++) { double x = X[(size_t)i * d + f]; bins[(size_t)f * N + i] = (x == x && x <= mx) ? (u8)x : MISS; } continue; } }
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
    }
    int KK = std::max(1, K); vector<vector<double>> F(KK, vector<double>(N)); double ysd = 1, ymu = 0;
    if (task == 0) { for (int i = 0; i < ntr; i++) ymu += y[i]; ymu /= ntr; double q = 0; for (int i = 0; i < ntr; i++) q += (y[i] - ymu) * (y[i] - ymu); ysd = std::sqrt(q / ntr); if (!(ysd > 0)) ysd = 1; }
    else if (task == 1) { double m = 0; for (int i = 0; i < ntr; i++) m += y[i]; m /= ntr; m = std::min(std::max(m, 1e-6), 1 - 1e-6); std::fill(F[0].begin(), F[0].end(), std::log(m / (1 - m))); }
    else { vector<double> c(KK, 1e-3); for (int i = 0; i < ntr; i++) c[(int)y[i]]++; for (int k = 0; k < KK; k++) std::fill(F[k].begin(), F[k].end(), std::log(c[k] / ntr)); }
    idx.resize(ntr); tmp.resize(ntr); g.resize(ntr); h.resize(ntr); wt.assign(ntr, 1.0); vector<int> perm(ntr); std::iota(perm.begin(), perm.end(), 0);
    vector<double> out(N); vector<int> leaf_of(N); vector<vector<double>> pr(KK, vector<double>(task == 2 ? ntr : 0)); vector<int> other; vector<char> inbag(N, 0);
    double best = INF; int bestr = 0, since = 0, R = (int)P(ROUNDS), rounds = 0, m = ntr; double nleaves = 0, nob = 0, nsp = 0;
    int ref = std::max(1, (int)P(OB_REFRESH));
    for (int it = 0; it < R; it++) {
      rounds = it + 1;
      if (task == 2) for (int i = 0; i < ntr; i++) { double mx = -INF, s = 0; for (int k = 0; k < KK; k++) mx = std::max(mx, F[k][i]); for (int k = 0; k < KK; k++) s += pr[k][i] = std::exp(F[k][i] - mx); for (int k = 0; k < KK; k++) pr[k][i] /= s; }
      // row sampling: without replacement, or Bayesian bootstrap weights
      if (P(SUBSAMPLE) < 1) { m = std::max(2, (int)(P(SUBSAMPLE) * ntr)); for (int i = 0; i < m; i++) std::swap(perm[i], perm[i + rng.below(ntr - i)]); std::fill(wt.begin(), wt.end(), 0.0); for (int i = 0; i < m; i++) wt[perm[i]] = 1; }
      if (P(BAG_TEMP) > 0) { m = ntr; for (int i = 0; i < ntr; i++) wt[i] = std::pow(-std::log(std::max(rng.u(), 1e-12)), P(BAG_TEMP)); }
      warm = it < (int)P(WARM_LINEAR) && dn > 0;
      for (int k = 0; k < KK; k++) {
        double sg = 0, sh = 0;
        for (int i = 0; i < ntr; i++) { double gi, hi;
          if (task == 0) { gi = F[0][i] - (y[i] - ymu) / ysd; hi = 1; } else if (task == 1) { double q = 1 / (1 + std::exp(-F[0][i])); gi = q - y[i]; hi = std::max(q * (1 - q), 1e-6); } else { double q = pr[k][i]; double c = (double)KK / (KK - 1); gi = (q - ((int)y[i] == k)) * c; hi = std::max(q * (1 - q) * c, 1e-6); }
          if (P(BAG_TEMP) > 0) { gi *= wt[i]; hi *= wt[i]; } g[i] = gi; h[i] = hi; sg += gi * gi / std::max(hi, 1e-12); sh += 1; }
        s2 = sg / sh; if (P(RS_DECAY) > 0) s2 *= 1.0 / (1 + it * P(LR) * P(RS_DECAY));
        if (it % ref == 0) { if (M) make_projections(); if (MC) make_cat_crosses(); }
        cols.clear(); double ct = P(COLSAMPLE_TREE); for (int f = 0; f < d; f++) if (nb[f] >= 1 && (ct >= 1 || rng.u() < ct)) cols.push_back(f); if (cols.empty()) cols.push_back(rng.below(d)); for (int f = d; f < D; f++) if (nb[f] > 0) cols.push_back(f);
        int cnt = 0; if (P(SUBSAMPLE) < 1 && !(P(BAG_TEMP) > 0)) { for (int i = 0; i < ntr; i++) if (wt[i] > 0) idx[cnt++] = i; } else for (int i = 0; i < ntr; i++) idx[cnt++] = i;
        std::fill(inbag.begin(), inbag.end(), 0); for (int i = 0; i < cnt; i++) inbag[idx[i]] = 1; other.clear(); for (int i = 0; i < N; i++) if (!inbag[i]) other.push_back(i);
        vector<double> gs; if (P(TREND) > 0 && dn) { gs = g; detrend(cnt); }
        grow(cnt);
        if (!gs.empty()) { g = gs; for (auto& nd : T) { nd.G = 0; for (int i = 0; i < nd.len; i++) nd.G += g[idx[nd.start + i]]; } }
        // node values with optional smoothing towards the parent
        double ps = warm ? 0 : P(PATH_SMOOTH); int nl = 0; for (size_t i = 0; i < T.size(); i++) { Node& nd = T[i]; double raw = nd.H > 0 ? -nd.G / (nd.H + P(L2)) : 0; if (ps > 0 && nd.parent >= 0) { double a = nd.len / (nd.len + ps); raw = a * raw + (1 - a) * T[nd.parent].v; } nd.v = raw; if (nd.l < 0) nd.leaf = nl++; else { nsp++; if (nd.s.f >= d) nob++; } }
        nleaves += nl;
        for (Node& nd : T) if (nd.l < 0) for (int i = 0; i < nd.len; i++) leaf_of[idx[nd.start + i]] = nd.leaf;
        vector<double> lv(nl); for (Node& nd : T) if (nd.l < 0) lv[nd.leaf] = nd.v;
        for (int q : other) { int i = 0; while (T[i].l >= 0) i = go_left(T[i].s, bins[(size_t)T[i].s.f * N + q]) ? T[i].l : T[i].r; leaf_of[q] = T[i].leaf; }
        for (int i = 0; i < N; i++) out[i] = lv[leaf_of[i]];
        int lm = warm ? 1 : (int)P(LEAF);
        for (Node& nd : T) if (nd.l < 0 && nd.len > 0) {
          if (lm == 0) { if (P(LOO) > 0) for (int i = 0; i < nd.len; i++) { int q = idx[nd.start + i]; double hh = nd.H - h[q] + P(L2); if (hh > 1e-9) out[q] += P(LOO) * (-(nd.G - g[q]) / hh - out[q]); } continue; }
          vector<int> fs; if (lm == 1) { if (dn <= 64 || warm) { fs.resize(dn); std::iota(fs.begin(), fs.end(), 0); } }
          if (lm >= 2 || (lm == 1 && dn > 64 && !warm)) for (int i = nd.parent; i >= 0; i = T[i].parent) { int f = T[i].s.f, j = -1; if (f >= d) { if (f < d + M) j = dn + (f - d); } else if (!cat[f]) j = (int)(std::lower_bound(num.begin(), num.end(), f) - num.begin()); if (j >= 0 && std::find(fs.begin(), fs.end(), j) == fs.end() && (int)fs.size() < (int)P(LIN_MAX_FEATS)) fs.push_back(j); }
          if (fs.empty() || nd.len < std::max((double)P(MIN_LINEAR), P(LIN_ROWS_PER_COEF) * fs.size() + 2)) { if (P(LOO) > 0) for (int i = 0; i < nd.len; i++) { int q = idx[nd.start + i]; double hh = nd.H - h[q] + P(L2); if (hh > 1e-9) out[q] += P(LOO) * (-(nd.G - g[q]) / hh - out[q]); } continue; }
          fit_leaf_linear(nd, fs, nd.v, out, leaf_of, other);
        }
        double lr = warm ? 1.0 : P(LR); vector<double>& Fk = F[k]; for (int i = 0; i < N; i++) Fk[i] += lr * out[i];
        prev_leaf.assign(leaf_of.begin(), leaf_of.begin() + ntr);
      }
      double s = 0; for (int i = ntr; i < ntr + nva; i++) {
        if (task == 0) { double e = F[0][i] * ysd + ymu - y[i]; s += e * e; } else if (task == 1) { double z = F[0][i]; s += std::log1p(std::exp(-std::fabs(z))) + (z > 0 ? (1 - y[i]) * z : -y[i] * z); }
        else { double mx = -INF, t = 0; for (int k = 0; k < KK; k++) mx = std::max(mx, F[k][i]); for (int k = 0; k < KK; k++) t += std::exp(F[k][i] - mx); s -= F[(int)y[i]][i] - mx - std::log(t); } }
      s /= nva; if (task == 0) s = std::sqrt(s); curve[it] = s;
      if (s < best) { best = s; bestr = it + 1; since = 0; for (int k = 0; k < KK; k++) for (int i = ntr; i < N; i++) best_out[(size_t)k * (nva + nte) + i - ntr] = task == 0 ? F[k][i] * ysd + ymu : F[k][i]; }
      else if (++since >= P(PATIENCE)) break;
    }
    info[0] = best; info[1] = bestr; info[2] = rounds; info[3] = nleaves / (rounds * KK); info[4] = nsp > 0 ? nob / nsp : 0; for (int f = 0; f < d; f++) imp_out[f] = imp[f]; return 0;
  }
  // Remove the global ridge trend from the gradients used for growth only.
  void detrend(int cnt) {
    int z = std::min(dn, 64); vector<double> A(z * z, 0.0), r(z, 0.0), mu(z, 0.0), row(z), w(z); double G = 0, H = 0; for (int i = 0; i < cnt; i++) { int q = idx[i]; G += g[q]; H += h[q]; for (int a = 0; a < z; a++) { row[a] = S[(size_t)a * N + q]; mu[a] += h[q] * row[a]; r[a] -= g[q] * row[a]; } for (int a = 0; a < z; a++) { double t = h[q] * row[a]; for (int b = 0; b <= a; b++) A[a * z + b] += t * row[b]; } }
    double tm = -G / H; for (int a = 0; a < z; a++) { r[a] -= tm * mu[a]; mu[a] /= H; } for (int a = 0; a < z; a++) { for (int b = 0; b <= a; b++) A[a * z + b] -= H * mu[a] * mu[b]; A[a * z + a] += 0.01 * H + 1e-9; }
    if (!chol(A, z)) return; chol_solve(A, z, r.data(), w.data()); for (int i = 0; i < cnt; i++) { int q = idx[i]; double t = tm; for (int a = 0; a < z; a++) t += w[a] * (S[(size_t)a * N + q] - mu[a]); g[q] += h[q] * t * P(TREND); }
  }
};
extern "C" int lab_fit(const double* X, const double* y, const u8* cat, int ntr, int nva, int nte, int d, int K, int task, const double* p, double* best_out, double* curve, double* info, double* imp_out) {
  Lab L((uint64_t)p[SEED] + 1); L.p = p; L.ntr = ntr; L.nva = nva; L.nte = nte; L.N = ntr + nva + nte; L.d = d; L.K = K; L.task = task; return L.fit(X, y, cat, best_out, curve, info, imp_out);
}
