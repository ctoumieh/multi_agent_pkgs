// grid_passes.hpp: counters -> the planner's grid with separable byte passes (ARM NEON): the classification (>= occupied_threshold
// occupied 100, <= free_threshold free 0, else unknown -1), then the map builder's SetUncertainToUnknown (a cube of
// ceil(inflation_dist / voxel) around every unknown voxel of the interior becomes unknown unless occupied), InflateObstacles (the
// builder's CreateMask sphere) and its potential field (the same mask's values by squared distance), each as passes over the whole
// grid instead of a mask stamped around every voxel. The same grid as the builder's own steps, voxel for voxel (11 Dec 2026: step
// against step on every cloud of 6 synthetic runs at 20 and 10 cm, and the published maps of 24 synthetic runs against the builder
// before). In the full stack 0.6 instead of 16.8 ms a cloud on 20-cm grids; 7.3 ms on 10-cm grids, where the builder's own steps
// take 0.4-1.1 s. Where NEON is not available (the x86 host) the map builder keeps its own steps (MAPPING_UTIL_GRID_PASSES).
#pragma once
#if defined(__ARM_NEON) || defined(__aarch64__)
#define MAPPING_UTIL_GRID_PASSES 1
#include <arm_neon.h>
#include <omp.h>
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mapping_util {
namespace grid {

// ---- separable byte-wise passes on a nx x ny x nz grid (x fastest) ----
struct G {
  int nx, ny, nz;
  size_t nxy, N;
};
static inline uint8_t sat(uint8_t a, uint8_t b) {
  const uint8_t s = a + b;
  return s < a ? 255 : s;
}
template <bool MAX>
static inline void fold(uint8_t* o, const uint8_t* a, size_t n, uint8_t s2) {
  size_t x = 0;
  const uint8x16_t v2 = vdupq_n_u8(s2);
  for (; x + 16 <= n; x += 16) {
    const uint8x16_t ov = vld1q_u8(o + x), av = vld1q_u8(a + x);
    vst1q_u8(o + x, MAX ? vmaxq_u8(ov, av) : vminq_u8(ov, vqaddq_u8(av, v2)));
  }
  for (; x + 8 <= n; x += 8) {
    const uint8x8_t ov = vld1_u8(o + x), av = vld1_u8(a + x);
    vst1_u8(o + x, MAX ? vmax_u8(ov, av) : vmin_u8(ov, vqadd_u8(av, vget_low_u8(v2))));
  }
  for (; x < n; x++) {
    const uint8_t av = a[x];
    o[x] = MAX ? std::max(o[x], av) : std::min(o[x], sat(av, s2));
  }
}
template <bool MAX>
static void pass_x(const G& g, const uint8_t* in, uint8_t* out, int w) {
#pragma omp parallel
  {
    std::vector<uint8_t> pad(g.nx + 2 * w + 16, MAX ? 0 : 255);
#pragma omp for schedule(static)
    for (int z = 0; z < g.nz; z++)
      for (int y = 0; y < g.ny; y++) {
        const size_t b = size_t(g.nx) * (y + size_t(g.ny) * z);
        std::memcpy(pad.data() + w, in + b, g.nx);
        uint8_t* o = out + b;
        std::memcpy(o, in + b, g.nx);
        for (int s = 1; s <= w; s++) {
          const uint8_t s2 = uint8_t(std::min(255, s * s));
          fold<MAX>(o, pad.data() + w - s, g.nx, s2);
          fold<MAX>(o, pad.data() + w + s, g.nx, s2);
        }
      }
  }
}
template <bool MAX>
static void pass_y(const G& g, const uint8_t* in, uint8_t* out, int w) {
#pragma omp parallel for schedule(static)
  for (int z = 0; z < g.nz; z++)
    for (int y = 0; y < g.ny; y++) {
      uint8_t* o = out + size_t(g.nx) * (y + size_t(g.ny) * z);
      std::memcpy(o, in + size_t(g.nx) * (y + size_t(g.ny) * z), g.nx);
      for (int s = 1; s <= w; s++) {
        const uint8_t s2 = uint8_t(std::min(255, s * s));
        for (int sg = -1; sg <= 1; sg += 2) {
          const int yy = y + sg * s;
          if (yy < 0 || yy >= g.ny) continue;
          fold<MAX>(o, in + size_t(g.nx) * (yy + size_t(g.ny) * z), g.nx, s2);
        }
      }
    }
}
static void sweep(const G& g, int axis, const uint8_t* src, uint8_t* out, const uint8_t* T) {
  const uint8x16_t tbl = vld1q_u8(T), one = vdupq_n_u8(1), c15 = vdupq_n_u8(15), z = vdupq_n_u8(0);
  const size_t L = axis == 2 ? g.nxy : size_t(g.nx), step = L;
  const int n = axis == 2 ? g.nz : g.ny, outer = axis == 2 ? 1 : g.nz;
  const size_t chunk = axis == 2 ? 2000 : L;
  const int nch = int((L + chunk - 1) / chunk);
#pragma omp parallel for schedule(static)
  for (int job = 0; job < outer * nch; job++) {
    const int o = job / nch;
    const size_t c0 = size_t(job % nch) * chunk, c1 = std::min(L, c0 + chunk);
    const size_t base = axis == 2 ? 0 : g.nxy * o;
    for (size_t x0 = c0; x0 < c1; x0 += 16) {
      const size_t x = std::min(x0, c1 - 16);
      uint8x16_t run = c15;
      for (int i = 0; i < n; i++) {
        const size_t q = base + step * i + x;
        run = vbslq_u8(vceqq_u8(vld1q_u8(src + q), z), vminq_u8(vaddq_u8(run, one), c15), z);
        vst1q_u8(out + q, run);
      }
      run = c15;
      for (int i = n - 1; i >= 0; i--) {
        const size_t q = base + step * i + x;
        run = vbslq_u8(vceqq_u8(vld1q_u8(src + q), z), vminq_u8(vaddq_u8(run, one), c15), z);
        vst1q_u8(out + q, vqtbl1q_u8(tbl, vminq_u8(run, vld1q_u8(out + q))));
      }
    }
  }
}
static void dstep(const G& g, int axis, const uint8_t* in, uint8_t* out, int st) {
  if (axis == 0) {
#pragma omp parallel for schedule(static)
    for (int z = 0; z < g.nz; z++)
      for (int y = 0; y < g.ny; y++) {
        const size_t b = size_t(g.nx) * (y + size_t(g.ny) * z);
        const uint8_t* i = in + b;
        uint8_t* o = out + b;
        std::memcpy(o, i, g.nx);
        fold<true>(o + st, i, g.nx - st, 0);
        fold<true>(o, i + st, g.nx - st, 0);
      }
  }
}
static uint8_t* dilate_cube(const G& g, uint8_t* a, uint8_t* b, int w) {  // returns the buffer holding the result
  uint8_t T[16];
  for (int d = 0; d < 16; d++) T[d] = d <= w ? 1 : 0;
  sweep(g, 2, a, b, T);
  sweep(g, 1, b, a, T);
  int hw = 0;
  while (hw < w) {
    const int st = std::min(hw + 1, w - hw);
    dstep(g, 0, a, b, st);
    std::swap(a, b);
    hw += st;
  }
  return a;
}
static void sqdist(const G& g, uint8_t* a, uint8_t* b, int w) {
  uint8_t T[16];
  for (int d = 0; d < 16; d++) T[d] = d <= w ? uint8_t(d * d) : 255;
  uint8_t* src = a;
  const size_t N = g.N;
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < N; i += 16) {
    const size_t j = std::min(i, N - 16);
    vst1q_u8(src + j, vceqq_u8(vld1q_u8(src + j), vdupq_n_u8(0)));
  }
  sweep(g, 2, src, b, T);
  pass_y<false>(g, b, a, w);
  pass_x<false>(g, a, b, w);
}
// the map builder's CreateMask (voxel_grid.cpp), literally
static std::vector<std::pair<Eigen::Vector3i, int8_t>> create_mask(double mask_dist, double pow, double res) {
  std::vector<std::pair<Eigen::Vector3i, int8_t>> mask;
  const double h_max = 100;
  const int rn = std::ceil(mask_dist / res);
  Eigen::Vector3i n;
  if (mask_dist > 0)
    for (n(0) = -rn; n(0) <= rn; n(0)++)
      for (n(1) = -rn; n(1) <= rn; n(1)++)
        for (n(2) = -rn; n(2) <= rn; n(2)++) {
          double dist = std::hypot(std::hypot(n(0), n(1)), n(2));
          dist = std::abs(dist - 1);
          if (dist * res >= mask_dist) continue;
          const double h = h_max * std::pow((1 - (double)std::hypot(std::hypot(n(0), n(1)), n(2)) / (rn + 1)), pow);
          if (h > 1e-3) mask.push_back(std::make_pair(n, (int8_t)h));
        }
  return mask;
}
static std::vector<int> mask_table(const std::vector<std::pair<Eigen::Vector3i, int8_t>>& m, int rn, int& d2max) {
  std::vector<int> t(3 * rn * rn + 1, -2);
  d2max = -1;
  int conflicts = 0;
  for (const auto& e : m) {
    const int d2 = e.first.squaredNorm();
    if (t[d2] != -2 && t[d2] != e.second) {
      conflicts++;
      t[d2] = std::max<int>(t[d2], e.second);
    } else
      t[d2] = e.second;
  }
  if (conflicts)
    std::fprintf(stderr,
                 "[map_builder] mask (radius %d voxels): %d offsets with another value than an offset of the same length; the "
                 "table keeps the largest\n",
                 rn, conflicts);
  Eigen::Vector3i n;
  for (n(0) = -rn; n(0) <= rn; n(0)++)
    for (n(1) = -rn; n(1) <= rn; n(1)++)
      for (n(2) = -rn; n(2) <= rn; n(2)++) {
        int& v = t[n.squaredNorm()];
        if (v == -2) v = -1;
      }
  int last = 127;
  bool ended = false;
  for (size_t d2 = 0; d2 < t.size(); d2++) {
    if (t[d2] == -2) continue;
    if (t[d2] < 0) {
      ended = true;
      continue;
    }
    if (ended || t[d2] > last) throw std::runtime_error("mask not monotone");
    last = t[d2];
    d2max = int(d2);
  }
  for (int d2 = 0; d2 <= d2max; d2++)
    if (t[d2] == -1) throw std::runtime_error("mask has a hole");
  return t;
}
// counters -> the planner's grid: classification (>= 1 occupied 100, <= -1 free 0, else unknown -1), then the builder's
// SetUncertainToUnknown, InflateObstacles and potential field
struct PostCtx {
  G g;
  int cs, rinf, rpot, inf_d2max, pot_d2max;
  std::vector<int> pot_tab;
  std::vector<uint8_t> a, b;
  double ms[4] = {0, 0, 0, 0};  // the last run: classification, unknown margin, inflation, potential field [ms]
  PostCtx(const G& gg, double vs, double infl, double pot, double powv) : g(gg), a(gg.N), b(gg.N) {
    cs = int(std::ceil(infl / vs));
    rinf = int(std::ceil(infl / vs));
    auto mi = create_mask(infl, 1, vs);
    mask_table(mi, rinf, inf_d2max);
    rpot = int(std::ceil(pot / vs));
    auto mp = create_mask(pot, powv, vs);
    pot_tab = mask_table(mp, rpot, pot_d2max);
    if (rinf > 15 || rpot > 15 || inf_d2max > 254 || pot_d2max > 254)
      throw std::runtime_error("masks too large for the byte passes");
    if (g.nx < 16 || g.N < 16) throw std::runtime_error("grid too small for the byte passes (fewer than 16 voxels along x)");
  }
  void run(const int8_t* val, int8_t* out, int occ_thr = 1,
           int free_thr = -1) {  // thresholds: the builder's occupied_ / free_threshold
    const G& G_ = g;
    const size_t N = g.N;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_ = [](std::chrono::steady_clock::time_point a0, std::chrono::steady_clock::time_point a1) {
      return std::chrono::duration<double, std::milli>(a1 - a0).count();
    };
    const auto t0 = now();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) out[i] = val[i] >= occ_thr ? 100 : (val[i] <= free_thr ? 0 : -1);
    const auto t1 = now();
#pragma omp parallel for schedule(static)
    for (int z = 0; z < G_.nz; z++)
      for (int y = 0; y < G_.ny; y++) {
        const size_t r = size_t(G_.nx) * (y + size_t(G_.ny) * z);
        uint8_t* ar = a.data() + r;
        if (!(z >= cs && z < G_.nz - cs && y >= cs && y < G_.ny - cs)) {
          std::memset(ar, 0, G_.nx);
          continue;
        }
        const int8_t* orow = out + r;
        for (int x = 0; x < G_.nx; x += 16) {
          const int xx = std::min(x, G_.nx - 16);
          vst1q_u8(ar + xx, vandq_u8(vceqq_u8(vreinterpretq_u8_s8(vld1q_s8(orow + xx)), vdupq_n_u8(255)), vdupq_n_u8(1)));
        }
        std::memset(ar, 0, cs);
        std::memset(ar + G_.nx - cs, 0, cs);
      }
    const uint8_t* dl = dilate_cube(g, a.data(), b.data(), cs);
    const int8x16_t unk = vdupq_n_s8(-1), occ = vdupq_n_s8(100);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i += 16) {
      const size_t j = std::min(i, N - 16);
      const int8x16_t o = vld1q_s8(out + j);
      const uint8x16_t m = vandq_u8(vtstq_u8(vld1q_u8(dl + j), vld1q_u8(dl + j)), vmvnq_u8(vceqq_s8(o, occ)));
      vst1q_s8(out + j, vbslq_s8(m, unk, o));
    }
    const auto t2 = now();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i += 16) {
      const size_t j = std::min(i, N - 16);
      vst1q_u8(a.data() + j, vmvnq_u8(vceqq_s8(vld1q_s8(out + j), occ)));
    }
    sqdist(g, a.data(), b.data(), rinf);
    const uint8x16_t lim = vdupq_n_u8(uint8_t(inf_d2max));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i += 16) {
      const size_t j = std::min(i, N - 16);
      const int8x16_t o = vbslq_s8(vcleq_u8(vld1q_u8(b.data() + j), lim), occ, vld1q_s8(out + j));
      vst1q_s8(out + j, o);
      vst1q_u8(a.data() + j, vmvnq_u8(vceqq_s8(o, occ)));
    }
    const auto t3 = now();
    sqdist(g, a.data(), b.data(), rpot);
    uint8_t tab[256];
    for (int d2 = 0; d2 < 256; d2++) tab[d2] = (d2 <= pot_d2max && pot_tab[d2] > 0) ? uint8_t(pot_tab[d2]) : 0;
    uint8x16x4_t T0, T1, T2, T3;
    for (int q = 0; q < 4; q++) {
      T0.val[q] = vld1q_u8(tab + 16 * q);
      T1.val[q] = vld1q_u8(tab + 64 + 16 * q);
      T2.val[q] = vld1q_u8(tab + 128 + 16 * q);
      T3.val[q] = vld1q_u8(tab + 192 + 16 * q);
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i += 16) {
      const size_t j = std::min(i, N - 16);
      const uint8x16_t d = vld1q_u8(b.data() + j), c64 = vdupq_n_u8(64);
      const uint8x16_t v =
          vorrq_u8(vorrq_u8(vqtbl4q_u8(T0, d), vqtbl4q_u8(T1, vsubq_u8(d, c64))),
                   vorrq_u8(vqtbl4q_u8(T2, vsubq_u8(d, vdupq_n_u8(128))), vqtbl4q_u8(T3, vsubq_u8(d, vdupq_n_u8(192)))));
      const int8x16_t o = vld1q_s8(out + j);
      const int8x16_t mx = vreinterpretq_s8_u8(vmaxq_u8(vreinterpretq_u8_s8(o), v));
      vst1q_s8(out + j, vbslq_s8(vceqq_s8(o, unk), o, mx));
    }
    const auto t4 = now();
    ms[0] = ms_(t0, t1);
    ms[1] = ms_(t1, t2);
    ms[2] = ms_(t2, t3);
    ms[3] = ms_(t3, t4);
  }
};
}  // namespace grid
}  // namespace mapping_util
#endif
