// free_space.hpp: the map builder's per-cloud free space and counter update on plain arrays (x fastest, the VoxelGrid layout).
//   RaysStop     the stop grid of the rays: 100 where the cloud has a point (any point, the other drones' too), -1 elsewhere
//   FreeRaysProj the rays' free space computed by projection (free_space_method "projective"): a voxel is cleared (0) when it
//                lies in a camera's field of view (the first camera, in the depth node's order, whose field holds it; the rays'
//                test: |angle| in the camera's z-x plane < hfov / 2, in its z-y plane < vfov / 2) and no voxel with a point lies
//                between that camera's centre and it: a z-buffer per camera of the voxels with points, each splatted over its
//                angular radius (splat, voxels) at its entry distance; a voxel is tested along its centre ray and 8 rays around
//                it (sample radius vsr, voxels). Blocks of 4 x 4 x 4 voxels wholly in front of or wholly behind the z-buffer are
//                decided at once, with bounds that keep the result the voxel-by-voxel one. Where the cloud has no point a camera
//                sees to the border, as the rays do. Against the rays (11 Dec 2026): 98.0-99.8 % of the voxels in the same class
//                (unknown / free / occupied) on synthetic scenes, 98.0-98.5 % in flight on the replay of the 8 Dec flight (96 %
//                on the ground, where the layer just above the floor further out stays unknown); it clears the far corners of
//                the window that fall between the rays. In the full stack (2 threads) 4 instead of 10 ms a cloud on 20-cm grids,
//                26 instead of 77 ms on 10-cm grids.
//   MergeStatus  the merge of the rays: 100 -> +1 where the voxel has >= min_points points not from another drone, 0 -> -1,
//                -1 -> unchanged
// Portable C++ and OpenMP; NEON where it is there (the merge, the projective method's list of voxels with points), the same results.
#pragma once
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define MAPPING_UTIL_FS_NEON 1
#endif
#include <omp.h>
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mapping_util {
namespace fs {

struct Cam {                   // a camera in grid coordinates (voxel units)
  Eigen::Vector3f p, x, y, z;  // centre; axes: x right, y down, z forward
  float ch2 = 0, cv2 = 0;      // cos^2 of hfov / 2, vfov / 2
  float hh = 0, hv = 0;        // hfov / 2, vfov / 2 [rad]
};

static inline float atan2f_fast(float y, float x) {  // max error ~1e-5 rad
  const float ax = std::fabs(x), ay = std::fabs(y), mx = std::max(ax, ay), mn = std::min(ax, ay);
  const float t = mn / (mx + 1e-30f), t2 = t * t;
  float a =
      t * (0.99997726f + t2 * (-0.33262347f + t2 * (0.19354346f + t2 * (-0.11643287f + t2 * (0.05265332f + t2 * -0.01172120f)))));
  a = ay > ax ? 1.57079637f - a : a;
  a = x < 0.f ? 3.14159274f - a : a;
  return y < 0.f ? -a : a;
}

// the rays' field-of-view test on the direction d (from the camera centre), and the direction in camera coordinates
static inline bool InFov(const Cam& c, float dx, float dy, float dz, float& X, float& Y, float& Z) {
  X = c.x(0) * dx + c.x(1) * dy + c.x(2) * dz;
  Y = c.y(0) * dx + c.y(1) * dy + c.y(2) * dz;
  Z = c.z(0) * dx + c.z(1) * dy + c.z(2) * dz;
  if (!(Z > 0.f)) return false;
  const float z2 = Z * Z;
  return z2 > c.ch2 * (X * X + z2) && z2 > c.cv2 * (Y * Y + z2);
}

static inline void RaysStop(const int8_t* acc, int8_t* stop, size_t n) {
#pragma omp parallel for schedule(static)
  for (long i = 0; i < long(n); i++) stop[i] = acc[i] > 0 ? 100 : -1;
}

static inline void MergeStatusScalar(const int8_t* stop, const int8_t* acc, const int8_t* drn, int8_t* val, size_t n, int minp, int vmin,
                                     int vmax) {
#pragma omp parallel for schedule(static)
  for (long i = 0; i < long(n); i++) {
    const int s = stop[i];
    if (s == -1) continue;
    const int v = val[i];
    if (s == 100) {
      if (acc[i] - drn[i] >= minp) val[i] = int8_t(std::min(vmax, v + 1));
    } else if (s == 0) {
      val[i] = int8_t(std::max(vmin, v - 1));
    }
  }
}
// The merge 16 voxels an instruction where NEON is there: the counters are within [vmin, vmax], the point counts within [0, 127]
// (acc - drn fits an int8), +1 / -1 saturating then bounded gives MergeStatusScalar's values; parameters beyond those ranges, and the
// last voxels of a grid that is not a multiple of 16, the scalar loop (11 Dec 2026: the same counters on 648 clouds, 0.58 -> 0.10 ms a
// cloud on 2 threads).
static inline void MergeStatus(const int8_t* stop, const int8_t* acc, const int8_t* drn, int8_t* val, size_t n, int minp, int vmin,
                               int vmax) {
#if defined(MAPPING_UTIL_FS_NEON)
  if (minp < -127 || minp > 127 || vmin < -127 || vmax > 126 || vmin > vmax) {
    MergeStatusScalar(stop, acc, drn, val, n, minp, vmin, vmax);
    return;
  }
  const int8x16_t c100 = vdupq_n_s8(100), c0 = vdupq_n_s8(0), one = vdupq_n_s8(1), lo = vdupq_n_s8(int8_t(vmin)), hi = vdupq_n_s8(int8_t(vmax)),
                  mp = vdupq_n_s8(int8_t(minp));
  const long n16 = long(n / 16) * 16;
#pragma omp parallel for schedule(static)
  for (long i = 0; i < n16; i += 16) {
    const int8x16_t s = vld1q_s8(stop + i), v = vld1q_s8(val + i), diff = vsubq_s8(vld1q_s8(acc + i), vld1q_s8(drn + i));
    const uint8x16_t up = vandq_u8(vceqq_s8(s, c100), vcgeq_s8(diff, mp)), dn = vceqq_s8(s, c0);
    const int8x16_t inc = vminq_s8(vqaddq_s8(v, one), hi), dec = vmaxq_s8(vqsubq_s8(v, one), lo);
    vst1q_s8(val + i, vbslq_s8(up, inc, vbslq_s8(dn, dec, v)));
  }
  if (size_t(n16) < n) MergeStatusScalar(stop + n16, acc + n16, drn + n16, val + n16, n - n16, minp, vmin, vmax);
#else
  MergeStatusScalar(stop, acc, drn, val, n, minp, vmin, vmax);
#endif
}

struct FreeRaysProj {
  float rho = 0.f;  // z-buffer pixel [rad]; 0: res_factor voxels at the grid's half-diagonal
  float res_factor = 0.25f;
  float splat = 0.75f;  // angular radius of a voxel with points, in voxels at its distance
  float vsr = 0.25f;    // > 0: a voxel whose centre ray is blocked is still cleared when one of 8 rays at this radius (voxels,
                        //      at its distance) around its centre is not (the rays clear a voxel any of their rays crosses)
  bool blocks = true;   // the 4 x 4 x 4 block culling (exact); false: voxel by voxel (the reference)
  int T = 8;            // z-buffer tiles for the blocks [pixels]
  std::vector<int> W, H, TW, TH;    // per camera: z-buffer and tile sizes
  std::vector<std::vector<float>> zb, tmin, tmax;
  double ms_prep = 0, ms_splat = 0, ms_tiles = 0, ms_class = 0;  // the last run's parts
  std::vector<int> hits;
  std::vector<std::vector<int>> hits_t;   // per thread (the NEON scan)
  long blocks8 = 0, blocks8_decided = 0;  // the last run: 8^3 blocks, decided as a whole
  // stop: in = RaysStop (100 where points), out = 0 for the voxels cleared; nx, ny, nz the grid
  void run(const std::vector<Cam>& cams, int8_t* stop, int nx, int ny, int nz) {
    const int nc = int(cams.size());
    if (nc == 0) return;
    auto tnow = [] { return std::chrono::steady_clock::now(); };
    auto tms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = tnow();
    if (rho <= 0.f) {  // a quarter of the angle of one voxel seen from the grid's half-diagonal
      const float hd = 0.5f * std::sqrt(float(nx) * nx + float(ny) * ny + float(nz) * nz);
      rho = res_factor / hd;
    }
    zb.resize(nc);
    tmin.resize(nc);
    tmax.resize(nc);
    W.resize(nc);
    H.resize(nc);
    TW.resize(nc);
    TH.resize(nc);
    for (int c = 0; c < nc; c++) {
      W[c] = int(std::ceil(2.f * cams[c].hh / rho)) + 1;
      H[c] = int(std::ceil(2.f * cams[c].hv / rho)) + 1;
      zb[c].assign(size_t(W[c]) * H[c], 1e30f);
    }
    const size_t nxy = size_t(nx) * ny, N = nxy * nz;
    hits.clear();
#if defined(MAPPING_UTIL_FS_NEON)
    {   // 16 voxels a test on all threads, each thread a contiguous range: the list in the same order
      const int nt = omp_get_max_threads();
      if (int(hits_t.size()) < nt) hits_t.resize(nt);
      const long nch = long((N + 15) / 16);
#pragma omp parallel
      {
        std::vector<int>& my = hits_t[omp_get_thread_num()];
        my.clear();
        const int8x16_t c100 = vdupq_n_s8(100);
#pragma omp for schedule(static)
        for (long q = 0; q < nch; q++) {
          const size_t i0 = size_t(q) * 16, i1 = std::min(N, i0 + 16);
          if (i1 == i0 + 16 && vmaxvq_u8(vceqq_s8(vld1q_s8(stop + i0), c100)) == 0) continue;
          for (size_t i = i0; i < i1; i++)
            if (stop[i] == 100) my.push_back(int(i));
        }
      }
      for (int t = 0; t < nt; t++) hits.insert(hits.end(), hits_t[t].begin(), hits_t[t].end());
    }
#else
    for (size_t i = 0; i < N; i++)
      if (stop[i] == 100) hits.push_back(int(i));
#endif
    const auto t1 = tnow();
    // z-buffers: every voxel with points, in every camera whose (enlarged) field holds it, splatted at its entry distance; one camera
    // per thread
#pragma omp parallel for schedule(dynamic, 1)
    for (int c = 0; c < nc; c++) {
      const Cam& C = cams[c];
      float* Z = zb[c].data();
      const int w = W[c], h = H[c];
      for (size_t q = 0; q < hits.size(); q++) {
        const int i = hits[q];
        const int ix = i % nx, iy = (i / nx) % ny, iz = int(i / nxy);
        const float dx = ix + 0.5f - C.p(0), dy = iy + 0.5f - C.p(1), dz = iz + 0.5f - C.p(2);
        const float X = C.x(0) * dx + C.x(1) * dy + C.x(2) * dz, Y = C.y(0) * dx + C.y(1) * dy + C.y(2) * dz,
                    Zc = C.z(0) * dx + C.z(1) * dy + C.z(2) * dz;
        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d < 1e-3f) continue;
        const float ra = std::asin(std::min(1.f, splat / d));
        if (Zc <= -splat) continue;
        const float u = atan2f_fast(X, Zc), v = atan2f_fast(Y, Zc);
        if (u < -C.hh - ra || u > C.hh + ra || v < -C.hv - ra || v > C.hv + ra) continue;
        const float zv = d - 0.5f;
        const int u0 = std::max(0, int(std::floor((u - ra + C.hh) / rho))),
                  u1 = std::min(w - 1, int(std::floor((u + ra + C.hh) / rho)));
        const int v0 = std::max(0, int(std::floor((v - ra + C.hv) / rho))),
                  v1 = std::min(h - 1, int(std::floor((v + ra + C.hv) / rho)));
        for (int bb = v0; bb <= v1; bb++) {
          float* row = Z + size_t(bb) * w;
          for (int aa = u0; aa <= u1; aa++) row[aa] = std::min(row[aa], zv);
        }
      }
    }
    const auto t2 = tnow();
    // tiles of the z-buffers (min / max over T x T pixels) for the blocks
#pragma omp parallel for schedule(dynamic, 1)
    for (int c = 0; c < nc; c++) {
      TW[c] = (W[c] + T - 1) / T;
      TH[c] = (H[c] + T - 1) / T;
      tmin[c].assign(size_t(TW[c]) * TH[c], 1e30f);
      tmax[c].assign(size_t(TW[c]) * TH[c], 0.f);
      const float* Z = zb[c].data();
      const int w = W[c];
      for (int b = 0; b < H[c]; b++) {
        const float* row = Z + size_t(b) * w;
        float* lo = tmin[c].data() + size_t(b / T) * TW[c];
        float* hi = tmax[c].data() + size_t(b / T) * TW[c];
        for (int ta = 0; ta < TW[c]; ta++) {
          const int a0 = ta * T, a1 = std::min(w, a0 + T);
          float mn = lo[ta], mx = hi[ta];
          for (int a = a0; a < a1; a++) {
            mn = std::min(mn, row[a]);
            mx = std::max(mx, row[a]);
          }
          lo[ta] = mn;
          hi[ta] = mx;
        }
      }
    }
    const auto t3 = tnow();
    ms_prep = tms(t0, t1);
    ms_splat = tms(t1, t2);
    ms_tiles = tms(t2, t3);
    if (!blocks) {
#pragma omp parallel for schedule(dynamic, 1)
      for (int iz = 0; iz < nz; iz++)
        for (int iy = 0; iy < ny; iy++) {
          int8_t* srow = stop + size_t(iz) * nxy + size_t(iy) * nx;
          for (int ix = 0; ix < nx; ix++)
            if (srow[ix] != 100 && Cleared(cams, ix, iy, iz)) srow[ix] = 0;
        }
      ms_class = tms(t3, tnow());
      return;
    }
    // blocks of 4 x 4 x 4 voxels: wholly in front of the hits of their camera -> all cleared, wholly behind -> none, else voxel by
    // voxel; the bounds are conservative, so the result is the voxel-by-voxel one exactly. Since 11 Dec 2026 a block in one camera's
    // field (the cameras before it out) tests its voxels against that camera only (Cleared would pass over the cameras before it, their
    // fields being beyond the block's by the test's margins, and pick that one), and the 4^3 blocks come in 8^3 blocks that are decided
    // first where they can be as a whole (outside every camera, or wholly in front of / behind the hits of their camera), with margins
    // one step wider than the 4^3 test's, so that every 4^3 block inside would decide the same: the same voxels cleared (648 clouds;
    // with the NEON list of hits, the projective free space 27.4 -> 25.2 ms a cloud in the full stack on 2 threads, 8 Dec replay).
    auto tile_range = [&](int cam, int aa0, int aa1, int bb0, int bb1, float& lo, float& hi) {
      lo = 1e30f;
      hi = 0.f;
      for (int tb = bb0 / T; tb <= bb1 / T; tb++)
        for (int ta = aa0 / T; ta <= aa1 / T; ta++) {
          const size_t t = size_t(tb) * TW[cam] + ta;
          lo = std::min(lo, tmin[cam][t]);
          hi = std::max(hi, tmax[cam][t]);
        }
    };
    // a 4^3 block (B = 4) as before 11 Dec 2026, its voxels tested against its camera only
    auto block4 = [&](int x0, int y0, int z0) {
      const int B = 4, x1 = std::min(nx, x0 + B), y1 = std::min(ny, y0 + B), z1 = std::min(nz, z0 + B);
      int vcam = -1;   // the block's camera, when it has one: the voxels are tested against it alone
      auto per_voxel = [&]() {
        for (int iz = z0; iz < z1; iz++)
          for (int iy = y0; iy < y1; iy++) {
            int8_t* srow = stop + size_t(iz) * nxy + size_t(iy) * nx;
            for (int ix = x0; ix < x1; ix++)
              if (srow[ix] != 100 && (vcam >= 0 ? ClearedCam(cams, vcam, ix, iy, iz) : Cleared(cams, ix, iy, iz))) srow[ix] = 0;
          }
      };
      const float cx[2] = {x0 + 0.5f, x1 - 0.5f}, cy[2] = {y0 + 0.5f, y1 - 0.5f}, cz[2] = {z0 + 0.5f, z1 - 0.5f};
      int cam = -1;
      bool partial = false;
      for (int c = 0; c < nc && cam < 0 && !partial; c++) {
        const Cam& C = cams[c];
        const float th = std::tan(C.hh), tv = std::tan(C.hv), m = 1e-3f;
        bool all_in = true, out1 = true, out2 = true, out3 = true, out4 = true;
        for (int k = 0; k < 8; k++) {
          const float dx = cx[k & 1] - C.p(0), dy = cy[(k >> 1) & 1] - C.p(1), dz = cz[k >> 2] - C.p(2);
          const float X = C.x(0) * dx + C.x(1) * dy + C.x(2) * dz, Y = C.y(0) * dx + C.y(1) * dy + C.y(2) * dz,
                      Z = C.z(0) * dx + C.z(1) * dy + C.z(2) * dz;
          const float lh = th * Z, lv = tv * Z;
          if (!(Z > m && X < lh * (1 - m) && -X < lh * (1 - m) && Y < lv * (1 - m) && -Y < lv * (1 - m))) all_in = false;
          if (!(X > lh * (1 + m) + m)) out1 = false;
          if (!(-X > lh * (1 + m) + m)) out2 = false;
          if (!(Y > lv * (1 + m) + m)) out3 = false;
          if (!(-Y > lv * (1 + m) + m)) out4 = false;
        }
        if (all_in)
          cam = c;
        else if (!(out1 || out2 || out3 || out4))
          partial = true;
      }
      if (partial) {
        per_voxel();
        return;
      }
      if (cam < 0) return;  // outside every camera: nothing cleared
      const Cam& C = cams[cam];
      float umin = 1e9f, umax = -1e9f, wmin = 1e9f, wmax = -1e9f, dmax = 0.f;
      for (int k = 0; k < 8; k++) {
        const float dx = cx[k & 1] - C.p(0), dy = cy[(k >> 1) & 1] - C.p(1), dz = cz[k >> 2] - C.p(2);
        const float X = C.x(0) * dx + C.x(1) * dy + C.x(2) * dz, Y = C.y(0) * dx + C.y(1) * dy + C.y(2) * dz,
                    Z = C.z(0) * dx + C.z(1) * dy + C.z(2) * dz;
        const float u = atan2f_fast(X, Z), w = atan2f_fast(Y, Z);
        umin = std::min(umin, u);
        umax = std::max(umax, u);
        wmin = std::min(wmin, w);
        wmax = std::max(wmax, w);
        dmax = std::max(dmax, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
      const float qx = std::min(std::max(C.p(0), cx[0]), cx[1]) - C.p(0), qy = std::min(std::max(C.p(1), cy[0]), cy[1]) - C.p(1),
                  qz = std::min(std::max(C.p(2), cz[0]), cz[1]) - C.p(2);
      const float dmin = std::sqrt(qx * qx + qy * qy + qz * qz);
      const int w_ = W[cam], h_ = H[cam];
      const int a0 = std::max(0, int((umin + C.hh) / rho) - 1), a1 = std::min(w_ - 1, int((umax + C.hh) / rho) + 1);
      const int b0 = std::max(0, int((wmin + C.hv) / rho) - 1), b1 = std::min(h_ - 1, int((wmax + C.hv) / rho) + 1);
      const int OI = vsr > 0.f ? int(vsr / std::max(dmin, 1e-3f) / rho + 0.5f) + 1 : 0;
      float zlo, zhi_dummy;
      tile_range(cam, a0, a1, b0, b1, zlo, zhi_dummy);
      if (dmax * (1 + 1e-5f) + 1e-4f < zlo) {  // every voxel of the block in front of every hit of its pixels: cleared
        for (int iz = z0; iz < z1; iz++)
          for (int iy = y0; iy < y1; iy++) {
            int8_t* srow = stop + size_t(iz) * nxy + size_t(iy) * nx;
            for (int ix = x0; ix < x1; ix++)
              if (srow[ix] != 100) srow[ix] = 0;
          }
        return;
      }
      float zlo_dummy, zhi;
      tile_range(cam, std::max(0, a0 - OI), std::min(w_ - 1, a1 + OI), std::max(0, b0 - OI), std::min(h_ - 1, b1 + OI), zlo_dummy, zhi);
      if (dmin * (1 - 1e-5f) - 1e-4f >= zhi) return;  // every voxel behind every hit of its pixels (and samples): none cleared
      vcam = cam;
      per_voxel();
    };
    // an 8^3 block decided as a whole: true when decided (and applied). Margins: the field tests 0.01 voxels wider (a 4^3 block inside
    // lies in the convex hull of these corners: the corner terms are linear in the position, their rounding ~1e-6 voxels), the pixel
    // ranges one pixel wider (a 4^3 block's range lies within one pixel of this block's), the distances 2e-5 relative + 2e-4 wider.
    auto block8 = [&](int x0, int y0, int z0) -> bool {
      const int x1 = std::min(nx, x0 + 8), y1 = std::min(ny, y0 + 8), z1 = std::min(nz, z0 + 8);
      const float cx[2] = {x0 + 0.5f, x1 - 0.5f}, cy[2] = {y0 + 0.5f, y1 - 0.5f}, cz[2] = {z0 + 0.5f, z1 - 0.5f};
      const float e = 1e-2f;
      int cam = -1;
      for (int c = 0; c < nc; c++) {
        const Cam& C = cams[c];
        const float th = std::tan(C.hh), tv = std::tan(C.hv), m = 1e-3f;
        bool all_in = true, out1 = true, out2 = true, out3 = true, out4 = true;
        for (int k = 0; k < 8; k++) {
          const float dx = cx[k & 1] - C.p(0), dy = cy[(k >> 1) & 1] - C.p(1), dz = cz[k >> 2] - C.p(2);
          const float X = C.x(0) * dx + C.x(1) * dy + C.x(2) * dz, Y = C.y(0) * dx + C.y(1) * dy + C.y(2) * dz,
                      Z = C.z(0) * dx + C.z(1) * dy + C.z(2) * dz;
          const float lh = th * Z, lv = tv * Z;
          if (!(Z > m + e && X < lh * (1 - m) - e && -X < lh * (1 - m) - e && Y < lv * (1 - m) - e && -Y < lv * (1 - m) - e)) all_in = false;
          if (!(X > lh * (1 + m) + m + e)) out1 = false;
          if (!(-X > lh * (1 + m) + m + e)) out2 = false;
          if (!(Y > lv * (1 + m) + m + e)) out3 = false;
          if (!(-Y > lv * (1 + m) + m + e)) out4 = false;
        }
        if (all_in) {
          cam = c;
          break;
        }
        if (out1 || out2 || out3 || out4) continue;  // every 4^3 block inside is out of this camera too
        return false;                                // undecided for this camera: the 4^3 blocks
      }
      if (cam < 0) return true;  // out of every camera: nothing cleared
      const Cam& C = cams[cam];
      float umin = 1e9f, umax = -1e9f, wmin = 1e9f, wmax = -1e9f, dmax = 0.f;
      for (int k = 0; k < 8; k++) {
        const float dx = cx[k & 1] - C.p(0), dy = cy[(k >> 1) & 1] - C.p(1), dz = cz[k >> 2] - C.p(2);
        const float X = C.x(0) * dx + C.x(1) * dy + C.x(2) * dz, Y = C.y(0) * dx + C.y(1) * dy + C.y(2) * dz,
                    Z = C.z(0) * dx + C.z(1) * dy + C.z(2) * dz;
        const float u = atan2f_fast(X, Z), w = atan2f_fast(Y, Z);
        umin = std::min(umin, u);
        umax = std::max(umax, u);
        wmin = std::min(wmin, w);
        wmax = std::max(wmax, w);
        dmax = std::max(dmax, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
      const float qx = std::min(std::max(C.p(0), cx[0]), cx[1]) - C.p(0), qy = std::min(std::max(C.p(1), cy[0]), cy[1]) - C.p(1),
                  qz = std::min(std::max(C.p(2), cz[0]), cz[1]) - C.p(2);
      const float dmin = std::sqrt(qx * qx + qy * qy + qz * qz);
      const int w_ = W[cam], h_ = H[cam];
      const int a0 = std::max(0, int((umin + C.hh) / rho) - 2), a1 = std::min(w_ - 1, int((umax + C.hh) / rho) + 2);
      const int b0 = std::max(0, int((wmin + C.hv) / rho) - 2), b1 = std::min(h_ - 1, int((wmax + C.hv) / rho) + 2);
      const int OI = vsr > 0.f ? int(vsr / std::max(dmin, 1e-3f) / rho + 0.5f) + 2 : 0;
      float zlo, zhi_dummy;
      tile_range(cam, a0, a1, b0, b1, zlo, zhi_dummy);
      if (dmax * (1 + 3e-5f) + 3e-4f < zlo) {
        for (int iz = z0; iz < z1; iz++)
          for (int iy = y0; iy < y1; iy++) {
            int8_t* srow = stop + size_t(iz) * nxy + size_t(iy) * nx;
            for (int ix = x0; ix < x1; ix++)
              if (srow[ix] != 100) srow[ix] = 0;
          }
        return true;
      }
      float zlo_dummy, zhi;
      tile_range(cam, std::max(0, a0 - OI), std::min(w_ - 1, a1 + OI), std::max(0, b0 - OI), std::min(h_ - 1, b1 + OI), zlo_dummy, zhi);
      return dmin * (1 - 3e-5f) - 3e-4f >= zhi;  // behind: nothing cleared
    };
    const int nbx = (nx + 7) / 8, nby = (ny + 7) / 8, nbz = (nz + 7) / 8;
    const long nb = long(nbx) * nby * nbz;
    long dec = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : dec)
    for (long q = 0; q < nb; q++) {
      const int x0 = int(q % nbx) * 8, y0 = int((q / nbx) % nby) * 8, z0 = int(q / (long(nbx) * nby)) * 8;
      if (block8(x0, y0, z0)) {
        dec++;
        continue;
      }
      for (int zz = z0; zz < std::min(nz, z0 + 8); zz += 4)
        for (int yy = y0; yy < std::min(ny, y0 + 8); yy += 4)
          for (int xx = x0; xx < std::min(nx, x0 + 8); xx += 4) block4(xx, yy, zz);
    }
    blocks8 = nb;
    blocks8_decided = dec;
    ms_class = tms(t3, tnow());
  }

  // Cleared for a voxel known to lie in camera c's field and outside the field of every camera before it (its block's test): that
  // camera's test alone, through InFov as Cleared (the same terms); InFov false cannot happen by the block test's margins, Cleared then.
  bool ClearedCam(const std::vector<Cam>& cams, int c, int ix, int iy, int iz) const {
    const Cam& C = cams[c];
    const float dx = ix + 0.5f - C.p(0), dy = iy + 0.5f - C.p(1), dz = iz + 0.5f - C.p(2);
    float X, Y, Zc;
    if (!InFov(C, dx, dy, dz, X, Y, Zc)) return Cleared(cams, ix, iy, iz);
    const float u = atan2f_fast(X, Zc), v = atan2f_fast(Y, Zc);
    const int w = W[c], h = H[c];
    const int a = std::min(w - 1, std::max(0, int((u + C.hh) / rho))), b = std::min(h - 1, std::max(0, int((v + C.hv) / rho)));
    const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
    const float* Zc_ = zb[c].data();
    if (d < Zc_[size_t(b) * w + a]) return true;
    if (vsr > 0.f) {
      const float o = vsr / std::max(d, 1e-3f) / rho;  // pixels
      const int oi = int(o + 0.5f), od = int(0.7071f * o + 0.5f);
      const int du[8] = {oi, -oi, 0, 0, od, od, -od, -od}, dv[8] = {0, 0, oi, -oi, od, -od, od, -od};
      for (int q = 0; q < 8; q++) {
        const int aa = std::min(w - 1, std::max(0, a + du[q])), bb = std::min(h - 1, std::max(0, b + dv[q]));
        if (d < Zc_[size_t(bb) * w + aa]) return true;
      }
    }
    return false;
  }
  // the voxel-by-voxel decision: the first camera whose field holds the voxel; cleared when its centre ray or one of the 8 rays
  // around it reaches the voxel before the z-buffer
  bool Cleared(const std::vector<Cam>& cams, int ix, int iy, int iz) const {
    for (size_t c = 0; c < cams.size(); c++) {
      const Cam& C = cams[c];
      const float dx = ix + 0.5f - C.p(0), dy = iy + 0.5f - C.p(1), dz = iz + 0.5f - C.p(2);
      float X, Y, Zc;
      if (!InFov(C, dx, dy, dz, X, Y, Zc)) continue;
      const float u = atan2f_fast(X, Zc), v = atan2f_fast(Y, Zc);
      const int w = W[c], h = H[c];
      const int a = std::min(w - 1, std::max(0, int((u + C.hh) / rho))), b = std::min(h - 1, std::max(0, int((v + C.hv) / rho)));
      const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
      const float* Zc_ = zb[c].data();
      if (d < Zc_[size_t(b) * w + a]) return true;
      if (vsr > 0.f) {
        const float o = vsr / std::max(d, 1e-3f) / rho;  // pixels
        const int oi = int(o + 0.5f), od = int(0.7071f * o + 0.5f);
        const int du[8] = {oi, -oi, 0, 0, od, od, -od, -od}, dv[8] = {0, 0, oi, -oi, od, -od, od, -od};
        for (int q = 0; q < 8; q++) {
          const int aa = std::min(w - 1, std::max(0, a + du[q])), bb = std::min(h - 1, std::max(0, b + dv[q]));
          if (d < Zc_[size_t(bb) * w + aa]) return true;
        }
      }
      return false;
    }
    return false;
  }
};

}  // namespace fs
}  // namespace mapping_util
