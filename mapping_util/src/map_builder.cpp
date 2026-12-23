#include <sstream>
#include "map_builder.hpp"
#include <algorithm>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
// +1 on a point counter, saturating at 127, safe when several threads count into the same voxel: the counters used to be raised by
// a test (< 127) and an atomic increment, two steps, so two threads that both saw 126 took the counter to 128, which wraps to -128
// in an int8_t: a voxel with that many points (a surface next to the drone) then counted as empty for that cloud and was cleared.
inline void CountPoint(int8_t *c) {
  int8_t old = __atomic_load_n(c, __ATOMIC_RELAXED);
  while (old < 127 && !__atomic_compare_exchange_n(c, &old, static_cast<int8_t>(old + 1), true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
  }
}

// One ray of RaycastAndClearVision. The walk is voxel_grid_util::Raycast's (Amanatides & Woo, the entry point of each voxel),
// written with the same expressions so it computes the same doubles, and the marking is RaycastAndClearVision's (each visited
// point's voxel turns free unless it holds points or is the collision voxel), with less work per step: the boundary offsets
// RayMod(start, 1) / RayMod(-start, 1) come per camera (every ray of a camera starts at its centre); the axis to step is chosen
// without branches (an axis that never steps has an infinite crossing time, which makes the same choices as Raycast's tests); the
// voxel's linear index follows the walk by the stride of the axis stepped; the distance guard (a voxel corner farther than the
// end) is evaluated only within sqrt(3) voxels of the end, where it can fire; the visited voxels are marked as the walk goes,
// each set once, except the last 8, held back for the collision rule (a voxel 8 or more steps before the collision cannot be the
// collision voxel: each step moves one voxel and a floored entry point is within one voxel of its own). The same voxels as
// IsLineClear + the visited points; the caller makes sure no ray can pass Raycast's 1500 voxels.
inline int RaySignum(int x) { return x == 0 ? 0 : x < 0 ? -1 : 1; }
inline double RayMod(double value, double modulus) { return fmod(fmod(value, modulus) + modulus, modulus); }
struct RayCam {   // a camera for the rays: centre, axes and field limits (as RaycastAndClearVision's test), RayMod of its centre
  ::Eigen::Vector3d x, y, z, p;
  double cos_v, cos_h, cv2, ch2, mpos[3], mneg[3];
};
inline void RayMark(int8_t *data, long i) {   // -1 (no point, not yet free) -> 0; a voxel with points (100) is never touched
  if (__atomic_load_n(data + i, __ATOMIC_RELAXED) == -1) __atomic_store_n(data + i, static_cast<int8_t>(0), __ATOMIC_RELAXED);
}
void TraceRayClear(const RayCam &cam, const ::Eigen::Vector3d &end, int8_t *data, int nx_, int ny_, int nz_) {
  const ::Eigen::Vector3d &start = cam.p;
  const double max_dist = (start - end).norm(), max_dist_squared = max_dist * max_dist;
  int x = (int)std::floor(start.x()), y = (int)std::floor(start.y()), z = (int)std::floor(start.z());
  const int endX = (int)std::floor(end.x()), endY = (int)std::floor(end.y()), endZ = (int)std::floor(end.z());
  const double dx = end.x() - start.x(), dy = end.y() - start.y(), dz = end.z() - start.z();
  const ::Eigen::Vector3d dir(dx, dy, dz);
  const int stepX = RaySignum(endX - x), stepY = RaySignum(endY - y), stepZ = RaySignum(endZ - z);
  // Raycast's intbound(s, ds): ds < 0 ? (1 - RayMod(-s, 1)) / -ds : (1 - RayMod(s, 1)) / ds
  double tMaxX = dx < 0 ? (1 - cam.mneg[0]) / -dx : (1 - cam.mpos[0]) / dx;
  double tMaxY = dy < 0 ? (1 - cam.mneg[1]) / -dy : (1 - cam.mpos[1]) / dy;
  double tMaxZ = dz < 0 ? (1 - cam.mneg[2]) / -dz : (1 - cam.mpos[2]) / dz;
  const double tDeltaX = ((double)stepX) / dx, tDeltaY = ((double)stepY) / dy, tDeltaZ = ((double)stepZ) / dz;
  const long nx = nx_, nxy = long(nx_) * ny_, sx = stepX, sy = long(stepY) * nx, sz = long(stepZ) * nxy;
  long idx = x + long(y) * nx + long(z) * nxy;
  const auto lin = [&](const ::Eigen::Vector3d &p) -> long {   // a point's voxel (floored), -1 outside the grid
    const int fx = (int)std::floor(p(0)), fy = (int)std::floor(p(1)), fz = (int)std::floor(p(2));
    return (fx >= 0 && fx < nx_ && fy >= 0 && fy < ny_ && fz >= 0 && fz < nz_) ? fx + long(fy) * nx + long(fz) * nxy : -1;
  };
  long held[8];
  int n = 0;
  const auto visit = [&](long li) {
    long &r = held[n & 7];
    if (n >= 8 && r >= 0) RayMark(data, r);
    r = li;
    n++;
  };
  bool collision = false;
  ::Eigen::Vector3d collision_pt(-1, -1, -1);
  if (stepX == 0 && stepY == 0 && stepZ == 0) {
    visit(lin(end));
    visit(lin(start));
  } else {
    const double t_guard = 1.0 - (1.7320508075688772 + 1e-6) / max_dist;   // below it no voxel corner is farther than the end
    const double ix = stepX ? 0.0 : INFINITY, iy = stepY ? 0.0 : INFINITY, iz = stepZ ? 0.0 : INFINITY;
    double tMax = 0;
    while (true) {
      const ::Eigen::Vector3d curr_point_real = start + std::min(1.0, tMax) * dir;
      if (x >= 0 && x < nx_ && y >= 0 && y < ny_ && z >= 0 && z < nz_) {
        if (__atomic_load_n(data + idx, __ATOMIC_RELAXED) == 100 && tMax <= 1) {  // ENV_BUILDER_OCC
          collision = true;
          collision_pt = curr_point_real;
          visit(lin(curr_point_real));
          break;
        }
        visit(lin(curr_point_real));
        if (tMax >= t_guard && (::Eigen::Vector3d(x, y, z) - start).squaredNorm() > max_dist_squared) break;
      }
      if (tMax >= 1) break;
      const double tx = tMaxX + ix, ty = tMaxY + iy, tz = tMaxZ + iz;
      const bool cx = tx < ty && tx < tz, cy = !(tx < ty) && ty < tz, cz = !(cx || cy);
      tMax = cx ? tMaxX : cy ? tMaxY : tMaxZ;
      x += cx ? stepX : 0;
      y += cy ? stepY : 0;
      z += cz ? stepZ : 0;
      idx += cx ? sx : cy ? sy : sz;
      tMaxX = cx ? tMaxX + tDeltaX : tMaxX;
      tMaxY = cy ? tMaxY + tDeltaY : tMaxY;
      tMaxZ = cz ? tMaxZ + tDeltaZ : tMaxZ;
    }
  }
  const long cv = collision ? lin((end - start) * 1e-7 + collision_pt) : -2;   // the collision voxel, never marked
  for (int k = std::max(0, n - 8); k < n; k++) {
    const long r = held[k & 7];
    if (r >= 0 && r != cv) RayMark(data, r);
  }
}
// Whether a camera's field holds a ray's end, as RaycastAndClearVision's test (dir_zy.z > cos_v && dir_zx.z > cos_h, the two
// projections normalized): decided first without roots or divisions, with a margin of 1e-9 (relative) on either side, far above
// the rounding of either computation; near a field's edge the test itself decides.
inline bool RayCamHolds(const RayCam &c, const ::Eigen::Vector3d &end) {
  const ::Eigen::Vector3d dir = end - c.p;
  const ::Eigen::Vector3d ux = dir - dir.dot(c.y) * c.y, uy = dir - dir.dot(c.x) * c.x;
  const double sh = ux.dot(c.z), nh = ux.squaredNorm(), sv = uy.dot(c.z), nv = uy.squaredNorm();
  if (sh > 0 && sh * sh > c.ch2 * nh * (1 + 1e-9) && sv > 0 && sv * sv > c.cv2 * nv * (1 + 1e-9)) return true;
  if (sh < 0 || sh * sh < c.ch2 * nh * (1 - 1e-9) || sv < 0 || sv * sv < c.cv2 * nv * (1 - 1e-9)) return false;
  ::Eigen::Vector3d dir_zx = ux, dir_zy = uy;   // near an edge: RaycastAndClearVision's test
  dir_zx.normalize();
  dir_zy.normalize();
  return dir_zy.dot(c.z) > c.cos_v && dir_zx.dot(c.z) > c.cos_h;
}
// The first camera whose field holds a ray's end. Each camera is tried first on d.x, d.y, d.z and |d|^2 (d = end - centre; with
// orthonormal axes |ux|^2 = |d|^2 - (d.y)^2, ux.z = d.z, and alike for uy): 12 products instead of RayCamHolds' 30 or so, with margins
// (1e-6 relative + 1e-9 |d|^2) far above the difference between these terms and RayCamHolds' own (~1e-15 |d|^2), so that when it
// decides, RayCamHolds decides the same; between the margins RayCamHolds decides. (11 Dec 2026: the same camera for every end of 43
// replay clouds, the same voxels on 648 clouds; the camera choice 2.0 -> 1.0 ms a cloud on one thread.)
inline int RayFirstCamera(const std::vector<RayCam> &cams, const ::Eigen::Vector3d &end) {
  for (size_t k = 0; k < cams.size(); k++) {
    const RayCam &c = cams[k];
    const double d0 = end(0) - c.p(0), d1 = end(1) - c.p(1), d2 = end(2) - c.p(2);
    const double a = d0 * c.x(0) + d1 * c.x(1) + d2 * c.x(2), b = d0 * c.y(0) + d1 * c.y(1) + d2 * c.y(2),
                 z = d0 * c.z(0) + d1 * c.z(1) + d2 * c.z(2);
    const double n2 = d0 * d0 + d1 * d1 + d2 * d2, e = 1e-9 * n2, z2 = z * z;
    const double h = c.ch2 * (n2 - b * b), v = c.cv2 * (n2 - a * a);
    if (z > 0 && z2 > e && z2 > h * (1 + 1e-6) + e && z2 > v * (1 + 1e-6) + e) return int(k);
    if ((z < 0 && z2 > e) || z2 < h * (1 - 1e-6) - e || z2 < v * (1 - 1e-6) - e) continue;
    if (RayCamHolds(c, end)) return int(k);
  }
  return -1;
}
// TraceRayClear for a camera whose centre lies at least one voxel inside the grid, with a lean walk while tMax < t_guard. There the
// walk's voxel and the entry point's voxel are inside the grid (the ray runs from the centre to a border voxel's centre and every
// crossing before its end lies on it), tMax < 1 (so the collision test's tMax <= 1, the end test and min(1, tMax) change nothing) and
// the distance guard cannot fire: those tests are left out, and the held voxels are all inside (>= 0). The axes that never step hold
// +inf as their crossing time (the same choices as tMax + inf). From t_guard on, TraceRayClear's body as it is. The same voxels,
// marked the same way (11 Dec 2026: 0 voxels differ in 648 clouds, synthetic and from the 8 Dec replay; with RayFirstCamera's pre-test
// the rays 1.4x faster alone, 28.6 -> 20.2 ms a cloud in the full stack on 4 threads).
inline long RayLinIn(const ::Eigen::Vector3d &p, long nx, long nxy) {   // the voxel of a point inside the grid: floor, as lin
#if defined(__aarch64__)
  return long(vcvtmd_s64_f64(p(0))) + long(vcvtmd_s64_f64(p(1))) * nx + long(vcvtmd_s64_f64(p(2))) * nxy;
#else
  return long(std::floor(p(0))) + long(std::floor(p(1))) * nx + long(std::floor(p(2))) * nxy;
#endif
}
void TraceRayClearLean(const RayCam &cam, const ::Eigen::Vector3d &end, int8_t *data, int nx_, int ny_, int nz_) {
  const ::Eigen::Vector3d &start = cam.p;
  const double max_dist = (start - end).norm(), max_dist_squared = max_dist * max_dist;
  int x = (int)std::floor(start.x()), y = (int)std::floor(start.y()), z = (int)std::floor(start.z());
  const int endX = (int)std::floor(end.x()), endY = (int)std::floor(end.y()), endZ = (int)std::floor(end.z());
  const double dx = end.x() - start.x(), dy = end.y() - start.y(), dz = end.z() - start.z();
  const ::Eigen::Vector3d dir(dx, dy, dz);
  const int stepX = RaySignum(endX - x), stepY = RaySignum(endY - y), stepZ = RaySignum(endZ - z);
  double tMaxX = dx < 0 ? (1 - cam.mneg[0]) / -dx : (1 - cam.mpos[0]) / dx;
  double tMaxY = dy < 0 ? (1 - cam.mneg[1]) / -dy : (1 - cam.mpos[1]) / dy;
  double tMaxZ = dz < 0 ? (1 - cam.mneg[2]) / -dz : (1 - cam.mpos[2]) / dz;
  const double tDeltaX = ((double)stepX) / dx, tDeltaY = ((double)stepY) / dy, tDeltaZ = ((double)stepZ) / dz;
  const long nx = nx_, nxy = long(nx_) * ny_, sx = stepX, sy = long(stepY) * nx, sz = long(stepZ) * nxy;
  long idx = x + long(y) * nx + long(z) * nxy;
  const auto lin = [&](const ::Eigen::Vector3d &p) -> long {   // a point's voxel (floored), -1 outside the grid
    const int fx = (int)std::floor(p(0)), fy = (int)std::floor(p(1)), fz = (int)std::floor(p(2));
    return (fx >= 0 && fx < nx_ && fy >= 0 && fy < ny_ && fz >= 0 && fz < nz_) ? fx + long(fy) * nx + long(fz) * nxy : -1;
  };
  long held[8];
  int n = 0;
  const auto visit = [&](long li) {
    long &r = held[n & 7];
    if (n >= 8 && r >= 0) RayMark(data, r);
    r = li;
    n++;
  };
  bool collision = false;
  ::Eigen::Vector3d collision_pt(-1, -1, -1);
  if (stepX == 0 && stepY == 0 && stepZ == 0) {
    visit(lin(end));
    visit(lin(start));
  } else {
    const double t_guard = 1.0 - (1.7320508075688772 + 1e-6) / max_dist;   // below it no voxel corner is farther than the end
    const double ix = stepX ? 0.0 : INFINITY, iy = stepY ? 0.0 : INFINITY, iz = stepZ ? 0.0 : INFINITY;
    if (!stepX) tMaxX = INFINITY;
    if (!stepY) tMaxY = INFINITY;
    if (!stepZ) tMaxZ = INFINITY;
    double tMax = 0;
    bool done = false;
    while (tMax < t_guard) {   // the lean walk
      const ::Eigen::Vector3d curr_point_real = start + tMax * dir;
      if (__atomic_load_n(data + idx, __ATOMIC_RELAXED) == 100) {  // ENV_BUILDER_OCC
        collision = true;
        collision_pt = curr_point_real;
        visit(RayLinIn(curr_point_real, nx, nxy));
        done = true;
        break;
      }
      long &r = held[n & 7];
      if (n >= 8) RayMark(data, r);
      r = RayLinIn(curr_point_real, nx, nxy);
      n++;
      const bool cx = tMaxX < tMaxY && tMaxX < tMaxZ, cy = !(tMaxX < tMaxY) && tMaxY < tMaxZ, cz = !(cx || cy);
      tMax = cx ? tMaxX : cy ? tMaxY : tMaxZ;
      x += cx ? stepX : 0;
      y += cy ? stepY : 0;
      z += cz ? stepZ : 0;
      idx += cx ? sx : cy ? sy : sz;
      tMaxX = cx ? tMaxX + tDeltaX : tMaxX;
      tMaxY = cy ? tMaxY + tDeltaY : tMaxY;
      tMaxZ = cz ? tMaxZ + tDeltaZ : tMaxZ;
    }
    while (!done) {   // TraceRayClear's body
      const ::Eigen::Vector3d curr_point_real = start + std::min(1.0, tMax) * dir;
      if (x >= 0 && x < nx_ && y >= 0 && y < ny_ && z >= 0 && z < nz_) {
        if (__atomic_load_n(data + idx, __ATOMIC_RELAXED) == 100 && tMax <= 1) {  // ENV_BUILDER_OCC
          collision = true;
          collision_pt = curr_point_real;
          visit(lin(curr_point_real));
          break;
        }
        visit(lin(curr_point_real));
        if (tMax >= t_guard && (::Eigen::Vector3d(x, y, z) - start).squaredNorm() > max_dist_squared) break;
      }
      if (tMax >= 1) break;
      const double tx = tMaxX + ix, ty = tMaxY + iy, tz = tMaxZ + iz;
      const bool cx = tx < ty && tx < tz, cy = !(tx < ty) && ty < tz, cz = !(cx || cy);
      tMax = cx ? tMaxX : cy ? tMaxY : tMaxZ;
      x += cx ? stepX : 0;
      y += cy ? stepY : 0;
      z += cz ? stepZ : 0;
      idx += cx ? sx : cy ? sy : sz;
      tMaxX = cx ? tMaxX + tDeltaX : tMaxX;
      tMaxY = cy ? tMaxY + tDeltaY : tMaxY;
      tMaxZ = cz ? tMaxZ + tDeltaZ : tMaxZ;
    }
  }
  const long cv = collision ? lin((end - start) * 1e-7 + collision_pt) : -2;   // the collision voxel, never marked
  for (int k = std::max(0, n - 8); k < n; k++) {
    const long r = held[k & 7];
    if (r >= 0 && r != cv) RayMark(data, r);
  }
}
}  // namespace

namespace mapping_util {

// =============================================================================
// OPTIMIZED PARALLEL POTENTIAL FIELD CREATION
// Original CreatePotentialField is O(dim^3 * mask_size) and single-threaded
// This version: 1) collects occupied voxels, 2) parallel applies mask
// Uses atomic CAS loop to safely compute max without race conditions
// =============================================================================
static void CreatePotentialFieldMask(::voxel_grid_util::VoxelGrid &vg,
                                     double potential_dist, double pow_val) {
  const Eigen::Vector3i dim = vg.GetDim();
  const double vox_size = vg.GetVoxSize();
  std::vector<int8_t> &data = vg.GetData();

  // Create mask (same as VoxelGrid::CreateMask)
  std::vector<std::pair<Eigen::Vector3i, int8_t>> mask;
  const double h_max = 100.0; // ENV_BUILDER_OCC
  const int rn = static_cast<int>(std::ceil(potential_dist / vox_size));

  if (potential_dist > 0) {
    for (int ni = -rn; ni <= rn; ni++) {
      for (int nj = -rn; nj <= rn; nj++) {
        for (int nk = -rn; nk <= rn; nk++) {
          double dist = std::sqrt(ni * ni + nj * nj + nk * nk);
          dist = std::abs(dist - 1);
          if (dist * vox_size >= potential_dist)
            continue;

          double h =
              h_max *
              std::pow(1.0 - std::sqrt(ni * ni + nj * nj + nk * nk) / (rn + 1),
                       pow_val);
          if (h > 1e-3) {
            mask.push_back(std::make_pair(Eigen::Vector3i(ni, nj, nk),
                                          static_cast<int8_t>(h)));
          }
        }
      }
    }
  }

  if (mask.empty())
    return;

  // Step 1: Collect occupied voxel indices (single-threaded, fast)
  std::vector<size_t> occupied_indices;
  occupied_indices.reserve(data.size() / 10); // Estimate ~10% occupied

  const size_t data_size = data.size();
  for (size_t idx = 0; idx < data_size; ++idx) {
    if (data[idx] == 100) { // ENV_BUILDER_OCC
      occupied_indices.push_back(idx);
    }
  }

  // Step 2: Parallel apply mask from each occupied voxel
  const size_t dim_x = dim[0], dim_y = dim[1], dim_z = dim[2];
  const size_t dim_xy = dim_x * dim_y;
  const size_t num_occupied = occupied_indices.size();
  const size_t mask_size = mask.size();

#pragma omp parallel for schedule(dynamic, 64)
  for (size_t o = 0; o < num_occupied; ++o) {
    const size_t idx = occupied_indices[o];

    // Convert index to coordinates
    const int k = idx / dim_xy;
    const int j = (idx - k * dim_xy) / dim_x;
    const int i = idx - k * dim_xy - j * dim_x;

    // Apply mask
    for (size_t m = 0; m < mask_size; ++m) {
      const int ni = i + mask[m].first[0];
      const int nj = j + mask[m].first[1];
      const int nk = k + mask[m].first[2];

      // Bounds check
      if (ni < 0 || ni >= static_cast<int>(dim_x) || nj < 0 ||
          nj >= static_cast<int>(dim_y) || nk < 0 ||
          nk >= static_cast<int>(dim_z)) {
        continue;
      }

      const size_t new_idx = ni + nj * dim_x + nk * dim_xy;
      const int8_t mask_val = mask[m].second;

      // Atomic CAS loop to safely compute max
      // This ensures we never overwrite a higher value with a lower one
      int8_t current = data[new_idx];
      while (current != -1 && current < mask_val) {
        // Try to replace 'current' with 'mask_val'
        // If data[new_idx] == current, set it to mask_val and return true
        // Otherwise, load the new value into 'current' and return false
        if (__atomic_compare_exchange_n(&data[new_idx], &current, mask_val,
                                        false, __ATOMIC_RELAXED,
                                        __ATOMIC_RELAXED)) {
          break; // Successfully wrote mask_val
        }
        // 'current' now contains the updated value, loop re-checks condition
      }
    }
  }
}

// 1-D squared distance transform (Felzenszwalb and Huttenlocher, "Distance Transforms of Sampled Functions", 2012) of f over n
// samples with the given stride: f = 0 at an occupied voxel, EDT_FAR elsewhere. All values are integers below 2^53, so every
// minimum is exact; v, z are scratch arrays of n and n + 1 entries.
static const double EDT_FAR = 1e9;
static void Edt1D(double *f, int n, size_t stride, int *v, double *z, double *d) {
  int k = 0;
  v[0] = 0;
  z[0] = -1e300;
  z[1] = 1e300;
  for (int q = 1; q < n; q++) {
    const double fq = f[q * stride] + double(q) * q;
    double s = (fq - (f[v[k] * stride] + double(v[k]) * v[k])) / (2.0 * q - 2.0 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (fq - (f[v[k] * stride] + double(v[k]) * v[k])) / (2.0 * q - 2.0 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e300;
  }
  k = 0;
  for (int q = 0; q < n; q++) {
    while (z[k + 1] < q)
      k++;
    const double dq = q - v[k];
    d[q] = dq * dq + f[v[k] * stride];
  }
  for (int q = 0; q < n; q++)
    f[q * stride] = d[q];
}

// The potential field from a distance transform instead of a mask stamped around every occupied voxel: the result is the
// same voxel for voxel. The mask version writes, into every voxel that is not unknown, the largest mask value of the occupied
// voxels around it; a mask value depends only on the squared offset (std::sqrt of the integer sum, then the same formula), and
// for a non-occupied voxel (offsets >= 1) it does not grow with the distance and its inclusion test is a distance limit, so the
// largest one is that of the nearest occupied voxel: the value of the squared distance to it, which the transform gives exactly.
// Cost: three passes over the grid (O(voxels)) instead of (occupied voxels x mask size) atomic updates.
void CreatePotentialFieldParallel(::voxel_grid_util::VoxelGrid &vg,
                                  double potential_dist, double pow_val) {
  if (potential_dist <= 0)
    return;
  const Eigen::Vector3i dim = vg.GetDim();
  const double vox_size = vg.GetVoxSize();
  std::vector<int8_t> &data = vg.GetData();
  const double h_max = 100.0; // ENV_BUILDER_OCC
  const int rn = static_cast<int>(std::ceil(potential_dist / vox_size));
  // the mask's value per squared offset (the expressions of CreatePotentialFieldMask); -1 = not in the mask
  const int d2_max = 3 * rn * rn;
  std::vector<int> val(d2_max + 1, -1);
  for (int d2 = 0; d2 <= d2_max; d2++) {
    double dist = std::sqrt(d2);
    dist = std::abs(dist - 1);
    if (dist * vox_size >= potential_dist)
      continue;
    double h = h_max * std::pow(1.0 - std::sqrt(d2) / (rn + 1), pow_val);
    if (h > 1e-3)
      val[d2] = static_cast<int8_t>(h);
  }
  // the shortcut holds when the values do not grow with the distance from 1 voxel on and stop at a limit; else the mask version
  bool monotone = true;
  for (int d2 = 2; d2 <= d2_max && monotone; d2++)
    if (val[d2] > val[d2 - 1])
      monotone = false;
  if (!monotone) {
    CreatePotentialFieldMask(vg, potential_dist, pow_val);
    return;
  }
  const int nx = dim[0], ny = dim[1], nz = dim[2];
  const size_t nxy = static_cast<size_t>(nx) * ny, n = nxy * nz;
  std::vector<double> f(n);
  bool any = false;
  for (size_t i = 0; i < n; i++) {
    const bool occ = data[i] == 100; // ENV_BUILDER_OCC
    f[i] = occ ? 0.0 : EDT_FAR;
    any = any || occ;
  }
  if (!any)
    return;
  const int nmax = std::max(nx, std::max(ny, nz));
#pragma omp parallel
  {
    std::vector<int> v(nmax);
    std::vector<double> z(nmax + 1), d(nmax);
#pragma omp for schedule(static)
    for (int kj = 0; kj < ny * nz; kj++) // along x
      Edt1D(f.data() + static_cast<size_t>(kj) * nx, nx, 1, v.data(), z.data(), d.data());
#pragma omp for schedule(static)
    for (int ki = 0; ki < nx * nz; ki++) { // along y
      const int k = ki / nx, i = ki % nx;
      Edt1D(f.data() + k * nxy + i, ny, nx, v.data(), z.data(), d.data());
    }
#pragma omp for schedule(static)
    for (int ji = 0; ji < static_cast<int>(nxy); ji++) // along z
      Edt1D(f.data() + ji, nz, nxy, v.data(), z.data(), d.data());
#pragma omp for schedule(static)
    for (size_t i = 0; i < n; i++) {
      if (data[i] == -1 || f[i] > d2_max)
        continue;
      const int m = val[static_cast<int>(f[i])];
      if (m > data[i])
        data[i] = static_cast<int8_t>(m);
    }
  }
}

MapBuilder::MapBuilder() : ::rclcpp::Node("map_builder") {
  DeclareRosParameters();
  InitializeRosParameters();

  on_shutdown(::std::bind(&MapBuilder::OnShutdown, this));

  pos_curr_.resize(3);
  first_transform_received_ = false;

  tf_buffer_ = ::std::make_shared<::tf2_ros::Buffer>(this->get_clock());
  tf_listener_ =
      ::std::make_shared<::tf2_ros::TransformListener>(*tf_buffer_, this);

  tf_subscriber_ = this->create_subscription<::tf2_msgs::msg::TFMessage>(
      "/tf", 10,
      ::std::bind(&MapBuilder::TfCallback, this, ::std::placeholders::_1));

  ::std::string vg_pub_topic = "agent_" + std::to_string(id_) + "/voxel_grid";
  voxel_grid_pub_ = create_publisher<::env_builder_msgs::msg::VoxelGridStamped>(
      vg_pub_topic, 10);
  health_pub_ = create_publisher<std_msgs::msg::String>("/drone_health", 10);
  if (!tracked_topic_.empty()) {
    tracked_sub_ = create_subscription<std_msgs::msg::String>(
        tracked_topic_, 10, ::std::bind(&MapBuilder::TrackedCallback, this, ::std::placeholders::_1));
  }

  ::std::string frustum_pub_topic = "agent_" + std::to_string(id_) + "/fov";
  frustum_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      frustum_pub_topic, 10);

  if (use_vision_) {
    RCLCPP_INFO(
        this->get_logger(),
        "Mode: VISION (Real Hardware) - Waiting for DepthEstimation...");

    camera_info_client_ =
        this->create_client<depth_estimation_ros2::srv::GetCameraInfo>(
            "/depth_estimation_node/get_camera_info");

    while (!camera_info_client_->wait_for_service(std::chrono::seconds(1))) {
      if (!rclcpp::ok())
        return;
      RCLCPP_INFO(this->get_logger(),
                  "Vision service not available, waiting...");
    }

    auto request =
        std::make_shared<depth_estimation_ros2::srv::GetCameraInfo::Request>();
    auto result = camera_info_client_->async_send_request(request);

    // A question can get lost while the two programs are still finding each
    // other. Without a time limit the map builder would wait for ever.
    auto answer = rclcpp::spin_until_future_complete(
        this->get_node_base_interface(), result, std::chrono::seconds(3));
    while (rclcpp::ok() && answer == rclcpp::FutureReturnCode::TIMEOUT) {
      RCLCPP_WARN(this->get_logger(),
                  "No answer from the depth node, asking again.");
      camera_info_client_->remove_pending_request(result);
      result = camera_info_client_->async_send_request(request);
      answer = rclcpp::spin_until_future_complete(
          this->get_node_base_interface(), result, std::chrono::seconds(3));
    }

    if (answer == rclcpp::FutureReturnCode::SUCCESS) {
      cameras_ = result.get()->cameras;
      RCLCPP_INFO(this->get_logger(), "Successfully received camera info.");
    } else {
      RCLCPP_ERROR(this->get_logger(),
                   "Failed to call service get_camera_info");
    }

    pointcloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        pointcloud_topic_, 10,
        std::bind(&MapBuilder::PointCloudCallback, this,
                  std::placeholders::_1));

  } else {
    RCLCPP_INFO(this->get_logger(), "Mode: SIMULATION (Using EnvBuilder Grid)");
    voxel_grid_sub_ =
        create_subscription<::env_builder_msgs::msg::VoxelGridStamped>(
            env_vg_topic_, 10,
            ::std::bind(&MapBuilder::EnvironmentVoxelGridCallback, this,
                        ::std::placeholders::_1));
  }
}

void MapBuilder::DeclareRosParameters() {
  declare_parameter("env_vg_topic", "env_builder_node/environment_voxel_grid");
  declare_parameter("pointcloud_topic", "/depth/pointcloud/combined");
  declare_parameter("id", 0);
  declare_parameter("voxel_grid_range", ::std::vector<double>(3, 10.0));
  declare_parameter("voxel_size", 0.3);
  declare_parameter("world_frame", "world");
  declare_parameter("agent_frame", "");
  declare_parameter("free_grid", true);
  declare_parameter("min_points_per_voxel", 10);
  declare_parameter("voxel_min_val", -5);
  declare_parameter("voxel_max_val", 7);
  declare_parameter("occupied_threshold", 4);
  declare_parameter("free_threshold", -4);
  declare_parameter("inflation_dist", 0.3);
  declare_parameter("potential_dist", 1.8);
  declare_parameter("potential_dist_max", 3.6);
  declare_parameter("potential_speed_max", 2.0);
  declare_parameter("potential_pow", 4.0);
  declare_parameter("fov_x", M_PI / 2);
  declare_parameter("fov_y", M_PI / 3);
  declare_parameter("fov_y_offset", 0.0);
  declare_parameter("frustum_length", 1.0);
  declare_parameter("limited_fov", true);
  declare_parameter("use_vision", false);
  declare_parameter("save_stats", false); // Default to false
  // the free space of a cloud: "rays" (a ray from a camera to every border voxel of the grid clears the voxels it crosses before one
  // with points) or "projective" (the same rules computed by projection, free_space.hpp); the map builder's OpenMP threads (0 =
  // OpenMP's default); the projective method's splat and sample radii (voxels)
  declare_parameter("free_space_method", "rays");
  declare_parameter("map_threads", 0);
  declare_parameter("rays_threads", 0);   // the rays' OpenMP threads (0 = map_threads): their one loop gains from more threads
  declare_parameter("projective_splat", 0.75);
  declare_parameter("projective_sample_radius", 0.25);
  declare_parameter("swarm_frames", std::vector<std::string>());
  declare_parameter("gated_frames", std::vector<std::string>());
  declare_parameter("tracked_topic", "");
  declare_parameter("tracked_timeout_s", 0.5);
  declare_parameter("filter_radius", 0.45);
  declare_parameter("drone_depth_min", 0.4);
  declare_parameter("drone_depth_max", 1.2);
  // How the points of the other drones are recognised: "sphere" (the points within drone_sphere_radius of the drone's /tf
  // position) or "pyramid" (the earlier rule: a square pyramid per camera window around the line of sight to that position:
  // filter_radius, drone_depth_min, drone_depth_max). Measured on the three-drone flight of 8 Dec 2026 (two observers, this
  // map builder, min_points_per_voxel 10, depth points with trust >= 0.5): without a filter a drone has a false voxel within
  // 0.5 m of it in 16 % of the views. The pyramid brings that to 0.03 % but also takes 5-9 real voxels out of every map
  // (220-390 points per view farther than 1 m from the drone, half of them through camera windows that cannot see the
  // drone: a pyramid is built for every window the drone is in front of, and at a grazing angle it opens into a slab metres
  // away). A sphere costs no measurable real voxels. By radius: 0.25 m 2.3 % of the views, 0.30 m 0.8 %, 0.35 m 0.16 %
  // (three single voxels in two 92-s flights, 2.5-4 m from the observer, gone after 0.1-0.4 s), 0.50 m 0.11 %,
  // 0.65-0.80 m 0.03 %; from 0.25 m on, no false voxel came within 1 m of the observer itself. A drone's points lie a
  // median 0.15 m from its /tf position, 90 % within 0.26 m, 99 % within 0.50 m.
  declare_parameter("drone_filter_shape", "sphere");
  declare_parameter("drone_sphere_radius", 0.35);
  // The sphere's radius grows with the drone's distance from this one: drone_sphere_radius + drone_sphere_radius_per_m * d,
  // at most drone_sphere_radius_max (0: no cap). Graded on every 17 Dec 2026 flight with two or three drones (2745 views of
  // a drone 0.8-4.2 m away, the sphere at the IMU where relloc placed it, 4.4-7.2 cm from the truth at the median, 16 cm at
  // worst): the depth puts a drone 4-6 cm in front of its IMU below 2 m, 15-19 cm at 2.5-3.5 m (single views 30-55 cm),
  // and it is mostly not seen beyond 3 m. Views that leave a voxel with >= 2 of its points outside: 0.35 m 1.7 % (from 2 m
  // on), 0.30 + 0.05 d 0.4 % (none below 2.5 m), 0.45 m 0.4 %. Moving the centre toward this drone or up gained little.
  declare_parameter("drone_sphere_radius_per_m", 0.0);
  declare_parameter("drone_sphere_radius_max", 0.0);
  // The depth node looks for this name before it sends a cloud for every image
  // set: the fault cured below (points on the border) comes with the clouds.
  declare_parameter("border_fault_cured", true);
}

void MapBuilder::InitializeRosParameters() {
  env_vg_topic_ = get_parameter("env_vg_topic").as_string();
  pointcloud_topic_ = get_parameter("pointcloud_topic").as_string();
  id_ = get_parameter("id").as_int();
  voxel_grid_range_ = get_parameter("voxel_grid_range").as_double_array();
  voxel_size_ = get_parameter("voxel_size").as_double();
  world_frame_ = get_parameter("world_frame").as_string();

  agent_frame_ = get_parameter("agent_frame").as_string();
  if (agent_frame_.empty()) {
    agent_frame_ = "agent_" + std::to_string(id_);
  }

  free_grid_ = get_parameter("free_grid").as_bool();
  min_points_per_voxel_ = get_parameter("min_points_per_voxel").as_int();
  voxel_min_val_ = get_parameter("voxel_min_val").as_int();
  voxel_max_val_ = get_parameter("voxel_max_val").as_int();
  {
    const std::string method = get_parameter("free_space_method").as_string();
    if (method != "rays" && method != "projective")
      RCLCPP_ERROR(get_logger(), "free_space_method \"%s\": neither \"rays\" nor \"projective\"; using \"rays\"", method.c_str());
    free_space_projective_ = method == "projective";
    map_threads_ = get_parameter("map_threads").as_int();
    if (map_threads_ > 0) omp_set_num_threads(map_threads_);
    rays_threads_ = get_parameter("rays_threads").as_int();
    free_proj_.splat = static_cast<float>(get_parameter("projective_splat").as_double());
    free_proj_.vsr = static_cast<float>(get_parameter("projective_sample_radius").as_double());
#if defined(MAPPING_UTIL_GRID_PASSES)
    const char *grid_steps = "separable passes";
#else
    const char *grid_steps = "the builder's own steps";
#endif
    RCLCPP_INFO(get_logger(), "map builder: %.2f-m voxels, %d point(s) a voxel; free space by %s on %d threads, the rest on %d; the "
                "planner's grid by %s", voxel_size_, min_points_per_voxel_, free_space_projective_ ? "projection" : "rays",
                (!free_space_projective_ && rays_threads_ > 0) ? rays_threads_ : omp_get_max_threads(), omp_get_max_threads(), grid_steps);
  }
  occupied_threshold_ = get_parameter("occupied_threshold").as_int();
  free_threshold_ = get_parameter("free_threshold").as_int();
  inflation_dist_ = get_parameter("inflation_dist").as_double();
  potential_dist_ = get_parameter("potential_dist").as_double();
  potential_dist_max_ = get_parameter("potential_dist_max").as_double();
  potential_speed_max_ = get_parameter("potential_speed_max").as_double();
  potential_pow_ = get_parameter("potential_pow").as_double();
  fov_x_ = get_parameter("fov_x").as_double();
  fov_y_ = get_parameter("fov_y").as_double();
  fov_y_offset_ = get_parameter("fov_y_offset").as_double();
  frustum_length_ = get_parameter("frustum_length").as_double();
  limited_fov_ = get_parameter("limited_fov").as_bool();
  use_vision_ = get_parameter("use_vision").as_bool();
  save_stats_ = get_parameter("save_stats").as_bool();
  swarm_frames_ = get_parameter("swarm_frames").as_string_array();
  gated_frames_ = get_parameter("gated_frames").as_string_array();
  tracked_topic_ = get_parameter("tracked_topic").as_string();
  tracked_timeout_s_ = get_parameter("tracked_timeout_s").as_double();
  filter_radius_ = get_parameter("filter_radius").as_double();
  drone_depth_min_ = get_parameter("drone_depth_min").as_double();
  drone_depth_max_ = get_parameter("drone_depth_max").as_double();
  drone_filter_sphere_ = get_parameter("drone_filter_shape").as_string() == "sphere";
  drone_sphere_radius_ = get_parameter("drone_sphere_radius").as_double();
  drone_sphere_radius_per_m_ = get_parameter("drone_sphere_radius_per_m").as_double();
  drone_sphere_radius_max_ = get_parameter("drone_sphere_radius_max").as_double();
  if (drone_filter_sphere_)
    RCLCPP_INFO(get_logger(), "other drones cut out by a sphere of %.2f + %.3f d m%s", drone_sphere_radius_, drone_sphere_radius_per_m_,
                drone_sphere_radius_max_ > 0.0 ? (", at most " + std::to_string(drone_sphere_radius_max_).substr(0, 4) + " m").c_str() : "");

  swarm_frames_.erase(
      std::remove(swarm_frames_.begin(), swarm_frames_.end(), agent_frame_),
      swarm_frames_.end());
}


void MapBuilder::TrackedCallback(const ::std_msgs::msg::String::SharedPtr msg) {
  const double now = this->get_clock()->now().seconds();
  std::map<std::string, double> since;
  std::istringstream in(msg->data);
  std::string frame;
  std::lock_guard<std::mutex> lk(tracked_mtx_);
  const bool fresh = now - tracked_time_ <= tracked_timeout_s_;
  while (in >> frame) {
    // "<frame>!": relloc's transform for that drone jumped (swarm_tf_node): its poses before now are not comparable, it
    // starts anew as a stale set does
    const bool jumped = !frame.empty() && frame.back() == '!';
    if (jumped) frame.pop_back();
    const auto it = tracked_since_.find(frame);
    since[frame] = (fresh && !jumped && it != tracked_since_.end()) ? it->second : now;  // a stale set starts every frame anew
  }
  tracked_since_ = since;
  tracked_time_ = now;
}

bool MapBuilder::CutDrone(const std::string &frame, double cloud_stamp) {
  if (std::find(gated_frames_.begin(), gated_frames_.end(), frame) == gated_frames_.end()) {
    return true;  // a drone in this one's frame: always cut out
  }
  std::lock_guard<std::mutex> lk(tracked_mtx_);
  if (this->get_clock()->now().seconds() - tracked_time_ > tracked_timeout_s_) {
    return false;
  }
  const auto it = tracked_since_.find(frame);
  return it != tracked_since_.end() && cloud_stamp >= it->second;
}

// -------------------------------------------------------------------------
// VISION CALLBACK (with comprehensive timing instrumentation)
// -------------------------------------------------------------------------
void MapBuilder::PointCloudCallback(
    const sensor_msgs::msg::PointCloud2::SharedPtr msg) {

  ::std_msgs::msg::String hb;
  hb.data = "Mapping";
  health_pub_->publish(hb);

  if (!first_transform_received_)
    return;

  static int callback_count = 0;
  callback_count++;

  auto t_start_total = std::chrono::high_resolution_clock::now();

  // 1. Get Transforms
  geometry_msgs::msg::TransformStamped tf_sensor_to_world;
  geometry_msgs::msg::TransformStamped tf_agent_to_world;
  try {
    tf_sensor_to_world = tf_buffer_->lookupTransform(
        world_frame_, msg->header.frame_id, msg->header.stamp);
    tf_agent_to_world = tf_buffer_->lookupTransform(world_frame_, agent_frame_,
                                                    msg->header.stamp);
  } catch (tf2::TransformException &ex) {
    RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                          "TF Error: %s", ex.what());
    return;
  }

  ::Eigen::Vector3d pos_curr(tf_agent_to_world.transform.translation.x,
                             tf_agent_to_world.transform.translation.y,
                             tf_agent_to_world.transform.translation.z);

  // 2. Initialize Grid
  if (voxel_grid_curr_.GetData().size() == 0) {
    ::Eigen::Vector3d origin;
    origin[0] = (pos_curr[0] - voxel_grid_range_[0] / 2);
    origin[1] = (pos_curr[1] - voxel_grid_range_[1] / 2);
    origin[2] = (pos_curr[2] - voxel_grid_range_[2] / 2);
    for (int i = 0; i < 3; ++i)
      origin[i] = floor(origin[i] / voxel_size_) * voxel_size_;

    ::Eigen::Vector3i dim;
    dim[0] = floor(voxel_grid_range_[0] / voxel_size_);
    dim[1] = floor(voxel_grid_range_[1] / voxel_size_);
    dim[2] = floor(voxel_grid_range_[2] / voxel_size_);
    voxel_grid_curr_ =
        ::voxel_grid_util::VoxelGrid(origin, dim, voxel_size_, true);
  }

  // ==================== TIMED SECTION: PCL Transform ====================
  auto t_start_pcl = std::chrono::high_resolution_clock::now();

  Eigen::Quaterniond q_s(tf_sensor_to_world.transform.rotation.w,
                         tf_sensor_to_world.transform.rotation.x,
                         tf_sensor_to_world.transform.rotation.y,
                         tf_sensor_to_world.transform.rotation.z);
  Eigen::Vector3d t_s(tf_sensor_to_world.transform.translation.x,
                      tf_sensor_to_world.transform.translation.y,
                      tf_sensor_to_world.transform.translation.z);

  Eigen::Isometry3d iso_sensor = Eigen::Isometry3d::Identity();
  iso_sensor.translate(t_s);
  iso_sensor.rotate(q_s);
  Eigen::Matrix4f sensor_to_world_mat = iso_sensor.matrix().cast<float>();

  const float r00 = sensor_to_world_mat(0, 0), r01 = sensor_to_world_mat(0, 1),
              r02 = sensor_to_world_mat(0, 2), tx = sensor_to_world_mat(0, 3);
  const float r10 = sensor_to_world_mat(1, 0), r11 = sensor_to_world_mat(1, 1),
              r12 = sensor_to_world_mat(1, 2), ty = sensor_to_world_mat(1, 3);
  const float r20 = sensor_to_world_mat(2, 0), r21 = sensor_to_world_mat(2, 1),
              r22 = sensor_to_world_mat(2, 2), tz = sensor_to_world_mat(2, 3);

  const size_t num_points = msg->width * msg->height;
  const uint32_t point_step = msg->point_step;
  const uint8_t *src_bytes = msg->data.data();

  // the transformed cloud goes into a buffer kept from cloud to cloud, and the NaN points (the sensor readiness test below) are
  // counted in the same loop
  if (cloud_buf_.size() != num_points * 3) cloud_buf_.resize(num_points * 3);
  float *cloud_transformed = cloud_buf_.data();
  size_t nan_count = 0;
#pragma omp parallel for schedule(static) reduction(+ : nan_count)
  for (size_t i = 0; i < num_points; ++i) {
    const float *pt =
        reinterpret_cast<const float *>(src_bytes + i * point_step);
    const float x = pt[0], y = pt[1], z = pt[2];
    const size_t out_idx = i * 3;
    const float X = r00 * x + r01 * y + r02 * z + tx;
    cloud_transformed[out_idx + 0] = X;
    cloud_transformed[out_idx + 1] = r10 * x + r11 * y + r12 * z + ty;
    cloud_transformed[out_idx + 2] = r20 * x + r21 * y + r22 * z + tz;
    nan_count += std::isnan(X);
  }

  auto t_end_pcl = std::chrono::high_resolution_clock::now();
  pcl_transform_comp_time_.push_back(
      std::chrono::duration<double, std::milli>(t_end_pcl - t_start_pcl)
          .count());

  // Sensor readiness check
  if (static_cast<float>(nan_count) / num_points > 0.5f)
    return;

  // Initialize Temp Grids
  Eigen::Vector3d origin_curr = voxel_grid_curr_.GetOrigin();
  Eigen::Vector3i dim_curr = voxel_grid_curr_.GetDim();
  double vox_size_curr = voxel_grid_curr_.GetVoxSize();

  // the cloud's point counters (all points; the other drones' points), kept from cloud to cloud, zeroed here
  accum_buf_.assign(static_cast<size_t>(dim_curr[0]) * dim_curr[1] * dim_curr[2], 0);
  drone_buf_.assign(accum_buf_.size(), 0);

  // ==================== TIMED SECTION: Point Counting & Pyramid Filtering
  // ====================
  auto t_start_count = std::chrono::high_resolution_clock::now();

  struct DroneFilter {
    Eigen::Matrix4f world_to_cam;
    float d_cam_x, d_cam_y, d_cam_z;
    float side;
    float z_min, z_max;
  };
  std::vector<DroneFilter> drone_filters;
  struct DroneSphere {
    float x, y, z, r2;
  };
  std::vector<DroneSphere> drone_spheres;
  const float s = static_cast<float>(filter_radius_);

  const double cloud_stamp = rclcpp::Time(msg->header.stamp).seconds();
  for (const auto &frame : swarm_frames_) {
    if (!CutDrone(frame, cloud_stamp)) {
      continue;  // placed only through relloc and not now: its points stay in the cloud
    }
    try {
      // No waiting for another drone's pose. A cloud is 0.2-0.3 s old when it gets here and the poses arrive 20-50 ms after
      // their stamps, so the sample for the cloud's stamp is in the buffer, or it is not coming (no relloc lock on that drone
      // yet, drone not flying, radio gap). With the 15-ms timeout that was here, tf2 slept 20 ms per cloud for every drone
      // without a frame: with two of them the map builder fell behind the depth node and, its queue holding 10 clouds, took
      // up clouds 0.6-1.3 s old from the ground until 3 s after take-off, so the drone filter started about 1 s after the
      // first pose arrived instead of 0.3 s (bench replays of the three-drone flight of 8 Dec 2026; without the wait the
      // clouds were 0.2-0.35 s old).
      auto t =
          tf_buffer_->lookupTransform(world_frame_, frame, msg->header.stamp);
      Eigen::Vector3d d_world(t.transform.translation.x,
                              t.transform.translation.y,
                              t.transform.translation.z);

      if (drone_filter_sphere_) {
        // larger with the distance: the depth's range error and the placement's
        double radius = drone_sphere_radius_ + drone_sphere_radius_per_m_ * (d_world - iso_sensor.translation()).norm();
        if (drone_sphere_radius_max_ > 0.0) radius = std::min(radius, drone_sphere_radius_max_);
        const float r = static_cast<float>(radius);
        drone_spheres.push_back({static_cast<float>(d_world.x()),
                                 static_cast<float>(d_world.y()),
                                 static_cast<float>(d_world.z()), r * r});
        continue;
      }

      for (size_t c_idx = 0; c_idx < cameras_.size(); ++c_idx) {
        const auto &camera_info = cameras_[c_idx];
        Eigen::Quaterniond q_c(
            camera_info.pose.orientation.w, camera_info.pose.orientation.x,
            camera_info.pose.orientation.y, camera_info.pose.orientation.z);
        Eigen::Vector3d t_c(camera_info.pose.position.x,
                            camera_info.pose.position.y,
                            camera_info.pose.position.z);

        Eigen::Isometry3d cam_pose_rel = Eigen::Isometry3d::Identity();
        cam_pose_rel.translate(t_c);
        cam_pose_rel.rotate(q_c);

        Eigen::Isometry3d cam_pose_world = iso_sensor * cam_pose_rel;
        Eigen::Isometry3d world_to_cam = cam_pose_world.inverse();
        Eigen::Vector3d d_cam = world_to_cam * d_world;

        if (d_cam.z() > 0.1) {
          DroneFilter f;
          f.world_to_cam = world_to_cam.matrix().cast<float>();
          f.d_cam_x = static_cast<float>(d_cam.x());
          f.d_cam_y = static_cast<float>(d_cam.y());
          f.d_cam_z = static_cast<float>(d_cam.z());
          f.side = s;
          f.z_min = f.d_cam_z - static_cast<float>(drone_depth_min_);
          f.z_max = f.d_cam_z + static_cast<float>(drone_depth_max_);
          drone_filters.push_back(f);
        }
      }
    } catch (tf2::TransformException &ex) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "TF failure for drone %s: %s (its points stay)",
                           frame.c_str(), ex.what());
      continue;
    }
  }

  const float ox = static_cast<float>(origin_curr[0]),
              oy = static_cast<float>(origin_curr[1]),
              oz = static_cast<float>(origin_curr[2]);
  const float x_max_g = ox + dim_curr[0] * static_cast<float>(vox_size_curr);
  const float y_max_g = oy + dim_curr[1] * static_cast<float>(vox_size_curr);
  const float z_max_g = oz + dim_curr[2] * static_cast<float>(vox_size_curr);
  const float inv_vs = 1.0f / static_cast<float>(vox_size_curr);

  std::vector<int8_t> &accum_data = accum_buf_;
  std::vector<int8_t> &drone_data = drone_buf_;
  const int dx = dim_curr[0], dy = dim_curr[1], dz = dim_curr[2];
  const size_t dxy = static_cast<size_t>(dx) * dy;

  std::atomic<int> points_filtered{0};

#pragma omp parallel for schedule(static)
  for (size_t p = 0; p < num_points; ++p) {
    const size_t p_idx = p * 3;
    const float px = cloud_transformed[p_idx + 0],
                py = cloud_transformed[p_idx + 1],
                pz = cloud_transformed[p_idx + 2];
    if (std::isnan(px) || px < ox || px >= x_max_g || py < oy ||
        py >= y_max_g || pz < oz || pz >= z_max_g)
      continue;

    const int i = static_cast<int>((px - ox) * inv_vs),
              j = static_cast<int>((py - oy) * inv_vs),
              k = static_cast<int>((pz - oz) * inv_vs);
    // A point within a float's rounding of the grid's upper limit passes the test above and still gets the index one past the
    // last voxel (origin -0.6, 20 voxels of 0.2: the float just below 3.4 gives 20): the counters below were then read and
    // incremented up to one z-layer past the end of their arrays.
    if (i >= dx || j >= dy || k >= dz)
      continue;
    const size_t idx = i + j * dx + k * dxy;

    CountPoint(&accum_data[idx]);

    bool in_sphere = false;
    for (const auto &sp : drone_spheres) {
      const float ddx = px - sp.x, ddy = py - sp.y, ddz = pz - sp.z;
      if (ddx * ddx + ddy * ddy + ddz * ddz <= sp.r2) {
        in_sphere = true;
        break;
      }
    }
    if (in_sphere) {
      points_filtered++;
      CountPoint(&drone_data[idx]);
      continue;
    }

    for (const auto &f : drone_filters) {
      float pcx = f.world_to_cam(0, 0) * px + f.world_to_cam(0, 1) * py +
                  f.world_to_cam(0, 2) * pz + f.world_to_cam(0, 3);
      float pcy = f.world_to_cam(1, 0) * px + f.world_to_cam(1, 1) * py +
                  f.world_to_cam(1, 2) * pz + f.world_to_cam(1, 3);
      float pcz = f.world_to_cam(2, 0) * px + f.world_to_cam(2, 1) * py +
                  f.world_to_cam(2, 2) * pz + f.world_to_cam(2, 3);

      if (pcz >= f.z_min && pcz <= f.z_max) {
        float inv_dz = 1.0f / f.d_cam_z;
        float d_ray_x = f.d_cam_x * pcz * inv_dz;
        float d_ray_y = f.d_cam_y * pcz * inv_dz;
        float allowed_w = f.side * pcz * inv_dz;

        if (std::abs(pcx - d_ray_x) <= allowed_w &&
            std::abs(pcy - d_ray_y) <= allowed_w) {
          points_filtered++;
          CountPoint(&drone_data[idx]);
          break;
        }
      }
    }
  }

  auto t_end_count = std::chrono::high_resolution_clock::now();
  point_counting_comp_time_.push_back(
      std::chrono::duration<double, std::milli>(t_end_count - t_start_count)
          .count());

  // ==================== TIMED SECTION: Raycast Logic Grid Setup
  // The stop grid of the rays: 100 where the cloud has a point (any point, the other drones' too, so the unknown shadow behind
  // a drone is kept), -1 elsewhere. The free space then turns -1 into 0 (cleared).
  auto t_start_ray_setup = std::chrono::high_resolution_clock::now();
  const size_t n_vox = static_cast<size_t>(dx) * dy * dz;
  std::vector<int8_t> &counters = voxel_grid_curr_.GetData();
  if (stop_buf_.size() != n_vox) stop_buf_.resize(n_vox);
  std::vector<int8_t> &stop = stop_buf_;
  fs::RaysStop(accum_data.data(), stop.data(), n_vox);
  auto t_end_ray_setup = std::chrono::high_resolution_clock::now();
  obstacle_map_comp_time_.push_back(std::chrono::duration<double, std::milli>(
                                        t_end_ray_setup - t_start_ray_setup)
                                        .count());

  // ==================== TIMED SECTION: Camera Pose Updates
  // ====================
  auto t_start_cam = std::chrono::high_resolution_clock::now();
  cameras_in_local_grid_.clear();
  std::vector<fs::Cam> cams;
  for (const auto &camera_info : cameras_) {
    Eigen::Quaterniond qc(
        camera_info.pose.orientation.w, camera_info.pose.orientation.x,
        camera_info.pose.orientation.y, camera_info.pose.orientation.z);
    Eigen::Vector3d tc(camera_info.pose.position.x, camera_info.pose.position.y,
                       camera_info.pose.position.z);
    Eigen::Isometry3d cp_rel = Eigen::Isometry3d::Identity();
    cp_rel.translate(tc).rotate(qc);
    Eigen::Isometry3d cp_world = iso_sensor * cp_rel;
    Eigen::Isometry3d cp_final = Eigen::Isometry3d::Identity();
    cp_final.translate(voxel_grid_curr_.GetCoordLocal(cp_world.translation()));
    cp_final.rotate(cp_world.rotation());
    cameras_in_local_grid_.push_back(cp_final);
    fs::Cam cam;
    const Eigen::Matrix3d rot = cp_final.rotation();
    cam.p = cp_final.translation().cast<float>();
    cam.x = rot.col(0).cast<float>();
    cam.y = rot.col(1).cast<float>();
    cam.z = rot.col(2).cast<float>();
    cam.hh = static_cast<float>(camera_info.hfov_radians / 2.0);
    cam.hv = static_cast<float>(camera_info.vfov_radians / 2.0);
    const double ch = cos(camera_info.hfov_radians / 2.0), cv = cos(camera_info.vfov_radians / 2.0);
    cam.ch2 = static_cast<float>(ch * ch);
    cam.cv2 = static_cast<float>(cv * cv);
    cams.push_back(cam);
  }
  auto t_end_cam = std::chrono::high_resolution_clock::now();
  camera_update_comp_time_.push_back(
      std::chrono::duration<double, std::milli>(t_end_cam - t_start_cam)
          .count());

  // ==================== TIMED SECTION: Raycast ====================
  // The free space: the rays (RaycastAndClearVision) or the same rules by projection (free_space.hpp).
  auto t_start_ray = std::chrono::high_resolution_clock::now();
  if (free_space_projective_) {
    free_proj_.run(cams, stop.data(), dx, dy, dz);
  } else {
    RaycastAndClearVision(stop.data(), dim_curr, voxel_grid_curr_.GetCoordLocal(pos_curr));
  }
  auto t_end_ray = std::chrono::high_resolution_clock::now();
  raycast_comp_time_.push_back(
      std::chrono::duration<double, std::milli>(t_end_ray - t_start_ray)
          .count());

  // ==================== TIMED SECTION: Map Update (The "Merge")
  // A voxel with points: +1 when >= min_points_per_voxel of them are not from another drone (a drone's own points change
  // nothing); a cleared voxel: -1; any other: unchanged (behind a wall or a drone).
  auto t_start_merge = std::chrono::high_resolution_clock::now();
  fs::MergeStatus(stop.data(), accum_data.data(), drone_data.data(), counters.data(), n_vox,
                  min_points_per_voxel_, voxel_min_val_, voxel_max_val_);
  auto t_end_merge = std::chrono::high_resolution_clock::now();
  merge_comp_time_.push_back(
      std::chrono::duration<double, std::milli>(t_end_merge - t_start_merge)
          .count());

  // ==================== The planner's grid: classification, unknown margin, inflation, potential field
  // With the separable passes the planner's grid is written straight into the message (no grid of its own and no copy of it into the
  // message); with the builder's own steps it is built in a VoxelGrid as before and converted.
  ::env_builder_msgs::msg::VoxelGridStamped vg_msg_stamped;
  bool grid_done = false;
#if defined(MAPPING_UTIL_GRID_PASSES)
  if (!grid_passes_off_) {
    try {
      if (!grid_post_ || grid_post_->g.nx != dx || grid_post_->g.ny != dy || grid_post_->g.nz != dz)
        grid_post_ = std::make_unique<grid::PostCtx>(grid::G{dx, dy, dz, dxy, n_vox}, vox_size_curr, inflation_dist_,
                                                     potential_dist_, potential_pow_);
      ::env_builder_msgs::msg::VoxelGrid &vgm = vg_msg_stamped.voxel_grid;
      vgm.data.resize(n_vox);
      grid_post_->run(counters.data(), vgm.data.data(), occupied_threshold_, free_threshold_);
      for (int k = 0; k < 3; k++) {
        vgm.origin[k] = origin_curr[k];
        vgm.dimension[k] = dim_curr[k];
      }
      vgm.voxel_size = vox_size_curr;
      threshold_comp_time_.push_back(grid_post_->ms[0]);
      uncertain_comp_time_.push_back(grid_post_->ms[1]);
      inflate_comp_time_.push_back(grid_post_->ms[2]);
      potential_field_comp_time_.push_back(grid_post_->ms[3]);
      grid_done = true;
    } catch (const std::exception &e) {   // masks or grid outside what the byte passes take: the builder's own steps from now on
      RCLCPP_ERROR(get_logger(), "the planner's grid by separable passes: %s; using the builder's own steps", e.what());
      grid_passes_off_ = true;
      grid_post_.reset();
    }
  }
#endif
  if (!grid_done) {
    ::voxel_grid_util::VoxelGrid voxel_grid(origin_curr, dim_curr, vox_size_curr, true);
    auto t_start_thresh = std::chrono::high_resolution_clock::now();
    {
      int8_t *out = voxel_grid.GetData().data();
      for (size_t i = 0; i < n_vox; i++)
        out[i] = counters[i] >= occupied_threshold_ ? 100 : (counters[i] <= free_threshold_ ? 0 : -1);
    }
    auto t_end_thresh = std::chrono::high_resolution_clock::now();
    threshold_comp_time_.push_back(
        std::chrono::duration<double, std::milli>(t_end_thresh - t_start_thresh)
            .count());

    auto t_start_unk = std::chrono::high_resolution_clock::now();
    SetUncertainToUnknown(voxel_grid);
    auto t_end_unk = std::chrono::high_resolution_clock::now();
    uncertain_comp_time_.push_back(
        std::chrono::duration<double, std::milli>(t_end_unk - t_start_unk)
            .count());

    auto t_start_inf = std::chrono::high_resolution_clock::now();
    voxel_grid.InflateObstacles(inflation_dist_);
    auto t_end_inf = std::chrono::high_resolution_clock::now();
    inflate_comp_time_.push_back(
        std::chrono::duration<double, std::milli>(t_end_inf - t_start_inf)
            .count());

    auto t_start_pot = std::chrono::high_resolution_clock::now();
    CreatePotentialFieldParallel(voxel_grid, potential_dist_, potential_pow_);
    auto t_end_pot = std::chrono::high_resolution_clock::now();
    potential_field_comp_time_.push_back(
        std::chrono::duration<double, std::milli>(t_end_pot - t_start_pot)
            .count());
    vg_msg_stamped.voxel_grid = ConvertVGUtilToVGMsg(voxel_grid);
  }

  vg_msg_stamped.voxel_grid.voxel_size = voxel_size_;
  vg_msg_stamped.header.stamp = now();
  vg_msg_stamped.header.frame_id = world_frame_;
  voxel_grid_pub_->publish(vg_msg_stamped);

  auto t_start_shift = std::chrono::high_resolution_clock::now();
  Eigen::Vector3i drone_v_idx;
  for (int k = 0; k < 3; k++)
    drone_v_idx[k] = std::floor((pos_curr[k] - origin_curr[k]) / vox_size_curr);
  Eigen::Vector3i shift = drone_v_idx - (dim_curr / 2);
  if (shift.norm() > 0) {
    Eigen::Vector3d n_o = origin_curr + shift.cast<double>() * vox_size_curr;
    Eigen::Vector3i s_d = dim_curr;
    // The voxels that enter the window keep 0, no evidence (unknown). They used to get GetVoxelInt() of a coordinate outside the old
    // grid, -1, which with free_threshold -1 published every entering voxel as FREE before any camera had seen it. The part that
    // stays is copied row by row (x is contiguous) instead of voxel by voxel.
    ::voxel_grid_util::VoxelGrid shifted_grid(n_o, s_d, vox_size_curr, true);
    const int dx = dim_curr[0], dy = dim_curr[1], dz = dim_curr[2];
    const int i0 = std::max(0, -shift[0]), i1 = std::min(dx, dx - shift[0]);
    if (i0 < i1) {
      const std::vector<int8_t> &src = voxel_grid_curr_.GetData();
      std::vector<int8_t> &dst = shifted_grid.GetData();
      for (int k = std::max(0, -shift[2]); k < std::min(dz, dz - shift[2]); k++)
        for (int j = std::max(0, -shift[1]); j < std::min(dy, dy - shift[1]); j++)
          std::memcpy(&dst[i0 + size_t(j) * dx + size_t(k) * dx * dy],
                      &src[i0 + shift[0] + size_t(j + shift[1]) * dx + size_t(k + shift[2]) * dx * dy], size_t(i1 - i0));
    }
    voxel_grid_curr_ = std::move(shifted_grid);
  }
  auto t_end_shift = std::chrono::high_resolution_clock::now();
  shift_comp_time_.push_back(
      std::chrono::duration<double, std::milli>(t_end_shift - t_start_shift)
          .count());

  auto t_end_total = std::chrono::high_resolution_clock::now();
  tot_comp_time_.push_back(
      std::chrono::duration<double, std::milli>(t_end_total - t_start_total)
          .count());
}

// -------------------------------------------------------------------------
// SIMULATION CALLBACK
// -------------------------------------------------------------------------
void MapBuilder::EnvironmentVoxelGridCallback(
    const ::env_builder_msgs::msg::VoxelGridStamped::SharedPtr vg_msg) {
  if (first_transform_received_) {
    auto t_start_wall_global = ::std::chrono::high_resolution_clock::now();
    double voxel_size = vg_msg->voxel_grid.voxel_size;

    ::std::array<double, 3> origin_grid = vg_msg->voxel_grid.origin;
    ::Eigen::Vector3d origin;
    pos_mutex_.lock();
    ::Eigen::Vector3d pos_curr(pos_curr_[0], pos_curr_[1], pos_curr_[2]);
    origin[0] = (pos_curr_[0] - voxel_grid_range_[0] / 2);
    origin[1] = (pos_curr_[1] - voxel_grid_range_[1] / 2);
    origin[2] = (pos_curr_[2] - voxel_grid_range_[2] / 2);
    pos_mutex_.unlock();
    for (int i = 0; i < 3; i++)
      origin[i] =
          round((origin[i] - origin_grid[i]) / voxel_size) * voxel_size +
          origin_grid[i];

    ::Eigen::Vector3i dim;
    dim[0] = floor(voxel_grid_range_[0] / voxel_size);
    dim[1] = floor(voxel_grid_range_[1] / voxel_size);
    dim[2] = floor(voxel_grid_range_[2] / voxel_size);

    ::std::vector<int> start_idx;
    for (int i = 0; i < 3; i++)
      start_idx.push_back(
          ::std::round((origin[i] - origin_grid[i]) / voxel_size));

    ::voxel_grid_util::VoxelGrid vg(origin, dim, voxel_size, free_grid_);
    ::std::array<uint32_t, 3> dim_env = vg_msg->voxel_grid.dimension;

    for (int i = start_idx[0]; i < start_idx[0] + int(dim[0]); i++) {
      for (int j = start_idx[1]; j < start_idx[1] + int(dim[1]); j++) {
        for (int k = start_idx[2]; k < start_idx[2] + int(dim[2]); k++) {
          int i_msg = i - start_idx[0];
          int j_msg = j - start_idx[1];
          int k_msg = k - start_idx[2];
          int idx_env =
              i + int(dim_env[0]) * j + int(dim_env[0]) * int(dim_env[1]) * k;
          int8_t data_val;
          if (i < 0 || j < 0 || k < 0 || i >= dim_env[0] || j >= dim_env[1] ||
              k >= dim_env[2])
            data_val = -1;
          else
            data_val = vg_msg->voxel_grid.data[idx_env];
          vg.SetVoxelInt(::Eigen::Vector3i(i_msg, j_msg, k_msg), data_val);
          if (free_grid_ && data_val == -1)
            vg.SetVoxelInt(::Eigen::Vector3i(i_msg, j_msg, k_msg), 0);
          else if (!free_grid_ && data_val == 0)
            vg.SetVoxelInt(::Eigen::Vector3i(i_msg, j_msg, k_msg), -1);
        }
      }
    }
    if (!free_grid_) {
      if (voxel_grid_curr_.GetData().size() == 0) {
        Eigen::Vector3d o = vg.GetOrigin();
        Eigen::Vector3i d = vg.GetDim();
        double vs = vg.GetVoxSize();
        voxel_grid_curr_ = ::voxel_grid_util::VoxelGrid(o, d, vs, false);
        ClearVoxelsCenter();
      }
      ::Eigen::Vector3d pos_curr_local = vg.GetCoordLocal(pos_curr);
      auto t_start_wall = ::std::chrono::high_resolution_clock::now();
      RaycastAndClear(vg, pos_curr_local);
      auto t_end_wall = ::std::chrono::high_resolution_clock::now();
      raycast_comp_time_.push_back(
          ::std::chrono::duration<double, std::milli>(t_end_wall - t_start_wall)
              .count());

      t_start_wall = ::std::chrono::high_resolution_clock::now();
      voxel_grid_curr_ = MergeVoxelGrids(voxel_grid_curr_, vg);
      t_end_wall = ::std::chrono::high_resolution_clock::now();
      merge_comp_time_.push_back(
          ::std::chrono::duration<double, std::milli>(t_end_wall - t_start_wall)
              .count());
    } else {
      voxel_grid_curr_ = vg;
    }

    ::voxel_grid_util::VoxelGrid voxel_grid = voxel_grid_curr_;

    auto t_start_wall = ::std::chrono::high_resolution_clock::now();
    SetUncertainToUnknown(voxel_grid);
    auto t_end_wall = ::std::chrono::high_resolution_clock::now();
    uncertain_comp_time_.push_back(
        ::std::chrono::duration<double, std::milli>(t_end_wall - t_start_wall)
            .count());

    t_start_wall = ::std::chrono::high_resolution_clock::now();
    voxel_grid.InflateObstacles(inflation_dist_);
    t_end_wall = ::std::chrono::high_resolution_clock::now();
    inflate_comp_time_.push_back(
        ::std::chrono::duration<double, std::milli>(t_end_wall - t_start_wall)
            .count());

    t_start_wall = ::std::chrono::high_resolution_clock::now();
    CreatePotentialFieldParallel(voxel_grid, potential_dist_, potential_pow_);
    t_end_wall = ::std::chrono::high_resolution_clock::now();
    potential_field_comp_time_.push_back(
        ::std::chrono::duration<double, std::milli>(t_end_wall - t_start_wall)
            .count());

    ::std::vector<Eigen::Vector3d> position_vec, velocity_vec, dimension_vec;
    for (const auto &obs : vg_msg->voxel_grid.dyn_obstacles) {
      position_vec.push_back(
          Eigen::Vector3d(obs.position[0] + origin_grid[0] - origin[0],
                          obs.position[1] + origin_grid[1] - origin[1],
                          obs.position[2] + origin_grid[2] - origin[2]));
      velocity_vec.push_back(
          Eigen::Vector3d(obs.velocity[0], obs.velocity[1], obs.velocity[2]));
      dimension_vec.push_back(Eigen::Vector3d(
          obs.dimension[0], obs.dimension[1], obs.dimension[2]));
    }

    t_start_wall = ::std::chrono::high_resolution_clock::now();
    voxel_grid.CreateDynamicObstaclesPotentialField(
        position_vec, velocity_vec, dimension_vec, potential_dist_,
        potential_dist_max_, potential_speed_max_, 50);
    t_end_wall = ::std::chrono::high_resolution_clock::now();
    dyn_obst_field_comp_time_.push_back(
        ::std::chrono::duration<double, std::milli>(t_end_wall - t_start_wall)
            .count());

    ::env_builder_msgs::msg::VoxelGrid vg_final_msg =
        ConvertVGUtilToVGMsg(voxel_grid);
    ::env_builder_msgs::msg::VoxelGridStamped vg_final_msg_stamped;
    vg_final_msg_stamped.voxel_grid = vg_final_msg;
    vg_final_msg_stamped.voxel_grid.voxel_size = voxel_size;
    vg_final_msg_stamped.header.stamp = now();
    vg_final_msg_stamped.header.frame_id = world_frame_;

    auto t_end_wall_global = ::std::chrono::high_resolution_clock::now();
    tot_comp_time_.push_back(::std::chrono::duration<double, std::milli>(
                                 t_end_wall_global - t_start_wall_global)
                                 .count());

    voxel_grid_pub_->publish(vg_final_msg_stamped);
  }
}

// -------------------------------------------------------------------------
// HELPERS
// -------------------------------------------------------------------------

// Vision Raycaster - clears visible voxels in vg_obstacles, then updates
// vg_curr_
// Vision Raycaster - marks cleared voxels as 0 in vg_raycast_logic
// Note: This function no longer updates voxel_grid_curr_; that logic is moved
// to PointCloudCallback
void MapBuilder::RaycastAndClearVision(int8_t *data, const ::Eigen::Vector3i &dim, const ::Eigen::Vector3d &start) {
  // The rays to the border voxels (each from the first camera whose field holds its end, TraceRayClear), in parallel on
  // rays_threads threads: a ray only turns unknown voxels (-1) free (0) and never touches a voxel with points (100), so the result
  // does not depend on the order of the rays and is the same as one ray after the other. `start` is not used: every ray starts at
  // its camera's centre.
  (void)start;
  const int dx = dim(0), dy = dim(1), dz = dim(2);
  ::std::vector<::Eigen::Vector3d> ends;
  ends.reserve(2 * (dx * dy + dx * dz + dy * dz));
  for (int i = 0; i < dx; i++)
    for (int j = 0; j < dy; j++)
      for (int k : {0, dz - 1})
        ends.emplace_back(i + 0.5, j + 0.5, k + 0.5);
  for (int i = 0; i < dx; i++)
    for (int k = 0; k < dz; k++)
      for (int j : {0, dy - 1})
        ends.emplace_back(i + 0.5, j + 0.5, k + 0.5);
  for (int j = 0; j < dy; j++)
    for (int k = 0; k < dz; k++)
      for (int i : {0, dx - 1})
        ends.emplace_back(i + 0.5, j + 0.5, k + 0.5);
  ::std::vector<RayCam> cams;
  for (size_t c = 0; c < cameras_in_local_grid_.size(); ++c) {
    const ::Eigen::Matrix3d rot = cameras_in_local_grid_[c].rotation();
    RayCam rc;
    rc.x = rot.col(0);
    rc.y = rot.col(1);
    rc.z = rot.col(2);
    rc.p = cameras_in_local_grid_[c].translation();
    rc.cos_v = cos(cameras_[c].vfov_radians / 2.0);
    rc.cos_h = cos(cameras_[c].hfov_radians / 2.0);
    rc.cv2 = rc.cos_v * rc.cos_v;
    rc.ch2 = rc.cos_h * rc.cos_h;
    for (int a = 0; a < 3; a++) {
      rc.mpos[a] = RayMod(rc.p(a), 1);
      rc.mneg[a] = RayMod(-rc.p(a), 1);
    }
    cams.push_back(rc);
  }
  // Raycast throws past 1500 voxels on a ray; no ray here can have that many (the steps are at most dx + dy + dz).
  if (dx + dy + dz + 8 > 1500)
    throw ::std::out_of_range("Too many raycast voxels");
  // the lean walk (TraceRayClearLean) for the cameras whose centre lies at least one voxel inside the grid (all of them unless the
  // window lags far behind the drone), TraceRayClear for any other
  ::std::vector<char> lean(cams.size());
  for (size_t c = 0; c < cams.size(); c++) {
    const ::Eigen::Vector3d &p = cams[c].p;
    lean[c] = p(0) >= 1 && p(0) <= dx - 1 && p(1) >= 1 && p(1) <= dy - 1 && p(2) >= 1 && p(2) <= dz - 1;
  }
  const int threads = rays_threads_ > 0 ? rays_threads_ : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 32) num_threads(threads)
  for (size_t e = 0; e < ends.size(); ++e) {
    const int k = RayFirstCamera(cams, ends[e]);
    if (k < 0)
      continue;
    if (lean[k])
      TraceRayClearLean(cams[k], ends[e], data, dx, dy, dz);
    else
      TraceRayClear(cams[k], ends[e], data, dx, dy, dz);
  }
}

// Sim Raycaster
void MapBuilder::RaycastAndClear(::voxel_grid_util::VoxelGrid &vg,
                                 const ::Eigen::Vector3d &start) {
  ::Eigen::Vector3d origin = vg.GetOrigin();
  ::Eigen::Vector3i dim = vg.GetDim();
  ::voxel_grid_util::VoxelGrid vg_final(origin, dim, vg.GetVoxSize(), false);
  ::std::vector<int> k_vec = {0, dim(2) - 1};
  for (int i = 0; i < dim(0); i++) {
    for (int j = 0; j < dim(1); j++) {
      for (int k : k_vec) {
        ::Eigen::Vector3d end(i + 0.5, j + 0.5, k + 0.5);
        ClearLine(vg, vg_final, start, end);
      }
    }
  }
  ::std::vector<int> j_vec = {0, dim(1) - 1};
  for (int i = 0; i < dim(0); i++) {
    for (int k = 0; k < dim(2); k++) {
      for (int j : j_vec) {
        ::Eigen::Vector3d end(i + 0.5, j + 0.5, k + 0.5);
        ClearLine(vg, vg_final, start, end);
      }
    }
  }
  ::std::vector<int> i_vec = {0, dim(0) - 1};
  for (int j = 0; j < dim(1); j++) {
    for (int k = 0; k < dim(2); k++) {
      for (int i : i_vec) {
        ::Eigen::Vector3d end(i + 0.5, j + 0.5, k + 0.5);
        ClearLine(vg, vg_final, start, end);
      }
    }
  }
  vg = vg_final;
}

// Vision ClearLine - marks cleared voxels as free (0) in vg_obstacles
void MapBuilder::ClearLineVision(::voxel_grid_util::VoxelGrid &vg_obstacles,
                                 const ::Eigen::Vector3d &start,
                                 const ::Eigen::Vector3d &end) {
  bool in_fov = false;
  ::Eigen::Vector3d start_f = start;

  for (size_t i = 0; i < cameras_in_local_grid_.size(); ++i) {
    const auto &cam_pose = cameras_in_local_grid_[i];
    const auto &cam_info = cameras_[i];
    ::Eigen::Matrix3d rot_mat = cam_pose.rotation();
    ::Eigen::Vector3d x_b = rot_mat.col(0);
    ::Eigen::Vector3d y_b = rot_mat.col(1);
    ::Eigen::Vector3d z_b = rot_mat.col(2);
    ::Eigen::Vector3d cam_position = cam_pose.translation();
    ::Eigen::Vector3d dir = end - cam_position;
    ::Eigen::Vector3d dir_zx = dir - dir.dot(y_b) * y_b;
    dir_zx.normalize();
    ::Eigen::Vector3d dir_zy = dir - dir.dot(x_b) * x_b;
    dir_zy.normalize();
    if (dir_zy.dot(z_b) > cos(cam_info.vfov_radians / 2.0) &&
        dir_zx.dot(z_b) > cos(cam_info.hfov_radians / 2.0)) {
      in_fov = true;
      start_f = cam_position;
      break;
    }
  }

  if (in_fov) {
    ::Eigen::Vector3d collision_pt;
    ::std::vector<::Eigen::Vector3d> visited_points;
    double max_dist_raycast = (start_f - end).norm();

    bool line_clear = ::path_finding_util::IsLineClear(
        start_f, end, vg_obstacles, max_dist_raycast, collision_pt,
        visited_points);

    Eigen::Vector3i collision_voxel(-1, -1, -1); // Invalid by default

    if (!line_clear) {
      // Record collision voxel to exclude from clearing
      ::Eigen::Vector3d last_point = (end - start_f) * 1e-7 + collision_pt;
      collision_voxel =
          Eigen::Vector3i(std::floor(last_point[0]), std::floor(last_point[1]),
                          std::floor(last_point[2]));
    }

    // Mark cleared voxels as free (0) in vg_obstacles, excluding collision
    // voxel
    Eigen::Vector3i dim = vg_obstacles.GetDim();
    for (size_t i = 0; i < visited_points.size(); i++) {
      Eigen::Vector3i pt(std::floor(visited_points[i](0)),
                         std::floor(visited_points[i](1)),
                         std::floor(visited_points[i](2)));

      // Skip if this is the collision voxel
      if (pt == collision_voxel) {
        continue;
      }

      // Bounds check and mark as free
      if (pt[0] >= 0 && pt[0] < dim[0] && pt[1] >= 0 && pt[1] < dim[1] &&
          pt[2] >= 0 && pt[2] < dim[2]) {
        // Only clear if not already occupied (don't overwrite obstacle
        // detections)
        if (vg_obstacles.GetVoxelInt(pt) != 100) {
          vg_obstacles.SetVoxelInt(pt, 0); // Mark as free
        }
      }
    }
  }
}

// Sim ClearLine
void MapBuilder::ClearLine(::voxel_grid_util::VoxelGrid &vg,
                           ::voxel_grid_util::VoxelGrid &vg_final,
                           const ::Eigen::Vector3d &start,
                           const ::Eigen::Vector3d &end) {
  bool in_fov = false;
  ::Eigen::Vector3d start_f = start;

  if (limited_fov_) {
    ::Eigen::Vector3d x_b = rot_mat_cam_.col(0);
    ::Eigen::Vector3d y_b = rot_mat_cam_.col(1);
    ::Eigen::Vector3d z_b = rot_mat_cam_.col(2);
    ::Eigen::Vector3d dir = end - start;
    ::Eigen::Vector3d dir_xz = dir - dir.dot(y_b) * y_b;
    dir_xz.normalize();
    ::Eigen::Vector3d dir_xy = dir - dir.dot(z_b) * y_b;
    dir_xy.normalize();
    if (dir_xz.dot(x_b) > cos(fov_y_ / 2) &&
        dir_xy.dot(x_b) > cos(fov_x_ / 2)) {
      in_fov = true;
      start_f = start;
    }
  } else {
    in_fov = true;
    start_f = start;
  }

  if (in_fov) {
    ::Eigen::Vector3d collision_pt;
    ::std::vector<::Eigen::Vector3d> visited_points;
    double max_dist_raycast = (start_f - end).norm();
    bool line_clear = ::path_finding_util::IsLineClear(
        start_f, end, vg, max_dist_raycast, collision_pt, visited_points);

    // the simulated sensor marks a voxel occupied only where the environment has an obstacle and free only where it has
    // none (vg holds the obstacles' voxels as occupied). A ray through a voxel edge (two axes crossed at the same parameter:
    // every diagonal ray when the drone's coordinates have the same fraction of a voxel, as at a start on round coordinates
    // or on voxel centres) has a visited segment of no length; its midpoint is the edge itself and was truncated into any
    // of the four voxels around it, so the obstacle voxel just marked occupied was written free again, or the collision
    // was marked in the free voxel beyond the edge (14 Dec 2026, simulated flights against the true environment: with the
    // start's voxel fixed in Raycast and this, no obstacle voxel published free and no free voxel inside an obstacle's
    // inflation away from the window's border, in 3,959 maps; before, in 15 % of the maps)
    if (line_clear) {
      visited_points.push_back(end);
    } else {
      ::Eigen::Vector3d last_point = (end - start_f) * 1e-7 + collision_pt;
      ::Eigen::Vector3i last_point_int(last_point[0], last_point[1],
                                       last_point[2]);
      if (vg.IsOccupied(last_point_int)) {
        vg_final.SetVoxelInt(last_point_int, 100);
      }
    }

    for (size_t i = 0; i < visited_points.size() - 1; i++) {
      const ::Eigen::Vector3i mid(
          (visited_points[i](0) + visited_points[i + 1](0)) / 2.0,
          (visited_points[i](1) + visited_points[i + 1](1)) / 2.0,
          (visited_points[i](2) + visited_points[i + 1](2)) / 2.0);
      if (!vg.IsOccupied(mid)) {
        vg_final.SetVoxelInt(mid, 0);
      }
    }
  }
}

::voxel_grid_util::VoxelGrid
MapBuilder::MergeVoxelGrids(const ::voxel_grid_util::VoxelGrid &vg_old,
                            const ::voxel_grid_util::VoxelGrid &vg_new) {
  ::voxel_grid_util::VoxelGrid vg_final = vg_new;
  double voxel_size = vg_final.GetVoxSize();
  ::Eigen::Vector3i dim = vg_final.GetDim();
  ::Eigen::Vector3d offset_double = (vg_final.GetOrigin() - vg_old.GetOrigin());
  ::Eigen::Vector3i offset_int;
  offset_int[0] = round(offset_double[0] / voxel_size);
  offset_int[1] = round(offset_double[1] / voxel_size);
  offset_int[2] = round(offset_double[2] / voxel_size);
  for (int i = 0; i < dim[0]; i++) {
    for (int j = 0; j < dim[1]; j++) {
      for (int k = 0; k < dim[2]; k++) {
        ::Eigen::Vector3i coord(i, j, k);
        if (vg_final.IsUnknown(coord)) {
          ::Eigen::Vector3i coord_final = coord + offset_int;
          int8_t vox_value = vg_old.GetVoxelInt(coord_final);
          vg_final.SetVoxelInt(coord, vox_value);
        }
      }
    }
  }
  return vg_final;
}

void MapBuilder::SetUncertainToUnknown(::voxel_grid_util::VoxelGrid &vg) {
  ::voxel_grid_util::VoxelGrid vg_final = vg;
  int cube_size = ceil(inflation_dist_ / vg.GetVoxSize());
  // a free voxel is unknown when an obstacle hidden in an unknown voxel would inflate it: the offsets of the inflation's own
  // mask (CreateMask's test), not the whole cube, whose corners reached 0.69 m, beyond the inflation, into the insides of
  // obstacles that no ray sees: voxels of a passage at the inflation limit next to an obstacle's edge stayed unknown however
  // well the passage was seen, and the planner waited at them for good (13 Dec 2026, simulated rooms)
  ::std::vector<::Eigen::Vector3i> offsets;
  for (int i_new = -cube_size; i_new <= cube_size; i_new++) {
    for (int j_new = -cube_size; j_new <= cube_size; j_new++) {
      for (int k_new = -cube_size; k_new <= cube_size; k_new++) {
        const double dist = ::std::hypot(::std::hypot(i_new, j_new), k_new);
        if (::std::abs(dist - 1) * vg.GetVoxSize() < inflation_dist_) {
          offsets.push_back(::Eigen::Vector3i(i_new, j_new, k_new));
        }
      }
    }
  }
  ::Eigen::Vector3i dim = vg.GetDim();
  for (int i = cube_size; i < dim[0] - cube_size; i++) {
    for (int j = cube_size; j < dim[1] - cube_size; j++) {
      for (int k = cube_size; k < dim[2] - cube_size; k++) {
        ::Eigen::Vector3i pt(i, j, k);
        if (vg.IsUnknown(pt)) {
          for (const ::Eigen::Vector3i &n : offsets) {
            ::Eigen::Vector3i neighbour = pt + n;
            if (!vg.IsOccupied(neighbour)) {
              vg_final.SetVoxelInt(neighbour, -1);
            }
          }
        }
      }
    }
  }
  vg = vg_final;
}

void MapBuilder::ClearVoxelsCenter() {
  ::Eigen::Vector3d pos_curr(pos_curr_[0], pos_curr_[1], pos_curr_[2]);
  ::Eigen::Vector3d pos_curr_local = voxel_grid_curr_.GetCoordLocal(pos_curr);
  int i_mid = floor(pos_curr_local(0));
  int j_mid = floor(pos_curr_local(1));
  int k_mid = floor(pos_curr_local(2));
  for (int i = i_mid - 2; i <= i_mid + 2; i++) {
    for (int j = j_mid - 2; j <= j_mid + 2; j++) {
      for (int k = k_mid - 2; k <= k_mid + 2; k++) {
        voxel_grid_curr_.SetVoxelInt(::Eigen::Vector3i(i, j, k), 0);
      }
    }
  }
}

void MapBuilder::TfCallback(const ::tf2_msgs::msg::TFMessage::SharedPtr msg) {
  for (const auto &transform_stamped : msg->transforms) {
    if (transform_stamped.header.frame_id == world_frame_ &&
        transform_stamped.child_frame_id == agent_frame_) {
      const ::geometry_msgs::msg::Transform &transform =
          transform_stamped.transform;
      pos_curr_[0] = transform.translation.x;
      pos_curr_[1] = transform.translation.y;
      pos_curr_[2] = transform.translation.z;
      ::Eigen::Quaterniond quat_curr;
      quat_curr.x() = transform.rotation.x;
      quat_curr.y() = transform.rotation.y;
      quat_curr.z() = transform.rotation.z;
      quat_curr.w() = transform.rotation.w;
      ::Eigen::Matrix3d rot_mat = quat_curr.normalized().toRotationMatrix();
      ::Eigen::Vector3d x_b = rot_mat.col(0);
      ::Eigen::Vector3d y_b = rot_mat.col(1);
      ::Eigen::Vector3d z_b = rot_mat.col(2);
      ::Eigen::Vector3d x_b_rotated =
          cos(fov_y_offset_) * x_b + sin(fov_y_offset_) * z_b;
      ::Eigen::Vector3d z_b_rotated =
          cos(fov_y_offset_) * z_b - sin(fov_y_offset_) * x_b;
      rot_mat_cam_.col(0) = x_b_rotated;
      rot_mat_cam_.col(1) = y_b;
      rot_mat_cam_.col(2) = z_b_rotated;
      first_transform_received_ = true;
      if (limited_fov_ && !use_vision_)
        PublishFrustum(transform_stamped);
    }
  }
}

void MapBuilder::PublishFrustum(
    const ::geometry_msgs::msg::TransformStamped &tf_stamped) {
  ::visualization_msgs::msg::MarkerArray marker_array;
  ::geometry_msgs::msg::Point point_0, point_1, point_2, point_3, point_4;
  point_0.x = 0;
  point_0.y = 0;
  point_0.z = 0;
  ::Eigen::Vector3d x_b(1, 0, 0);
  ::Eigen::Vector3d y_b(0, 1, 0);
  ::Eigen::Vector3d z_b(0, 0, 1);
  ::Eigen::Vector3d x_b_rotated =
      cos(fov_y_offset_) * x_b + sin(fov_y_offset_) * z_b;
  ::Eigen::Vector3d z_b_rotated =
      cos(fov_y_offset_) * z_b - sin(fov_y_offset_) * x_b;
  ::Eigen::Vector3d top_left = frustum_length_ * x_b_rotated +
                               tan(fov_x_ / 2) * frustum_length_ * y_b +
                               tan(fov_y_ / 2) * frustum_length_ * z_b;
  ::Eigen::Vector3d bottom_left = frustum_length_ * x_b_rotated +
                                  tan(fov_x_ / 2) * frustum_length_ * y_b -
                                  tan(fov_y_ / 2) * frustum_length_ * z_b;
  ::Eigen::Vector3d top_right = frustum_length_ * x_b_rotated -
                                tan(fov_x_ / 2) * frustum_length_ * y_b +
                                tan(fov_y_ / 2) * frustum_length_ * z_b;
  ::Eigen::Vector3d bottom_right = frustum_length_ * x_b_rotated -
                                   tan(fov_x_ / 2) * frustum_length_ * y_b -
                                   tan(fov_y_ / 2) * frustum_length_ * z_b;
  point_1.x = top_left(0);
  point_1.y = top_left(1);
  point_1.z = top_left(2);
  point_2.x = bottom_left(0);
  point_2.y = bottom_left(1);
  point_2.z = bottom_left(2);
  point_3.x = top_right(0);
  point_3.y = top_right(1);
  point_3.z = top_right(2);
  point_4.x = bottom_right(0);
  point_4.y = bottom_right(1);
  point_4.z = bottom_right(2);
  ::visualization_msgs::msg::Marker line_0;
  line_0.header.frame_id = agent_frame_;
  line_0.header.stamp = tf_stamped.header.stamp;
  line_0.type = visualization_msgs::msg::Marker::LINE_LIST;
  line_0.action = visualization_msgs::msg::Marker::ADD;
  line_0.scale.x = 0.1;
  line_0.color.b = 1.0;
  line_0.color.a = 1.0;
  auto add_line = [&](int id, const auto &p1, const auto &p2) {
    ::visualization_msgs::msg::Marker l = line_0;
    l.id = id;
    l.points.push_back(p1);
    l.points.push_back(p2);
    marker_array.markers.push_back(l);
  };
  add_line(0, point_0, point_1);
  add_line(1, point_0, point_2);
  add_line(2, point_0, point_3);
  add_line(3, point_0, point_4);
  add_line(4, point_1, point_2);
  add_line(5, point_2, point_4);
  add_line(6, point_4, point_3);
  add_line(7, point_3, point_1);
  frustum_pub_->publish(marker_array);
}

void MapBuilder::DisplayCompTime(::std::vector<double> &comp_time) {
  if (comp_time.empty())
    return;
  double max_t = 0;
  double min_t = 1e10;
  double sum_t = 0;
  for (double t : comp_time) {
    if (t > max_t)
      max_t = t;
    if (t < min_t)
      min_t = t;
    sum_t += t;
  }
  double mean_t = sum_t / comp_time.size();
  double std_dev_t = 0;
  for (double t : comp_time)
    std_dev_t += (t - mean_t) * (t - mean_t);
  std_dev_t = sqrt(std_dev_t / comp_time.size());
  ::std::cout << ::std::endl << "mean: " << mean_t;
  ::std::cout << ::std::endl << "std_dev: " << std_dev_t;
  ::std::cout << ::std::endl << "max: " << max_t;
  ::std::cout << ::std::endl << "min: " << min_t << ::std::endl;
}

void MapBuilder::SaveAndDisplayCompTime(::std::vector<double> &comp_time,
                                        ::std::string &filename) {
  if (save_stats_) {
    ::std::string filename_full = "/tmp/planner_logs/" + filename;
    ::std::ofstream myfile;
    myfile.open(filename_full);
    for (int i = 0; i < int(comp_time.size()); i++) {
      myfile << ::std::fixed << comp_time[i] << ",";
    }
    myfile.close();
  }

  // Also print to console
  std::cout << filename << ": ";
  DisplayCompTime(comp_time);
}

void MapBuilder::OnShutdown() {
  ::std::string log_dir = "/tmp/planner_logs/";
  try {
    ::std::filesystem::create_directories(log_dir);
  } catch (const ::std::exception &e) {
    ::std::cerr << "Error creating log directory: " << e.what() << ::std::endl;
  }

  // Save all metrics using the helper function (saves file AND prints stats)
  std::string filename;

  // --- NEW: Vision pipeline detailed timing ---
  filename = "comp_time_pcl_transform_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(pcl_transform_comp_time_, filename);

  filename = "comp_time_point_counting_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(point_counting_comp_time_, filename);

  filename = "comp_time_obstacle_map_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(obstacle_map_comp_time_, filename);

  filename = "comp_time_camera_update_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(camera_update_comp_time_, filename);

  filename = "comp_time_threshold_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(threshold_comp_time_, filename);

  filename = "comp_time_shift_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(shift_comp_time_, filename);

  // --- Existing timing ---
  filename = "comp_time_raycast_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(raycast_comp_time_, filename);

  filename = "comp_time_merge_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(merge_comp_time_, filename);

  filename = "comp_time_uncertain_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(uncertain_comp_time_, filename);

  filename = "comp_time_inflate_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(inflate_comp_time_, filename);

  filename = "comp_time_potential_field_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(potential_field_comp_time_, filename);

  filename = "comp_time_dyn_obst_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(dyn_obst_field_comp_time_, filename);

  filename = "comp_time_total_" + std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(tot_comp_time_, filename);
}

::voxel_grid_util::VoxelGrid
ConvertVGMsgToVGUtil(::env_builder_msgs::msg::VoxelGrid &vg_msg) {
  ::Eigen::Vector3d origin(vg_msg.origin[0], vg_msg.origin[1],
                           vg_msg.origin[2]);
  ::Eigen::Vector3i dimension(vg_msg.dimension[0], vg_msg.dimension[1],
                              vg_msg.dimension[2]);
  return ::voxel_grid_util::VoxelGrid(origin, dimension, vg_msg.voxel_size,
                                      vg_msg.data);
}

::env_builder_msgs::msg::VoxelGrid
ConvertVGUtilToVGMsg(::voxel_grid_util::VoxelGrid &vg) {
  ::env_builder_msgs::msg::VoxelGrid vg_msg;
  ::Eigen::Vector3d origin = vg.GetOrigin();
  vg_msg.origin[0] = origin[0];
  vg_msg.origin[1] = origin[1];
  vg_msg.origin[2] = origin[2];
  ::Eigen::Vector3i dim = vg.GetDim();
  vg_msg.dimension[0] = dim[0];
  vg_msg.dimension[1] = dim[1];
  vg_msg.dimension[2] = dim[2];
  vg_msg.voxel_size = vg.GetVoxSize();
  vg_msg.data = vg.GetData();
  return vg_msg;
}
} // namespace mapping_util
