// free_space.hpp: the map builder's per-cloud stop grid and counter update on plain arrays (x fastest, the VoxelGrid layout).
//   RaysStop     the stop grid of the rays: 100 where the cloud has a point (any point, the other drones' too), -1 elsewhere
//   MergeStatus  the merge of the rays: 100 -> +1 where the voxel has >= min_points points not from another drone, 0 -> -1, -1 ->
//                unchanged
// Portable C++ and OpenMP.
#pragma once
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace mapping_util {
namespace fs {

static inline void RaysStop(const int8_t* acc, int8_t* stop, size_t n) {
#pragma omp parallel for schedule(static)
  for (long i = 0; i < long(n); i++) stop[i] = acc[i] > 0 ? 100 : -1;
}

static inline void MergeStatus(const int8_t* stop, const int8_t* acc, const int8_t* drn, int8_t* val, size_t n, int minp, int vmin,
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

}  // namespace fs
}  // namespace mapping_util
