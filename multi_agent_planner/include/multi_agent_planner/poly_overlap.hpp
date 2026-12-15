// The largest ball inside the intersection of convex polyhedra {x : A x <= b} (the Chebyshev centre), as the LP
//   max r  s.t.  a_i . x + |a_i| r <= b_i  for the planes of every polyhedron,  r <= r_cap
// solved by an active-set (primal simplex) method over v = (x, y, z, r) from a feasible start: x0 given, r = the smallest
// signed distance of x0 to the planes. At most 4 constraints are active (4 make a vertex); Bland's rule (smallest index) on
// ties, so it ends. The projections use a QR factorisation of the active rows (the normal equations lost the vertices of
// nearly parallel planes: a leftover of 2e-9 read as a direction, and the method gave up from 7 % of the starts on a
// simulated corridor, 13 Dec 2026). The radius returned is the one the centre found actually has.
// No solver library: a few microseconds for the planner's polyhedra (tens of planes).
#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <vector>

namespace poly_overlap {

struct Halfspaces {
  const Eigen::Matrix<double, Eigen::Dynamic, 3> *A;
  const Eigen::Matrix<double, Eigen::Dynamic, 1> *b;
};

// Returns r (r_cap if the cap binds); the centre in *centre. Returns -inf when the method does not settle within its
// iteration limit (the caller then treats the polyhedra as not overlapping).
inline double MaxInscribedBall(const std::vector<Halfspaces> &polys, const Eigen::Vector3d &x0, double r_cap,
                               Eigen::Vector3d *centre = nullptr) {
  // the rows, scaled to unit normals: g_i = (n_i, 1), h_i = b_i / |a_i|; the cap: (0, 0, 0, 1) <= r_cap. A normal seen
  // before (a face both polyhedra share) is kept once, with the tighter offset: twice in a vertex, it made the system
  // singular and the method cycled (13 Dec 2026)
  std::vector<Eigen::Vector4d> g;
  std::vector<double> h;
  for (const Halfspaces &p : polys) {
    for (int i = 0; i < int(p.A->rows()); i++) {
      const double n = p.A->row(i).norm();
      if (!(n > 0.0)) continue;
      const Eigen::Vector4d gi(p.A->coeff(i, 0) / n, p.A->coeff(i, 1) / n, p.A->coeff(i, 2) / n, 1.0);
      const double hi = p.b->coeff(i) / n;
      bool seen = false;
      for (int j = 0; j < int(g.size()) && !seen; j++) {
        if ((g[j] - gi).cwiseAbs().maxCoeff() < 1e-12) {
          h[j] = std::min(h[j], hi);
          seen = true;
        }
      }
      if (!seen) {
        g.push_back(gi);
        h.push_back(hi);
      }
    }
  }
  g.emplace_back(0.0, 0.0, 0.0, 1.0);
  h.push_back(r_cap);
  const int m = int(g.size());
  // the radius of the largest ball around x inside all the planes (and the cap)
  auto radius_at = [&](const Eigen::Vector3d &x) {
    double r = r_cap;
    for (int i = 0; i + 1 < m; i++) r = std::min(r, h[i] - g[i].head<3>().dot(x));
    return r;
  };

  // feasible start: x0 with r = its smallest signed distance to the planes (and <= r_cap)
  Eigen::Vector4d v(x0.x(), x0.y(), x0.z(), 0.0);
  int i0 = 0;
  double r0 = std::numeric_limits<double>::infinity();
  for (int i = 0; i < m; i++) {
    const double s = h[i] - g[i].head<3>().dot(x0);   // the row's r coefficient is 1
    if (s < r0) {
      r0 = s;
      i0 = i;
    }
  }
  v[3] = r0;
  const Eigen::Vector4d c(0.0, 0.0, 0.0, 1.0);
  int W[4] = {i0, -1, -1, -1};
  int k = 1;
  const double tol = 1e-9, tol_d = 1e-8;
  for (int it = 0; it < 200; it++) {
    // the active rows as columns, G^T = Q R; d = c projected on the null space of the rows (zero at a vertex)
    Eigen::Matrix<double, 4, Eigen::Dynamic, 0, 4, 4> Gt(4, k);
    for (int j = 0; j < k; j++) Gt.col(j) = g[W[j]];
    const Eigen::HouseholderQR<Eigen::Matrix<double, 4, Eigen::Dynamic, 0, 4, 4>> qr(Gt);
    Eigen::Vector4d d = Eigen::Vector4d::Zero();
    if (k < 4) {
      const Eigen::Matrix4d Q = qr.householderQ();
      d = c - Q.leftCols(k) * (Q.leftCols(k).transpose() * c);
    }
    if (d.norm() > tol_d) {
      // move along d until the first constraint outside the working set blocks (Bland: smallest index on ties); rows
      // nearly parallel to d (|g . u| <= tol) cannot block within the polyhedra's extent
      const Eigen::Vector4d u = d / d.norm();
      double t_best = std::numeric_limits<double>::infinity();
      int j_best = -1;
      for (int i = 0; i < m; i++) {
        bool active = false;
        for (int j = 0; j < k; j++) active = active || W[j] == i;
        if (active) continue;
        const double gu = g[i].dot(u);
        if (gu <= tol) continue;
        const double t = std::max(0.0, (h[i] - g[i].dot(v)) / gu);
        if (t < t_best - 1e-15) {
          t_best = t;
          j_best = i;
        }
      }
      if (j_best < 0) return -std::numeric_limits<double>::infinity();   // cannot happen with the cap
      v += t_best * u;
      W[k++] = j_best;
    } else {
      // stationary: the multipliers solve G^T lambda = c; optimal when none is negative, else drop the smallest-index
      // constraint with a negative one
      const Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 4, 1> lambda = qr.solve(c);
      int drop = -1;
      for (int j = 0; j < k; j++)
        if (lambda[j] < -1e-12 && (drop < 0 || W[j] < W[drop])) drop = j;
      if (drop < 0) {
        if (centre) *centre = v.head<3>();
        return radius_at(v.head<3>());
      }
      for (int j = drop; j + 1 < k; j++) W[j] = W[j + 1];
      k--;
    }
  }
  return -std::numeric_limits<double>::infinity();
}

}  // namespace poly_overlap
