#pragma once
// The small solves of GrowPatch without a ceres::Problem.
//
// Growing a patch solves tens of thousands of least-squares problems with 1 to
// about 200 free vertices. This file solves the same problems with the same
// trust-region rules as ceres::Solve (Levenberg-Marquardt with Jacobi scaling,
// the same radius updates and stopping tests), but
//  - the derivatives are written out instead of being carried through
//    12-component dual numbers for every grid segment,
//  - the grid segments near an edge come from small tiles that all terms and
//    all solves of a thread share,
//  - the normal equations are assembled directly and factored as a band matrix.
// The terms and their weights are those of vc/tracer/CostFunctions.hpp. Results
// differ from Ceres' by rounding, not byte for byte.

#include "vc/core/util/GridStore.hpp"
#include "vc/core/util/NormalGridVolume.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace vc::tracer::local_solve {

inline constexpr float kRoiRadius = 64.0f;    // NormalConstraintPlane::roi_radius_
inline constexpr float kPathRadius = 80.0f;   // NormalConstraintPlane::query_radius_
inline constexpr float kSnapMove = 1.0f;      // NormalConstraintPlane::cache_radius_snap_

// Eight floats at a time (GCC and Clang vector types: AVX, SSE or NEON, whatever the build targets).
using Float8 = float __attribute__((vector_size(32)));
using Int8 = int32_t __attribute__((vector_size(32)));
inline Float8 load8(const float* p)
{
    Float8 v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// The grid segments whose middle lies within kRoiRadius of a square of kSize
// grid pixels, in the order in which GridStore::get returns their paths.
struct Tile {
    static constexpr int kSize = 32;
    bool present = false;            // false: no such slice. (The store itself is not kept: the grid cache may drop it.)
    int n = 0;
    std::vector<float> buf;          // 8 arrays of `stride` floats
    int stride = 0;
    std::vector<uint8_t> link;       // bit 0: segment i-1 precedes i on its path, bit 1: i+1 follows
    std::vector<float> far;          // x, y of the middles between kRoiRadius and kPathRadius
    const float* mx() const { return buf.data(); }
    const float* my() const { return buf.data() + stride; }
    const float* nx() const { return buf.data() + 2 * stride; }
    const float* ny() const { return buf.data() + 3 * stride; }
    const float* ax() const { return buf.data() + 4 * stride; }
    const float* ay() const { return buf.data() + 5 * stride; }
    const float* bx() const { return buf.data() + 6 * stride; }
    const float* by() const { return buf.data() + 7 * stride; }
    size_t bytes() const { return sizeof(Tile) + 64 + buf.capacity() * 4 + link.capacity() + far.capacity() * 4; }
};

// Tiles of one thread. Eviction happens only in beginSolve(), so a tile pointer
// is good for the length of a solve.
class Tiles {
public:
    void beginSolve(const vc::core::util::NormalGridVolume* volume)
    {
        if (volume != volume_) {
            young_.clear();
            old_.clear();
            bytes_ = 0;
            volume_ = volume;
        }
        if (bytes_ > kMaxBytes / 2) {
            old_ = std::move(young_);
            young_.clear();
            bytes_ = 0;
        }
    }

    const Tile* get(int plane, int slice, int tx, int ty)
    {
        const uint64_t key = (uint64_t(plane) << 60) | (uint64_t(uint32_t(slice) & 0xfffffff) << 32) |
                             (uint64_t(uint16_t(tx)) << 16) | uint64_t(uint16_t(ty));
        if (const auto it = young_.find(key); it != young_.end()) return it->second.get();
        std::unique_ptr<Tile> tile;
        if (const auto it = old_.find(key); it != old_.end()) {
            tile = std::move(it->second);
            old_.erase(it);
        } else {
            tile = make(plane, slice, tx, ty);
        }
        bytes_ += tile->bytes();
        return young_.emplace(key, std::move(tile)).first->second.get();
    }

private:
    static constexpr size_t kMaxBytes = size_t(192) << 20;

    std::unique_ptr<Tile> make(int plane, int slice, int tx, int ty)
    {
        auto tile = std::make_unique<Tile>();
        const auto store = volume_->get_grid(plane, slice);
        if (!store) return tile;
        tile->present = true;
        const int x0 = tx * Tile::kSize, y0 = ty * Tile::kSize, pad = int(kPathRadius) + 1;
        const auto paths = store->get(cv::Rect(x0 - pad, y0 - pad, Tile::kSize + 2 * pad, Tile::kSize + 2 * pad));
        // Distance of a point to the square, squared.
        const auto outside = [&](float x, float y) {
            const float dx = std::max({float(x0) - x, 0.f, x - float(x0 + Tile::kSize)});
            const float dy = std::max({float(y0) - y, 0.f, y - float(y0 + Tile::kSize)});
            return dx * dx + dy * dy;
        };
        constexpr float near = (kRoiRadius + 0.1f) * (kRoiRadius + 0.1f), far = (kPathRadius + 0.1f) * (kPathRadius + 0.1f);
        scratch_.clear();
        for (const auto& path : paths) {
            bool linked = false;
            for (size_t i = 0; i + 1 < path->size(); ++i) {
                const float ax = (*path)[i].x, ay = (*path)[i].y, bx = (*path)[i + 1].x, by = (*path)[i + 1].y;
                const float mx = 0.5f * (ax + bx), my = 0.5f * (ay + by), d = outside(mx, my);
                if (d > near) {
                    linked = false;
                    if (d <= far) {
                        tile->far.push_back(mx);
                        tile->far.push_back(my);
                    }
                    continue;
                }
                float tx_ = bx - ax, ty_ = by - ay;
                const float length = std::sqrt(tx_ * tx_ + ty_ * ty_);
                if (length > 0) {
                    tx_ /= length;
                    ty_ /= length;
                }
                if (linked) tile->link.back() |= 2;
                tile->link.push_back(linked ? 1 : 0);
                scratch_.push_back({mx, my, -ty_, tx_, ax, ay, bx, by});
                linked = true;
            }
        }
        tile->n = int(scratch_.size());
        tile->stride = (tile->n + 7) & ~7;
        tile->buf.assign(size_t(tile->stride) * 8, 0.f);
        for (int i = 0; i < tile->n; ++i)
            for (int k = 0; k < 8; ++k) tile->buf[size_t(k) * tile->stride + i] = scratch_[i][k];
        // Padding: too far from everything to count.
        for (int i = tile->n; i < tile->stride; ++i) {
            tile->buf[i] = 1e9f;
            for (int k = 4; k < 8; ++k) tile->buf[size_t(k) * tile->stride + i] = 1e9f;
        }
        return tile;
    }

    const vc::core::util::NormalGridVolume* volume_ = nullptr;
    std::unordered_map<uint64_t, std::unique_ptr<Tile>> young_, old_;
    std::vector<std::array<float, 8>> scratch_;
    size_t bytes_ = 0;
};

struct NormalTerm {
    int plane;                 // 0: XY, 1: XZ, 2: YZ
    double w_normal, w_snap;
    // The selected pair of segments, kept while the edge moves less than kSnapMove.
    int slice = std::numeric_limits<int>::min();
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    bool found = false;
    std::array<float, 8> pair{};   // segment near p1, segment near p2
    const Tile* tile = nullptr;
    int tile_slice = 0, tile_x = 0, tile_y = 0;
};

struct Grid {
    const vc::core::util::NormalGridVolume* volume = nullptr;
    double scale = 1.0;
    int spacing = 1;
    int z_min = -1, z_max = std::numeric_limits<int>::max();
    double snap_range = 16.0;     // snap_search_range
    double snap_trigger = 4.0;    // snap_trig_th
    double turn_cos = -1.0;       // max_snap_seg_turn_cos: the merger lock leaves out segments turned farther from the edge
    bool coast = false;           // coast_on_no_snap: no snap pair costs nothing
    bool turnLimit() const { return turn_cos > -0.99; }
    Tiles* tiles = nullptr;
};

inline float pointSegmentSq(float px, float py, float ax, float ay, float bx, float by)
{
    const float ux = bx - ax, uy = by - ay, vx = px - ax, vy = py - ay, len = ux * ux + uy * uy;
    if (len < 1e-9f) return vx * vx + vy * vy;
    const float t = std::max(0.f, std::min(1.f, (vx * ux + vy * uy) / len));
    const float dx = vx - t * ux, dy = vy - t * uy;
    return dx * dx + dy * dy;
}

// NormalConstraintPlane for the edge from a (in the plane) to the point where the
// segment c-b1 or c-b2 passes the plane. J: derivatives by a, b1, b2, c.
inline double normalTerm(const Grid& grid, NormalTerm& term, const double* a, const double* b1, const double* b2,
                         const double* c, double* J)
{
    std::fill_n(J, 12, 0.0);
    const int k = 2 - term.plane;
    const double r1 = b1[k] - a[k], r2 = b2[k] - a[k], rc = c[k] - a[k];
    if ((r1 > 0 && r2 > 0 && rc > 0) || (r1 < 0 && r2 < 0 && rc < 0)) return 0;
    const double* b = nullptr;
    if (std::abs(rc) < 1e-9)
        b = std::abs(r1) > 1e-9 ? b1 : std::abs(r2) > 1e-9 ? b2 : nullptr;
    else if (rc > 0)
        b = r1 <= 0 ? b1 : r2 <= 0 ? b2 : nullptr;
    else
        b = r1 >= 0 ? b1 : r2 >= 0 ? b2 : nullptr;
    if (!b) return 0;
    const double den = (b[k] - a[k]) - rc;
    if (std::abs(den) < 1e-9) return 0;
    const double t = -rc / den;
    const int u = term.plane == 2 ? 1 : 0, v = term.plane == 0 ? 1 : 2;
    if (grid.z_min != -1 && float(a[2]) < grid.z_min) return 0;
    if (grid.z_max != -1 && float(a[2]) > grid.z_max) return 0;
    const double p1x = a[u] * grid.scale, p1y = a[v] * grid.scale;
    const double p2x = (c[u] + t * (b[u] - c[u])) * grid.scale, p2y = (c[v] + t * (b[v] - c[v])) * grid.scale;

    // Weight by the angle between the quad and the plane (not differentiated).
    double angle;
    {
        const double v1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v2[3] = {b[0] - c[0], b[1] - c[1], b[2] - c[2]};
        const double x[3] = {v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]};
        const double len = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        if (len < 1e-18) return 0;
        angle = 0.5 * (1 - x[k] * x[k] / len);
    }

    const float x1 = float(p1x), y1 = float(p1y), x2 = float(p2x), y2 = float(p2y);
    const float mx = 0.5f * (x1 + x2), my = 0.5f * (y1 + y2);
    const float coord = float(float(a[k]) * grid.scale);
    const int slice = int(std::round(coord / grid.spacing)) * grid.spacing;
    const int tx = int(std::floor(mx / Tile::kSize)), ty = int(std::floor(my / Tile::kSize));
    if (!term.tile || term.tile_slice != slice || term.tile_x != tx || term.tile_y != ty) {
        term.tile = grid.tiles->get(term.plane, slice, tx, ty);
        term.tile_slice = slice;
        term.tile_x = tx;
        term.tile_y = ty;
    }
    const Tile& tile = *term.tile;
    if (!tile.present) return 0;

    const double ex = p2x - p1x, ey = p2y - p1y, len_sq = ex * ex + ey * ey, len = std::sqrt(len_sq);
    const double nx = ey / len, ny = -ex / len;

    // The normal loss is the mean of 1 - |n.N| over the segments, weighted by
    // 1/distance^2, so its value and derivative need three sums only.
    double sum = 0, gx = 0, gy = 0;
    {
        const float *MX = tile.mx(), *MY = tile.my(), *NX = tile.nx(), *NY = tile.ny();
        const float fnx = float(nx), fny = float(ny);
        const Float8 one = Float8{} + 1.0f, ten = Float8{} + 10.0f;
        const Int8 sign = Int8{} + std::numeric_limits<int32_t>::min();
        const bool limit = grid.turnLimit();
        const float turn = float(grid.turn_cos);
        for (int i = 0; i < tile.stride;) {
            // Short float sums, collected in double.
            Float8 s{}, sx{}, sy{};
            for (const int end = std::min(tile.stride, i + 128); i < end; i += 8) {
                const Float8 dx = mx - load8(MX + i), dy = my - load8(MY + i), d = dx * dx + dy * dy;
                Float8 w = Float8(Int8(one / (d > ten ? d : ten)) & Int8(d <= kRoiRadius * kRoiRadius));
                const Float8 sx_ = load8(NX + i), sy_ = load8(NY + i), along = fnx * sx_ + fny * sy_;
                if (limit) w = Float8(Int8(w) & (Int8(along >= turn) | Int8(along <= -turn)));
                const Float8 signed_w = Float8(Int8(w) ^ (Int8(along) & sign));
                s += w;
                sx += signed_w * sx_;
                sy += signed_w * sy_;
            }
            for (int q = 0; q < 8; ++q) {
                sum += s[q];
                gx += sx[q];
                gy += sy[q];
            }
        }
    }
    if (sum == 0.0) {
        bool near = false;
        for (size_t i = 0; i < tile.far.size() && !near; i += 2) {
            const float dx = mx - tile.far[i], dy = my - tile.far[i + 1];
            near = dx * dx + dy * dy <= kPathRadius * kPathRadius;
        }
        for (int i = 0; i < tile.n && !near; ++i) {
            const float dx = mx - tile.mx()[i], dy = my - tile.my()[i];
            near = dx * dx + dy * dy <= kPathRadius * kPathRadius;
        }
        if (!near) return 0;
    }

    double value = 0, g1x = 0, g1y = 0, g2x = 0, g2y = 0;
    if (sum > 1e-9) {
        gx /= sum;
        gy /= sum;
        const double dot = nx * gx + ny * gy;
        value = term.w_normal * (1.0 - dot);
        // d dot / d e
        const double dx = (-gy - dot * ex / len) / len, dy = (gx - dot * ey / len) / len;
        g2x = -term.w_normal * dx;
        g2y = -term.w_normal * dy;
        g1x = -g2x;
        g1y = -g2y;
    }

    if (term.w_snap != 0.0) {
        const float move = (x1 - term.x1) * (x1 - term.x1) + (y1 - term.y1) * (y1 - term.y1) +
                           (x2 - term.x2) * (x2 - term.x2) + (y2 - term.y2) * (y2 - term.y2);
        // With a turn limit the pair depends on the edge's direction and is looked up every time.
        if (grid.turnLimit() || term.slice != slice || !(move < kSnapMove * kSnapMove)) {
            term.slice = slice;
            term.x1 = x1; term.y1 = y1; term.x2 = x2; term.y2 = y2;
            term.found = false;
            const float *AX = tile.ax(), *AY = tile.ay(), *BX = tile.bx(), *BY = tile.by();
            const float trigger = float(grid.snap_trigger * grid.snap_trigger), range = float(grid.snap_range * grid.snap_range);
            const float *MX = tile.mx(), *MY = tile.my(), *NX = tile.nx(), *NY = tile.ny();
            // The merger lock: segment i lies along the edge, j along i, and j's middle within the range of i's line.
            const auto lies_along_edge = [&](int i) { return std::abs(nx * NX[i] + ny * NY[i]) >= grid.turn_cos; };
            const auto continues = [&](int i, int j) {
                return std::abs(NX[j] * NX[i] + NY[j] * NY[i]) >= grid.turn_cos &&
                       std::abs((MX[j] - x2) * NX[i] + (MY[j] - y2) * NY[i]) <= grid.snap_range;
            };
            float best = std::numeric_limits<float>::max();
            for (int block = 0; block < tile.stride; block += 8) {
                const Float8 ax = load8(AX + block), ay = load8(AY + block);
                const Float8 ux = load8(BX + block) - ax, uy = load8(BY + block) - ay, vx = x2 - ax, vy = y2 - ay;
                const Float8 l = ux * ux + uy * uy, tiny = Float8{} + 1e-9f, zero{}, one = zero + 1.0f;
                Float8 f = (vx * ux + vy * uy) / (l > tiny ? l : tiny);
                f = f > zero ? f : zero;
                f = f < one ? f : one;
                const Float8 dx = vx - f * ux, dy = vy - f * uy, d2 = dx * dx + dy * dy;
                const Int8 hit = Int8(d2 < trigger);
                int hits = 0;
                for (int q = 0; q < 8; ++q) hits |= hit[q];
                if (!hits) continue;
                for (int q = 0; q < 8; ++q) {
                    if (!(d2[q] < trigger)) continue;
                    const int i = block + q;
                    if (grid.turnLimit() && !lies_along_edge(i)) continue;
                    for (const int j : {i + 1, i - 1}) {
                        if (!(tile.link[i] & (j > i ? 2 : 1))) continue;
                        if (grid.turnLimit() && !continues(i, j)) continue;
                        const float d1 = pointSegmentSq(x1, y1, AX[j], AY[j], BX[j], BY[j]);
                        if (!(d1 < range)) continue;
                        const float d = 0.5f * (std::sqrt(d1) / float(grid.snap_range) + std::sqrt(d2[q]) / float(grid.snap_trigger));
                        if (d < best) {
                            best = d;
                            term.found = true;
                            term.pair = {AX[j], AY[j], BX[j], BY[j], AX[i], AY[i], BX[i], BY[i]};
                        }
                    }
                }
            }
        }
        if (term.found) {
            // Distance to a segment over `range`, and its derivative.
            const auto distance = [](double px, double py, const float* s, double range, double* g) {
                const double ux = double(s[2]) - s[0], uy = double(s[3]) - s[1], vx = px - s[0], vy = py - s[1], l = ux * ux + uy * uy;
                const double f = l < 1e-9 ? 0.0 : std::clamp((vx * ux + vy * uy) / l, 0.0, 1.0);
                const double dx = vx - f * ux, dy = vy - f * uy, d = dx * dx + dy * dy;
                if (d < 1e-9) {
                    g[0] = 2 * dx / range;
                    g[1] = 2 * dy / range;
                    return d / range;
                }
                const double root = std::sqrt(d);
                g[0] = dx / (root * range);
                g[1] = dy / (root * range);
                return root / range;
            };
            double h1[2], h2[2];
            const double d1 = distance(p1x, p1y, term.pair.data(), grid.snap_range, h1);
            const double d2 = distance(p2x, p2y, term.pair.data() + 4, grid.snap_trigger, h2);
            value += term.w_snap * (d1 * (1 - d2) + d2);
            g1x += term.w_snap * (1 - d2) * h1[0];
            g1y += term.w_snap * (1 - d2) * h1[1];
            g2x += term.w_snap * (1 - d1) * h2[0];
            g2y += term.w_snap * (1 - d1) * h2[1];
        } else if (!grid.coast) {
            value += term.w_snap;
        }
    }

    const double s = angle * grid.scale;
    g1x *= s; g1y *= s; g2x *= s; g2y *= s;
    double* Jb = J + (b == b1 ? 3 : 6);
    double* Jc = J + 9;
    const double q = (g2x * (b[u] - c[u]) + g2y * (b[v] - c[v])) / den;
    J[u] = g1x;
    J[v] = g1y;
    J[k] = q;
    Jc[u] = (1 - t) * g2x;
    Jc[v] = (1 - t) * g2y;
    Jc[k] = (t - 1) * q;
    Jb[u] = t * g2x;
    Jb[v] = t * g2y;
    Jb[k] = -t * q;
    return value * angle;
}

// DistLoss
inline double distTerm(double target, double w, const double* a, const double* b, double* J)
{
    const double d[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]}, sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (!(sq > 0)) {
        std::fill_n(J, 6, 0.0);
        return w * (sq - 1);
    }
    const double dist = std::sqrt(sq);
    const bool close = sq < target * target;
    const double g = close ? -w * target / (sq * dist) : w / (target * dist);
    for (int i = 0; i < 3; ++i) {
        J[i] = g * d[i];
        J[3 + i] = -J[i];
    }
    return close ? w * (target / dist - 1) : w * (dist / target - 1);
}

// StraightLoss
inline double straightTerm(double w, double cos_th, const double* a, const double* b, const double* c, double* J)
{
    const double d1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, d2[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]};
    const double l1 = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2], l2 = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
    if (l1 <= 1e-24 || l2 <= 1e-24) {
        std::fill_n(J, 9, 0.0);
        return 0;
    }
    const double inv = 1 / (std::sqrt(l1) * std::sqrt(l2)), dot = (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) * inv;
    double value = w * (1 - dot), g = -w;
    if (dot <= cos_th) {
        const double p = cos_th - dot;
        value += w * 8 * p * p;
        g -= w * 16 * p;
    }
    for (int i = 0; i < 3; ++i) {
        const double g1 = g * (d2[i] * inv - dot * d1[i] / l1), g2 = g * (d1[i] * inv - dot * d2[i] / l2);
        J[i] = -g1;
        J[3 + i] = g1 - g2;
        J[6 + i] = g2;
    }
    return value;
}

// SymmetricDirichletLoss with unit steps in u and v
inline double dirichletTerm(double unit, double w, double eps_abs, double eps_rel, const double* p, const double* pu,
                            const double* pv, double* J)
{
    double u[3], v[3];
    for (int i = 0; i < 3; ++i) {
        u[i] = (pu[i] - p[i]) / unit;
        v[i] = (pv[i] - p[i]) / unit;
    }
    const double a = u[0] * u[0] + u[1] * u[1] + u[2] * u[2], c = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const double b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2], tr = a + c, det = a * c - b * b;
    const double safe = det + eps_abs + eps_rel * std::abs(tr), e = tr + tr / safe;
    if (!std::isfinite(e)) {
        std::fill_n(J, 9, 0.0);
        return 0;
    }
    const double by_det = -tr / (safe * safe), by_tr = 1 + 1 / safe + by_det * eps_rel;
    const double by_a = by_tr + by_det * c, by_c = by_tr + by_det * a, by_b = -2 * b * by_det;
    for (int i = 0; i < 3; ++i) {
        J[3 + i] = w * (2 * by_a * u[i] + by_b * v[i]) / unit;
        J[6 + i] = w * (2 * by_c * v[i] + by_b * u[i]) / unit;
        J[i] = -J[3 + i] - J[6 + i];
    }
    return w * (e - 4);
}

// NormalOffsetPriorLoss: keeps a new vertex near the plane through `at` with normal `n`
struct Offset {
    std::array<double, 3> at, n;
    double deadzone, w;
};
inline double offsetTerm(const Offset& o, const double* p, double* J)
{
    const double d = (p[0] - o.at[0]) * o.n[0] + (p[1] - o.at[1]) * o.n[1] + (p[2] - o.at[2]) * o.n[2];
    const bool inside = std::abs(d) <= o.deadzone;
    const double slope = 0.1 * o.w + (inside ? 0.0 : o.w);
    for (int i = 0; i < 3; ++i) J[i] = slope * o.n[i];
    return 0.1 * o.w * d + (inside ? 0.0 : std::copysign(o.w * (std::abs(d) - o.deadzone), d));
}

// One problem: vertices (some free), terms, and Ceres' trust-region loop.
class Problem {
public:
    struct Options {
        int max_iterations = 1000;
        double function_tolerance = 1e-6;
    };
    struct Result {
        double cost = 0;
        int iterations = 0;
        bool usable = true;
    };

    void begin(const Grid& grid)
    {
        grid_ = grid;
        points_.clear();
        free_.clear();
        terms_.clear();
        normals_.clear();
        offsets_.clear();
        unknowns_ = 0;
        band_ = 3;
        if (grid_.tiles) grid_.tiles->beginSolve(grid_.volume);
    }
    // Free vertices get their unknowns in the order in which they are added.
    int addPoint(double* xyz, bool free)
    {
        points_.push_back(xyz);
        free_.push_back(free ? unknowns_ : -1);
        if (free) unknowns_ += 3;
        return int(points_.size()) - 1;
    }
    void dist(int a, int b, double target, double w) { add({Kind::Dist, 2, {a, b, 0, 0}, w, target, 0}); }
    void straight(int a, int b, int c, double w, double cos_th) { add({Kind::Straight, 3, {a, b, c, 0}, w, cos_th, 0}); }
    void dirichlet(int p, int u, int v, double w, double unit) { add({Kind::Dirichlet, 3, {p, u, v, 0}, w, unit, 0}); }
    void normal(int a, int b1, int b2, int c, int plane, double w_normal, double w_snap)
    {
        if (add({Kind::Normal, 4, {a, b1, b2, c}, 0, 0, int(normals_.size())}))
            normals_.push_back({.plane = plane, .w_normal = w_normal, .w_snap = w_snap});
    }
    void offset(int p, const Offset& o)
    {
        if (add({Kind::Offset, 1, {p, 0, 0, 0}, 0, 0, int(offsets_.size())})) offsets_.push_back(o);
    }
    size_t terms() const { return terms_.size(); }
    int unknowns() const { return unknowns_; }

    Result solve(const Options& options)
    {
        Result result;
        const int n = unknowns_, width = band_;
        if (n == 0 || terms_.empty()) return result;
        x_.resize(n);
        for (size_t i = 0; i < points_.size(); ++i)
            if (free_[i] >= 0) std::copy_n(points_[i], 3, &x_[free_[i]]);
        double cost;
        if (!evaluate(cost, H_, g_)) {
            result.usable = false;
            return result;
        }
        scale_.resize(n);
        for (int i = 0; i < n; ++i) scale_[i] = 1 / (1 + std::sqrt(H_[size_t(i) * width]));
        step_.resize(n);
        double radius = 1e4, shrink = 2;
        int invalid = 0;
        candidate_ = x_;
        for (;;) {
            double steepest = 0;
            for (int i = 0; i < n; ++i) steepest = std::max(steepest, std::abs(g_[i]));
            if (steepest <= 1e-10 || result.iterations >= options.max_iterations || radius <= 1e-32) break;
            ++result.iterations;

            // Scaled normal equations with the Levenberg-Marquardt diagonal.
            U_.resize(H_.size());
            damp_.resize(n);
            for (int i = 0; i < n; ++i) {
                const double* from = &H_[size_t(i) * width];
                double* to = &U_[size_t(i) * width];
                const int m = std::min(width, n - i);
                const double s = scale_[i];
                for (int j = 0; j < m; ++j) to[j] = from[j] * s * scale_[i + j];
                damp_[i] = std::clamp(to[0], 1e-6, 1e32) / radius;
                to[0] += damp_[i];
                step_[i] = -g_[i] * s;
            }
            double model = -1;
            if (factor(n, width)) {
                substitute(n, width);
                double gain = 0;
                for (int i = 0; i < n; ++i) gain += step_[i] * (damp_[i] * step_[i] - g_[i] * scale_[i]);
                model = 0.5 * gain;
            }
            if (!(model > 0)) {
                if (++invalid >= 5) {
                    result.usable = false;
                    break;
                }
                radius *= 0.5;
                continue;
            }
            invalid = 0;
            double moved = 0, size = 0;
            for (int i = 0; i < n; ++i) {
                const double d = step_[i] * scale_[i];
                candidate_[i] = x_[i] + d;
                moved += d * d;
                size += x_[i] * x_[i];
            }
            place(candidate_);
            double next;
            if (!evaluate(next, H2_, g2_)) next = std::numeric_limits<double>::max();
            if (std::sqrt(moved) <= 1e-8 * (std::sqrt(size) + 1e-8)) break;
            const double change = cost - next;
            if (std::abs(change) <= options.function_tolerance * cost) break;
            const double quality = change / model;
            if (quality > 1e-3) {
                x_.swap(candidate_);
                H_.swap(H2_);
                g_.swap(g2_);
                cost = next;
                const double q = 2 * quality - 1;
                radius = std::min(1e16, radius / std::max(1.0 / 3.0, 1 - q * q * q));
                shrink = 2;
            } else {
                radius /= shrink;
                shrink *= 2;
            }
        }
        place(x_);
        result.cost = cost;
        return result;
    }

    // Residual and derivatives of one term (tests).
    double term(size_t i, double* J) { return evaluateTerm(terms_[i], J); }

private:
    enum class Kind : uint8_t { Dist, Straight, Dirichlet, Normal, Offset };
    struct Term {
        Kind kind;
        uint8_t count;
        std::array<int, 4> point;
        double w, p;
        int extra;  // place in normals_ or offsets_
    };

    bool add(const Term& term)
    {
        int low = std::numeric_limits<int>::max(), high = -1;
        for (int i = 0; i < term.count; ++i)
            if (const int f = free_[term.point[i]]; f >= 0) {
                low = std::min(low, f);
                high = std::max(high, f);
            }
        if (high < 0) return false;
        band_ = std::max(band_, high - low + 3);
        terms_.push_back(term);
        return true;
    }

    void place(const std::vector<double>& x)
    {
        for (size_t i = 0; i < points_.size(); ++i)
            if (free_[i] >= 0) std::copy_n(&x[free_[i]], 3, points_[i]);
    }

    double evaluateTerm(const Term& t, double* J)
    {
        const auto p = [&](int i) { return points_[t.point[i]]; };
        switch (t.kind) {
            case Kind::Dist: return distTerm(t.p, t.w, p(0), p(1), J);
            case Kind::Straight: return straightTerm(t.w, t.p, p(0), p(1), p(2), J);
            case Kind::Dirichlet: return dirichletTerm(t.p, t.w, 1e-8, 1e-2, p(0), p(1), p(2), J);
            case Kind::Normal: return normalTerm(grid_, normals_[t.extra], p(0), p(1), p(2), p(3), J);
            case Kind::Offset: return offsetTerm(offsets_[t.extra], p(0), J);
        }
        return 0;
    }

    // Cost, upper band of J^T J (row i holds columns i, i+1, ...) and J^T r.
    bool evaluate(double& cost, std::vector<double>& H, std::vector<double>& g)
    {
        const int width = band_;
        H.assign(size_t(unknowns_) * width + 8, 0.0);
        g.assign(unknowns_, 0.0);
        cost = 0;
        double J[12];
        for (const Term& t : terms_) {
            double r = evaluateTerm(t, J);
            if (!std::isfinite(r)) return false;
            if (t.kind == Kind::Dirichlet) {
                // CauchyLoss(1)
                const double sum = 1 + r * r, root = std::sqrt(1 / sum);
                cost += 0.5 * std::log(sum);
                r *= root;
                for (int i = 0; i < 9; ++i) J[i] *= root;
            } else {
                cost += 0.5 * r * r;
            }
            for (int i = 0; i < t.count; ++i) {
                const int fi = free_[t.point[i]];
                if (fi < 0) continue;
                const double* Ji = J + 3 * i;
                g[fi] += Ji[0] * r;
                g[fi + 1] += Ji[1] * r;
                g[fi + 2] += Ji[2] * r;
                double* row = &H[size_t(fi) * width];
                row[0] += Ji[0] * Ji[0];
                row[1] += Ji[0] * Ji[1];
                row[2] += Ji[0] * Ji[2];
                row[width] += Ji[1] * Ji[1];
                row[width + 1] += Ji[1] * Ji[2];
                row[2 * width] += Ji[2] * Ji[2];
                for (int j = 0; j < t.count; ++j) {
                    const int d = free_[t.point[j]] - fi;
                    if (d <= 0 || free_[t.point[j]] < 0) continue;
                    const double* Jj = J + 3 * j;
                    for (int r3 = 0; r3 < 3; ++r3) {
                        double* to = row + size_t(r3) * width + d - r3;
                        to[0] += Ji[r3] * Jj[0];
                        to[1] += Ji[r3] * Jj[1];
                        to[2] += Ji[r3] * Jj[2];
                    }
                }
            }
        }
        return std::isfinite(cost);
    }

    // U^T U = U_ in place, three rows at a time. The diagonal is kept inverted.
    bool factor(int n, int width)
    {
        double* const U = U_.data();
        const auto row = [&](int i) { return U + size_t(i) * width; };
        for (int k = 0; k < n; k += 3) {
            // Rows k, k+1, k+2 (n is a multiple of 3).
            for (int a = 0; a < 3; ++a) {
                double* ra = row(k + a);
                const int ma = std::min(width, n - k - a);
                for (int b = 0; b < a; ++b) {
                    const double* rb = row(k + b) + (a - b);
                    const double f = rb[0];
                    const int m = std::min(ma, width - (a - b));
#pragma omp simd
                    for (int j = 0; j < m; ++j) ra[j] -= f * rb[j];
                }
                if (!(ra[0] > 0)) return false;
                const double inv = 1 / std::sqrt(ra[0]);
                ra[0] = inv;
#pragma omp simd
                for (int j = 1; j < ma; ++j) ra[j] *= inv;
            }
            // Column j of the three rows; row k ends one column before row k+1 does.
            const double *r0 = row(k), *r1 = row(k + 1) - 1, *r2 = row(k + 2) - 2;
            const int reach = std::min(width, n - k);           // columns k+3 .. k+reach-1 in row k
            const int reach2 = std::min(width + 2, n - k);
            for (int i = 3; i < reach2; ++i) {
                const double f0 = i < reach ? r0[i] : 0.0, f1 = i < width + 1 ? r1[i] : 0.0, f2 = r2[i];
                if (f0 == 0.0 && f1 == 0.0 && f2 == 0.0) continue;
                double* to = row(k + i) - i;
#pragma omp simd
                for (int j = i; j < reach; ++j) to[j] -= f0 * r0[j] + f1 * r1[j] + f2 * r2[j];
                for (int j = std::max(i, reach); j < reach2; ++j)
                    to[j] -= (j < width + 1 ? f1 * r1[j] : 0.0) + f2 * r2[j];
            }
        }
        return true;
    }

    void substitute(int n, int width)
    {
        const double* const U = U_.data();
        double* const s = step_.data();
        for (int i = 0; i < n; ++i) {
            const double* r = U + size_t(i) * width;
            const double f = s[i] *= r[0];
            const int m = std::min(width, n - i);
#pragma omp simd
            for (int j = 1; j < m; ++j) s[i + j] -= f * r[j];
        }
        for (int i = n - 1; i >= 0; --i) {
            const double* r = U + size_t(i) * width;
            const int m = std::min(width, n - i);
            double sum = s[i];
#pragma omp simd reduction(- : sum)
            for (int j = 1; j < m; ++j) sum -= r[j] * s[i + j];
            s[i] = sum * r[0];
        }
    }

    Grid grid_;
    std::vector<double*> points_;
    std::vector<int> free_;
    std::vector<Term> terms_;
    std::vector<NormalTerm> normals_;
    std::vector<Offset> offsets_;
    int unknowns_ = 0, band_ = 3;
    std::vector<double> x_, candidate_, scale_, step_, damp_, H_, H2_, g_, g2_, U_;
};

} // namespace vc::tracer::local_solve
