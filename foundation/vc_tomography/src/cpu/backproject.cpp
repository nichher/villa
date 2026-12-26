#include <algorithm>
#include <cmath>
#include <vector>

#include "common/interp_core.hpp"
#include "vc_tomography/kernels.hpp"

namespace vc_tomography {

int interp_from_name(const std::string& name) {
    using namespace interp_core;
    return named(name, {Linear, Cubic, Lanczos3, BSpline3, BSpline5}, "the interpolation");
}

namespace cpu {

namespace {
// The same sums as backproject_k, block by block of kBackprojectTile^2 pixels with the angles outside the pixels: a row
// of pixels reads neighbouring samples of one sinogram row, so the inner loop runs in vector registers and rows that
// miss the detector are skipped. Every sample is computed by backproject_k's own expressions, in the same order per pixel.
template <int K>
void backproject_block(const float* sino, const std::vector<float>& cs, const std::vector<float>& sn, float* slice, int n_angles, int n_det,
                       int nx, const BackprojectParams& p, float c, float r, float fan_max, int y0, int y1, int x0, int x1) {
    constexpr int B = kBackprojectTile;
    alignas(64) float acc[B * B] = {}, xs[B];
    const int w = x1 - x0, T = interp_core::tap_count<K>(), L = interp_core::tap_lo<K>();
    for (int i = 0; i < w; ++i) xs[i] = static_cast<float>(x0 + i + p.x0) - c;
    for (int a = 0; a < n_angles; ++a) {
        const float* row = sino + static_cast<std::size_t>(a) * n_det;
        const float ca = cs[a], sa = sn[a];
        for (int iy = y0; iy < y1; ++iy) {
            const float y = static_cast<float>(iy + p.y0) - c;
            float* out = acc + (iy - y0) * B;
            const float e0 = xs[0] * ca + y * sa + p.rot_center, e1 = xs[w - 1] * ca + y * sa + p.rot_center;
            const float reach = fan_max * (std::fabs(xs[0]) + std::fabs(xs[w - 1]) + std::fabs(y)) + 0.01f;
            const float lo = (std::min(e0, e1) - reach) * p.u_scale, hi = (std::max(e0, e1) + reach) * p.u_scale;
            if (hi < interp_core::reach_lo<K>() || lo >= static_cast<float>(n_det) + interp_core::reach_hi<K>()) continue;   // off the detector
            if (lo + L >= 1.f && hi + L + T <= static_cast<float>(n_det) - 1.f) {   // every tap on the detector
                // (u >= 0 here: the conversion to int is the floor)
                int js[B];
                float f[B];
                if (p.fan) {
                    const float* fan = p.fan;
                    const int last = p.n_fan - 1;
                    const float rot = p.rot_center, us = p.u_scale;
#pragma omp simd
                    for (int i = 0; i < w; ++i) {
                        const float t = xs[i] * ca + y * sa + rot;
                        const int m = std::min(static_cast<int>(t + 0.5f), last);
                        const float u = (t + fan[m] * (xs[i] * sa - y * ca)) * us;
                        js[i] = static_cast<int>(u);
                        f[i] = u - static_cast<float>(js[i]);
                    }
                } else {
                    const float rot = p.rot_center, us = p.u_scale;
#pragma omp simd
                    for (int i = 0; i < w; ++i) {
                        const float u = (xs[i] * ca + y * sa + rot) * us;
                        js[i] = static_cast<int>(u);
                        f[i] = u - static_cast<float>(js[i]);
                    }
                }
                if constexpr (K == interp_core::BSpline3) {   // combine_taps<BSpline3>, spelled out for the vector unit
                    const float *v0 = row - 1, *v1 = row, *v2 = row + 1, *v3 = row + 2;
#pragma omp simd
                    for (int i = 0; i < w; ++i) {
                        const float q = f[i], k0 = interp_core::bspline3_outer(q + 1.f), k1 = interp_core::bspline3_inner(q), k2 = interp_core::bspline3_inner(1.f - q), k3 = interp_core::bspline3_outer(2.f - q);
                        const float k2s = q > 0.f ? k2 : 1.f / 6.f;
                        const int j = js[i];
                        out[i] += v3[j] * k3 + (v2[j] * k2s + (v1[j] * k1 + v0[j] * k0));
                    }
                } else {
                    for (int i = 0; i < w; ++i) out[i] += interp_core::combine_taps<K>(row + js[i] + L, f[i]);
                }
            } else {
                for (int i = 0; i < w; ++i) {
                    const float x = xs[i], t = x * ca + y * sa + p.rot_center;
                    const float u = p.fan ? (t + p.fan[interp_core::fan_column(t, p.n_fan)] * (x * sa - y * ca)) * p.u_scale : t * p.u_scale;
                    out[i] += interp_core::sample_row<K>(row, n_det, u);
                }
            }
        }
    }
    for (int iy = y0; iy < y1; ++iy) {
        const float y = static_cast<float>(iy + p.y0) - c;
        float* out = slice + static_cast<std::size_t>(iy) * nx + x0;
        for (int i = 0; i < w; ++i) out[i] = (p.clip_outer_circle && xs[i] * xs[i] + y * y > r * r ? 0.f : acc[(iy - y0) * B + i]) * p.scale;
    }
}

template <int K>
void backproject_k(const float* sino, const std::vector<float>& cs, const std::vector<float>& sn, float* slice,
                   int n_angles, int n_det, int ny, int nx, const BackprojectParams& p, float c, float r) {
    float fan_max = 0.f;
    if (p.fan)   // (an entry that is not finite: no reach is known, so every sample takes the checked path)
        for (int m = 0; m < p.n_fan; ++m) fan_max = std::isfinite(p.fan[m]) ? std::max(fan_max, std::fabs(p.fan[m])) : INFINITY;
    if (p.tiles) {   // the listed tiles; the rest of the slice is 0
        const BackprojectTiles t(ny, nx, p.x0, p.y0);
        std::fill(slice, slice + static_cast<std::size_t>(ny) * nx, 0.f);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < p.n_tiles; ++i) {
            const int tx = p.tiles[i] % t.ntx, ty = p.tiles[i] / t.ntx;
            backproject_block<K>(sino, cs, sn, slice, n_angles, n_det, nx, p, c, r, fan_max, t.y_lo(ty), t.y_hi(ty), t.x_lo(tx), t.x_hi(tx));
        }
        return;
    }
    constexpr int B = kBackprojectTile;
    const int by = (ny + B - 1) / B, bx = (nx + B - 1) / B;
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < by * bx; ++i) {
        const int y0 = i / bx * B, x0 = i % bx * B;
        backproject_block<K>(sino, cs, sn, slice, n_angles, n_det, nx, p, c, r, fan_max, y0, std::min(ny, y0 + B), x0, std::min(nx, x0 + B));
    }
}
// backproject_k transposed: each angle's row (one thread each: no two threads add into one row) gathers what every
// computed pixel spreads onto the taps it reads, at the position backproject_k computes for it, by the same expressions
template <int K>
void backproject_adjoint_k(const float* slice, const std::vector<float>& cs, const std::vector<float>& sn, float* sino,
                           int n_angles, int n_det, int ny, int nx, const BackprojectParams& p, float c, float r) {
    // the computed pixels, row by row: [x_lo, x_hi) of each slice row (several spans with tiles)
    struct Span { int iy, x_lo, x_hi; };
    std::vector<Span> spans;
    if (p.tiles) {
        const BackprojectTiles t(ny, nx, p.x0, p.y0);
        for (int i = 0; i < p.n_tiles; ++i) {
            const int tx = p.tiles[i] % t.ntx, ty = p.tiles[i] / t.ntx;
            for (int iy = t.y_lo(ty); iy < t.y_hi(ty); ++iy) spans.push_back({iy, t.x_lo(tx), t.x_hi(tx)});
        }
    } else {
        for (int iy = 0; iy < ny; ++iy) spans.push_back({iy, 0, nx});
    }
    const int T = interp_core::tap_count<K>();
#pragma omp parallel for schedule(dynamic, 4)
    for (int a = 0; a < n_angles; ++a) {
        float* row = sino + static_cast<std::size_t>(a) * n_det;
        std::fill(row, row + n_det, 0.f);
        for (const Span& s : spans) {
            const float y = static_cast<float>(s.iy + p.y0) - c;
            for (int ix = s.x_lo; ix < s.x_hi; ++ix) {
                const float v = slice[static_cast<std::size_t>(s.iy) * nx + ix];
                if (v == 0.f) continue;
                const float x = static_cast<float>(ix + p.x0) - c;
                if (p.clip_outer_circle && x * x + y * y > r * r) continue;
                float u;
                if (p.fan) {
                    const float t = x * cs[a] + y * sn[a] + p.rot_center;
                    const float g = p.fan[interp_core::fan_column(t, p.n_fan)];
                    u = (t + g * (x * sn[a] - y * cs[a])) * p.u_scale;
                } else {
                    u = (x * cs[a] + y * sn[a] + p.rot_center) * p.u_scale;
                }
                if (!(u >= interp_core::reach_lo<K>() && u < static_cast<float>(n_det) + interp_core::reach_hi<K>())) continue;
                const float fu = std::floor(u);
                const int j = static_cast<int>(fu) + interp_core::tap_lo<K>();
                float wt[6];
                interp_core::tap_weights<K>(u - fu, wt);
                const float vs = v * p.scale;
                for (int t = 0; t < T; ++t)
                    if (j + t >= 0 && j + t < n_det) row[j + t] += vs * wt[t];
            }
        }
    }
}
}  // namespace

void backproject_adjoint(const float* slice, const float* angles, float* sino, int n_angles, int n_det,
                         int ny, int nx, const BackprojectParams& p) {
    if (p.fan && p.n_fan < 1) throw Error("backproject_adjoint: a fan without columns");
    const float c = p.center >= 0.f ? p.center : 0.5f * static_cast<float>(std::max(nx, ny) - 1);
    const float r = p.clip_radius >= 0.f ? p.clip_radius : c;
    std::vector<float> cs(n_angles), sn(n_angles);
    for (int a = 0; a < n_angles; ++a) {
        cs[a] = std::cos(angles[a]);
        sn[a] = std::sin(angles[a]);
    }
    interp_core::dispatch_interp(p.interp, "backproject_adjoint", [&](auto k) {
        backproject_adjoint_k<decltype(k)::value>(slice, cs, sn, sino, n_angles, n_det, ny, nx, p, c, r);
    });
}

void backproject(const float* sino, const float* angles, float* slice, int n_angles, int n_det,
                 int ny, int nx, const BackprojectParams& p) {
    if (p.fan && p.n_fan < 1) throw Error("backproject: a fan without columns");
    const float c = p.center >= 0.f ? p.center : 0.5f * static_cast<float>(std::max(nx, ny) - 1);
    const float r = p.clip_radius >= 0.f ? p.clip_radius : c;
    std::vector<float> cs(n_angles), sn(n_angles);
    for (int a = 0; a < n_angles; ++a) {
        cs[a] = std::cos(angles[a]);
        sn[a] = std::sin(angles[a]);
    }
    interp_core::dispatch_interp(p.interp, "backproject", [&](auto k) {
        backproject_k<decltype(k)::value>(sino, cs, sn, slice, n_angles, n_det, ny, nx, p, c, r);
    });
}

}  // namespace cpu
}  // namespace vc_tomography
