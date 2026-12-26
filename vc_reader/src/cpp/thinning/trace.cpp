#include "common.hpp"
#include "history.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>



namespace vcr::thinning {
namespace {

using detail::PointHistory;
constexpr std::array<int,8> kNeighborDx={-1,0,1,-1,1,-1,0,1};
constexpr std::array<int,8> kNeighborDy={-1,-1,-1,0,0,1,1,1};
struct TraceResult {
    bool hasSecondPoint = false;
    Point secondPoint;
    uint64_t steps = 0;
    uint64_t candidateEvaluations = 0;
};

// Visited pixels, one bit each: the walks read this map at scattered places, and at
// an eighth of the image size far more of it stays in the processor cache.
inline void mark(std::uint8_t* visited, std::size_t pixel) {
    visited[pixel >> 3] |= std::uint8_t(1u << (pixel & 7));
}
inline bool marked(const std::uint8_t* visited, std::size_t pixel) {
    return visited[pixel >> 3] >> (pixel & 7) & 1;
}

template <bool StorePoints>
static TraceResult tracePath(
    const Point& startPoint,
    const detail::View& distTransform,
    std::uint8_t* visited,
    std::uint8_t* visitImage,
    PointHistory history,
    const Point& seedPoint,
    std::vector<Point>* tracedPoints)
{
    const auto& table=detail::penalties().values;
    std::array<std::ptrdiff_t,8> neighborOffsets;
    for (size_t ni = 0; ni < kNeighborDx.size(); ++ni)
        neighborOffsets[ni] = std::ptrdiff_t(kNeighborDy[ni]) * distTransform.cols + kNeighborDx[ni];
    Point currentPoint = startPoint;
    std::uint64_t visitIndex = 0;
    TraceResult result;

    if constexpr (StorePoints) {
        tracedPoints->clear();
    }

    while (true) {
        if (currentPoint != seedPoint) {
            const auto pixel = std::size_t(currentPoint.y) * distTransform.cols + currentPoint.x;
            mark(visited, pixel);
            if (visitImage != nullptr) {
                visitImage[pixel] = static_cast<uint8_t>(std::min<std::uint64_t>(visitIndex + 1, 255));
            }
        }

        if constexpr (StorePoints) {
            tracedPoints->push_back(currentPoint);
        }

        ++result.steps;
        if (!result.hasSecondPoint && result.steps == 2) {
            result.hasSecondPoint = true;
            result.secondPoint = currentPoint;
        }
        ++visitIndex;

        history.push_back(currentPoint);
        const auto& scores = table[history.count-1][history.code];

        float maxDist = -std::numeric_limits<float>::max();
        Point nextPoint{-1, -1};

        if (currentPoint.x > 0 && currentPoint.x < distTransform.cols - 1 &&
            currentPoint.y > 0 && currentPoint.y < distTransform.rows - 1) {
            // All eight neighbours exist: same candidates, order and arithmetic, without the bounds tests.
            const auto* centre = distTransform.ptr<uint8_t>(currentPoint.y) + currentPoint.x;
            size_t best = 0;
            for (size_t ni = 0; ni < kNeighborDx.size(); ++ni) {
                const float effectiveDist = static_cast<float>(centre[neighborOffsets[ni]]) + scores[ni];
                if (effectiveDist > maxDist) {
                    maxDist = effectiveDist;
                    best = ni;
                }
            }
            result.candidateEvaluations += kNeighborDx.size();
            nextPoint = Point{currentPoint.x + kNeighborDx[best], currentPoint.y + kNeighborDy[best]};
        } else for (size_t ni = 0; ni < kNeighborDx.size(); ++ni) {
            const int nx = currentPoint.x + kNeighborDx[ni];
            const int ny = currentPoint.y + kNeighborDy[ni];
            if (nx < 0 || nx >= distTransform.cols || ny < 0 || ny >= distTransform.rows) {
                continue;
            }

            ++result.candidateEvaluations;
            const auto* distRow = distTransform.ptr<uint8_t>(ny);
            const float dist = static_cast<float>(distRow[nx]);

            const float effectiveDist = dist + scores[ni];
            if (effectiveDist > maxDist) {
                maxDist = effectiveDist;
                nextPoint = Point{nx, ny};
            }
        }

        if (nextPoint.x == -1) {
            break;
        }

        const auto next = std::size_t(nextPoint.y) * distTransform.cols + nextPoint.x;
        if (distTransform.data[next] == 0 ||
            (marked(visited, next) && nextPoint != seedPoint)) {
            break;
        }

        currentPoint = nextPoint;
    }

    return result;
}

// The pruning rule: at least two points and a polyline length of minLengthPx or more.
bool keeps(const std::vector<Point>& trace, PruneParams params)
{
    if (trace.size() < 2) {
        return false;
    }
    double length = 0.0;
    for (size_t k = 1; k < trace.size(); ++k) {
        const double dx = double(trace[k].x) - trace[k - 1].x;
        const double dy = double(trace[k].y) - trace[k - 1].y;
        length += std::sqrt(dx * dx + dy * dy);
    }
    return !(length < params.minLengthPx);
}

} // namespace

void trace(const std::uint8_t* input, std::size_t rows, std::size_t cols,
           std::uint8_t* outputImage, Traces* traces, Scratch& scratch,
           Stats* stats, PruneParams pruneParams, Backend backend, std::size_t stride)
{
    const auto n = detail::validate(input, rows, cols, 1);
    if (!std::isfinite(pruneParams.minLengthPx) || pruneParams.minLengthPx < 0)
        throw std::invalid_argument("minLengthPx must be finite and nonnegative");
    if (pruneParams.minLengthPx > 0 && !traces)
        throw std::invalid_argument("pruning requires traces");
    if (!stride) stride = cols;
    if (stride < cols || (rows && stride > SIZE_MAX / rows))
        throw std::invalid_argument("invalid input row stride");
    if (backend != Backend::Cpu && backend != Backend::Cuda)
        throw std::invalid_argument("invalid thinning backend");
#ifndef VC_READER_CUDA
    if (backend == Backend::Cuda) throw std::runtime_error("CUDA support is not built");
#endif
    if (!n) { if (traces) traces->clear(); return; }
#ifdef VC_READER_CUDA
    if (backend == Backend::Cuda) {
        detail::traceCudaHost(input,rows,cols,outputImage,traces,stats,pruneParams,stride);return;
    }
#endif
    Stats localStats;
    detail::prepare(input, int(rows), int(cols), stride, scratch, localStats);
    detail::View distTransform{scratch.distance.data(), int(rows), int(cols)};
    scratch.visited.assign((n + 7) / 8, 0);
    auto* visited = scratch.visited.data();
    // A requested image takes the visit indices; it is only written, never read. With
    // pruning it is redrawn from the kept traces below, so the walks leave it alone.
    auto* visitImage = pruneParams.minLengthPx > 0.0 ? nullptr : outputImage;
    if (visitImage != nullptr) std::fill_n(visitImage, n, std::uint8_t(0));

    if (traces != nullptr) {
        traces->clear();
        traces->reserve(scratch.seedPoints.size());
    }

    const auto traceStart = std::chrono::steady_clock::now();

    for (const auto& seed : scratch.seedPoints) {
        const auto pixel = std::size_t(seed.y) * cols + seed.x;
        if (marked(visited, pixel)) {
            continue;
        }
        mark(visited, pixel);
        if (visitImage != nullptr) visitImage[pixel] = 1;

        PointHistory initialHistory;

        if (traces != nullptr) {
            const auto firstResult = tracePath<true>(
                seed, distTransform, visited, visitImage, initialHistory, seed, &scratch.firstPath);
            localStats.traceSteps += firstResult.steps;
            localStats.candidateEvaluations += firstResult.candidateEvaluations;

            // A first walk that stops at the seed has written nothing, so the second walk,
            // which then starts from the same state, would repeat it.
            const bool stopped = firstResult.steps == 1;
            PointHistory secondHistory;
            if (firstResult.hasSecondPoint) {
                secondHistory.push_back(firstResult.secondPoint);
            }
            auto& fullTrace = scratch.secondPath;
            if (stopped) fullTrace.assign(1, seed);
            const auto secondResult = stopped ? firstResult : tracePath<true>(
                seed, distTransform, visited, visitImage, secondHistory, seed, &fullTrace);
            localStats.traceSteps += secondResult.steps;
            localStats.candidateEvaluations += secondResult.candidateEvaluations;

            // Both walks start with the seed, so neither is empty. A trace that pruning
            // would drop is counted here and never stored.
            std::reverse(fullTrace.begin(), fullTrace.end());
            fullTrace.insert(fullTrace.end(), scratch.firstPath.begin() + 1, scratch.firstPath.end());
            ++localStats.traceCount;
            if (pruneParams.minLengthPx > 0.0 && !keeps(fullTrace, pruneParams)) {
                ++localStats.tracesPruned;
            } else {
                traces->push_back(fullTrace);
            }
        } else {
            const auto firstResult = tracePath<false>(
                seed, distTransform, visited, visitImage, initialHistory, seed, nullptr);
            localStats.traceSteps += firstResult.steps;
            localStats.candidateEvaluations += firstResult.candidateEvaluations;

            PointHistory secondHistory;
            if (firstResult.hasSecondPoint) {
                secondHistory.push_back(firstResult.secondPoint);
            }
            const auto secondResult = firstResult.steps == 1 ? firstResult : tracePath<false>(
                seed, distTransform, visited, visitImage, secondHistory, seed, nullptr);
            localStats.traceSteps += secondResult.steps;
            localStats.candidateEvaluations += secondResult.candidateEvaluations;
        }
    }

    localStats.tracePathsSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - traceStart).count();

    if (traces != nullptr) {
        localStats.tracesKept += traces->size();
        if (pruneParams.minLengthPx > 0.0 && outputImage != nullptr) {
            // Re-rasterise from kept traces. The visit-index encoding is
            // sacrificed when pruning is enabled in image+trace mode.
            std::fill_n(outputImage, n, std::uint8_t(0));
            for (const auto& trace : *traces) {
                for (const auto& p : trace) {
                    outputImage[std::size_t(p.y) * cols + p.x] = 255;
                }
            }
        }
    }

    if (stats != nullptr) {
        stats->accumulate(localStats);
    }
}

void prune(std::vector<std::vector<Point>>& traces,
                         PruneParams params,
                         Stats* stats)
{
    if (!std::isfinite(params.minLengthPx) || params.minLengthPx < 0)
        throw std::invalid_argument("minLengthPx must be finite and nonnegative");
    uint64_t pruned = 0;
    size_t out = 0;
    for (size_t i = 0; i < traces.size(); ++i) {
        auto& trace = traces[i];

        if (!keeps(trace, params)) {
            ++pruned;
            continue;
        }

        if (out != i) {
            traces[out] = std::move(trace);
        }
        ++out;
    }
    traces.resize(out);

    if (stats != nullptr) {
        stats->tracesPruned += pruned;
        stats->tracesKept += out;
    }
}

} // namespace vcr::thinning
