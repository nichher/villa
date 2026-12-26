#include "common.hpp"
#include <vc_reader/distance_transform.hpp>
#include <cstring>
namespace vcr::thinning::detail {
void prepare(const std::uint8_t* input, int rows, int cols, std::size_t stride, Scratch& scratch, Stats& stats) {
    const auto start = std::chrono::steady_clock::now();
    const auto n = std::size_t(rows) * cols;
    scratch.distance.resize(n);
    auto* d = scratch.distance.data();
    if (stride != std::size_t(cols)) {
        for (int y=0;y<rows;++y) std::copy_n(input+std::size_t(y)*stride,cols,d+std::size_t(y)*cols);
        input=d;
    }
    distance::manhattan(input,d,{std::size_t(rows),std::size_t(cols)});
    stats.distanceTransformSeconds = elapsed(start);
    const auto seedStart = std::chrono::steady_clock::now();
    scratch.seedPoints.clear();
    // A seed is a foreground pixel with no larger value among its neighbours inside the image.
    const auto edge = [&](int x, int y) {
        const auto v = d[std::size_t(y) * cols + x];
        if (!v) return;
        for (int yy = std::max(0, y-1); yy <= std::min(rows-1, y+1); ++yy)
            for (int xx = std::max(0, x-1); xx <= std::min(cols-1, x+1); ++xx)
                if (d[std::size_t(yy)*cols+xx] > v) return;
        scratch.seedPoints.push_back({x,y});
    };
    // Away from the left and right edge the same test runs on blocks of a row without branches.
    // A missing row above or below is replaced by the row itself, which cannot exceed its own maximum.
    constexpr int block = 256;
    std::uint8_t isSeed[block] = {};
    for (int y = 0; y < rows; ++y) {
        const auto* row = d + std::size_t(y) * cols;
        const auto* above = y ? row - cols : row;
        const auto* below = y + 1 < rows ? row + cols : row;
        edge(0, y);
        for (int start = 1, count; (count = std::min(block, cols - 1 - start)) > 0; start += count) {
            for (int i = 0; i < count; ++i) {
                const int x = start + i;
                const auto side = std::max(row[x-1], row[x+1]);
                const auto up = std::max({above[x-1], above[x], above[x+1]});
                const auto down = std::max({below[x-1], below[x], below[x+1]});
                isSeed[i] = (row[x] != 0) & (std::max({side, up, down}) <= row[x]);
            }
            for (int i = 0; i < count; i += 8) {
                std::uint64_t any;
                std::memcpy(&any, isSeed + i, 8);
                if (!any) continue;
                for (int k = i; k < std::min(i + 8, count); ++k) if (isSeed[k]) scratch.seedPoints.push_back({start + k, y});
            }
        }
        if (cols > 1) edge(cols - 1, y);
    }
    stats.seedCount = scratch.seedPoints.size();
    stats.seedDetectionSeconds = elapsed(seedStart);
}
}
