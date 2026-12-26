#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "vc/core/util/NormalGridGenerate.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <opencv2/core.hpp>
#include <vc_reader/thinning.hpp>
#include "vc_reader/zarr_write.hpp"

using namespace vc::core::util;

namespace {

constexpr auto kDirections = {
    NormalGridSliceDirection::XY, NormalGridSliceDirection::XZ, NormalGridSliceDirection::YZ};
constexpr size_t kNoLimit = std::numeric_limits<size_t>::max();

struct TempDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("vc-ng-" + std::to_string(std::random_device{}()));
    ~TempDirectory() { std::filesystem::remove_all(path); }
};

vcr::zarr::Writer createArray(const std::filesystem::path& path,
                              std::vector<std::int64_t> shape, std::vector<std::int64_t> chunks)
{
    vcr::zarr::CreateOptions options;
    options.version = 2;
    options.shape = {shape.begin(), shape.end()};
    options.chunks = {chunks.begin(), chunks.end()};
    options.dtype = "|u1";
    return vcr::zarr::Writer::create(path.string(), options);
}

}  // namespace

TEST_CASE("Native normal-grid assembly covers sparse edges and parallel read errors")
{
    TempDirectory root;
    const auto path = root.path / "2";
    auto writer = createArray(path, {3, 5, 7}, {2, 3, 4});
    std::vector<std::uint8_t> bytes(24, 1);
    writer.writeChunk({1, 1, 1}, bytes.data(), bytes.size());
    const std::array<int, 1> first = {0};
    auto source = vcr::zarr::openArray(path.string(), {});
    for (auto direction : kDirections) {
        const BinaryChunkLayer layer(source, direction, 1, first, kNoLimit, 2);
        const cv::Size size = normalGridSliceSize({3, 5, 7}, direction);
        std::vector<std::uint8_t> image;
        layer.draw(0, cv::Rect(0, 0, size.width, size.height), image);
        const int expected = direction == NormalGridSliceDirection::XY ? 6 :
                             direction == NormalGridSliceDirection::XZ ? 3 : 2;
        CHECK(std::ranges::count(image, 255) == expected);
        CHECK(std::ranges::count(image, 0) == size.area() - expected);
    }
    {
        std::ofstream broken(writer.chunkPath({1, 1, 1}), std::ios::binary | std::ios::trunc);
        broken << "invalid compressed chunk";
    }
    // A corrupt chunk is noted and skipped: it reads as fill.
    auto reopened = vcr::zarr::openArray(path.string(), {});
    const BinaryChunkLayer broken(reopened, NormalGridSliceDirection::XY, 1, first, kNoLimit, 2);
    CHECK(broken.occupied(0).empty());
    CHECK(reopened.array->stats().corrupt == 1);
    writer.setFillValue(1);
    auto nonzero = vcr::zarr::openArray(path.string(), {});
    CHECK_THROWS(BinaryChunkLayer(nonzero, NormalGridSliceDirection::XY, 0, first, kNoLimit, 2));
}

TEST_CASE("Any memory budget yields the slices of the volume")
{
    // The second layer is a partial chunk; 45 columns do not fill a byte.
    constexpr int kDepth = 13, kRows = 26, kCols = 45, kThreshold = 51;
    cv::Mat volume(kDepth * kRows, kCols, CV_8U, cv::Scalar(0));
    TempDirectory root;
    const auto path = root.path / "volume";
    auto writer = createArray(path, {kDepth, kRows, kCols}, {8, 9, 20});
    std::mt19937 random(7);
    for (int chunk = 0; chunk < 18; ++chunk) {
        if (random() % 3 == 0) continue;  // absent chunk
        const int cz = chunk / 9, cy = chunk / 3 % 3, cx = chunk % 3;
        std::vector<std::uint8_t> bytes(8 * 9 * 20);
        for (int i = 0; i < std::ssize(bytes); ++i) {
            bytes[i] = static_cast<std::uint8_t>(random());
            const int z = cz * 8 + i / 180, y = cy * 9 + i / 20 % 9, x = cx * 20 + i % 20;
            if (z < kDepth && y < kRows && x < kCols) volume.at<std::uint8_t>(z * kRows + y, x) = bytes[i];
        }
        writer.writeChunk({cz, cy, cx}, bytes.data(), bytes.size());
    }
    auto source = vcr::zarr::openArray(path.string(), {});
    const std::vector<int> slices = {0, 1, 3, 4};
    for (auto direction : kDirections) {
        const auto size = normalGridSliceSize({kDepth, kRows, kCols}, direction);
        const int depth = direction == NormalGridSliceDirection::XY ? 8 :
                          direction == NormalGridSliceDirection::XZ ? 9 : 20;
        for (size_t budget : {kNoLimit, size_t{300}, size_t{0}}) {
            size_t passes = 0;
            for (size_t done = 0, held = 0; done < slices.size(); done += held, ++passes) {
                const BinaryChunkLayer layer(source, direction, 1,
                    std::span<const int>(slices).subspan(done), budget, 2, kThreshold);
                held = layer.sliceCount();
                REQUIRE(held > 0);
                CHECK((held == 1 || layer.bytes() <= budget));
                for (size_t i = 0; i < held; ++i) {
                    std::vector<std::uint8_t> image;
                    layer.draw(i, cv::Rect(0, 0, size.width, size.height), image);
                    const int s = depth + slices[done + i];
                    size_t wrong = 0;
                    for (int row = 0; row < size.height; ++row) {
                        for (int col = 0; col < size.width; ++col) {
                            const auto value =
                                direction == NormalGridSliceDirection::XY ? volume.at<std::uint8_t>(s * kRows + row, col) :
                                direction == NormalGridSliceDirection::XZ ? volume.at<std::uint8_t>(row * kRows + s, col) :
                                                                           volume.at<std::uint8_t>(row * kRows + col, s);
                            wrong += image[row * size.width + col] != (value >= kThreshold ? 255 : 0);
                        }
                    }
                    CHECK(wrong == 0);
                }
            }
            if (budget == kNoLimit) CHECK(passes == 1);
            if (budget == 0) CHECK(passes == slices.size());
        }
    }
}

TEST_CASE("Tracing the occupied part equals tracing the full slice")
{
    // Surface up to every edge of the middle chunk, and to the volume edge.
    for (const std::int64_t column : {1, 2}) {
        TempDirectory root;
        const auto path = root.path / "volume";
        auto writer = createArray(path, {16, 48, 48}, {16, 16, 16});
        std::vector<std::uint8_t> bytes(16 * 16 * 16);
        std::mt19937 random(11);
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = random() % 5 != 0;
        writer.writeChunk({0, 1, column}, bytes.data(), bytes.size());
        auto source = vcr::zarr::openArray(path.string(), {});
        std::vector<int> slices(16);
        std::iota(slices.begin(), slices.end(), 0);
        const BinaryChunkLayer layer(source, NormalGridSliceDirection::XY, 0, slices, kNoLimit);
        for (size_t slice = 0; slice < slices.size(); ++slice) {
            const auto traces = [&](const cv::Rect& part) {
                std::vector<std::uint8_t> image;
                layer.draw(slice, part, image);
                vcr::thinning::Traces result;
                vcr::thinning::Scratch scratch;
                vcr::thinning::trace(image.data(), part.height, part.width, image.data(), &result, scratch);
                for (auto& trace : result)
                    for (auto& point : trace) { point.x += part.x; point.y += part.y; }
                return result;
            };
            const cv::Rect part = layer.occupied(slice);
            // The chunk and one pixel around it, as far as the slice goes.
            CHECK(part == cv::Rect(static_cast<int>(column) * 16 - 1, 15, column == 1 ? 18 : 17, 18));
            const auto cropped = traces(part);
            CHECK_FALSE(cropped.empty());
            CHECK(cropped == traces(cv::Rect(0, 0, 48, 48)));
        }
    }
}
