// The direct solver of GrowPatch against the ceres terms and ceres::Solve, on normal grids of tilted sheets.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/tracer/CostFunctions.hpp"
#include "../src/LocalSolve.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

namespace fs = std::filesystem;
namespace ls = vc::tracer::local_solve;
using vc::core::util::GridStore;
using vc::core::util::NormalGridVolume;

namespace {

constexpr int kSize = 256, kSpacing = 4;
constexpr double kTiltY = 0.3, kTiltZ = 0.2, kGap = 18.0;  // sheets: x + 0.3 y + 0.2 z = 18 c

// Normal grids of the sheets, removed again at the end.
struct Grids {
    fs::path root = fs::temp_directory_path() / ("vc_local_solve_" + std::to_string(std::random_device{}()));
    std::unique_ptr<NormalGridVolume> volume;

    Grids()
    {
        const char* names[3] = {"xy", "xz", "yz"};
        for (const char* name : names) fs::create_directories(root / name);
        std::ofstream(root / "metadata.json") << "{\"sparse-volume\":" << kSpacing << ",\"spiral-step\":20.0}\n";
        for (int plane = 0; plane < 3; ++plane)
            for (int slice = 0; slice < kSize; slice += kSpacing) {
                GridStore store(cv::Rect(0, 0, kSize, kSize), 32);
                for (int c = 0; c < 30; ++c) {
                    std::vector<cv::Point> path;
                    for (int v = 0; v < kSize; v += 5) {
                        const double u = plane == 0 ? c * kGap - kTiltY * v - kTiltZ * slice
                                       : plane == 1 ? c * kGap - kTiltZ * v - kTiltY * slice
                                                    : (c * kGap - slice - kTiltZ * v) / kTiltY;
                        if (u >= 0 && u < kSize) path.push_back({int(std::lround(u)), v});
                    }
                    if (path.size() > 1) store.add(path);
                }
                char file[32];
                std::snprintf(file, sizeof(file), "%06d.grid", slice);
                store.save((root / names[plane] / file).string());
            }
        volume = std::make_unique<NormalGridVolume>(root.string(), 0);
    }
    ~Grids()
    {
        volume.reset();
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
    ls::Grid grid(ls::Tiles& tiles) const
    {
        ls::Grid g;
        g.volume = volume.get();
        g.scale = volume->coordinateScale();
        g.spacing = volume->sliceSpacing();
        g.tiles = &tiles;
        return g;
    }
};

double sheetX(double y, double z) { return 10 * kGap - kTiltY * y - kTiltZ * z; }

}  // namespace

TEST_CASE("normal terms and their derivatives equal those of NormalConstraintPlane")
{
    Grids grids;
    ls::Tiles tiles;
    tiles.beginSolve(grids.volume.get());
    ls::Grid grid = grids.grid(tiles);
    // With the merger lock: its default limits, as GrowPatch passes them.
    bool lock = false;
    SUBCASE("plain") {}
    SUBCASE("merger lock")
    {
        lock = true;
        grid.snap_range = 4.0;
        grid.snap_trigger = 2.0;
        grid.turn_cos = std::cos(22.0 * 3.14159265358979323846 / 180.0);
        grid.coast = true;
    }
    std::mt19937 rng(1);
    std::normal_distribution<double> noise;
    int nonzero = 0, differ = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const double y = 128 + 20 * noise(rng), z = 128 + 20 * noise(rng);
        double q[4][3], J[12], expected[12], r;
        for (int i = 0; i < 4; ++i) {
            q[i][1] = y + 20 * (i % 2) + noise(rng);
            q[i][2] = z + 20 * (i / 2) + noise(rng);
            q[i][0] = sheetX(q[i][1], q[i][2]) + 3 * noise(rng);
        }
        const int plane = trial % 3;
        std::unique_ptr<ceres::CostFunction> term(NormalConstraintPlane::Create(
            *grids.volume, plane, 10.0, 0.1, false, -1, -1, false, grid.snap_range, grid.turn_cos, lock, grid.snap_trigger));
        const double* parameters[4] = {q[0], q[1], q[2], q[3]};
        double* jacobians[4] = {expected, expected + 3, expected + 6, expected + 9};
        REQUIRE(term->Evaluate(parameters, &r, jacobians));
        ls::NormalTerm own{.plane = plane, .w_normal = 10.0, .w_snap = 0.1};
        const double value = ls::normalTerm(grid, own, q[0], q[1], q[2], q[3], J);
        nonzero += r != 0;
        double error = std::abs(value - r);
        for (int i = 0; i < 12; ++i) error = std::max(error, std::abs(J[i] - expected[i]));
        differ += error > 1e-4;
    }
    CHECK(nonzero > 500);
    // The two search the snap pair in float and double: a tie may fall the other way.
    CHECK(differ <= 3);
}

TEST_CASE("the merger lock's placement term equals NormalOffsetPriorLoss")
{
    std::mt19937 rng(3);
    std::normal_distribution<double> noise;
    for (int trial = 0; trial < 200; ++trial) {
        const cv::Vec3d at(noise(rng), noise(rng), noise(rng)), n = cv::normalize(cv::Vec3d(noise(rng), noise(rng), noise(rng)));
        const double p[3] = {at[0] + 3 * noise(rng), at[1] + 3 * noise(rng), at[2] + 3 * noise(rng)};
        std::unique_ptr<ceres::CostFunction> term(NormalOffsetPriorLoss::Create(at, n, 1.5, 0.5));
        const double* parameters[1] = {p};
        double r, expected[3], J[3], *jacobians[1] = {expected};
        REQUIRE(term->Evaluate(parameters, &r, jacobians));
        CHECK(ls::offsetTerm({{at[0], at[1], at[2]}, {n[0], n[1], n[2]}, 1.5, 0.5}, p, J) == doctest::Approx(r));
        for (int i = 0; i < 3; ++i) CHECK(J[i] == doctest::Approx(expected[i]));
    }
}

TEST_CASE("a whole window ends at the cost that ceres::Solve finds, and held vertices stay")
{
    Grids grids;
    ls::Tiles tiles;
    std::mt19937 rng(2);
    std::normal_distribution<double> noise;
    for (const int radius : {1, 2, 3}) {
        const int side = 2 * radius + 5, count = side * side;
        std::vector<std::array<double, 3>> start(count), a, b;
        for (int i = 0; i < side; ++i)
            for (int j = 0; j < side; ++j) {
                const double y = 128 + 12 * (j - side / 2) + 0.5 * noise(rng), z = 128 + 12 * (i - side / 2) + 0.5 * noise(rng);
                start[i * side + j] = {sheetX(y, z) + noise(rng), y, z};
            }
        a = b = start;
        const auto moves = [&](int i, int j) {
            i -= side / 2, j -= side / 2;
            return i * i + j * j <= radius * radius;
        };
        ceres::Problem reference;
        ls::Problem direct;
        direct.begin(grids.grid(tiles));
        std::vector<int> id(count);
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < side; ++i)
                for (int j = 0; j < side; ++j)
                    if (moves(i, j) == (pass == 0)) id[i * side + j] = direct.addPoint(b[i * side + j].data(), pass == 0);
        for (int i = 1; i + 1 < side; ++i)
            for (int j = 1; j + 1 < side; ++j) {
                const int p = i * side + j, u = p + 1, v = p + side, d = v + 1;
                for (const int s : {1, side}) {
                    reference.AddResidualBlock(DistLoss::Create(12, 1), nullptr, a[p].data(), a[p + s].data());
                    direct.dist(id[p], id[p + s], 12, 1);
                    reference.AddResidualBlock(StraightLoss::Create(0.2f), nullptr, a[p - s].data(), a[p].data(), a[p + s].data());
                    direct.straight(id[p - s], id[p], id[p + s], 0.2f, StraightLoss::kStraightAngleCosThreshold);
                }
                for (int plane = 0; plane < 3; ++plane) {
                    reference.AddResidualBlock(NormalConstraintPlane::Create(*grids.volume, plane, 10.0, 0.0), nullptr,
                                               a[p].data(), a[u].data(), a[v].data(), a[d].data());
                    direct.normal(id[p], id[u], id[v], id[d], plane, 10.0, 0.0);
                }
            }
        for (int i = 0; i < side; ++i)
            for (int j = 0; j < side; ++j)
                if (double* x = a[i * side + j].data(); !moves(i, j) && reference.HasParameterBlock(x))
                    reference.SetParameterBlockConstant(x);
        ceres::Solver::Options options;
        options.linear_solver_type = ceres::DENSE_QR;
        options.max_num_iterations = 1000;
        ceres::Solver::Summary summary;
        ceres::Solve(options, &reference, &summary);
        // Terms between held vertices only are part of ceres' fixed cost and are not added by the direct solver.
        const double expected = summary.final_cost - summary.fixed_cost;
        const auto result = direct.solve({});
        CHECK(result.usable);
        CHECK(result.cost == doctest::Approx(expected).epsilon(0.01));
        for (int i = 0; i < side; ++i)
            for (int j = 0; j < side; ++j)
                if (!moves(i, j)) CHECK(b[i * side + j] == start[i * side + j]);
    }
}
