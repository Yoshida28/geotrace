#include "geotrace/geotrace.hpp"

#include <benchmark/benchmark.h>
#include <algorithm>
#include <opencv2/imgproc.hpp>

using namespace geotrace;

static void pipeline(benchmark::State& state) {
    cv::setNumThreads(1);
    constexpr Layer metal{1, 0};
    const int size = static_cast<int>(state.range(0));
    cv::Mat image(size, size, CV_8U, cv::Scalar(16));
    LayerGeometry design;
    std::vector<std::int64_t> truth;
    for (int y = 24; y + 24 < size; y += 48) {
        design[metal].push_back({{24, y}, {size - 24, y}, {size - 24, y + 12}, {24, y + 12}});
        if (y % 5 == 0) {
            truth.push_back(y);
            image(cv::Rect{24, y, size / 2 - 32, 12}).setTo(230);
            image(cv::Rect{size / 2 + 8, y, size / 2 - 32, 12}).setTo(230);
        } else image(cv::Rect{24, y, size - 48, 12}).setTo(230);
    }
    Options options;
    options.threads = static_cast<int>(state.range(1));
    options.tileSize = 256;
    Patch patch;
    patch.id = "synthetic";
    patch.layer = metal;
    patch.load = [&image] { return image; };
    const double s = size;
    patch.landmarks = {{{0, 0}, {0, 0}}, {{s, 0}, {s, 0}}, {{0, s}, {0, s}}, {{s, s}, {s, s}}};
    const QueryGeometry query = [&design](Rect64, const std::vector<Layer>&) { return design; };
    const std::vector<Patch> patches{patch};
    Report result;
    for (auto _ : state) {
        result = analyze(1e-9, query, patches, {}, options);
        benchmark::DoNotOptimize(result.defects.data());
    }

    std::vector<std::int64_t> hits;
    std::size_t matches = 0;
    for (const auto& d : result.defects) {
        if (d.kind != "broken_line" || std::abs(d.bounds.left - (size / 2 - 8)) > 1 ||
            std::abs(d.bounds.right - (size / 2 + 8)) > 1) continue;
        const auto y = std::ranges::find_if(truth, [&](auto expected) { return std::abs(d.bounds.top - expected) <= 1; });
        if (y != truth.end() && std::ranges::find(hits, *y) == hits.end()) {
            hits.push_back(*y);
            ++matches;
        }
    }
    state.counters["precision"] = result.defects.empty() ? 0 : double(matches) / result.defects.size();
    state.counters["recall"] = truth.empty() ? 0 : double(matches) / truth.size();
    state.SetItemsProcessed(state.iterations() * std::int64_t(size) * size);
}

BENCHMARK(pipeline)->Args({1024, 1})->Args({1024, 4})->Args({4096, 1})->Args({4096, 4})
    ->MeasureProcessCPUTime()->UseRealTime()->Unit(benchmark::kMillisecond);
