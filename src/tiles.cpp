#include "internal.hpp"
#include "index.hpp"

#include <algorithm>

namespace geotrace::detail {
std::vector<cv::Rect> partition(cv::Rect core, const Paths64& shapes, const Affine& affine,
                                const Options& options) {
    std::vector<Entry<std::int64_t>> entries;
    entries.reserve(shapes.size());
    for (std::size_t i = 0; i < shapes.size(); ++i)
        entries.emplace_back(toBox(Clipper2Lib::GetBounds(shapes[i])), i);
    const Index<std::int64_t> index(entries.begin(), entries.end());
    std::vector<cv::Rect> pending{core}, result;
    while (!pending.empty()) {
        const auto tile = pending.back();
        pending.pop_back();
        const auto window = bgi::intersects(toBox(Clipper2Lib::GetBounds(footprint(affine, tile))));
        auto count = std::size_t{};
        for (auto it = index.qbegin(window); it != index.qend() && count <= options.maxShapesPerTile; ++it)
            ++count;
        const bool alongX = tile.width >= tile.height;
        const int extent = alongX ? tile.width : tile.height;
        const bool dense = count > options.maxShapesPerTile;
        if (extent <= options.tileSize && (!dense || extent / 2 < options.minTileSize)) {
            result.push_back(tile);
            continue;
        }
        auto first = tile;
        auto second = tile;
        if (alongX) {
            first.width = extent / 2;
            second.x += first.width;
            second.width -= first.width;
        } else {
            first.height = extent / 2;
            second.y += first.height;
            second.height -= first.height;
        }
        pending.push_back(second);
        pending.push_back(first);
    }
    return result;
}
}
