#include "internal.hpp"
#include "index.hpp"

#include <boost/geometry/algorithms/distance.hpp>
#include <boost/geometry/geometries/linestring.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace geotrace::detail {
using namespace Clipper2Lib;

Point64 quantize(cv::Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
        std::abs(p.x) > coordinateLimit || std::abs(p.y) > coordinateLimit)
        throw std::runtime_error("coordinate outside the supported DBU range");
    return {std::llround(p.x), std::llround(p.y)};
}
Path64 rectangle(Rect64 r) {
    return {{r.left, r.top}, {r.right, r.top}, {r.right, r.bottom}, {r.left, r.bottom}};
}
Path64 footprint(const Affine& affine, cv::Rect r) {
    Path64 result;
    for (auto p : {r.tl(), cv::Point(r.x + r.width, r.y), r.br(), cv::Point(r.x, r.y + r.height)})
        result.push_back(quantize(affine(p)));
    if (Area(result) < 0) std::ranges::reverse(result);
    return result;
}
Paths64 mapPixels(Paths64 source, const Affine& affine, cv::Point origin) {
    const auto& m = affine.matrix;
    const bool reflection = m(0, 0) * m(1, 1) < m(0, 1) * m(1, 0);
    for (auto& ring : source) {
        ring = TrimCollinear(ring);
        for (auto& point : ring)
            point = quantize(affine({double(point.x) + origin.x, double(point.y) + origin.y}));
        if (reflection) std::ranges::reverse(ring);
    }
    return unite(source);
}
Paths64 unite(const Paths64& p) { return Union(p, FillRule::NonZero); }
Paths64 intersect(const Paths64& a, const Paths64& b) { return Intersect(a, b, FillRule::NonZero); }
Paths64 subtract(const Paths64& a, const Paths64& b) { return Difference(a, b, FillRule::NonZero); }
Paths64 offset(const Paths64& p, double d) {
    return d == 0 ? p : InflatePaths(p, d, JoinType::Miter, EndType::Polygon);
}
double area(const Paths64& p) { return std::abs(Area(p)); }

static void collect(const PolyPath64& node, std::vector<Paths64>& out) {
    for (const auto& outer : node) {
        Paths64 part{outer->Polygon()};
        for (const auto& hole : *outer) {
            part.push_back(hole->Polygon());
        }
        out.push_back(std::move(part));
        for (const auto& hole : *outer) collect(*hole, out);
    }
}
std::vector<Paths64> components(const Paths64& p) {
    PolyTree64 tree;
    Clipper64 clipper;
    clipper.AddSubject(p);
    if (!clipper.Execute(ClipType::Union, FillRule::NonZero, tree))
        throw std::runtime_error("polygon component extraction failed");
    std::vector<Paths64> result;
    collect(tree, result);
    return result;
}

namespace {
double boundaryDistance(const Paths64& a, const Paths64& b) {
    using Line = bg::model::linestring<bg::model::point<double, 2, bg::cs::cartesian>>;
    const auto line = [](const auto& ring) {
        Line out;
        out.reserve(ring.size() + 1);
        for (auto point : ring) out.emplace_back(point.x, point.y);
        out.push_back(out.front());
        return out;
    };
    auto minimum = std::numeric_limits<double>::infinity();
    for (const auto& x : a) {
        const auto first = line(x);
        for (const auto& y : b) minimum = std::min(minimum, bg::distance(first, line(y)));
    }
    return minimum;
}

bool shifted(const Paths64& a, const Paths64& b, std::int64_t tolerance) {
    const auto x = GetBounds(a), y = GetBounds(b);
    const auto consistent = [tolerance](std::int64_t first, std::int64_t second) {
        return std::abs(first) > tolerance && std::abs(first - second) <= tolerance;
    };
    if (!consistent(x.left - y.left, x.right - y.right) &&
        !consistent(x.top - y.top, x.bottom - y.bottom)) return false;
    return 2 * area(intersect(a, b)) > std::max(area(a), area(b));
}

struct Regions {
    std::vector<Paths64> parts;
    Index<std::int64_t> index;

    explicit Regions(const Paths64& paths) : parts(components(paths)) {
        std::vector<Entry<std::int64_t>> entries;
        for (std::size_t i = 0; i < parts.size(); ++i)
            entries.emplace_back(toBox(GetBounds(parts[i])), i);
        index = Index<std::int64_t>(entries.begin(), entries.end());
    }
    std::vector<std::size_t> overlapping(const Paths64& shape) const {
        std::vector<std::size_t> hits;
        if (shape.empty()) return hits;
        const auto query = bgi::intersects(toBox(GetBounds(shape)));
        for (auto it = index.qbegin(query); it != index.qend(); ++it)
            if (area(intersect(shape, parts[it->second])) > 0) hits.push_back(it->second);
        return hits;
    }
};

void directional(bool missing, Layer layer, const Paths64& a, const Paths64& b,
                 const Paths64& interior, const Options& options, double quality,
                 std::vector<Defect>& out) {
    const Regions opposite(b);
    const Regions original(a);
    const auto d = std::max<std::int64_t>(1, options.toleranceDbu);
    const auto tolerated = offset(b, static_cast<double>(options.toleranceDbu));
    for (auto& region : components(subtract(a, b))) {
        if (area(subtract(region, tolerated)) < options.minAreaDbu2) continue;
        const auto neighborhood = offset(region, static_cast<double>(d + 1));
        auto neighbors = opposite.overlapping(neighborhood);
        const auto parents = original.overlapping(region);
        std::string kind = missing ? "missing_structure" : "unexpected_structure";
        if (neighbors.size() > 1 && parents.size() == 1) {
            // A candidate must connect regions belonging to the same opposite-side parent.
            std::size_t attached = 0;
            for (auto i : neighbors)
                attached += area(intersect(opposite.parts[i], original.parts[parents[0]])) > 0;
            if (attached > 1) kind = missing ? "broken_line" : "potential_bridge";
        } else if (neighbors.size() == 1 && parents.size() == 1) {
            const auto& parent = original.parts[parents[0]];
            const auto edge = subtract(parent, offset(parent, -static_cast<double>(d + 1)));
            if (area(intersect(region, edge)) > 0) {
                const auto neighbor = neighbors.front();
                const auto& matched = opposite.parts[neighbor];
                kind = shifted(parent, matched, options.toleranceDbu)
                    ? "edge_displacement" : "width_variation";
                if (!missing && options.spacingDbu > 0 && area(intersect(parent, matched)) > 0) {
                    const auto wide = offset(region, static_cast<double>(options.spacingDbu + 1));
                    for (auto i : opposite.overlapping(wide)) {
                        if (i == neighbor) continue;
                        const auto& other = opposite.parts[i];
                        const double gap = boundaryDistance(region, other);
                        if (gap > 0 && gap < static_cast<double>(options.spacingDbu) &&
                            gap < boundaryDistance(matched, other)) {
                            kind = "spacing_deviation";
                            break;
                        }
                    }
                }
            }
        }
        Defect event;
        event.kind = std::move(kind);
        event.layers = {layer};
        event.bounds = GetBounds(region);
        event.areaDbu2 = area(region);
        event.coverageEdge = area(subtract(region, interior)) > 0;
        event.confidence = quality * (event.coverageEdge ? 0.5 : 1.0);
        event.geometry = std::move(region);
        out.push_back(std::move(event));
    }
}
}

void classify(Layer layer, const Paths64& expected, const Paths64& observed, const Paths64& coverage,
              const Options& options, double quality, std::vector<Defect>& out) {
    const auto interior = offset(coverage, -static_cast<double>(std::max<std::int64_t>(1, options.toleranceDbu)));
    directional(true, layer, expected, observed, interior, options, quality, out);
    directional(false, layer, observed, expected, interior, options, quality, out);
}
}
