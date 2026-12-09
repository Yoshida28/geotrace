#pragma once
#include <boost/geometry/geometries/box.hpp>
#include <boost/geometry/geometries/point.hpp>
#include <boost/geometry/strategies/strategies.hpp>
#include <boost/geometry/index/rtree.hpp>

namespace geotrace::detail {
namespace bg = boost::geometry;
namespace bgi = boost::geometry::index;
template<class T> using Box = bg::model::box<bg::model::point<T, 2, bg::cs::cartesian>>;
template<class T> using Entry = std::pair<Box<T>, std::size_t>;
template<class T> using Index = bgi::rtree<Entry<T>, bgi::quadratic<16>>;
inline Box<std::int64_t> toBox(Clipper2Lib::Rect64 r) {
    return {{r.left, r.top}, {r.right, r.bottom}};
}
}
