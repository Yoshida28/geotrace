#include "internal.hpp"
#include "index.hpp"

#include <gdstk/gdstk.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <unordered_map>

namespace geotrace {
namespace {
using namespace detail;
using Vec = cv::Point2d;
using Matrix = cv::Matx22d;
using B = Box<double>;
template<class T> std::span<const T> items(const gdstk::Array<T>& a) { return {a.items, a.count}; }

Vec vector(gdstk::Vec2 value) { return {value.x, value.y}; }
struct Transform {
    Matrix linear = Matrix::eye();
    Vec shift;
    Vec operator()(Vec p) const { return Vec(linear * cv::Vec2d(p.x, p.y)) + shift; }
    Transform inverse() const {
        Transform inverse{linear.inv(), {}};
        inverse.shift = -inverse(shift);
        return inverse;
    }
    Transform thenLocal(const Transform& local) const {
        return {linear * local.linear, (*this)(local.shift)};
    }
};
struct Bounds {
    Vec lo, hi;
    B box() const { return {{lo.x, lo.y}, {hi.x, hi.y}}; }
    std::array<Vec, 4> corners() const { return {lo, hi, Vec(lo.x, hi.y), Vec(hi.x, lo.y)}; }
    void expand(Vec p) {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
    }
    Bounds mapped(const Transform& t) const {
        Bounds result{t(lo), t(lo)};
        for (auto p : corners()) result.expand(t(p));
        return result;
    }
    Bounds translated(Vec d) const { return {lo + d, hi + d}; }
};
struct Shape {
    Layer layer;
    std::vector<Vec> vertices;
};
struct Reference {
    std::size_t child;
    Transform transform;
    const gdstk::Repetition* repetition;
    Bounds childBox;
};
struct Cell {
    std::vector<Shape> shapes;
    std::vector<Reference> refs;
    Index<double> index;
    std::optional<Bounds> bounds;
    bool hasAbsoluteWidth{};
};

template<class F>
void visitOffsets(const gdstk::Repetition& rep, const Bounds& eligible, F emit) {
    using Type = gdstk::RepetitionType;
    if (rep.type != Type::Rectangular && rep.type != Type::Regular) {
        gdstk::Array<gdstk::Vec2> offsets{};
        rep.get_offsets(offsets);
        if (offsets.count == 0) emit(Vec{});
        for (auto offset : items(offsets)) emit(vector(offset));
        offsets.clear();
        return;
    }

    const auto a = rep.type == Type::Regular ? vector(rep.v1) : Vec(rep.spacing.x, 0);
    const auto b = rep.type == Type::Regular ? vector(rep.v2) : Vec(0, rep.spacing.y);
    const double epsilon = 1e-9;
    const auto range = [&](double lo, double hi, std::uint64_t n) {
        const auto bound = [n](double value) {
            return static_cast<std::uint64_t>(std::clamp(value, 0.0, static_cast<double>(n)));
        };
        return std::pair{bound(std::ceil(lo - epsilon)), bound(std::floor(hi + epsilon) + 1)};
    };
    auto columns = std::pair<std::uint64_t, std::uint64_t>{0, rep.columns};
    auto rows = std::pair<std::uint64_t, std::uint64_t>{0, rep.rows};
    const Matrix lattice(a.x, b.x, a.y, b.y);
    if (std::abs(cv::determinant(lattice)) > 1e-15) {
        const auto coords = eligible.mapped({lattice.inv(), {}});
        columns = range(coords.lo.x, coords.hi.x, rep.columns);
        rows = range(coords.lo.y, coords.hi.y, rep.rows);
    } else if (rep.rows == 1 && a.dot(a) > 0) {
        const auto coords = eligible.mapped({Matrix(a.x, a.y, 0, 0) / a.dot(a), {}});
        columns = range(coords.lo.x, coords.hi.x, rep.columns);
    } else if (rep.columns == 1 && b.dot(b) > 0) {
        const auto coords = eligible.mapped({Matrix(b.x, b.y, 0, 0) / b.dot(b), {}});
        rows = range(coords.lo.x, coords.hi.x, rep.rows);
    }
    if (a == Vec{} && columns.second > 0) columns.second = 1;
    if (b == Vec{} && rows.second > 0) rows.second = 1;
    for (auto i = columns.first; i < columns.second; ++i)
        for (auto j = rows.first; j < rows.second; ++j)
            emit(a * static_cast<double>(i) + b * static_cast<double>(j));
}

struct Polygons {
    gdstk::Array<gdstk::Polygon*> entries{};
    ~Polygons() {
        for (auto* p : items(entries)) { p->clear(); gdstk::free_allocation(p); }
        entries.clear();
    }
};
}

struct Layout::Data {
    gdstk::Library library{};
    std::filesystem::path source;
    std::vector<Cell> cells;
    std::unordered_map<const gdstk::Cell*, std::size_t> indices;
    std::vector<unsigned char> state;
    double scale{};
    std::size_t top{};

    ~Data() { library.free_all(); }

    void indexCell(const gdstk::Cell* input) {
        const auto i = indices.at(input);
        if (state[i] == 2) return;
        if (state[i] == 1) throw std::runtime_error("cyclic GDS cell hierarchy");
        state[i] = 1;
        auto& cell = cells[i];
        std::vector<Entry<double>> entries;
        const auto store = [&](Bounds bounds, std::size_t id) {
            if (cell.bounds) {
                cell.bounds->expand(bounds.lo);
                cell.bounds->expand(bounds.hi);
            } else cell.bounds = bounds;
            entries.emplace_back(bounds.box(), id);
        };
        const auto addPolygon = [&](const gdstk::Polygon* p) {
            if (p->point_array.count < 3) return;
            Shape shape{{gdstk::get_layer(p->tag), gdstk::get_type(p->tag)}, {}};
            Bounds bound{vector(p->point_array[0]), vector(p->point_array[0])};
            shape.vertices.reserve(p->point_array.count);
            for (auto point : items(p->point_array)) {
                shape.vertices.push_back(vector(point));
                bound.expand(vector(point));
            }
            store(bound, cell.shapes.size());
            cell.shapes.push_back(std::move(shape));
        };
        for (auto* p : items(input->polygon_array)) addPolygon(p);
        Polygons paths;
        const auto polygonize = [&](auto* path) {
            cell.hasAbsoluteWidth |= !path->scale_width;
            if (path->to_polygons(false, 0, paths.entries) != gdstk::ErrorCode::NoError)
                throw std::runtime_error("GDS path polygonization failed");
        };
        for (auto* p : items(input->flexpath_array)) polygonize(p);
        for (auto* p : items(input->robustpath_array)) polygonize(p);
        for (auto* p : items(paths.entries)) addPolygon(p);

        for (auto* ref : items(input->reference_array)) {
            if (ref->type != gdstk::ReferenceType::Cell || !ref->cell)
                throw std::runtime_error("unresolved GDS cell reference");
            if (ref->magnification <= 0 || !std::isfinite(ref->magnification) ||
                !std::isfinite(ref->rotation))
                throw std::runtime_error("invalid GDS reference transform");
            indexCell(ref->cell);
            const auto child = indices.at(ref->cell);
            if (cells[child].hasAbsoluteWidth && ref->magnification != 1)
                throw std::runtime_error("absolute-width GDS paths under magnified references are unsupported");
            cell.hasAbsoluteWidth |= cells[child].hasAbsoluteWidth;
            if (!cells[child].bounds) continue;
            const double x = std::cos(ref->rotation) * ref->magnification;
            const double y = std::sin(ref->rotation) * ref->magnification;
            const double sign = ref->x_reflection ? -1 : 1;
            const Transform transform{Matrix(x, -sign * y, y, sign * x), vector(ref->origin)};
            const auto box = cells[child].bounds->mapped(transform);
            auto bounds = box;
            gdstk::Array<gdstk::Vec2> extrema{};
            ref->repetition.get_extrema(extrema);
            for (auto d : items(extrema)) {
                bounds.expand(box.lo + vector(d));
                bounds.expand(box.hi + vector(d));
            }
            extrema.clear();
            store(bounds, cell.shapes.size() + cell.refs.size());
            cell.refs.push_back({child, transform, &ref->repetition, box});
        }
        cell.index = Index<double>(entries.begin(), entries.end());
        state[i] = 2;
    }

    void visit(std::size_t id, const Bounds& window, const Transform& transform,
               const std::set<Layer>& layers, LayerGeometry& output) const {
        const auto local = window.mapped(transform.inverse());
        const auto& cell = cells[id];
        const auto filter = bgi::intersects(local.box());
        std::vector<std::size_t> hits;
        for (auto it = cell.index.qbegin(filter); it != cell.index.qend(); ++it)
            hits.push_back(it->second);
        std::ranges::sort(hits);
        for (auto hit : hits) {
            if (hit < cell.shapes.size()) {
                const auto& shape = cell.shapes[hit];
                if (!layers.contains(shape.layer)) continue;
                Path64 polygon;
                polygon.reserve(shape.vertices.size());
                for (auto p : shape.vertices) polygon.push_back(quantize(transform(p) * scale));
                auto area = Clipper2Lib::Area(polygon);
                if (area < 0) std::ranges::reverse(polygon);
                if (area != 0) output[shape.layer].push_back(std::move(polygon));
            } else {
                const auto& ref = cell.refs[hit - cell.shapes.size()];
                const Bounds eligible{local.lo - ref.childBox.hi, local.hi - ref.childBox.lo};
                visitOffsets(*ref.repetition, eligible, [&](Vec offset) {
                    if (!bg::intersects(local.box(), ref.childBox.translated(offset).box())) return;
                    auto instance = ref.transform;
                    instance.shift += offset;
                    visit(ref.child, window, transform.thenLocal(instance), layers, output);
                });
            }
        }
    }
};

Layout::Layout(std::shared_ptr<const Data> data) : data_(std::move(data)) {}
Layout Layout::readGds(const std::filesystem::path& path, std::string_view top) {
    auto data = std::make_shared<Data>();
    gdstk::ErrorCode error{};
    data->library = gdstk::read_gds(path.string().c_str(), 0, 0, nullptr, &error);
    if (error != gdstk::ErrorCode::NoError || !std::isfinite(data->library.unit) ||
        !std::isfinite(data->library.precision) || data->library.unit <= 0 || data->library.precision <= 0)
        throw std::runtime_error("could not read GDSII file: " + path.string());
    data->source = path;
    data->scale = data->library.unit / data->library.precision;
    auto& cells = data->library.cell_array;
    data->cells.resize(cells.count);
    data->state.resize(cells.count);
    for (std::size_t i = 0; i < cells.count; ++i) data->indices.emplace(cells[i], i);
    gdstk::Cell* root = nullptr;
    if (!top.empty()) {
        root = data->library.get_cell(std::string(top).c_str());
    } else {
        gdstk::Array<gdstk::Cell*> roots{};
        gdstk::Array<gdstk::RawCell*> raw{};
        data->library.top_level(roots, raw);
        if (roots.count == 1) root = roots[0];
        roots.clear();
        raw.clear();
    }
    if (!root) throw std::runtime_error("choose an existing top cell (automatic selection requires one root)");
    data->top = data->indices.at(root);
    data->indexCell(root);
    return Layout(std::move(data));
}

double Layout::databaseUnitMeters() const { return data_->library.precision; }
double Layout::userUnitMeters() const { return data_->library.unit; }
Rect64 Layout::bounds() const {
    const auto& box = data_->cells[data_->top].bounds;
    if (!box) return {};
    const auto a = detail::quantize(box->lo * data_->scale);
    const auto b = detail::quantize(box->hi * data_->scale);
    return {a.x, a.y, b.x, b.y};
}

std::vector<Layer> Layout::layers() const {
    std::set<Layer> result;
    for (const auto& cell : data_->cells)
        for (const auto& shape : cell.shapes) result.insert(shape.layer);
    return {result.begin(), result.end()};
}

unsigned Layout::writeMarkedGds(const std::filesystem::path& output, const Report& report) const {
    const auto parent = output.has_parent_path() ? output.parent_path() : std::filesystem::path(".");
    auto pattern = (parent / ".geotrace-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot stage marked GDS next to " + output.string());
    struct Stage {
        std::filesystem::path path;
        ~Stage() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } stage{pattern};

    Data copy;
    gdstk::ErrorCode error{};
    copy.library = gdstk::read_gds(data_->source.c_str(), 0, 0, nullptr, &error);
    if (error != gdstk::ErrorCode::NoError) throw std::runtime_error("could not reopen source GDS");
    auto* root = copy.library.get_cell(data_->library.cell_array[data_->top]->name);
    if (!root) throw std::runtime_error("could not locate GDS top cell for export");

    std::set<unsigned> used;
    gdstk::Set<gdstk::Tag> tags{};
    copy.library.get_shape_tags(tags);
    copy.library.get_label_tags(tags);
    for (auto* it = tags.next(nullptr); it; it = tags.next(it)) used.insert(gdstk::get_layer(it->value));
    tags.clear();
    unsigned layer = 255;
    while (used.contains(layer) && layer > 0) --layer;
    if (used.contains(layer)) throw std::runtime_error("no free GDS layer between 0 and 255");

    const auto add = [&](Rect64 r, bool electrical) {
        if (r.IsEmpty()) return;
        constexpr auto low = std::numeric_limits<std::int32_t>::min();
        constexpr auto high = std::numeric_limits<std::int32_t>::max();
        if (r.left < low || r.top < low || r.right > high || r.bottom > high)
            throw std::runtime_error("defect marker exceeds the GDSII coordinate range");
        auto* p = static_cast<gdstk::Polygon*>(gdstk::allocate_clear(sizeof(gdstk::Polygon)));
        *p = gdstk::rectangle({r.left / data_->scale, r.top / data_->scale},
                             {r.right / data_->scale, r.bottom / data_->scale},
                             gdstk::make_tag(layer, electrical ? 1 : 0));
        root->polygon_array.append(p);
    };
    for (const auto& defect : report.defects) {
        const auto r = defect.bounds;
        const auto w = std::max<std::int64_t>(1, std::min(r.Width(), r.Height()) / 12);
        add({r.left, r.top, r.right, r.top + w}, defect.electrical);
        add({r.left, r.bottom - w, r.right, r.bottom}, defect.electrical);
        add({r.left, r.top + w, r.left + w, r.bottom - w}, defect.electrical);
        add({r.right - w, r.top + w, r.right, r.bottom - w}, defect.electrical);
    }
    const auto temporary = stage.path / "marked.gds";
    if (copy.library.write_gds(temporary.c_str(), 8190, nullptr) != gdstk::ErrorCode::NoError)
        throw std::runtime_error("could not write marked GDS");
    std::filesystem::create_hard_link(temporary, output);
    return layer;
}

LayerGeometry Layout::query(Rect64 roi, const std::vector<Layer>& layers) const {
    if (roi.IsEmpty()) return {};
    const double scale = data_->scale;
    // Include half a DBU on each side for vertices rounded onto the requested grid.
    const Bounds window{{(roi.left - 0.5) / scale, (roi.top - 0.5) / scale},
                        {(roi.right + 0.5) / scale, (roi.bottom + 0.5) / scale}};
    LayerGeometry result;
    data_->visit(data_->top, window, {}, {layers.begin(), layers.end()}, result);
    return result;
}
}
