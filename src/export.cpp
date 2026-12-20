#include "internal.hpp"
#include "index.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace geotrace::detail {
namespace {
using Json = nlohmann::json;

std::vector<cv::Point> toPixels(const Path64& path, const Affine& mapping) {
    std::vector<cv::Point> result;
    result.reserve(path.size());
    const auto coordinate = [](double x) {
        return static_cast<int>(std::lround(std::clamp(x, -1e7, 1e7)));
    };
    for (auto p : path) {
        const auto pixel = mapping({double(p.x), double(p.y)});
        result.emplace_back(coordinate(pixel.x), coordinate(pixel.y));
    }
    return result;
}

void drawDefect(cv::Mat& image, const Defect& defect, const Affine& mapping, std::size_t index, bool overview = false) {
    const cv::Scalar color = defect.electrical ? cv::Scalar(0, 170, 255) : cv::Scalar(255, 229, 68);
    for (const auto& ring : defect.geometry)
        cv::polylines(image, toPixels(ring, mapping), true, color, 2, cv::LINE_AA);
    const auto& box = defect.bounds;
    const auto center = mapping({(box.left + box.right) / 2.0, (box.top + box.bottom) / 2.0});
    const cv::Point anchor(std::clamp(center.x, 0.0, double(image.cols - 1)),
                           std::clamp(center.y, 0.0, double(image.rows - 1)));
    const int radius = overview ? 15 : 5;
    const double textScale = overview ? 0.7 : 0.44;
    cv::drawMarker(image, anchor, color, cv::MARKER_CROSS, 2 * radius + 1, overview ? 2 : 1);
    int baseline = 0;
    const auto label = std::to_string(index + 1);
    const auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, textScale, 1, &baseline);
    const cv::Point origin(std::clamp(anchor.x + radius + 2, 0, std::max(0, image.cols - size.width)),
                           std::min(image.rows - 1, std::max(size.height, anchor.y - 6)));
    cv::putText(image, label, origin, cv::FONT_HERSHEY_SIMPLEX, textScale, cv::Scalar(), 3, cv::LINE_AA);
    cv::putText(image, label, origin, cv::FONT_HERSHEY_SIMPLEX, textScale, color, 1, cv::LINE_AA);
}

void saveImage(const std::filesystem::path& file, const cv::Mat& pixels) {
    if (!cv::imwrite(file.string(), pixels)) throw std::runtime_error("could not write " + file.string());
}

void overview(const Layout& layout, const std::vector<Patch>& patches, const Report& report, const std::filesystem::path& directory) {
    auto bounds = layout.bounds();
    for (const auto& defect : report.defects) {
        if (bounds.IsEmpty()) bounds = defect.bounds;
        bounds.left = std::min(bounds.left, defect.bounds.left);
        bounds.top = std::min(bounds.top, defect.bounds.top);
        bounds.right = std::max(bounds.right, defect.bounds.right);
        bounds.bottom = std::max(bounds.bottom, defect.bounds.bottom);
    }
    constexpr int padding = 20;
    const double scale = 2000.0 / std::max<std::int64_t>({1, bounds.Width(), bounds.Height()});
    const auto width = static_cast<int>(std::ceil(bounds.Width() * scale)) + 2 * padding;
    const auto height = static_cast<int>(std::ceil(bounds.Height() * scale)) + 2 * padding;
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(30, 24, 21));
    const Affine mapping{cv::Matx23d{scale, 0, padding - bounds.left * scale,
                                    0, -scale, padding + bounds.bottom * scale}};
    const auto layers = layout.layers();
    std::set<Layer> inspected;
    for (const auto& patch : patches) inspected.insert(patch.layer);
    // Bound the temporary geometry for the overview to a strip of the top cell.
    for (int start = 0; start < height && !bounds.IsEmpty(); start += 128) {
        auto strip = image.rowRange(start, std::min(height, start + 128));
        auto stripMapping = mapping;
        stripMapping.matrix(1, 2) -= start;
        const auto a = static_cast<std::int64_t>(std::floor(bounds.bottom - (start + strip.rows - padding) / scale));
        const auto b = static_cast<std::int64_t>(std::ceil(bounds.bottom - (start - padding) / scale));
        const auto shapes = layout.query({bounds.left, a, bounds.right, b}, layers);
        const auto paint = [&](bool inspectedPass) {
            for (const auto& [layer, rings] : shapes) {
                if (inspected.contains(layer) != inspectedPass) continue;
                const auto shade = (inspectedPass ? 95 : 40) + (layer.number * 37) % 40;
                const cv::Scalar color(shade + 15, shade, shade - 10);
                for (const auto& ring : rings) {
                    const auto box = Clipper2Lib::GetBounds(ring);
                    const auto points = toPixels(ring, stripMapping);
                    if (box.Width() > bounds.Width() / 2 && box.Height() > bounds.Height() / 2)
                        cv::polylines(strip, points, true, color);
                    else
                        cv::fillPoly(strip, points, color);
                }
            }
        };
        paint(false);
        paint(true);
    }
    for (std::size_t i = 0; i < report.defects.size(); ++i)
        drawDefect(image, report.defects[i], mapping, i, true);
    saveImage(directory / "whole-layout.png", image);
}

void patchImages(const std::vector<Patch>& patches, const Report& report,
                 const std::filesystem::path& directory) {
    std::map<Layer, std::vector<Entry<std::int64_t>>> entries;
    for (std::size_t i = 0; i < report.defects.size(); ++i)
        for (auto layer : report.defects[i].layers)
            entries[layer].emplace_back(toBox(report.defects[i].bounds), i);
    std::map<Layer, Index<std::int64_t>> indexes;
    for (const auto& [layer, data] : entries)
        indexes.emplace(layer, Index<std::int64_t>(data.begin(), data.end()));

    Json output = Json::array();
    for (std::size_t i = 0; i < patches.size(); ++i) {
        const auto& patch = patches[i];
        const auto found = indexes.find(patch.layer);
        if (found == indexes.end()) continue;
        const auto& registration = report.registrations.at(i).second;
        const Paths64 footprintPaths{footprint(registration.pixelToDbu, registration.core)};
        const auto filter = bgi::intersects(toBox(Clipper2Lib::GetBounds(footprintPaths)));
        std::vector<std::size_t> hits;
        for (auto it = found->second.qbegin(filter); it != found->second.qend(); ++it)
            if (area(intersect(footprintPaths, report.defects[it->second].geometry)) > 0)
                hits.push_back(it->second);
        if (hits.empty()) continue;
        std::ranges::sort(hits);
        const auto gray = grayscale(patch.load());
        cv::Mat image;
        cv::cvtColor(gray, image, cv::COLOR_GRAY2BGR);
        const auto& m = registration.pixelToDbu.matrix;
        auto inverse = cv::Matx22d(m(0,0), m(0,1), m(1,0), m(1,1)).inv();
        auto offset = -(inverse * cv::Vec2d(m(0,2), m(1,2)));
        if(registration.pairedReferenceToObserved) {
            const auto& a=*registration.pairedReferenceToObserved;
            const cv::Matx22d linear(a(0,0),a(0,1),a(1,0),a(1,1));
            inverse=linear*inverse;
            offset=linear*offset+cv::Vec2d(a(0,2),a(1,2));
        } else if (registration.pairedDisplacement)
            offset += cv::Vec2d(registration.pairedDisplacement->x, registration.pairedDisplacement->y);
        const Affine worldToPixel{cv::Matx23d{inverse(0,0), inverse(0,1), offset[0],
                                              inverse(1,0), inverse(1,1), offset[1]}};
        for (auto hit : hits) drawDefect(image, report.defects[hit], worldToPixel, hit);
        for (auto& hit : hits) ++hit;
        const auto filename = "patch-" + std::to_string(i + 1) + ".png";
        saveImage(directory / filename, image);
        output.push_back({{"file", filename}, {"patch", patch.id},
                          {"layer", {patch.layer.number, patch.layer.datatype}}, {"defects", hits}});
    }
    std::ofstream index(directory / "index.json");
    index << output.dump(2) << '\n';
    index.close();
    if (!index) throw std::runtime_error("could not write image index");
}
}

Report finishJob(const Layout& layout, const std::vector<Patch>& patches,
                 const Connectivity& connectivity, const Options& options, const Exports& exports) {
    if (!exports.markedGds.empty() && std::filesystem::exists(exports.markedGds))
        throw std::runtime_error("marked GDS output already exists");
    if (!exports.images.empty() && std::filesystem::exists(exports.images))
        throw std::runtime_error("image output directory already exists");
    auto report = analyze(layout, patches, connectivity, options);
    bool createdImages = false;
    try {
        if (!exports.images.empty()) {
            if (!std::filesystem::create_directory(exports.images))
                throw std::runtime_error("could not create image output directory");
            createdImages = true;
            overview(layout, patches, report, exports.images);
            patchImages(patches, report, exports.images);
        }
        if (!exports.markedGds.empty())
            report.markerLayer = layout.writeMarkedGds(exports.markedGds, report);
    } catch (...) {
        if (createdImages) {
            std::error_code ec;
            std::filesystem::remove_all(exports.images, ec);
        }
        throw;
    }
    return report;
}
}
