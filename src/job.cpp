#include "internal.hpp"
#include "job_config.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <stdexcept>

namespace geotrace::detail {
using Json = nlohmann::json;
Layer layerFrom(const Json& data) {
    const auto values = data.get<std::array<int, 2>>();
    for (int v : values)
        if (v < 0 || v > 65535) throw std::runtime_error("GDS layer or datatype outside [0, 65535]");
    return {static_cast<unsigned>(values[0]), static_cast<unsigned>(values[1])};
}
static cv::Point2d pointFrom(const Json& data) {
    const auto p = data.get<std::array<double, 2>>();
    return {p[0], p[1]};
}
std::function<cv::Mat()> imageLoader(std::filesystem::path path) {
    return [path = std::move(path)] {
        auto image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
        if (image.empty()) throw std::runtime_error("could not read image: " + path.string());
        return image;
    };
}
Json readJson(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("could not open JSON file: " + path.string());
    return Json::parse(input);
}

Options readOptions(const Json& spec) {
    Options options;
    if (spec.contains("options")) {
        const auto& opt = spec.at("options");
        options.threads = opt.value("threads", options.threads);
        options.tileSize = opt.value("tile_size", options.tileSize);
        options.minTileSize = opt.value("min_tile_size", std::min(options.minTileSize, options.tileSize));
        options.maxShapesPerTile = opt.value("max_shapes_per_tile", options.maxShapesPerTile);
        options.halo = opt.value("halo", options.halo);
        options.pairedSeedSigma = opt.value("paired_seed_sigma", options.pairedSeedSigma);
        options.pairedAddedPeakFraction = opt.value("paired_added_peak_fraction", options.pairedAddedPeakFraction);
        options.pairedV3SearchSigma = opt.value("paired_v3_search_sigma", options.pairedV3SearchSigma);
        options.pairedV3Stage = opt.value("paired_v3_stage", options.pairedV3Stage);
        options.pairedBridgeRadius = opt.value("paired_bridge_radius", options.pairedBridgeRadius);
        options.pairedGrowSigma = opt.value("paired_grow_sigma", options.pairedGrowSigma);
        options.minAreaDbu2 = opt.value("min_area_dbu2", options.minAreaDbu2);
        options.toleranceDbu = opt.value("tolerance_dbu", options.toleranceDbu);
        options.spacingDbu = opt.value("spacing_dbu", options.spacingDbu);
        options.registration.maxErrorDbu = opt.value("registration_max_error_dbu", options.registration.maxErrorDbu);
        options.registration.minInlierFraction =
            opt.value("registration_min_inlier_fraction", options.registration.minInlierFraction);
    }
    return options;
}

Connectivity readConnectivity(const Json& spec, const std::filesystem::path& base) {
    Connectivity rules;
    if (spec.contains("connectivity")) {
        const auto& c = spec.at("connectivity");
        auto path = base / c.at("netlist").get<std::string>();
        std::ifstream spice(path);
        if (!spice) throw std::runtime_error("could not open netlist: " + path.string());
        rules.netlist = readSpice(spice);
        rules.completeCoverage = c.value("complete_coverage", false);
        for (const auto& layer : c.at("conductors")) rules.conductors.push_back(layerFrom(layer));
        if (c.contains("contacts"))
            for (const auto& cut : c.at("contacts"))
                rules.contacts.push_back({layerFrom(cut.at("cut")), layerFrom(cut.at("first")), layerFrom(cut.at("second"))});
        for (const auto& anchor : c.at("anchors"))
            rules.anchors.push_back({anchor.at("terminal").get<std::string>(), layerFrom(anchor.at("layer")),
                                    detail::quantize(pointFrom(anchor.at("point_dbu")))});
    }
    return rules;
}
}

namespace geotrace {
Report runJob(const std::filesystem::path& manifest, const Exports& exports) {
    using namespace detail;
    const auto spec = readJson(manifest);
    if (spec.value("schema_version", 1) != 1) throw std::runtime_error("unsupported job schema version");
    const auto absolute = [&](const Json& path) {
        return manifest.parent_path() / path.get<std::string>();
    };
    const auto layout = Layout::readGds(absolute(spec.at("gds")), spec.value("top", std::string{}));
    std::vector<Patch> patches;
    const auto& entries = spec.at("patches");
    if (!entries.is_array()) throw std::runtime_error("patches must be a JSON array");
    for (const auto& data : entries) {
        Patch patch;
        patch.id = data.at("id").get<std::string>();
        patch.layer = layerFrom(data.at("layer"));
        patch.load = imageLoader(absolute(data.at("image")));
        patch.bright = data.value("bright", true);
        if (data.contains("core")) {
            const auto rect = data.at("core").get<std::array<int, 4>>();
            patch.core = {rect[0], rect[1], rect[2], rect[3]};
            if (rect[2] <= 0 || rect[3] <= 0) throw std::runtime_error("empty patch core");
        }
        if (data.contains("landmarks")) {
            for (const auto& lm : data.at("landmarks"))
                patch.landmarks.push_back({pointFrom(lm.at("pixel")), pointFrom(lm.at("dbu"))});
        }
        if (data.contains("guide")) {
            const auto& guide = data.at("guide");
            patch.loadGuide = imageLoader(absolute(guide.at("image")));
            const auto m = guide.at("pixel_to_dbu").get<std::array<std::array<double, 3>, 2>>();
            patch.guideToDbu.matrix = {m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]};
        }
        patches.push_back(std::move(patch));
    }
    return finishJob(layout, patches, readConnectivity(spec, manifest.parent_path()), readOptions(spec), exports);
}
}
