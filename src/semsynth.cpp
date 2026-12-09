#include "internal.hpp"
#include "job_config.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <set>
#include <stdexcept>

namespace geotrace {
namespace {
constexpr std::string_view columns =
    "col,row,x_min_dbu,y_min_dbu,x_max_dbu,y_max_dbu,nm_per_pixel,changed_pixels,sem,clean,mask";

void trimLineEnding(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
}

std::array<std::string, 11> rowFields(const std::string& line) {
    std::istringstream input(line);
    std::array<std::string, 11> fields;
    for (auto& field : fields)
        if (!std::getline(input, field, ',') || field.empty())
            throw std::runtime_error("expected 11 nonempty SEMSynth CSV fields");
    if (input.peek() != EOF || line.back() == ',')
        throw std::runtime_error("too many SEMSynth CSV fields");
    return fields;
}

int parseInteger(std::string_view value) {
    int number{};
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::runtime_error("invalid SEMSynth CSV integer: " + std::string(value));
    return number;
}

int pixels(int lower, int upper, unsigned scale) {
    const auto span = std::int64_t(upper) - lower;
    if (span <= 0 || span % scale != 0 || span / scale > std::numeric_limits<int>::max())
        throw std::runtime_error("invalid SEMSynth patch bounds or scale");
    return static_cast<int>(span / scale);
}
void appendDataset(const std::filesystem::path& dataset, const nlohmann::json& cfg,
                   const nlohmann::json& spec, double dbu, std::string_view prefix,
                   std::vector<Patch>& patches) {
    using namespace detail;
    const auto layer = layerFrom({cfg.at("layer"), cfg.at("datatype")});
    const auto scale = cfg.at("dbu_per_pixel").get<std::int64_t>();
    if (scale <= 0 || scale > std::numeric_limits<unsigned>::max())
        throw std::runtime_error("invalid SEMSynth dbu_per_pixel");

    const auto& imaging = cfg.at("imaging");
    const auto background = imaging.at("background").get<double>();
    const auto contrast = imaging.at("material_contrast").get<double>();
    if (!std::isfinite(background) || !std::isfinite(contrast) ||
        background < 0 || background > 255 || std::abs(contrast) > 255)
        throw std::runtime_error("invalid SEMSynth imaging calibration");
    const double material = std::clamp(background + contrast, 0.0, 255.0);
    const double effectiveContrast = std::abs(material - background);
    const double minimumDelta = spec.value("paired_min_delta", std::max(4.0, 0.10 * effectiveContrast));
    if (!std::isfinite(minimumDelta) || minimumDelta <= 0 || minimumDelta > 255 || effectiveContrast < 1)
        throw std::runtime_error("SEMSynth needs visible material contrast and a positive paired_min_delta");
    const auto nmPerPixel = dbu * 1e9 * scale;

    std::ifstream input(dataset / "manifest.csv");
    if (!input) throw std::runtime_error("missing SEMSynth manifest.csv (dataset may be incomplete)");
    std::string line;
    std::getline(input, line);
    trimLineEnding(line);
    if (line != columns) throw std::runtime_error("unrecognized SEMSynth manifest.csv header");
    const auto firstPatch = patches.size();
    while (std::getline(input, line)) {
        trimLineEnding(line);
        try {
            const auto row = rowFields(line);
            const auto col = parseInteger(row[0]);
            const auto gridRow = parseInteger(row[1]);
            if (col < 0 || gridRow < 0) throw std::runtime_error("negative SEMSynth grid position");
            const int left = parseInteger(row[2]), bottom = parseInteger(row[3]);
            const int right = parseInteger(row[4]), top = parseInteger(row[5]);
            const cv::Size extent(pixels(left, right, scale), pixels(bottom, top, scale));
            std::size_t consumed = 0;
            const auto recordedScale = std::stod(row[6], &consumed);
            if (consumed != row[6].size() || !std::isfinite(recordedScale) ||
                std::abs(recordedScale - nmPerPixel) > 1e-6 * nmPerPixel)
                throw std::runtime_error("SEMSynth pixel scale disagrees with the original GDS database unit");

            Patch patch;
            const auto gridId = std::to_string(col) + "_" + std::to_string(gridRow);
            patch.id = std::string(prefix) + gridId;
            patch.layer = layer;
            patch.bright = contrast > 0;
            const auto name = gridId + ".png";
            if (row[8] != "sem/" + name || row[9] != "clean/" + name)
                throw std::runtime_error("SEMSynth patch image paths do not match the grid position");
            patch.load = imageLoader(dataset / row[8]);
            const double step = scale;
            patch.pairedReference = PairedReference{imageLoader(dataset / row[9]),
                Affine{cv::Matx23d{step, 0, double(left), 0, -step, double(top)}},
                extent, (background + material) / 2, minimumDelta};
            patches.push_back(std::move(patch));
        } catch (const std::exception& e) {
            throw std::runtime_error("SEMSynth manifest.csv line " + std::to_string(patches.size() - firstPatch + 2)
                                     + ": " + e.what());
        }
    }
    if (input.bad()) throw std::runtime_error("SEMSynth manifest.csv read failed");
    if (patches.size() == firstPatch) throw std::runtime_error("SEMSynth dataset contains no patches");
}

void checkSchema(const nlohmann::json& spec) {
    if (spec.value("schema_version", 1) != 1)
        throw std::runtime_error("unsupported settings schema version");
}
}

Report runSemSynthJob(const std::filesystem::path& originalGds,
                      const std::filesystem::path& dataset,
                      const std::filesystem::path& settings, const Exports& exports) {
    using namespace detail;
    const auto cfg = readJson(dataset / "config.json");
    const auto spec = settings.empty() ? nlohmann::json::object() : readJson(settings);
    checkSchema(spec);
    const auto layout = Layout::readGds(originalGds, cfg.at("top_cell").get<std::string>());
    std::vector<Patch> patches;
    appendDataset(dataset, cfg, spec, layout.databaseUnitMeters(), {}, patches);
    return finishJob(layout, patches, readConnectivity(spec, settings.parent_path()), readOptions(spec), exports);
}

Report runSemSynthBatch(const std::filesystem::path& originalGds,
                        const std::filesystem::path& manifest, const Exports& exports) {
    using namespace detail;
    const auto spec = readJson(manifest);
    checkSchema(spec);
    const auto& entries = spec.at("datasets");
    if (!entries.is_array() || entries.empty())
        throw std::runtime_error("datasets must be a nonempty array of SEMSynth directories");

    std::vector<Patch> patches;
    std::set<std::filesystem::path> seen;
    std::optional<Layout> layout;
    std::string top;
    for (const auto& entry : entries) {
        const auto dataset = manifest.parent_path() / entry.get<std::string>();
        try {
            if (!seen.insert(std::filesystem::canonical(dataset)).second)
                throw std::runtime_error("duplicate dataset");
            const auto cfg = readJson(dataset / "config.json");
            const auto root = cfg.at("top_cell").get<std::string>();
            if (!layout) {
                top = root;
                layout = Layout::readGds(originalGds, top);
            } else if (root != top) {
                throw std::runtime_error("datasets must use the same GDS top cell");
            }
            const auto prefix = std::to_string(seen.size()) + ":" + dataset.filename().string() + "/";
            appendDataset(dataset, cfg, spec, layout->databaseUnitMeters(), prefix, patches);
        } catch (const std::exception& e) {
            throw std::runtime_error(dataset.string() + ": " + e.what());
        }
    }
    return finishJob(*layout, patches, readConnectivity(spec, manifest.parent_path()), readOptions(spec), exports);
}
}
