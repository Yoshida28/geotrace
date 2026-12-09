#include "geotrace/geotrace.hpp"

#include <opencv2/core.hpp>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    const auto mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view{};
    if (mode.empty() || mode == "--help") {
        std::cerr << "Usage: geotrace job.json [EXPORT OPTIONS]\n"
                  << "       geotrace --semsynth ORIGINAL.gds DATASET_DIR [SETTINGS.json] [EXPORT OPTIONS]\n"
                  << "       geotrace --semsynth-batch ORIGINAL.gds BATCH.json [EXPORT OPTIONS]\n"
                  << "Export options: --marked-gds NEW.gds --images NEW_DIR --no-json\n";
        return mode == "--help" ? 0 : 2;
    }
    try {
        const bool batch = mode == "--semsynth-batch";
        const bool semsynth = mode == "--semsynth";
        geotrace::Exports exports;
        bool json = true;
        std::vector<std::filesystem::path> inputs;
        for (int i = batch || semsynth ? 2 : 1; i < argc; ++i) {
            const std::string_view argument = argv[i];
            if (argument == "--no-json") {
                json = false;
            } else if (argument == "--marked-gds" || argument == "--images") {
                auto& path = argument == "--images" ? exports.images : exports.markedGds;
                if (!path.empty() || ++i >= argc || std::string_view(argv[i]).starts_with("--"))
                    throw std::invalid_argument("expected one path for " + std::string(argument));
                path = argv[i];
            } else if (argument.starts_with("--")) {
                throw std::invalid_argument("unknown option " + std::string(argument));
            } else {
                inputs.emplace_back(argv[i]);
            }
        }
        const auto count = inputs.size();
        if ((batch && count != 2) || (semsynth && count != 2 && count != 3) ||
            (!batch && !semsynth && count != 1))
            throw std::invalid_argument("incorrect input paths, see --help");
        if (!json && exports.images.empty() && exports.markedGds.empty())
            throw std::invalid_argument("select an export when using --no-json");

        cv::setNumThreads(1);
        const auto report = batch ? geotrace::runSemSynthBatch(inputs[0], inputs[1], exports)
            : semsynth ? geotrace::runSemSynthJob(inputs[0], inputs[1], count == 3 ? inputs[2] : "", exports)
            : geotrace::runJob(inputs[0], exports);
        if (json) std::cout << geotrace::toJson(report);
        else if (report.markerLayer) std::cerr << "GDS marker layer: " << *report.markerLayer << '\n';
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "geotrace: " << error.what() << '\n';
        return 1;
    }
}
