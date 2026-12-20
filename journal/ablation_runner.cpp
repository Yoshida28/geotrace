#include <geotrace/geotrace.hpp>
#include <nlohmann/json.hpp>
#include <chrono>
#include <iostream>
#include <string>

// Keep CLI-equivalent inspections in one process to amortize dynamic library startup.
int main() {
    using Json = nlohmann::json;
    cv::setNumThreads(1);
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto input = Json::parse(line);
            const auto started = std::chrono::steady_clock::now();
            const auto report = geotrace::runSemSynthJob(input.at("gds").get<std::string>(),
                input.at("dataset").get<std::string>(), input.at("settings").get<std::string>());
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
            auto output = Json::parse(geotrace::toJson(report));
            output["runtime_ms"] = elapsed;
            std::cout << output.dump() << std::endl;
        } catch (const std::exception& error) {
            std::cout << Json{{"error", error.what()}}.dump() << std::endl;
        }
    }
}
