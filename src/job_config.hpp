#pragma once

#include "geotrace/geotrace.hpp"
#include <nlohmann/json.hpp>

namespace geotrace::detail {
nlohmann::json readJson(const std::filesystem::path&);
Layer layerFrom(const nlohmann::json&);
std::function<cv::Mat()> imageLoader(std::filesystem::path);
Options readOptions(const nlohmann::json&);
Connectivity readConnectivity(const nlohmann::json&, const std::filesystem::path&);
}
