#include "geotrace/geotrace.hpp"

#include <nlohmann/json.hpp>
#include <cmath>

namespace geotrace {
namespace {
using Json = nlohmann::json;
Json layerJson(Layer layer) { return Json::array({layer.number, layer.datatype}); }
}

std::string toJson(const Report& report) {
    Json result{{"schema_version", 1}, {"coordinate_system", "gds_database_units"},
                {"database_unit_meters", report.databaseUnitMeters},
                {"registrations", Json::array()}, {"defects", Json::array()}};
    if(report.electricalVerificationComplete) result["electrical_verification_complete"]=*report.electricalVerificationComplete;
    if (report.markerLayer) result["marked_gds_layer"] = *report.markerLayer;
    for (const auto& [patch, r] : report.registrations) {
        const auto& m = r.pixelToDbu.matrix;
        result["registrations"].push_back({
            {"patch", patch}, {"source", r.fromMetadata ? "metadata" : "estimated"}, {"pixel_to_dbu", {{m(0,0), m(0,1), m(0,2)}, {m(1,0), m(1,1), m(1,2)}}},
            {"rms_dbu", r.rmsDbu}, {"inliers", r.inliers}, {"inlier_fraction", r.inlierFraction}});
        if (r.pairedDisplacement) {
            auto& entry = result["registrations"].back();
            entry["paired_displacement_px"] = {r.pairedDisplacement->x, r.pairedDisplacement->y};
            entry["paired_differential_blur_px"] = r.pairedBlur;
            entry["paired_fit_improvement"] = r.pairedFitImprovement;
            entry["paired_fit_ambiguous"] = r.pairedFitAmbiguous;
            entry["paired_noise_to_contrast"] = r.pairedNoiseRatio;
            entry["paired_search_score"] = r.pairedSearchScore;
            entry["paired_search_applied"] = r.pairedSearchApplied;
            entry["paired_psf_border_uncertainty_px"] = int(std::ceil(3*std::abs(r.pairedBlur)));
            if(r.pairedReferenceToObserved) {
                const auto& m=*r.pairedReferenceToObserved;
                entry["paired_reference_to_observed"]={{m(0,0),m(0,1),m(0,2)},{m(1,0),m(1,1),m(1,2)}};
                entry["paired_input_unverified"]=r.pairedInputUnverified;
            }
            entry["measurement_status"] = r.pairedInputUnverified || r.pairedFitAmbiguous || r.pairedNoiseRatio>.18 || std::abs(r.pairedBlur)>2.5
                ? "review_required" : "inspected";
            entry["valid_core_px"] = {r.core.x,r.core.y,r.core.width,r.core.height};
        }
    }
    for (const auto& d : report.defects) {
        Json rings = Json::array(), layers = Json::array();
        for (const auto& path : d.geometry) {
            Json points = Json::array();
            for (auto p : path) points.push_back(Json::array({p.x, p.y}));
            rings.push_back(std::move(points));
        }
        for (auto layer : d.layers) layers.push_back(layerJson(layer));
        const auto& r = d.bounds;
        result["defects"].push_back({{"kind", d.kind}, {"layers", std::move(layers)},
            {"nets", d.nets}, {"geometry_dbu", std::move(rings)},
            {"bounds_dbu", {r.left, r.top, r.right, r.bottom}}, {"area_dbu2", d.areaDbu2},
            {"confidence", d.confidence}, {"electrical", d.electrical}, {"coverage_edge", d.coverageEdge}});
    }
    result["connectivity_changes"] = Json::array();
    for (const auto& change : report.connectivityChanges)
        result["connectivity_changes"].push_back({{"kind", change.kind}, {"nets", change.nets},
                                                  {"terminal_groups", change.terminalGroups}});
    return result.dump(2) + "\n";
}

}
