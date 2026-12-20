#pragma once

#include <clipper2/clipper.h>
#include <opencv2/core.hpp>

#include <compare>
#include <filesystem>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace geotrace {
using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;
using Clipper2Lib::Rect64;

struct Layer {
    unsigned number{}, datatype{};
    auto operator<=>(const Layer&) const = default;
};
using LayerGeometry = std::map<Layer, Paths64>;

// Geometry uses the GDSII database grid. Affines map pixel edges to that grid.
struct Affine {
    cv::Matx23d matrix{1, 0, 0, 0, 1, 0};
    cv::Point2d operator()(cv::Point2d point) const;
};
struct Landmark {
    cv::Point2d pixel, dbu;
};
struct Registration {
    Affine pixelToDbu;
    double rmsDbu{}, inlierFraction{1};
    int inliers{};
    bool fromMetadata{};
    cv::Rect core;
    std::optional<cv::Point2d> pairedDisplacement; // Observed coordinates minus reference coordinates.
    double pairedBlur{}, pairedFitImprovement{}, pairedNoiseRatio{}, pairedSearchScore{};
    bool pairedFitAmbiguous{}, pairedSearchApplied{}, pairedInputUnverified{};
    std::optional<cv::Matx23d> pairedReferenceToObserved;
};
struct RegistrationLimits {
    double maxErrorDbu{2};
    double minInlierFraction{0.65};
};
Registration fitRegistration(const std::vector<Landmark>& points, RegistrationLimits limits = {});
Registration matchRegistration(const cv::Mat& sem, const cv::Mat& guide,
                               Affine guideToDbu, RegistrationLimits limits = {});

struct Report;

class Layout {
public:
    static Layout readGds(const std::filesystem::path&, std::string_view top = {});
    double databaseUnitMeters() const;
    double userUnitMeters() const;
    Rect64 bounds() const;
    std::vector<Layer> layers() const;
    unsigned writeMarkedGds(const std::filesystem::path& output, const Report&) const;
    LayerGeometry query(Rect64 roi, const std::vector<Layer>& layers) const;
private:
    struct Data;
    explicit Layout(std::shared_ptr<const Data> data);
    std::shared_ptr<const Data> data_;
};

struct Netlist {
    std::map<std::string, std::vector<std::string>> terminalsByNet;
    std::string netOf(std::string_view terminal) const;
};
Netlist readSpice(std::istream&);
struct Anchor {
    std::string terminal;
    Layer layer;
    Point64 point;
};
struct Contact {
    Layer cut, first, second;
};
struct Connectivity {
    Netlist netlist;
    std::vector<Anchor> anchors;
    std::vector<Layer> conductors;
    std::vector<Contact> contacts;
    bool completeCoverage{};
};

// Co-registered SEM reference with a known pixel-to-DBU calibration.
struct PairedReference {
    std::function<cv::Mat()> load;
    Affine pixelToDbu;
    cv::Size extent;
    double threshold{}, minimumDelta{};
};
struct Patch {
    std::string id;
    Layer layer;
    std::function<cv::Mat()> load;
    std::vector<Landmark> landmarks;
    std::function<cv::Mat()> loadGuide;
    Affine guideToDbu;
    cv::Rect core;  // Optional owned rectangle. Pixels outside it provide image context.
    bool bright{true};
    std::optional<PairedReference> pairedReference;
};
struct Options {
    int threads{1};
    int tileSize{512};
    int minTileSize{64};
    std::size_t maxShapesPerTile{512};
    int halo{8};
    double minAreaDbu2{4};
    std::int64_t toleranceDbu{1};
    std::int64_t spacingDbu{4};
    RegistrationLimits registration;
    double pairedSeedSigma{0};  // Zero selects the original paired method.
    double pairedAddedPeakFraction{0};  // Optional relative boundary cutoff for added material.
    double pairedGrowSigma{0};  // Zero uses the seed threshold without region growing.
    double pairedV3SearchSigma{7}; // Minimum whitened forward-search evidence.
    int pairedV3Stage{0}; // 0: V2; 1: acquisition matching; 2: coherent evidence; 3: contour refinement; 4: degraded-image forward search; 5: direct model fit experiment.
    int pairedBridgeRadius{0};  // Optional bridge contact neighborhood in pixels.
};

struct Defect {
    std::string kind;
    std::vector<Layer> layers;
    std::vector<std::string> nets;
    Paths64 geometry;
    Rect64 bounds{};
    double areaDbu2{}, confidence{};
    bool electrical{};
    bool coverageEdge{};
};
struct ConnectivityChange {
    std::string kind;
    std::vector<std::string> nets;
    std::vector<std::vector<std::string>> terminalGroups;
};
struct Report {
    double databaseUnitMeters{};
    std::vector<std::pair<std::string, Registration>> registrations;
    std::vector<Defect> defects;
    std::vector<ConnectivityChange> connectivityChanges;
    std::optional<unsigned> markerLayer;
    std::optional<bool> electricalVerificationComplete;
};
using QueryGeometry = std::function<LayerGeometry(Rect64, const std::vector<Layer>&)>;
Report analyze(double databaseUnitMeters, const QueryGeometry&, const std::vector<Patch>&,
               const Connectivity& = {}, const Options& = {});
Report analyze(const Layout&, const std::vector<Patch>&, const Connectivity& = {},
               const Options& = {});
std::string toJson(const Report&);
struct Exports {
    std::filesystem::path markedGds;
    std::filesystem::path images;
};
Report runJob(const std::filesystem::path& manifest, const Exports& = {});
Report runSemSynthJob(const std::filesystem::path& originalGds,
                      const std::filesystem::path& dataset,
                      const std::filesystem::path& settings = {}, const Exports& = {});
Report runSemSynthBatch(const std::filesystem::path& originalGds,
                        const std::filesystem::path& manifest, const Exports& = {});
}
