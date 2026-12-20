#pragma once
#include "geotrace/geotrace.hpp"

namespace geotrace::detail {
constexpr double coordinateLimit = 1e12;
Point64 quantize(cv::Point2d);
void validateAffine(const Affine&);
Path64 rectangle(Rect64);
Path64 footprint(const Affine&, cv::Rect);
Paths64 unite(const Paths64&);
Paths64 intersect(const Paths64&, const Paths64&);
Paths64 subtract(const Paths64&, const Paths64&);
Paths64 offset(const Paths64&, double);
std::vector<Paths64> components(const Paths64&);
double area(const Paths64&);

cv::Mat grayscale(const cv::Mat&);
cv::Mat normalize(const cv::Mat&);
cv::Mat gaussianSmooth(const cv::Mat&, double sigma);
cv::Mat segment(const cv::Mat&, bool bright, int halo);
struct PairedMatch {
    cv::Mat observed, reference;
    cv::Point2d displacement{};
    double blur{}, improvement{};
    cv::Rect valid;
    bool ambiguous{}, inputUnverified{};
    cv::Matx23d referenceToObserved{1,0,0,0,1,0};
};
PairedMatch matchPair(const cv::Mat& observed, const cv::Mat& reference, bool production = false);
struct OccupancyChanges {
    cv::Mat removed, added;
    double noiseRatio{}, searchScore{};
    bool searchApplied{};
};
OccupancyChanges segmentPair(const cv::Mat& sem, const cv::Mat& clean, bool bright,
                             double threshold, double minimumDelta);
OccupancyChanges segmentAdaptivePair(const cv::Mat& sem, const cv::Mat& clean, bool bright,
                                     double seedSigma, double growSigma, double addedPeakFraction,
                                     double occupancyThreshold, int bridgeRadius, int v3Stage = 0, double differentialBlur = 0, const cv::Mat& nominalMask = {}, double searchSigma = 7);
OccupancyChanges refineOptics(const cv::Mat& reference, const cv::Mat& residual,
                             const cv::Mat& coverage, double gain, double sigma,
                             const cv::Mat& removed, const cv::Mat& added);
OccupancyChanges searchOptics(const cv::Mat& reference, const cv::Mat& residual,
                             const cv::Mat& coverage, double gain, double noise, double contrast,
                             const cv::Mat& removed, const cv::Mat& added, double threshold, bool directModel=false);
Paths64 trace(const cv::Mat& mask, cv::Rect tile);
Paths64 mapPixels(Paths64, const Affine&, cv::Point origin);
std::vector<cv::Rect> partition(cv::Rect, const Paths64&, const Affine&, const Options&);
void classify(Layer, const Paths64& expected, const Paths64& observed, const Paths64& coverage,
              const Options&, double quality, std::vector<Defect>&);
std::string folded(std::string_view);
Report finishJob(const Layout&, const std::vector<Patch>&, const Connectivity&,
                 const Options&, const Exports&);
void verify(const Connectivity&, const LayerGeometry& expected, const LayerGeometry& observed,
            const LayerGeometry& coverage, Report&);
}
