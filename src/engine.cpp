#include "internal.hpp"

#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <set>
#include <stdexcept>
#include <tuple>

namespace geotrace {
namespace {
using namespace detail;
void append(Paths64& a, Paths64 b) {
    a.insert(a.end(), std::make_move_iterator(b.begin()), std::make_move_iterator(b.end()));
}
// Binary reduction keeps each polygon in at most one live level and avoids re-unioning
// the entire accumulated layout every time a new patch is read.
class Reduction {
    std::vector<Paths64> levels;
public:
    void add(Paths64 shapes) {
        if (shapes.empty()) return;
        for (auto& level : levels) {
            if (level.empty()) { level = std::move(shapes); return; }
            append(shapes, std::move(level));
            level.clear();
            shapes = unite(shapes);
            if (shapes.empty()) return;
        }
        levels.push_back(std::move(shapes));
    }
    Paths64 finish() {
        Paths64 all;
        for (auto& level : levels) append(all, std::move(level));
        levels.clear();
        return unite(all);
    }
};
cv::Mat nominalOccupancy(const Paths64& paths, const Affine& affine, cv::Rect context, int samples) {
    const auto& m=affine.matrix;
    const auto inverse=cv::Matx22d(m(0,0),m(0,1),m(1,0),m(1,1)).inv();
    std::vector<std::vector<cv::Point2d>> rings;
    for(const auto& path:paths) {
        auto& ring=rings.emplace_back();
        for(auto point:path) {
            const auto pixel=inverse*cv::Vec2d(point.x-m(0,2),point.y-m(1,2));
            ring.emplace_back(pixel[0]-context.x,pixel[1]-context.y);
        }
    }
    cv::Mat mask(context.size(),CV_32F,cv::Scalar(0));
    std::vector<double> crossings;
    for(int row=0;row<mask.rows*samples;++row) {
        crossings.clear();
        const double y=(row+.5)/samples;
        for(const auto& ring:rings) {
            if(ring.empty()) continue;
            auto a=ring.back();
            for(auto b:ring) {
                if((a.y>y)!=(b.y>y)) crossings.push_back(a.x+(y-a.y)*(b.x-a.x)/(b.y-a.y));
                a=b;
            }
        }
        std::ranges::sort(crossings);
        for(std::size_t i=1;i<crossings.size();i+=2) {
            const int start=int(std::clamp(std::ceil(crossings[i-1]*samples-.5),0.,double(mask.cols)*samples));
            const int end=int(std::clamp(std::ceil(crossings[i]*samples-.5),0.,double(mask.cols)*samples));
            for(int col=start;col<end;++col)
                mask.at<float>(row/samples,col/samples)+=1.f/(samples*samples);
        }
    }
    return mask;
}
struct LayerWork {
    Reduction design, sem;
    Paths64 coverage;
    double quality{1};
};
}

Report analyze(double dbu, const QueryGeometry& query, const std::vector<Patch>& patches,
               const Connectivity& connectivity, const Options& options) {
    if (!std::isfinite(dbu) || dbu <= 0 || !query || patches.empty() ||
        options.threads < 1 || options.tileSize < 2 || options.minTileSize < 1 ||
        options.minTileSize > options.tileSize || options.maxShapesPerTile == 0 ||
        options.halo < 0 || options.spacingDbu < 0 || options.spacingDbu > 1000000 || options.toleranceDbu < 0 || options.toleranceDbu > 1000000 ||
        !std::isfinite(options.pairedSeedSigma) || options.pairedSeedSigma < 0 ||
        !std::isfinite(options.pairedGrowSigma) || options.pairedGrowSigma < 0 ||
        options.pairedGrowSigma > options.pairedSeedSigma ||
        !std::isfinite(options.pairedAddedPeakFraction) || options.pairedAddedPeakFraction < 0 ||
        options.pairedAddedPeakFraction >= 1 ||
        !std::isfinite(options.pairedV3SearchSigma) || options.pairedV3SearchSigma < 3 || options.pairedV3SearchSigma > 30 ||
        options.pairedV3Stage < 0 || options.pairedV3Stage > 6 ||
        (options.pairedV3Stage > 0 && options.pairedSeedSigma <= 0) ||
        options.pairedBridgeRadius < 0 || options.pairedBridgeRadius > 4 ||
        !std::isfinite(options.minAreaDbu2) || options.minAreaDbu2 <= 0 ||
        !std::isfinite(options.registration.maxErrorDbu) || options.registration.maxErrorDbu <= 0)
        throw std::runtime_error("invalid analysis options, units or input");

    std::set<std::string> ids;
    const auto serial = options.threads == 1;
    oneapi::tbb::task_arena arena(options.threads);
    const auto parallel = [&](std::size_t n, const auto& task) {
        if (serial || n == 1) {
            for (std::size_t i = 0; i < n; ++i) task(i);
        } else {
            arena.execute([&] { oneapi::tbb::parallel_for(std::size_t{}, n, task); });
        }
    };
    Report report;
    report.databaseUnitMeters = dbu;
    std::map<Layer, LayerWork> work;
    for (const auto& patch : patches) {
        const auto& pair = patch.pairedReference;
        const int registrationSources = int(!patch.landmarks.empty()) + int(bool(patch.loadGuide))
                                        + int(pair.has_value());
        if (patch.id.empty() || !ids.insert(patch.id).second || !patch.load || registrationSources != 1)
            throw std::runtime_error("patch requires a unique id, SEM image and one registration source");

        try {
            const auto image = patch.load();
            if (image.empty()) throw std::runtime_error("could not read SEM image");
            const cv::Rect extent(0, 0, image.cols, image.rows);
            const auto r = patch.core;
            const bool whole = r == cv::Rect{};
            if (!whole && (r.x < 0 || r.y < 0 || r.width <= 0 || r.height <= 0 ||
                          r.x > image.cols || r.y > image.rows ||
                          r.width > image.cols - r.x || r.height > image.rows - r.y))
                throw std::runtime_error("patch core is outside the image");
            auto core = whole ? extent : r;
            PairedMatch matched;
            auto registration = [&]() -> Registration {
                if (pair) {
                    validateAffine(pair->pixelToDbu);
                    if (!pair->load || image.size() != pair->extent ||
                        !std::isfinite(pair->threshold) || pair->threshold < 0 || pair->threshold > 255 ||
                        !std::isfinite(pair->minimumDelta) || pair->minimumDelta <= 0 || pair->minimumDelta > 255)
                        throw std::runtime_error("paired SEM dimensions or calibration disagree with metadata");
                    return {pair->pixelToDbu, 0, 1, 0, true, {}};
                }
                return patch.landmarks.empty()
                    ? matchRegistration(image, patch.loadGuide(), patch.guideToDbu, options.registration)
                    : fitRegistration(patch.landmarks, options.registration);
            }();
            if (pair && options.pairedV3Stage > 0) {
                const auto reference = pair->load();
                if (reference.size() != pair->extent)
                    throw std::runtime_error("clean SEM dimensions disagree with metadata");
                matched = matchPair(image, reference, options.pairedV3Stage>=6);
                core &= matched.valid;
                registration.pairedDisplacement = matched.displacement;
                registration.pairedBlur = matched.blur;
                registration.pairedFitImprovement = matched.improvement;
                registration.pairedFitAmbiguous = matched.ambiguous;
                registration.pairedInputUnverified = matched.inputUnverified;
                if(options.pairedV3Stage>=6) registration.pairedReferenceToObserved=matched.referenceToObserved;
            }
            registration.core = core;
            report.registrations.emplace_back(patch.id, registration);
            if (core.empty() || matched.inputUnverified) continue;
            const auto& affine = registration.pixelToDbu;
            Paths64 patchFootprint{footprint(affine, core)};
            if (area(patchFootprint) == 0) throw std::runtime_error("patch is smaller than the DBU grid");
            auto& layer = work[patch.layer];
            auto owned = subtract(patchFootprint, layer.coverage);
            if (owned.empty()) continue;
            auto layers = query(Clipper2Lib::GetBounds(owned), {patch.layer});
            auto& design = layers[patch.layer];
            const auto tiles = partition(core, design, affine, options);
            const auto halo = options.halo;
            const cv::Point begin = core.tl() - cv::Point(std::min(halo, core.x), std::min(halo, core.y));
            const cv::Point end = core.br() + cv::Point(std::min(halo, extent.width - core.br().x),
                                                      std::min(halo, extent.height - core.br().y));
            const cv::Rect context(begin, end);
            auto expectedPatch = intersect(unite(design), owned);
            const auto traceMask = [&](const cv::Mat& mask) -> Paths64 {
                if (mask.empty()) return {};
                std::vector<Paths64> slices(tiles.size());
                parallel(tiles.size(), [&](std::size_t i) { slices[i] = trace(mask, tiles[i] - begin); });
                Reduction segments;
                for (auto& slice : slices) segments.add(std::move(slice));
                return intersect(mapPixels(segments.finish(), affine, begin), owned);
            };

            if (pair) {
                const auto clean = matched.reference.empty() ? pair->load() : matched.reference;
                const auto& measured = matched.observed.empty() ? image : matched.observed;
                if (clean.size() != pair->extent)
                    throw std::runtime_error("clean SEM dimensions disagree with metadata");
                const auto occupancy = options.pairedV3Stage >= 2
                    ? nominalOccupancy(unite(design),affine,context,options.pairedV3Stage>=3 ? 4 : 1) : cv::Mat{};
                const auto changes = options.pairedSeedSigma > 0
                    ? segmentAdaptivePair(measured(context), clean(context), patch.bright,
                                          options.pairedSeedSigma, options.pairedGrowSigma, options.pairedAddedPeakFraction, pair->threshold, options.pairedBridgeRadius,
                                          options.pairedV3Stage, matched.blur, occupancy, options.pairedV3SearchSigma)
                    : segmentPair(measured(context), clean(context), patch.bright,
                                  pair->threshold, pair->minimumDelta);
                if (options.pairedV3Stage>0) {
                    auto& quality=report.registrations.back().second;
                    quality.pairedNoiseRatio=changes.noiseRatio;
                    quality.pairedSearchScore=changes.searchScore;
                    quality.pairedSearchApplied=changes.searchApplied;
                    if(options.pairedV3Stage>=6 && (context.width>144 || context.height>144) &&
                       (changes.searchApplied || matched.blur!=0 || changes.noiseRatio>.04))
                        quality.pairedFitAmbiguous=true;
                }
                if (changes.removed.empty() && changes.added.empty()) {
                    layer.sem.add(expectedPatch);
                } else {
                    auto observedPatch = subtract(expectedPatch, traceMask(changes.removed));
                    append(observedPatch, traceMask(changes.added));
                    layer.sem.add(unite(observedPatch));
                }
            } else {
                layer.sem.add(traceMask(segment(image(context), patch.bright, halo)));
            }
            layer.design.add(std::move(expectedPatch));
            append(layer.coverage, std::move(owned));
            layer.coverage = unite(layer.coverage);
            layer.quality = std::min(layer.quality, registration.inlierFraction /
                      (1 + registration.rmsDbu / options.registration.maxErrorDbu));
        } catch (const std::exception& error) {
            throw std::runtime_error("patch " + patch.id + ": " + error.what());
        }
    }

    std::vector<Layer> layerIds;
    LayerGeometry expected, observed, coverage;
    std::vector<double> quality;
    for (auto& [id, data] : work) {
        layerIds.push_back(id);
        expected.emplace(id, data.design.finish());
        observed.emplace(id, data.sem.finish());
        coverage.emplace(id, std::move(data.coverage));
        quality.push_back(data.quality);
    }
    std::vector<std::vector<Defect>> events(layerIds.size());
    parallel(layerIds.size(), [&](std::size_t i) {
        const auto layer = layerIds[i];
        classify(layer, std::as_const(expected).at(layer), std::as_const(observed).at(layer),
                 std::as_const(coverage).at(layer), options, quality[i], events[i]);
    });
    for (auto& list : events)
        report.defects.insert(report.defects.end(), std::make_move_iterator(list.begin()),
                              std::make_move_iterator(list.end()));

    const bool uncertain=options.pairedV3Stage>0 && std::ranges::any_of(report.registrations,[](const auto& entry) {
        const auto& r=entry.second;
        return r.pairedDisplacement && (r.pairedInputUnverified || r.pairedFitAmbiguous || r.pairedNoiseRatio>.18 ||
               std::abs(r.pairedBlur)>2.5 || cv::norm(*r.pairedDisplacement)>0);
    });
    if(options.pairedV3Stage>=6 && !connectivity.anchors.empty()) {
        bool complete=connectivity.completeCoverage && !uncertain;
        for(const auto& layer:connectivity.conductors) complete &= coverage.contains(layer);
        for(const auto& contact:connectivity.contacts) complete &= coverage.contains(contact.cut);
        report.electricalVerificationComplete=complete;
    }
    if (uncertain && connectivity.completeCoverage) {
        auto limited=connectivity;
        limited.completeCoverage=false;
        verify(limited,expected,observed,coverage,report);
    } else {
        verify(connectivity,expected,observed,coverage,report);
    }
    std::ranges::stable_sort(report.defects, [](const auto& a, const auto& b) {
        return std::tie(a.layers, a.bounds.left, a.bounds.top, a.bounds.right, a.bounds.bottom, a.kind, a.nets)
             < std::tie(b.layers, b.bounds.left, b.bounds.top, b.bounds.right, b.bounds.bottom, b.kind, b.nets);
    });
    return report;
}

Report analyze(const Layout& layout, const std::vector<Patch>& patches,
               const Connectivity& connectivity, const Options& options) {
    return analyze(layout.databaseUnitMeters(), [&](Rect64 window, const std::vector<Layer>& layers) {
        return layout.query(window, layers);
    }, patches, connectivity, options);
}
}
