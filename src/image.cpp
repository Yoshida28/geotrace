#include "internal.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace geotrace::detail {
cv::Mat grayscale(const cv::Mat& image) {
    if (image.empty() || (image.depth() != CV_8U && image.depth() != CV_16U))
        throw std::runtime_error("SEM must be an 8-bit or 16-bit image");
    cv::Mat gray;
    switch (image.channels()) {
        case 1: gray = image; break;
        case 3: cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY); break;
        case 4: cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY); break;
        default: throw std::runtime_error("unsupported SEM channel count");
    }
    if (gray.depth() == CV_8U) return gray;
    cv::Mat result;
    gray.convertTo(result, CV_8U, 1.0 / 257.0);
    return result;
}

cv::Mat normalize(const cv::Mat& image) {
    cv::Mat normalized;
    cv::normalize(grayscale(image), normalized, 0, 255, cv::NORM_MINMAX);
    return normalized;
}

cv::Mat segment(const cv::Mat& image, bool bright, int halo) {
    const auto gray = grayscale(image);
    cv::Mat filtered;
    if (halo > 0) cv::GaussianBlur(gray, filtered, {3, 3}, 0.65);
    else filtered = gray;
    cv::Mat foreground;
    const int polarity = bright ? cv::THRESH_BINARY : cv::THRESH_BINARY_INV;
    const double threshold = cv::threshold(filtered, foreground, 0, 255, polarity | cv::THRESH_OTSU);
    // A low-contrast patch can contain only one class. Preserve its absolute intensity.
    cv::Mat high = filtered > threshold;
    cv::Mat low = ~high;
    if (cv::countNonZero(high) == 0 || cv::countNonZero(low) == 0 ||
        cv::mean(filtered, high)[0] - cv::mean(filtered, low)[0] < 12) {
        cv::threshold(filtered, foreground, 127, 255, polarity);
    }
    return foreground;
}

OccupancyChanges segmentPair(const cv::Mat& sem, const cv::Mat& clean, bool bright,
                             double threshold, double minimumDelta) {
    const auto before = grayscale(clean);
    const auto after = grayscale(sem);
    if (cv::norm(before, after, cv::NORM_INF) == 0) return {};

    const int polarity = bright ? cv::THRESH_BINARY : cv::THRESH_BINARY_INV;
    cv::Mat nominal, measured;
    cv::threshold(before, nominal, threshold, 255, polarity);
    cv::threshold(after, measured, threshold, 255, polarity);

    const auto changed = [minimumDelta](const cv::Mat& low, const cv::Mat& high,
                                        const cv::Mat& from, const cv::Mat& to) {
        cv::Mat delta;
        cv::subtract(high, low, delta);
        cv::Mat mask = (delta >= std::ceil(minimumDelta)) & from & ~to;
        return cv::countNonZero(mask) ? mask : cv::Mat{};
    };
    const auto removed = bright ? changed(after, before, nominal, measured)
                                : changed(before, after, nominal, measured);
    auto added = bright ? changed(before, after, measured, nominal)
                        : changed(after, before, measured, nominal);
    if (!added.empty()) {
        // A blurred contact can already look occupied in the clean image. Extend
        // one pixel where the measured image supports the connection.
        cv::Mat neighborhood, adverse;
        cv::dilate(added, neighborhood, cv::getStructuringElement(cv::MORPH_CROSS, {3, 3}));
        cv::subtract(bright ? before : after, bright ? after : before, adverse);
        added = neighborhood & measured & (adverse < std::ceil(minimumDelta));
    }
    return {removed, added};
}

namespace {
float quantile(const cv::Mat& values, double fraction) {
    std::vector<float> samples;
    samples.reserve(values.total());
    for (int y = 0; y < values.rows; ++y) {
        const auto* row = values.ptr<float>(y);
        samples.insert(samples.end(), row, row + values.cols);
    }
    auto position = samples.begin() + static_cast<std::size_t>(fraction * (samples.size() - 1));
    std::nth_element(samples.begin(), position, samples.end());
    return *position;
}

cv::Mat hysteresis(const cv::Mat& residual, double high, double low, double peakFraction = 0) {
    cv::Mat seeds = residual > high;
    if (!cv::countNonZero(seeds)) return {};
    if (low == high && peakFraction == 0) return seeds;
    cv::Mat labels;
    const int count = cv::connectedComponents(residual > low, labels, 4);
    std::vector<unsigned char> keep(count, 0);
    std::vector<float> peaks(count, 0);
    for (int y = 0; y < labels.rows; ++y)
        for (int x = 0; x < labels.cols; ++x) {
            const int label = labels.at<int>(y, x);
            if (seeds.at<unsigned char>(y, x)) keep[label] = 255;
            if (label) peaks[label] = std::max(peaks[label], residual.at<float>(y, x));
        }
    for (int y = 0; y < labels.rows; ++y)
        for (int x = 0; x < labels.cols; ++x)
            seeds.at<unsigned char>(y, x) = residual.at<float>(y, x) >= peakFraction * peaks[labels.at<int>(y, x)]
                ? keep[labels.at<int>(y, x)] : 0;
    return seeds;
}
} // namespace

cv::Mat gaussianSmooth(const cv::Mat& image, double sigma) {
    if (sigma == 0) return image;
    cv::Mat result;
    cv::GaussianBlur(image, result, {}, sigma);
    return result;
}

OccupancyChanges segmentAdaptivePair(const cv::Mat& sem, const cv::Mat& clean, bool bright,
                                     double seedSigma, double growSigma, double addedPeakFraction,
                                     double occupancyThreshold, int bridgeRadius, int v3Stage, double differentialBlur, const cv::Mat& nominalCoverage, double searchSigma) {
    const cv::Mat nominalMask=nominalCoverage.empty() ? cv::Mat{} : nominalCoverage>=.5;
    const auto before = grayscale(clean);
    const auto after = grayscale(sem);
    if (cv::norm(before, after, cv::NORM_INF) == 0) return {};

    // Smooth only the radiometric fit; preserve the original defect boundaries for detection.
    cv::Mat x, y;
    before.convertTo(x, CV_32F);
    after.convertTo(y, CV_32F);
    cv::GaussianBlur(x, x, {3, 3}, 0.65);
    cv::GaussianBlur(y, y, {3, 3}, 0.65);
    cv::Mat inliers(x.size(), CV_8U, cv::Scalar(255)), residual, magnitude;
    double gain = 1.0;
    for (int iteration = 0; iteration < 3; ++iteration) {
        cv::Scalar mean, deviation;
        cv::meanStdDev(x, mean, deviation, inliers);
        if (cv::countNonZero(inliers) > 2 && deviation[0] >= 2.0) {
            const double covariance = cv::mean(x.mul(y), inliers)[0] - mean[0] * cv::mean(y, inliers)[0];
            gain = std::clamp(covariance / (deviation[0] * deviation[0]), 0.25, 4.0);
        }
        residual = y - gain * x;
        residual -= quantile(residual, 0.5);
        cv::absdiff(residual, cv::Scalar(0), magnitude);
        inliers = magnitude <= std::max(1.0f, quantile(magnitude, 0.8));
    }

    const double contrast = gain * (quantile(x, 0.95) - quantile(x, 0.05));
    before.convertTo(x, CV_32F);
    after.convertTo(y, CV_32F);
    residual = y - gain * x;
    const double offset = quantile(residual, 0.5);
    residual -= offset;
    if(v3Stage>=6) {
        // A robust plane accounts for smooth detector/charging drift without changing geometry.
        cv::Matx33d normal; cv::Vec3d rhs, coefficients{};
        for(int iteration=0;iteration<3;++iteration) {
            normal=cv::Matx33d::zeros();rhs=cv::Vec3d{};
            cv::Mat errors=residual.clone();
            for(int r=0;r<errors.rows;++r) for(int c=0;c<errors.cols;++c)
                errors.at<float>(r,c)-=float(coefficients.dot(cv::Vec3d(1,2.*c/errors.cols-1,2.*r/errors.rows-1)));
            cv::Mat absolute; cv::absdiff(errors,cv::Scalar(0),absolute);
            const double cutoff=std::max(2.,2.5*1.4826*quantile(absolute,.5));
            for(int r=0;r<errors.rows;++r) for(int c=0;c<errors.cols;++c) {
                const cv::Vec3d f(1,2.*c/errors.cols-1,2.*r/errors.rows-1);
                const double w=std::min(1.,cutoff/std::max(.001,std::abs(double(errors.at<float>(r,c)))));
                normal+=w*(f*f.t());rhs+=w*f*residual.at<float>(r,c);
            }
            coefficients=normal.inv(cv::DECOMP_SVD)*rhs;
        }
        if(std::hypot(coefficients[1],coefficients[2])>std::max(3.,.04*contrast))
            for(int r=0;r<residual.rows;++r) for(int c=0;c<residual.cols;++c)
                residual.at<float>(r,c)-=float(coefficients.dot(cv::Vec3d(1,2.*c/residual.cols-1,2.*r/residual.rows-1)));
    }
    cv::absdiff(residual, cv::Scalar(0), magnitude);
    // The contrast-relative floor prevents shared-noise pairs from growing faint halos.
    const double measuredNoise=1.4826*quantile(magnitude,.5);
    const double sigma = std::max({1.0, 0.02 * contrast, measuredNoise});
    if(v3Stage>=6 && (sem.cols>144 || sem.rows>144) && !nominalCoverage.empty() && measuredNoise<.015*contrast && differentialBlur==0) {
        // Bound optical reconstruction to overlapping fields, with disjoint ownership.
        OccupancyChanges combined{cv::Mat::zeros(sem.size(),CV_8U),cv::Mat::zeros(sem.size(),CV_8U)};
        const cv::Rect extent(0,0,sem.cols,sem.rows);
        const int tiles=((sem.cols+95)/96)*((sem.rows+95)/96);
        const double threshold=std::sqrt(searchSigma*searchSigma+2*std::log(double(tiles)));
        for(int y=0;y<sem.rows;y+=96) for(int x=0;x<sem.cols;x+=96) {
            const cv::Rect core=cv::Rect(x,y,96,96)&extent;
            const cv::Rect window=cv::Rect(x-16,y-16,128,128)&extent;
            const auto local=segmentAdaptivePair(sem(window),clean(window),bright,seedSigma,growSigma,addedPeakFraction,occupancyThreshold,bridgeRadius,v3Stage,differentialBlur,nominalCoverage(window),threshold);
            const cv::Rect owned=core-window.tl();
            if(!local.removed.empty()) local.removed(owned).copyTo(combined.removed(core));
            if(!local.added.empty()) local.added(owned).copyTo(combined.added(core));
            combined.noiseRatio=std::max(combined.noiseRatio,local.noiseRatio);
            combined.searchScore=std::max(combined.searchScore,local.searchScore);
            combined.searchApplied|=local.searchApplied;
        }
        return combined;
    }
    const double high = seedSigma * sigma;
    const double low = growSigma > 0 ? growSigma * sigma : high;
    cv::Mat negative = -residual;
    auto added = hysteresis(bright ? residual : negative, high, low, addedPeakFraction);
    auto removed = hysteresis(bright ? negative : residual, high, low);
    if (v3Stage >= 2 && sigma > .25*contrast && sigma > 5 && contrast < 75 && !nominalMask.empty()) {
        // Estimate the filtered noise from the actual residual, including the
        // correlation introduced by registration and PSF matching.
        const auto recover=[&](cv::Mat current, const cv::Mat& signal, const cv::Mat& allowed) {
            for(double width : {.8,1.6}) {
                const auto filtered=gaussianSmooth(signal,width);
                cv::Mat centered=filtered-quantile(filtered,.5), absolute;
                cv::absdiff(centered,cv::Scalar(0),absolute);
                const double noise=std::max({.75,.012*contrast,1.4826*quantile(absolute,.5)});
                const auto regions=hysteresis(centered,5.3*noise,3.5*noise,.62);
                if(regions.empty()) continue;
                cv::Mat labels;
                int count=cv::connectedComponents(regions,labels,4);
                for(int label=1;label<count;++label) {
                    cv::Mat region=labels==label;
                    const int size=cv::countNonZero(region);
                    region &= allowed;
                    if (cv::countNonZero(region) < std::max(2.,.6*size)) continue;
                    // A lower-resolution candidate must not duplicate a native-resolution one.
                    if(!current.empty() && cv::countNonZero(region & current)) continue;
                    if(current.empty()) current=region;
                    else current |= region;
                }
            }
            return current;
        };
        added=recover(added,bright ? residual : negative,~nominalMask);
        removed=recover(removed,bright ? negative : residual,nominalMask);
    }
    if (bridgeRadius > 0 && !added.empty()) {
        const cv::Mat positive = bright ? residual : negative;
        const cv::Mat nominal = bright ? x > occupancyThreshold : x <= occupancyThreshold;
        const double measuredThreshold = gain * occupancyThreshold + offset;
        const cv::Mat measured = bright ? y > measuredThreshold : y <= measuredThreshold;
        cv::Mat nominalLabels, changeLabels;
        cv::connectedComponents(nominal, nominalLabels, 4);
        auto broad = hysteresis(positive, high, low);
        if (v3Stage >= 2 && sigma > .25*contrast && sigma > 5 && contrast < 75) {
            if (broad.empty()) broad=added;
            else broad |= added;
        }
        const int count = cv::connectedComponents(broad, changeLabels, 4);
        const auto kernel = cv::getStructuringElement(cv::MORPH_CROSS, {2*bridgeRadius+1, 2*bridgeRadius+1});
        const auto cross = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
        for (int label = 1; label < count; ++label) {
            cv::Mat region = changeLabels == label, neighborhood;
            if (!cv::countNonZero(region & added)) continue;
            cv::dilate(region, neighborhood, kernel);
            int contact = 0;
            bool bridge = false;
            for (int row = 0; row < nominal.rows && !bridge; ++row)
                for (int col = 0; col < nominal.cols; ++col) {
                    const int wire = nominalLabels.at<int>(row, col);
                    if (!wire || !neighborhood.at<unsigned char>(row, col)) continue;
                    if (contact && wire != contact) { bridge = true; break; }
                    contact = wire;
                }
            if (!bridge) continue;
            // Occupancy restores weak junction pixels where two nominal conductors meet.
            cv::Mat core = region & measured & ~nominal;
            if (!cv::countNonZero(core)) continue;
            cv::Mat extension;
            cv::dilate(core, extension, cross);
            added &= ~region;
            added |= extension & measured & (positive >= -sigma);
            // The old wire edge loses secondary-electron brightness when a contact forms.
            if (!removed.empty()) removed &= ~(neighborhood & measured);
        }
    }
    OccupancyChanges result{removed,added};
    if (v3Stage >= 3 && measuredNoise < .015*contrast && differentialBlur==0)
        result=refineOptics(x,residual,nominalCoverage,gain,sigma,removed,added);
    if (v3Stage >= 4 && (measuredNoise >= .015*contrast || differentialBlur!=0))
        result=searchOptics(x,residual,nominalCoverage,gain,sigma,contrast,removed,added,searchSigma,
                           v3Stage>=5 && (differentialBlur<0 || sigma>.12*contrast));
    result.noiseRatio=sigma/std::max(1.,contrast);
    return result;
}

Paths64 trace(const cv::Mat& mask, cv::Rect tile) {
    using Run = std::pair<int, int>;
    std::map<Run, int> active, current;
    Paths64 rectangles;
    const auto close = [&](Run span, int top, int bottom) {
        rectangles.push_back(rectangle({span.first, top, span.second, bottom}));
    };
    for (int y = tile.y; y < tile.y + tile.height; ++y) {
        const auto* row = mask.ptr<unsigned char>(y);
        for (int x = tile.x; x < tile.br().x;) {
            if (!row[x]) { ++x; continue; }
            const int start = x++;
            while (x < tile.br().x && row[x]) ++x;
            const Run span{start, x};
            const auto old = active.find(span);
            if (old == active.end()) current.emplace(span, y);
            else current.insert(active.extract(old));
        }
        for (const auto& [span, top] : active) close(span, top, y);
        active.clear();
        active.swap(current);
    }
    for (const auto& [span, top] : active) close(span, top, tile.br().y);
    return unite(rectangles);
}
}
