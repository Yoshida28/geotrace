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
