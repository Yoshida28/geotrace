#include "internal.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <stdexcept>

namespace geotrace {
cv::Point2d Affine::operator()(cv::Point2d p) const {
    const auto v = matrix * cv::Vec3d(p.x, p.y, 1);
    return {v[0], v[1]};
}

void detail::validateAffine(const Affine& affine) {
    const auto& m = affine.matrix;
    const auto a = std::hypot(m(0, 0), m(1, 0));
    const auto b = std::hypot(m(0, 1), m(1, 1));
    const auto det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
    for (double coefficient : m.val)
        if (!std::isfinite(coefficient)) throw std::runtime_error("nonfinite registration");
    if (a < 1e-9 || b < 1e-9 || std::abs(det) < a * b * 1e-4 ||
        std::min(a, b) < std::max(a, b) * 1e-4)
        throw std::runtime_error("degenerate registration");
}

Registration fitRegistration(const std::vector<Landmark>& points, RegistrationLimits limits) {
    if (points.size() < 4 || !std::isfinite(limits.maxErrorDbu) || limits.maxErrorDbu <= 0 ||
        !std::isfinite(limits.minInlierFraction) ||
        limits.minInlierFraction < 0.5 || limits.minInlierFraction > 1)
        throw std::runtime_error("invalid registration limits or too few landmarks (minimum four)");

    // Center DBU and pixel coordinates before OpenCV's float-based robust fit.
    const auto origin = points.front();
    std::vector<cv::Point2f> px, dbu;
    for (const auto& p : points) {
        detail::quantize(p.dbu);
        if (!std::isfinite(p.pixel.x) || !std::isfinite(p.pixel.y) ||
            std::abs(p.pixel.x) > 1e9 || std::abs(p.pixel.y) > 1e9)
            throw std::runtime_error("invalid landmark pixel");
        px.emplace_back(p.pixel - origin.pixel);
        dbu.emplace_back(p.dbu - origin.dbu);
    }
    cv::Mat mask;
    const cv::Mat fit = cv::estimateAffine2D(px, dbu, mask, cv::RANSAC, limits.maxErrorDbu);
    if (fit.empty()) throw std::runtime_error("affine registration could not be estimated");

    // Refit the consensus with original double-precision positions.
    const int count = cv::countNonZero(mask);
    if (count < 4 || static_cast<double>(count) / points.size() < limits.minInlierFraction)
        throw std::runtime_error("affine registration has insufficient inliers");
    cv::Mat predictors(count, 3, CV_64F), targets(count, 2, CV_64F);
    int row = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!mask.ptr<unsigned char>()[i]) continue;
        const auto p = points[i].pixel - origin.pixel;
        const auto q = points[i].dbu - origin.dbu;
        predictors.at<double>(row, 0) = p.x;
        predictors.at<double>(row, 1) = p.y;
        predictors.at<double>(row, 2) = 1;
        targets.at<double>(row, 0) = q.x;
        targets.at<double>(row, 1) = q.y;
        ++row;
    }
    cv::Mat centered = predictors.colRange(0, 2).clone();
    cv::Mat mean;
    cv::reduce(centered, mean, 0, cv::REDUCE_AVG);
    centered -= cv::repeat(mean, count, 1);
    cv::SVD spatial(centered, cv::SVD::NO_UV);
    if (spatial.w.at<double>(1) < std::max(1e-6, spatial.w.at<double>(0) * 1e-4))
        throw std::runtime_error("registration landmarks have insufficient two-dimensional spread");

    cv::Mat coefficients;
    if (!cv::solve(predictors, targets, coefficients, cv::DECOMP_SVD))
        throw std::runtime_error("affine refit failed");
    Registration result;
    for (int axis = 0; axis < 2; ++axis)
        for (int col = 0; col < 3; ++col)
            result.pixelToDbu.matrix(axis, col) = coefficients.at<double>(col, axis);
    const auto translated = origin.dbu - result.pixelToDbu(origin.pixel) + result.pixelToDbu({0, 0});
    result.pixelToDbu.matrix(0, 2) = translated.x;
    result.pixelToDbu.matrix(1, 2) = translated.y;
    detail::validateAffine(result.pixelToDbu);

    double error = 0;
    double maxError = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!mask.ptr<unsigned char>()[i]) continue;
        const auto delta = result.pixelToDbu(points[i].pixel) - points[i].dbu;
        error += delta.dot(delta);
        maxError = std::max(maxError, cv::norm(delta));
    }
    result.rmsDbu = std::sqrt(error / count);
    if (result.rmsDbu > limits.maxErrorDbu || maxError > limits.maxErrorDbu * 1.5)
        throw std::runtime_error("registration residual exceeds tolerance");
    result.inliers = count;
    result.inlierFraction = static_cast<double>(count) / points.size();
    return result;
}

Registration matchRegistration(const cv::Mat& sem, const cv::Mat& guide,
                               Affine guideToDbu, RegistrationLimits limits) {
    detail::validateAffine(guideToDbu);
    auto orb = cv::ORB::create(2400);
    std::vector<cv::KeyPoint> keys, guideKeys;
    cv::Mat descriptors, guideDescriptors;
    orb->detectAndCompute(detail::normalize(sem), cv::noArray(), keys, descriptors);
    orb->detectAndCompute(detail::normalize(guide), cv::noArray(), guideKeys, guideDescriptors);
    if (descriptors.rows < 4 || guideDescriptors.rows < 4)
        throw std::runtime_error("registration guide or SEM lacks features");
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> forward, reverse;
    matcher.knnMatch(descriptors, guideDescriptors, forward, 2);
    matcher.knnMatch(guideDescriptors, descriptors, reverse, 2);
    const auto reliable = [](const auto& matches) {
        return matches.size() == 2 && matches[0].distance < 0.8 * matches[1].distance;
    };
    std::vector<Landmark> points;
    for (const auto& matches : forward) {
        if (!reliable(matches)) continue;
        const auto& match = matches[0];
        const auto& back = reverse[match.trainIdx];
        if (!reliable(back) || back[0].trainIdx != match.queryIdx) continue;
        constexpr double center = 0.5;
        points.push_back({cv::Point2d(keys[match.queryIdx].pt) + cv::Point2d(center, center),
            guideToDbu(cv::Point2d(guideKeys[match.trainIdx].pt) + cv::Point2d(center, center))});
    }
    if (points.size() < 8) throw std::runtime_error("fewer than eight reciprocal feature matches");
    auto result = fitRegistration(points, limits);
    if (result.inliers < 8) throw std::runtime_error("fewer than eight registration inliers");
    const auto bounds = cv::boundingRect([&] {
        std::vector<cv::Point2f> inliers;
        for (const auto& point : points)
            if (cv::norm(result.pixelToDbu(point.pixel) - point.dbu) <= limits.maxErrorDbu)
                inliers.emplace_back(point.pixel);
        return inliers;
    }());
    if (bounds.width < sem.cols * 0.15 || bounds.height < sem.rows * 0.15)
        throw std::runtime_error("registration matches cover too little of the patch");
    return result;
}
}
