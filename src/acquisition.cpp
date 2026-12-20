#include "internal.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace geotrace::detail {
namespace {
cv::Mat translate(const cv::Mat& image, cv::Point2d displacement) {
    cv::Mat result;
    cv::warpAffine(image, result, cv::Matx23d{1,0,-displacement.x,0,1,-displacement.y},
                   image.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    return result;
}

// A robust relative residual normalizes radiometric drift while limiting the
// contribution of local defects to the global acquisition fit.
double matchCost(const cv::Mat& reference, const cv::Mat& measured, const cv::Rect& core) {
    const auto x = reference(core);
    const auto y = measured(core);
    cv::Scalar mx, sx, my, sy;
    cv::meanStdDev(x, mx, sx);
    cv::meanStdDev(y, my, sy);
    if (sx[0] < 2 || sy[0] < 2) return 1;
    const double gain = std::clamp((x.dot(y)/x.total() - mx[0]*my[0])/(sx[0]*sx[0]), .25, 4.);
    const double offset = my[0] - gain * mx[0];
    const double scale = std::max(2., sy[0]);
    double loss = 0;
    for (int row=0; row<x.rows; ++row) {
        const float* a=x.ptr<float>(row);
        const float* b=y.ptr<float>(row);
        for(int col=0; col<x.cols; ++col) {
            const double error=(b[col] - gain*a[col] - offset)/scale;
            loss += std::min(error*error, .25);
        }
    }
    return loss/x.total();
}
}

PairedMatch matchPair(const cv::Mat& observed, const cv::Mat& reference, bool production) {
    PairedMatch result{observed, reference, {}, 0, 0, {0,0,observed.cols,observed.rows}};
    if (observed.cols < 24 || observed.rows < 24) {
        result.inputUnverified=production;
        if(production) result.valid={};
        return result;
    }
    const auto before = grayscale(reference), after = grayscale(observed);
    if (production) {
        cv::Scalar mean, deviation, measuredMean, measuredDeviation;
        cv::meanStdDev(before, mean, deviation);
        cv::meanStdDev(after, measuredMean, measuredDeviation);
        result.inputUnverified = deviation[0]<2 || measuredDeviation[0]<2 ||
            cv::norm(before, after, cv::NORM_INF)==0;
        if (result.inputUnverified) { result.valid={}; return result; }
    }
    if (cv::norm(before, after, cv::NORM_INF) == 0) return result;
    cv::Mat x,y;
    before.convertTo(x,CV_32F);
    after.convertTo(y,CV_32F);
    const auto a=gaussianSmooth(x,.8), b=gaussianSmooth(y,.8);
    const cv::Rect core(5,5,a.cols-10,a.rows-10);
    cv::Mat gx,gy;
    cv::Sobel(a(core),gx,CV_32F,1,0,1);
    cv::Sobel(a(core),gy,CV_32F,0,1,1);
    const double xx=gx.dot(gx),yy=gy.dot(gy),xy=gx.dot(gy);
    const double smallest=.5*(xx+yy-std::sqrt((xx-yy)*(xx-yy)+4*xy*xy));
    result.ambiguous=xx+yy<1 || smallest<.015*(xx+yy);
    const double identity=matchCost(a,b,core);
    if (identity < .004) return result;
    if (identity >= 1) { result.ambiguous=true; return result; }
    double best=identity;
    cv::Point2d bestShift{};
    double bestBlur=0;
    struct FitCandidate {cv::Mat left,right;cv::Point2d shift;double blur,loss;};
    std::vector<FitCandidate> candidates;
    // Short grid over relative PSF width. Positive means the reference is sharper.
    for (double blur : {0., .75, 1.5, 2.5, 3.75, -.75}) {
        const auto left = gaussianSmooth(a,std::max(0.,blur));
        const auto right = gaussianSmooth(b,std::max(0.,-blur));
        cv::Mat scores;
        cv::matchTemplate(right,left(core),scores,cv::TM_CCOEFF_NORMED);
        cv::Point peak;
        cv::minMaxLoc(scores,nullptr,nullptr,nullptr,&peak);
        cv::Point2d shift{double(std::clamp(peak.x-5,-4,4)),double(std::clamp(peak.y-5,-4,4))};
        const auto cost=[&](cv::Point2d p) {
            if (std::abs(p.x)>4 || std::abs(p.y)>4) return 1.;
            return matchCost(left,translate(right,p),core)+.0005*std::abs(blur)+.00015*p.dot(p);
        };
        double loss=cost(shift);
        for (auto candidate : {cv::Point2d{shift.x,0},cv::Point2d{0,shift.y},cv::Point2d{}}) {
            const double value=cost(candidate);
            if (value < loss) { loss=value; shift=candidate; }
        }
        candidates.push_back({left,right,shift,blur,loss});
    }
    std::ranges::sort(candidates,[](const auto& a,const auto& b){return a.loss<b.loss;});
    for(std::size_t index=0;index<std::min<std::size_t>(3,candidates.size());++index) {
        const auto& fit=candidates[index];
        auto shift=fit.shift;
        double loss=fit.loss;
        const auto cost=[&](cv::Point2d p) {
            if(std::abs(p.x)>4 || std::abs(p.y)>4) return 1.;
            return matchCost(fit.left,translate(fit.right,p),core)+.0005*std::abs(fit.blur)+.00015*p.dot(p);
        };
        for (double step : {.5,.25,.125}) {
            for (auto direction : {cv::Point2d{1,0},cv::Point2d{-1,0},cv::Point2d{0,1},cv::Point2d{0,-1}}) {
                const auto candidate=shift+direction*step;
                const double value=cost(candidate);
                if (value < loss) { loss=value; shift=candidate; }
            }
        }
        if (loss<best) {best=loss;bestShift=shift;bestBlur=fit.blur;}
    }
    // Refine differential PSF width after the discrete search.
    for(double step:{.25,.125}) {
        const double center=bestBlur;
        for(double blur:{center-step,center+step}) {
            if(blur< -1. || blur>4.25) continue;
            const auto left=gaussianSmooth(a,std::max(0.,blur));
            const auto right=gaussianSmooth(b,std::max(0.,-blur));
            const double loss=matchCost(left,translate(right,bestShift),core)+.0005*std::abs(blur)+.00015*bestShift.dot(bestShift);
            if(loss<best) {best=loss;bestBlur=blur;}
        }
    }
    result.improvement=(identity-best)/identity;
    if (result.improvement < .20 || (cv::norm(bestShift)<.20 && std::abs(bestBlur)<.5)) {
        if(!production || identity<.025) return result;
        bestShift={}; bestBlur=0;
    }
    // A small fitted shift is usually a local defect perturbation in clean pairs.
    if (cv::norm(bestShift)<.20) bestShift={};
    if (std::abs(bestBlur)<.35) bestBlur=0;
    result.blur=bestBlur;
    const auto fitReference=gaussianSmooth(a,std::max(0.,bestBlur));
    const auto fitObserved=gaussianSmooth(b,std::max(0.,-bestBlur));
    // Improvement from blur alone must not authorize a spurious translation.
    double chosen=matchCost(fitReference,translate(fitObserved,bestShift),core);
    if(bestBlur<=.5) for(bool horizontal:{true,false}) {
        auto alternative=bestShift;
        if(horizontal) alternative.x=0; else alternative.y=0;
        const double loss=matchCost(fitReference,translate(fitObserved,alternative),core);
        if(loss-chosen<std::max(.0003,.10*loss)) {
            bestShift=alternative;
            chosen=loss;
        }
    }
    result.displacement=bestShift;
    for(auto axis:{cv::Point2d{.75,0},cv::Point2d{0,.75}}) {
        const double alternative=std::min(matchCost(fitReference,translate(fitObserved,bestShift+axis),core),
                                          matchCost(fitReference,translate(fitObserved,bestShift-axis),core));
        if(alternative-chosen<.0003) result.ambiguous=true;
    }
    auto aligned=translate(y,bestShift);
    result.referenceToObserved=cv::Matx23d{1,0,bestShift.x,0,1,bestShift.y};
    if (production && chosen>.025) {
        const cv::Point2f center((x.cols-1)*.5f,(x.rows-1)*.5f);
        // Search a small similarity transform only when translation leaves substantial residual.
        const auto transform=[&](double angle,double scale) {
            const double theta=angle*CV_PI/180, a=scale*std::cos(theta), b=scale*std::sin(theta);
            return cv::Matx23d{a,b,(1-a)*center.x-b*center.y+bestShift.x,
                               -b,a,b*center.x+(1-a)*center.y+bestShift.y};
        };
        double angle=0, scale=1, loss=chosen;
        for (double step : {2.,1.,.5}) {
            for (int direction : {-1,1}) for (bool rotate : {true,false}) {
                const double a0=angle+(rotate ? direction*step : 0);
                const double s0=scale+(rotate ? 0 : direction*step*.01);
                auto matrix=transform(a0,s0);
                cv::Mat warped;
                cv::warpAffine(fitObserved,warped,matrix,x.size(),cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,cv::BORDER_REFLECT_101);
                const double cost=matchCost(fitReference,warped,core)+.0004*(a0*a0+1000*(s0-1)*(s0-1));
                if(cost<loss) {loss=cost; angle=a0; scale=s0;}
            }
        }
        if(loss<.8*chosen) {
            auto matrix=transform(angle,scale);
            result.referenceToObserved=cv::Matx23d(matrix);
            cv::warpAffine(y,aligned,matrix,x.size(),cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,cv::BORDER_REFLECT_101);
            result.ambiguous=true; // Similarity fit does not establish full acquired coverage.
        } else if(chosen>.10) result.ambiguous=true;
    }
    aligned=gaussianSmooth(aligned,std::max(0.,-bestBlur));
    const auto matched=gaussianSmooth(x,std::max(0.,bestBlur));
    cv::Mat outputObserved, outputReference;
    aligned.convertTo(outputObserved,CV_8U);
    matched.convertTo(outputReference,CV_8U);
    result.observed=outputObserved;
    result.reference=outputReference;
    // A finite patch cannot support a wide PSF near its acquired boundary.
    int psfMargin=std::abs(bestBlur)>2.5 ? int(std::ceil(1.5*std::abs(bestBlur))) : 0;
    if(production && (result.referenceToObserved(0,0)!=1 || result.referenceToObserved(0,1)!=0)) {
        const auto& m=result.referenceToObserved;
        psfMargin+=int(std::ceil(std::max(x.cols,x.rows)*(std::abs(m(0,0)-1)+std::abs(m(0,1)))));
    }
    const int left=psfMargin+std::max(0,int(std::ceil(-bestShift.x)));
    const int right=psfMargin+std::max(0,int(std::ceil(bestShift.x)));
    const int top=psfMargin+std::max(0,int(std::ceil(-bestShift.y)));
    const int bottom=psfMargin+std::max(0,int(std::ceil(bestShift.y)));
    result.valid={left,top,std::max(0,x.cols-left-right),std::max(0,x.rows-top-bottom)};
    return result;
}

} // namespace geotrace::detail
