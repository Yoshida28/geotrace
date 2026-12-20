#include "internal.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>

namespace geotrace::detail {
namespace {
// Calibrate a small material/edge emission model against the known reference
// geometry. A local occupancy change only affects the finite optical support.
struct Optics {
    cv::Mat blurred, dx, dy;
    cv::Vec4d weights{};
    double error{};
};
constexpr std::array<double,5> beam{1./16,4./16,6./16,4./16,1./16};
double weight(int index) { return index>=-2 && index<=2 ? beam[index+2] : 0.; }

Optics optics(const cv::Mat& coverage) {
    Optics result;
    cv::Mat kernel(1,5,CV_64F);
    std::copy(beam.begin(),beam.end(),kernel.ptr<double>());
    cv::sepFilter2D(coverage,result.blurred,CV_32F,kernel,kernel);
    cv::Sobel(result.blurred,result.dx,CV_32F,1,0,1);
    cv::Sobel(result.blurred,result.dy,CV_32F,0,1,1);
    return result;
}
double intensity(const cv::Vec4d& w,double occupancy,double dx,double dy) {
    return std::clamp(w[0]+w[1]*occupancy+w[2]*std::sqrt(dx*dx+dy*dy)+w[3]*dx,0.,255.);
}

bool fitOptics(Optics& model,const cv::Mat& reference) {
    if (reference.rows<16 || reference.cols<16) return false;
    cv::Matx44d normal=cv::Matx44d::zeros();
    cv::Vec4d target{};
    int count=0;
    for(int y=4;y<reference.rows-4;++y)
        for(int x=4;x<reference.cols-4;++x) {
            const double observed=reference.at<float>(y,x);
            if(observed<=1 || observed>=254) continue;
            const double a=model.blurred.at<float>(y,x), dx=model.dx.at<float>(y,x), dy=model.dy.at<float>(y,x);
            const cv::Vec4d features{1,a,std::sqrt(dx*dx+dy*dy),dx};
            normal+=features*features.t();
            target+=observed*features;
            ++count;
        }
    if(count<32 || !cv::solve(normal,target,model.weights,cv::DECOMP_SVD)) return false;
    if(std::abs(model.weights[1])<15 || std::abs(model.weights[1])>300 || std::abs(model.weights[2])>300)
        return false;
    double error=0;
    for(int y=4;y<reference.rows-4;++y)
        for(int x=4;x<reference.cols-4;++x) {
            const double predicted=intensity(model.weights,model.blurred.at<float>(y,x),model.dx.at<float>(y,x),model.dy.at<float>(y,x));
            error+=std::abs(reference.at<float>(y,x)-predicted);
        }
    model.error=error/((reference.rows-8)*(reference.cols-8));
    return model.error<8.;
}

} // namespace

OccupancyChanges refineOptics(const cv::Mat& reference,const cv::Mat& residual,const cv::Mat& coverage,
                             double gain,double sigma,const cv::Mat& removed,const cv::Mat& added) {
    if(coverage.empty() || (removed.empty() && added.empty())) return {removed,added};
    auto nominal=optics(coverage);
    if(!fitOptics(nominal,reference)) return {removed,added};
    cv::Mat removalSupport=cv::Mat::zeros(coverage.size(),CV_8U);
    cv::Mat additionSupport=removalSupport.clone();
    cv::Mat state=coverage.clone();
    const auto neighborhood=cv::getStructuringElement(cv::MORPH_RECT,{5,5});
    if(!removed.empty()) {
        cv::dilate(removed,removalSupport,neighborhood);
        state.setTo(0,removed);
    }
    if(!added.empty()) {
        cv::dilate(added,additionSupport,neighborhood);
        state.setTo(1,added);
    }
    const cv::Mat active=removalSupport | additionSupport;
    auto estimate=optics(state);
    cv::Mat error(coverage.size(),CV_32F);
    for(int y=0;y<state.rows;++y)
        for(int x=0;x<state.cols;++x) {
            const auto render=[&](const Optics& m){
                return intensity(nominal.weights,m.blurred.at<float>(y,x),m.dx.at<float>(y,x),m.dy.at<float>(y,x));
            };
            error.at<float>(y,x)=gain*(render(estimate)-render(nominal))-residual.at<float>(y,x);
        }
    const double initial=cv::norm(error,cv::NORM_L2SQR);
    const double penalty=std::max(4.,sigma*sigma*.5);
    std::vector<cv::Point> sites;
    cv::findNonZero(active,sites);
    if(sites.size()>1500) return {removed,added}; // shortcut: local refinement, revisit for large connected regions
    for(int pass=0;pass<3;++pass) {
        if(pass%2) std::reverse(sites.begin(),sites.end());
        bool changed=false;
        for(auto p:sites) {
            if(p.x<3 || p.y<3 || p.x>=state.cols-3 || p.y>=state.rows-3) continue;
            const auto original=coverage.at<float>(p);
            const auto previous=state.at<float>(p);
            auto difference=[&](float value,bool apply) {
                const double delta=value-previous;
                double cost=penalty*(std::abs(value-original)-std::abs(previous-original));
                for(int dy=-3;dy<=3;++dy)
                    for(int dx=-3;dx<=3;++dx) {
                        const auto q=p+cv::Point(dx,dy);
                        const double dBlur=delta*weight(dx)*weight(dy);
                        const double dX=delta*(weight(dx+1)-weight(dx-1))*weight(dy);
                        const double dY=delta*weight(dx)*(weight(dy+1)-weight(dy-1));
                        auto& b=estimate.blurred.at<float>(q);
                        auto& gx=estimate.dx.at<float>(q);
                        auto& gy=estimate.dy.at<float>(q);
                        auto& e=error.at<float>(q);
                        const double shift=gain*(intensity(nominal.weights,b+dBlur,gx+dX,gy+dY)-
                                                  intensity(nominal.weights,b,gx,gy));
                        cost+=shift*(2*e+shift);
                        if(apply) {b+=dBlur;gx+=dX;gy+=dY;e+=shift;}
                    }
                return cost;
            };
            float selected=previous;
            double best=0;
            for(float value : {original,0.f,.25f,.5f,.75f,1.f}) {
                if(value==previous ||
                   (value<original && !removalSupport.at<unsigned char>(p)) ||
                   (value>original && !additionSupport.at<unsigned char>(p))) continue;
                const double cost=difference(value,false);
                if(cost<best) {best=cost;selected=value;}
            }
            if(selected!=previous) {
                difference(selected,true);
                state.at<float>(p)=selected;
                changed=true;
            }
        }
        if(!changed) break;
    }
    if(cv::norm(error,cv::NORM_L2SQR)>.95*initial) return {removed,added};
    // shortcut: one refined component per connected candidate neighborhood,
    // revisit for unresolved same-polarity defects separated by fewer than four pixels.
    const auto supportedComponents=[&](const cv::Mat& refined,const cv::Mat& support,const cv::Mat& original) {
        if(original.empty()) return cv::Mat{};
        cv::Mat groups,labels;
        const int groupCount=cv::connectedComponents(support,groups,4);
        const int count=cv::connectedComponents(refined,labels,4);
        std::vector<int> best(groupCount,0), bestArea(groupCount,0);
        for(int label=1;label<count;++label) {
            const cv::Mat region=labels==label;
            const int area=cv::countNonZero(region);
            for(int group=1;group<groupCount;++group) {
                if(area>bestArea[group] && cv::countNonZero(region & (groups==group))) {
                    best[group]=label;
                    bestArea[group]=area;
                }
            }
        }
        cv::Mat result=cv::Mat::zeros(refined.size(),CV_8U);
        for(int group=1;group<groupCount;++group)
            if(best[group]) result |= labels==best[group];
        return result;
    };
    auto refinedRemoved=supportedComponents(coverage-state>=.5,removalSupport,removed);
    auto refinedAdded=supportedComponents(state-coverage>=.5,additionSupport,added);
    if ((refinedRemoved.empty() || !cv::countNonZero(refinedRemoved)) &&
        (refinedAdded.empty() || !cv::countNonZero(refinedAdded))) return {removed,added};
    return {refinedRemoved,refinedAdded};
}
namespace {
struct PostOptics {
    cv::Vec4d weights{};
    cv::Mat raw;
    double sigma{}, error{1e9};
};

cv::Mat emission(const cv::Mat& coverage,const cv::Vec4d& weights) {
    cv::Mat dx,dy;
    cv::Sobel(coverage,dx,CV_32F,1,0,1);
    cv::Sobel(coverage,dy,CV_32F,0,1,1);
    cv::Mat result(coverage.size(),CV_32F);
    for(int y=0;y<result.rows;++y)
        for(int x=0;x<result.cols;++x)
            result.at<float>(y,x)=intensity(weights,coverage.at<float>(y,x),dx.at<float>(y,x),dy.at<float>(y,x));
    return result;
}

PostOptics fitPostOptics(const cv::Mat& coverage,const cv::Mat& reference) {
    cv::Mat dx,dy,edge;
    cv::Sobel(coverage,dx,CV_32F,1,0,1);
    cv::Sobel(coverage,dy,CV_32F,0,1,1);
    cv::magnitude(dx,dy,edge);
    PostOptics best;
    const cv::Rect interior(5,5,coverage.cols-10,coverage.rows-10);
    if(interior.empty()) return best;
    const auto fitWidth=[&](double width) {
        if(width<.4 || width>5.) return;
        const auto material=gaussianSmooth(coverage,width);
        const auto contour=gaussianSmooth(edge,width);
        const auto direction=gaussianSmooth(dx,width);
        cv::Matx44d normal=cv::Matx44d::zeros();
        cv::Vec4d target{};
        for(int y=interior.y;y<interior.br().y;++y)
            for(int x=interior.x;x<interior.br().x;++x) {
                const cv::Vec4d features{1,material.at<float>(y,x),contour.at<float>(y,x),direction.at<float>(y,x)};
                normal+=features*features.t();
                target+=reference.at<float>(y,x)*features;
            }
        cv::Vec4d weights;
        if(!cv::solve(normal,target,weights,cv::DECOMP_SVD) || std::abs(weights[1])<15 ||
           std::abs(weights[1])>300 || std::abs(weights[2])>300) return;
        auto raw=emission(coverage,weights);
        auto rendered=gaussianSmooth(raw,width);
        const double error=cv::norm(rendered(interior),reference(interior),cv::NORM_L1)/interior.area();
        if(error<best.error) best={weights,raw,width,error};
    };
    for(double width : {.6,1.,1.5,2.,2.7,3.5,4.5}) fitWidth(width);
    if(!best.raw.empty()) {
        for(double step:{.25,.125}) {
            const double center=best.sigma;
            fitWidth(center-step);
            fitWidth(center+step);
        }
    }
    return best;
}

cv::Mat occupancyEvidence(const cv::Mat& coverage,const PostOptics& model,const cv::Mat& backprojected,bool removal) {
    cv::Mat dx,dy;
    cv::Sobel(coverage,dx,CV_32F,1,0,1);
    cv::Sobel(coverage,dy,CV_32F,0,1,1);
    cv::Mat score=cv::Mat::zeros(coverage.size(),CV_32F);
    for(int y=1;y<coverage.rows-1;++y)
        for(int x=1;x<coverage.cols-1;++x) {
            const cv::Point p(x,y);
            const double change=(removal ? 0. : 1.)-coverage.at<float>(p);
            if(std::abs(change)<.5) continue;
            double numerator=0,energy=0;
            for(auto offset : {cv::Point(0,0),cv::Point(-1,0),cv::Point(1,0),cv::Point(0,-1),cv::Point(0,1)}) {
                const auto q=p+offset;
                const double occupancy=coverage.at<float>(q)+(offset==cv::Point{} ? change : 0);
                const double gx=dx.at<float>(q)-offset.x*change;
                const double gy=dy.at<float>(q)-offset.y*change;
                const double delta=intensity(model.weights,occupancy,gx,gy)-model.raw.at<float>(q);
                numerator+=delta*backprojected.at<float>(q);
                energy+=delta*delta;
            }
            if(energy>1) score.at<float>(p)=numerator/std::sqrt(energy);
        }
    return score;
}

cv::Rect expand(cv::Rect box,int amount,cv::Size size) {
    return cv::Rect(box.x-amount,box.y-amount,box.width+2*amount,box.height+2*amount)&
           cv::Rect(0,0,size.width,size.height);
}

struct Proposal {
    cv::Rect box, support;
    cv::Rect2d region;
    bool removal{};
    double score{}, amplitude{};
    cv::Mat delta;
};

cv::Mat removeNuisance(const cv::Mat& reference,const cv::Mat& residual,double noise) {
    cv::Mat dx,dy,laplace;
    cv::Sobel(reference,dx,CV_32F,1,0,1);
    cv::Sobel(reference,dy,CV_32F,0,1,1);
    cv::Laplacian(reference,laplace,CV_32F,1);
    cv::Vec3d parameters{};
    for(int iteration=0;iteration<3;++iteration) {
        cv::Matx33d normal=cv::Matx33d::zeros();
        cv::Vec3d target{};
        for(int y=4;y<residual.rows-4;++y)
            for(int x=4;x<residual.cols-4;++x) {
                const cv::Vec3d features{dx.at<float>(y,x),dy.at<float>(y,x),laplace.at<float>(y,x)};
                const double sample=residual.at<float>(y,x);
                const double error=sample-parameters.dot(features);
                const double weight=std::min(1.,2*noise/std::max(1.,std::abs(error)));
                normal+=weight*features*features.t();
                target+=weight*sample*features;
            }
        if(!cv::solve(normal,target,parameters,cv::DECOMP_SVD)) return residual;
    }
    parameters[0]=std::clamp(parameters[0],-.3,.3);
    parameters[1]=std::clamp(parameters[1],-.3,.3);
    parameters[2]=std::clamp(parameters[2],-1.,1.);
    return residual-parameters[0]*dx-parameters[1]*dy-parameters[2]*laplace;
}

double overlapLength(double a,double b,double start) {
    return std::max(0.,std::min(b,start+1)-std::max(a,start));
}
void applyFootprint(cv::Mat& occupancy,const cv::Rect2d& region,cv::Point origin,bool removal) {
    for(int y=0;y<occupancy.rows;++y) {
        const double height=overlapLength(region.y,region.y+region.height,y+origin.y);
        if(height==0) continue;
        for(int x=0;x<occupancy.cols;++x) {
            const double fraction=height*overlapLength(region.x,region.x+region.width,x+origin.x);
            auto& sample=occupancy.at<float>(y,x);
            sample+=(removal ? -sample : 1.-sample)*fraction;
        }
    }
}
} // namespace

namespace {
struct DirectFit {cv::Mat reference,residual;double sigma{},gain{},cost{1e30};};
DirectFit fitObservedModel(const PostOptics& model,const cv::Mat& observed,double noise,double initialGain) {
    DirectFit best;
    const cv::Rect interior(5,5,observed.cols-10,observed.rows-10);
    if(interior.empty()) return best;
    for(double width:{model.sigma-.5,model.sigma-.25,model.sigma,model.sigma+.25,model.sigma+.5}) {
        if(width<.4 || width>5) continue;
        const auto predicted=gaussianSmooth(model.raw,width);
        double gain=initialGain,offset=cv::mean(observed-gain*predicted)[0];
        for(int pass=0;pass<3;++pass) {
            cv::Matx22d normal=cv::Matx22d::zeros();
            cv::Vec2d target{};
            for(int y=interior.y;y<interior.br().y;++y)
                for(int x=interior.x;x<interior.br().x;++x) {
                    const double a=predicted.at<float>(y,x), b=observed.at<float>(y,x);
                    const double error=b-gain*a-offset;
                    const double weight=std::min(1.,2*noise/std::max(1.,std::abs(error)));
                    const cv::Vec2d features{a,1};
                    normal+=weight*features*features.t();
                    target+=weight*b*features;
                }
            cv::Vec2d parameters;
            if(!cv::solve(normal,target,parameters,cv::DECOMP_SVD)) break;
            gain=std::clamp(parameters[0],.5*initialGain,2*initialGain);
            offset=parameters[1];
        }
        cv::Mat difference=observed-gain*predicted-offset;
        cv::Mat squared=difference(interior).mul(difference(interior));
        cv::min(squared,9*noise*noise,squared);
        const double cost=cv::mean(squared)[0];
        if(cost<best.cost) best={predicted,difference,width,gain,cost};
    }
    return best;
}
} // namespace

OccupancyChanges searchOptics(const cv::Mat& reference,const cv::Mat& residual,const cv::Mat& coverage,
                             double gain,double noise,double contrast,const cv::Mat& removed,const cv::Mat& added,double threshold,bool directModel) {
    if(coverage.empty() || coverage.cols<20 || coverage.rows<20) return {removed,added};
    auto model=fitPostOptics(coverage,reference);
    if(model.raw.empty() || model.error>std::max(7.,.08*contrast)) return {removed,added};
    cv::Mat fittedReference=reference, fittedResidual=residual;
    if(directModel) {
        const cv::Mat observed=residual+gain*reference;
        const auto fit=fitObservedModel(model,observed,noise,gain);
        const cv::Rect interior(5,5,coverage.cols-10,coverage.rows-10);
        cv::Mat squared=residual(interior).mul(residual(interior));
        cv::min(squared,9*noise*noise,squared);
        if(!fit.residual.empty() && fit.cost<.90*cv::mean(squared)[0]) {
            fittedReference=fit.reference;
            fittedResidual=fit.residual;
            model.sigma=fit.sigma;
            gain=fit.gain;
            cv::Mat magnitude;
            cv::absdiff(fittedResidual(interior),cv::Scalar(0),magnitude);
            std::vector<float> samples;
            for(int y=0;y<magnitude.rows;++y)
                samples.insert(samples.end(),magnitude.ptr<float>(y),magnitude.ptr<float>(y)+magnitude.cols);
            auto middle=samples.begin()+samples.size()/2;
            std::nth_element(samples.begin(),middle,samples.end());
            noise=std::max({1.,.02*contrast,1.4826*double(*middle),.65*noise});
        }
    }
    const cv::Rect extent(0,0,coverage.cols,coverage.rows);
    const int padding=int(std::ceil(3*model.sigma))+2;
    const int margin=std::max(4,int(std::ceil(1.8*model.sigma)));
    cv::Mat validity=cv::Mat::zeros(coverage.size(),CV_32F);
    if(coverage.cols<=2*margin || coverage.rows<=2*margin) return {removed,added};
    validity(cv::Rect(margin,margin,coverage.cols-2*margin,coverage.rows-2*margin)).setTo(1);
    const cv::Mat signal=removeNuisance(fittedReference,fittedResidual,noise).mul(validity);
    cv::Mat bounded;
    cv::max(fittedResidual,-3*noise,bounded);
    cv::min(bounded,3*noise,bounded);
    const double power=std::max(1.,cv::mean(bounded.mul(bounded))[0]);
    const auto adjacent=[&](int dx,int dy) {
        const cv::Rect first(0,0,bounded.cols-dx,bounded.rows-dy);
        const cv::Rect second(dx,dy,first.width,first.height);
        return std::clamp(cv::mean(bounded(first).mul(bounded(second)))[0]/power,0.,.8);
    };
    const double correlationFactor=(1+2*adjacent(1,0))*(1+2*adjacent(0,1));
    const double variance=noise*noise*correlationFactor;
    const double operatingThreshold=noise>.25*contrast && contrast<75 ? threshold*5./7. : threshold;
    const double minimumScore=operatingThreshold*operatingThreshold;
    struct RawProposal { cv::Rect box,support; cv::Rect2d region; bool removal{}; cv::Mat delta; double rank{}; };
    const auto rawProposal=[&](cv::Rect2d region,bool removal) {
        region &= cv::Rect2d(extent);
        if(region.empty()) return RawProposal{};
        const cv::Point lo(int(std::floor(region.x)),int(std::floor(region.y)));
        const cv::Point hi(int(std::ceil(region.x+region.width)),int(std::ceil(region.y+region.height)));
        const cv::Rect box(lo,hi);
        RawProposal candidate{box,{},region,removal,{},0};
        candidate.support=expand(box,2,coverage.size());
        const auto support=candidate.support;
        auto changed=coverage(support).clone();
        const cv::Rect local=box-support.tl();
        const cv::Mat original=changed(local);
        if(removal ? cv::sum(original)[0]<1.5 : box.area()-cv::sum(original)[0]<1.5) return candidate;
        auto changedBox=changed(local);
        applyFootprint(changedBox,region,box.tl(),removal);
        cv::Mat raw=emission(changed,model.weights)-model.raw(support);
        candidate.delta=cv::Mat::zeros(raw.size(),CV_32F);
        const auto affected=expand(local,1,raw.size());
        raw(affected).copyTo(candidate.delta(affected));
        candidate.delta*=gain;
        return candidate;
    };
    const auto evaluateRaw=[&](const RawProposal& raw,const cv::Mat& evidence) {
        Proposal candidate{raw.box,{},raw.region,raw.removal,0,0,{}};
        if(raw.delta.empty()) return candidate;
        candidate.support=expand(raw.box,padding,coverage.size());
        const auto support=candidate.support;
        cv::Mat delta=cv::Mat::zeros(support.size(),CV_32F);
        raw.delta.copyTo(delta(raw.support-support.tl()));
        cv::GaussianBlur(delta,delta,{},model.sigma,0,cv::BORDER_CONSTANT);
        delta=delta.mul(validity(support));
        const double energy=delta.dot(delta);
        if(energy<variance) return candidate;
        const double correlation=delta.dot(evidence(support));
        candidate.amplitude=std::clamp(correlation/energy,.85,1.15);
        candidate.score=(2*candidate.amplitude*correlation-candidate.amplitude*candidate.amplitude*energy)/variance;
        candidate.delta=delta;
        return candidate;
    };
    const auto evaluate=[&](cv::Rect2d box,bool removal,const cv::Mat& evidence) {
        return evaluateRaw(rawProposal(box,removal),evidence);
    };
    auto evidence=signal.clone();
    cv::Mat recoveredRemoved=cv::Mat::zeros(coverage.size(),CV_8U);
    cv::Mat recoveredAdded=recoveredRemoved.clone();
    const cv::Mat nominal=coverage>=.5;
    const auto refine=[&](Proposal best,const cv::Mat& signal) {
        for(double step : {2.,1.,.5,.25}) for(int pass=0;pass<(step>=1 ? 2 : 1);++pass) {
            const double previousScore=best.score;
            const auto box=best.region;
            for(auto change : {cv::Rect2d(-step,0,0,0),cv::Rect2d(step,0,0,0),
                              cv::Rect2d(0,-step,0,0),cv::Rect2d(0,step,0,0),
                              cv::Rect2d(-step,0,step,0),cv::Rect2d(0,0,step,0),
                              cv::Rect2d(0,-step,0,step),cv::Rect2d(0,0,0,step),
                              cv::Rect2d(step,0,-step,0),cv::Rect2d(0,0,-step,0),
                              cv::Rect2d(0,step,0,-step),cv::Rect2d(0,0,0,-step)}) {
                auto proposal=evaluate({box.x+change.x,box.y+change.y,box.width+change.width,
                                        box.height+change.height},best.removal,signal);
                if(proposal.score>best.score) best=std::move(proposal);
            }
            if(best.score==previousScore) break;
        }
        return best;
    };
    // Search both signs and several generic rectangular footprints. The model
    // determines the sign and geometry from SEM evidence rather than defect labels.
    const std::vector<cv::Size> sizes{{2,2},{3,3},{2,4},{4,2},{4,4},{3,6},{6,3},{6,6},{2,8},{8,2},{4,8},{8,4},
                                     {8,8},{4,16},{16,4},{8,16},{16,8},{12,12},{16,16},{24,4},{4,24}};
    double recoveredScore=0, bestScore=0;
    // shortcut: at most two independent proposals; retain ordinary detector when its fit is stronger.
    for(int iteration=0;iteration<2;++iteration) {
        Proposal best;
        const auto backprojected=gaussianSmooth(evidence,model.sigma);
        for(bool removal:{false,true}) {
            std::vector<RawProposal> shortlist;
            const cv::Mat allowed=removal ? nominal : ~nominal;
            const auto& original=removal ? removed : added;
            std::vector<cv::Point> centers;
            if(!original.empty() && cv::countNonZero(original)) {
                std::vector<cv::Point> points;
                cv::findNonZero(original,points);
                cv::Point lo=points.front(),hi=lo;
                for(auto p:points) {
                    lo.x=std::min(lo.x,p.x); lo.y=std::min(lo.y,p.y);
                    hi.x=std::max(hi.x,p.x); hi.y=std::max(hi.y,p.y);
                }
                const cv::Rect box(lo,hi+cv::Point(1,1));
                centers.emplace_back(box.x+box.width/2,box.y+box.height/2);
                auto candidate=evaluate(box,removal,evidence);
                if(candidate.score>best.score) best=std::move(candidate);
            }
            const auto takePeaks=[&](cv::Mat magnitude,int count) {
                magnitude.setTo(0,~allowed);
                for(int peak=0;peak<count;++peak) {
                    cv::Point center;
                    double value;
                    cv::minMaxLoc(magnitude,nullptr,&value,nullptr,&center);
                    if(value<1) break;
                    if(std::ranges::none_of(centers,[&](auto p){return cv::norm(p-center)<2.;}))
                        centers.push_back(center);
                    magnitude(expand({center.x,center.y,1,1},4,magnitude.size())).setTo(0);
                }
            };
            for(double width:{1.,2.5}) {
                cv::Mat magnitude;
                cv::absdiff(gaussianSmooth(evidence,width),cv::Scalar(0),magnitude);
                takePeaks(magnitude,2);
            }
            const auto physical=occupancyEvidence(coverage,model,backprojected,removal);
            for(double width:{.8,2.})
                takePeaks(gaussianSmooth(physical,width),2);
            const auto propose=[&](cv::Point center,cv::Size size) {
                const cv::Rect box(center.x-size.width/2,center.y-size.height/2,size.width,size.height);
                auto candidate=rawProposal(box,removal);
                if(candidate.delta.empty()) return;
                const double energy=candidate.delta.dot(candidate.delta);
                if(energy<=0) return;
                candidate.rank=candidate.delta.dot(backprojected(candidate.support))/std::sqrt(energy);
                if(candidate.rank>0) shortlist.push_back(std::move(candidate));
            };
            for(auto center:centers)
                for(auto size:sizes) propose(center,size);
            // Dense, shape-specific matched evidence catches elongated or weak
            // candidates whose center is not a pointwise residual maximum.
            if(noise>.12*contrast && model.sigma<3) for(auto size:sizes) {
                cv::Mat coherent;
                cv::boxFilter(physical,coherent,CV_32F,size,{-1,-1},false,cv::BORDER_CONSTANT);
                coherent.setTo(0,~allowed);
                for(int peak=0;peak<2;++peak) {
                    cv::Point center;
                    double value;
                    cv::minMaxLoc(coherent,nullptr,&value,nullptr,&center);
                    if(value<=0) break;
                    propose(center,size);
                    coherent(expand({center.x,center.y,1,1},3,coherent.size())).setTo(0);
                }
            }
            // The adjoint convolution gives the exact numerator without rendering every blurred candidate.
            std::ranges::sort(shortlist,[](const auto& a,const auto& b){return a.rank>b.rank;});
            const auto count=std::min<std::size_t>(model.sigma>=3 ? 40 : 24,shortlist.size());
            for(std::size_t index=0;index<count;++index) {
                auto candidate=evaluateRaw(shortlist[index],evidence);
                if(candidate.score>best.score) best=std::move(candidate);
            }
        }
        bestScore=std::max(bestScore,best.score);
        if(best.score<minimumScore) break;
        best=refine(std::move(best),evidence);
        bestScore=std::max(bestScore,best.score);
        if(best.score<minimumScore) break;
        auto& target=best.removal ? recoveredRemoved : recoveredAdded;
        const auto previous=coverage(best.box);
        auto changed=previous.clone();
        applyFootprint(changed,best.region,best.box.tl(),best.removal);
        const cv::Mat allowed=best.removal ? previous-changed>=.5 : changed-previous>=.5;
        if(!cv::countNonZero(allowed) || cv::countNonZero(target(best.box)&allowed)) break;
        target(best.box)|=allowed;
        evidence(best.support)-=best.amplitude*best.delta;
        recoveredScore+=best.score;
    }
    if(recoveredScore==0) return {removed,added,0,bestScore,false};
    auto ordinary=coverage.clone();
    if(!removed.empty()) ordinary.setTo(0,removed);
    if(!added.empty()) ordinary.setTo(1,added);
    const cv::Mat ordinaryDelta=(gain*gaussianSmooth(emission(ordinary,model.weights)-model.raw,model.sigma)).mul(validity);
    const double ordinaryScore=(2*ordinaryDelta.dot(signal)-ordinaryDelta.dot(ordinaryDelta))/variance;
    if(recoveredScore<std::max(minimumScore,1.15*ordinaryScore)) return {removed,added,0,bestScore,false};
    return {recoveredRemoved,recoveredAdded,0,bestScore,true};
}
} // namespace geotrace::detail
