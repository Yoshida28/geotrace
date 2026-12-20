#include "geotrace/geotrace.hpp"

#include <gdstk/gdstk.hpp>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <unistd.h>

using namespace geotrace;
using namespace Clipper2Lib;

namespace {
constexpr Layer metal{1, 0}, otherMetal{2, 0}, via{3, 0};

Path64 box(int left, int top, int right, int bottom) {
    return {{left, top}, {right, top}, {right, bottom}, {left, bottom}};
}
Patch patch(cv::Mat image, Layer layer = metal) {
    Patch p;
    p.id = std::to_string(layer.number);
    p.layer = layer;
    p.load = [image] { return image; };
    p.landmarks = {{{0, 0}, {0, 0}}, {{160, 0}, {160, 0}},
                   {{0, 120}, {0, 120}}, {{160, 120}, {160, 120}}};
    return p;
}
Report compare(const LayerGeometry& design, const std::vector<Patch>& patches,
               const Connectivity& connectivity = {}, Options options = {}) {
    return analyze(1e-9, [&design](Rect64, const std::vector<Layer>&) { return design; },
                   patches, connectivity, options);
}
cv::Mat blank() { return cv::Mat(120, 160, CV_8U, cv::Scalar(16)); }
void draw(cv::Mat& image, cv::Rect rect) { image(rect).setTo(230); }
bool contains(const Report& report, std::string_view kind) {
    return std::ranges::any_of(report.defects, [kind](const auto& d) { return d.kind == kind; });
}
}

TEST(Registration, EstimatesAffineDespiteAnOutlier) {
    const auto fit = fitRegistration({{{0, 0}, {100, 200}}, {{100, 0}, {300, 225}},
        {{0, 100}, {150, 500}}, {{100, 100}, {350, 525}}, {{20, 40}, {160, 325}},
        {{50, 75}, {-100, -500}}});
    const auto point = fit.pixelToDbu({40, 60});
    EXPECT_NEAR(point.x, 210, 0.001);
    EXPECT_NEAR(point.y, 390, 0.001);
    EXPECT_EQ(fit.inliers, 5);
}

TEST(Registration, RejectsCollinearLandmarks) {
    EXPECT_THROW(fitRegistration({{{0,0},{0,0}}, {{1,0},{1,0}}, {{2,0},{2,0}}}),
                 std::runtime_error);
}

TEST(Registration, MatchesFeaturesBetweenAnImageAndItsGuide) {
    cv::Mat guide(320, 320, CV_8U);
    cv::RNG generator(904);
    generator.fill(guide, cv::RNG::UNIFORM, 0, 255);
    cv::GaussianBlur(guide, guide, {3, 3}, 0.65);
    cv::Mat sem;
    cv::warpAffine(guide, sem, cv::Matx23d{1, 0, 11, 0, 1, 7}, guide.size());
    const auto mapping = matchRegistration(sem, guide, {}, {2, 0.65});
    const auto point = mapping.pixelToDbu({100, 100});
    EXPECT_NEAR(point.x, 89, 0.5);
    EXPECT_NEAR(point.y, 93, 0.5);
}

TEST(Layout, LoadsPathsAndQueriesRepeatedHierarchyInDatabaseUnits) {
    const auto name = std::filesystem::temp_directory_path() /
        ("geotrace-layout-" + std::to_string(getpid()) + ".gds");
    gdstk::Library lib{};
    lib.init("test", 1e-6, 1e-9);
    auto* leaf = static_cast<gdstk::Cell*>(gdstk::allocate_clear(sizeof(gdstk::Cell)));
    auto* root = static_cast<gdstk::Cell*>(gdstk::allocate_clear(sizeof(gdstk::Cell)));
    leaf->init("leaf");
    root->init("root");
    lib.cell_array.append(leaf);
    lib.cell_array.append(root);
    auto* polygon = static_cast<gdstk::Polygon*>(gdstk::allocate_clear(sizeof(gdstk::Polygon)));
    *polygon = gdstk::rectangle({0,0}, {0.01,0.02}, gdstk::make_tag(1, 0));
    leaf->polygon_array.append(polygon);
    auto* path = static_cast<gdstk::FlexPath*>(gdstk::allocate_clear(sizeof(gdstk::FlexPath)));
    path->init({0.02, 0.01}, 1, 0.004, 0, 0.0005, gdstk::make_tag(2, 0));
    path->simple_path = true;
    path->scale_width = true;
    path->segment(gdstk::Vec2{0.04, 0.01}, nullptr, nullptr, false);
    leaf->flexpath_array.append(path);
    auto* ref = static_cast<gdstk::Reference*>(gdstk::allocate_clear(sizeof(gdstk::Reference)));
    ref->init(leaf);
    ref->origin = {0.1, 0.06};
    ref->repetition.type = gdstk::RepetitionType::Rectangular;
    ref->repetition.columns = 10;
    ref->repetition.rows = 1;
    ref->repetition.spacing = {0.1, 0};
    root->reference_array.append(ref);
    EXPECT_EQ(lib.write_gds(name.c_str(), 199, nullptr), gdstk::ErrorCode::NoError);
    const auto layout = Layout::readGds(name, "root");
    EXPECT_NEAR(layout.databaseUnitMeters(), 1e-9, 1e-18);
    const auto queried = layout.query({290, 50, 350, 90}, {metal, otherMetal});
    ASSERT_EQ(queried.at(metal).size(), 1);
    EXPECT_EQ(GetBounds(queried.at(metal)).left, 300);
    EXPECT_EQ(GetBounds(queried.at(metal)).bottom, 80);
    EXPECT_EQ(GetBounds(queried.at(otherMetal)).left, 320);
    EXPECT_EQ(GetBounds(queried.at(otherMetal)).top, 68);

    path->scale_width = false;
    ref->magnification = 2;
    const auto status = lib.write_gds(name.c_str(), 199, nullptr);
    lib.free_all();
    EXPECT_EQ(status, gdstk::ErrorCode::NoError);
    EXPECT_THROW(Layout::readGds(name, "root"), std::runtime_error);
    std::filesystem::remove(name);
}

TEST(Netlist, PreservesNamedTerminalConnectivity) {
    std::istringstream spice("* flattened\nR1 IN MID 1k\nM1 OUT MID 0\n+ 0 NMOS\n.end\n");
    const auto graph = readSpice(spice);
    EXPECT_EQ(graph.netOf("R1:2"), "MID");
    EXPECT_EQ(graph.netOf("m1:2"), "MID");
    EXPECT_EQ(graph.terminalsByNet.at("0").size(), 2);
}

TEST(Pipeline, LocalizesOneBreakAcrossTileAndPatchBoundariesDeterministically) {
    const LayerGeometry design{{metal, {box(15, 20, 145, 105)}}};
    auto image = blank();
    draw(image, {15, 20, 57, 85});
    draw(image, {88, 20, 57, 85});
    auto left = patch(image);
    left.id = "left";
    left.core = {0, 0, 80, 120};
    auto right = patch(image);
    right.id = "right";
    right.core = {80, 0, 80, 120};
    const std::vector<Patch> patches{left, right};
    Options options;
    options.tileSize = 32;
    options.minTileSize = 16;
    options.maxShapesPerTile = 1;
    options.toleranceDbu = 1;
    const auto serial = compare(design, patches, {}, options);
    ASSERT_EQ(serial.defects.size(), 1);
    EXPECT_EQ(serial.defects[0].kind, "broken_line");
    EXPECT_NEAR(serial.defects[0].bounds.left, 72, 1);
    EXPECT_NEAR(serial.defects[0].bounds.right, 88, 1);
    EXPECT_FALSE(serial.defects[0].electrical);
    options.threads = 4;
    EXPECT_EQ(toJson(serial), toJson(compare(design, patches, {}, options)));
}

TEST(Pipeline, PreservesAHoleInSegmentedGeometry) {
    auto image = blank();
    draw(image, {20,20,100,80});
    image(cv::Rect{55,45,25,25}).setTo(16);
    EXPECT_TRUE(contains(compare({{metal, {box(20,20,120,100)}}}, {patch(image)}),
                         "missing_structure"));
}

TEST(Pipeline, SuppressesDisagreementInsideThePositionTolerance) {
    auto image = blank();
    draw(image, {21,20,100,80});
    EXPECT_TRUE(compare({{metal, {box(20,20,120,100)}}}, {patch(image)}).defects.empty());
}

TEST(Connectivity, ConfirmsAnOpenUsingMappedTerminalsInCompleteCoverage) {
    auto image = blank();
    draw(image, {10,30,55,16});
    draw(image, {80,30,60,16});
    Connectivity c;
    c.conductors = {metal};
    c.anchors = {{"R1:1", metal, {20,38}}, {"R2:1", metal, {130,38}}};
    c.netlist.terminalsByNet = {{"net", {"R1:1","R2:1"}}};
    c.completeCoverage = true;
    EXPECT_TRUE(contains(compare({{metal,{box(10,30,140,46)}}}, {patch(image)}, c), "open"));
    c.completeCoverage = false;
    EXPECT_FALSE(contains(compare({{metal,{box(10,30,140,46)}}}, {patch(image)}, c), "open"));
}

TEST(Connectivity, RequiresAValidContactToConfirmCrossLayerShorts) {
    const LayerGeometry design{{metal, {box(10,45,140,75)}},
                               {otherMetal, {box(60,10,85,110)}}};
    auto first = blank();
    auto second = blank();
    auto cut = blank();
    draw(first, {10,45,130,30});
    draw(second, {60,10,25,100});
    draw(cut, {65,50,10,10});
    Connectivity c;
    c.conductors = {metal, otherMetal};
    c.anchors = {{"R1:1", metal, {20,60}}, {"R2:1", otherMetal, {72,90}}};
    c.netlist.terminalsByNet = {{"A", {"R1:1"}}, {"B", {"R2:1"}}};
    c.completeCoverage = true;
    const std::vector<Patch> patches{patch(first), patch(second, otherMetal), patch(cut, via)};
    EXPECT_FALSE(contains(compare(design, patches, c), "short"));
    c.contacts = {{via, metal, otherMetal}};
    EXPECT_TRUE(contains(compare(design, patches, c), "short"));
    EXPECT_FALSE(contains(compare(design, {patch(first), patch(second, otherMetal)}, c), "short"));
}

TEST(Pipeline, RotatedRegistrationIsIndependentOfTileSize) {
    auto image = blank();
    draw(image, {10,16,132,78});
    auto input = patch(image);
    const Affine affine{cv::Matx23d{1.9, -0.6, 100, 0.6, 1.9, 100}};
    for (auto& lm : input.landmarks) lm.dbu = affine(lm.pixel);
    const LayerGeometry empty;
    Options options;
    options.tileSize = 512;
    options.minTileSize = 8;
    options.halo = 0;
    const auto wide = compare(empty, {input}, {}, options);
    ASSERT_EQ(wide.defects.size(), 1);
    options.tileSize = 9;
    const auto tiled = compare(empty, {input}, {}, options);
    ASSERT_EQ(tiled.defects.size(), 1);
    EXPECT_EQ(tiled.defects.front().areaDbu2, wide.defects.front().areaDbu2);
}

TEST(Connectivity, DoesNotLabelAnUnrelatedNotchAsAnOpen) {
    auto image = blank();
    draw(image, {10,30,55,20});
    draw(image, {80,30,60,20});
    image(cv::Rect{29,30,9,8}).setTo(16);
    Connectivity c;
    c.conductors = {metal};
    c.anchors = {{"R1:1", metal, {20,40}}, {"R2:1", metal, {130,40}}};
    c.netlist.terminalsByNet = {{"net", {"R1:1","R2:1"}}};
    c.completeCoverage = true;
    const auto report = compare({{metal, {box(10,30,140,50)}}}, {patch(image)}, c);
    int opens = 0;
    for (const auto& defect : report.defects) {
        if (defect.kind != "open") continue;
        ++opens;
        EXPECT_NEAR(defect.bounds.left, 65, 1);
    }
    EXPECT_EQ(opens, 1);
}

TEST(Pipeline, DistinguishesAWholeLineShiftFromWidthChange) {
    const LayerGeometry design{{metal, {box(30, 30, 105, 80)}}};
    auto image = blank();
    draw(image, {34, 30, 75, 50});
    const auto result = compare(design, {patch(image)});
    EXPECT_TRUE(contains(result, "edge_displacement"));
    EXPECT_FALSE(contains(result, "width_variation"));
}

TEST(Pipeline, DetectsReducedSpacingWithoutAssigningAShort) {
    const LayerGeometry design{{metal, {box(20, 30, 60, 80), box(70, 30, 115, 80)}}};
    auto image = blank();
    draw(image, {20, 30, 47, 50});
    draw(image, {70, 30, 45, 50});
    const auto result = compare(design, {patch(image)});
    EXPECT_TRUE(contains(result, "spacing_deviation"));
    EXPECT_FALSE(contains(result, "short"));
}

TEST(Job, AnalyzesLayoutImageAndNetlistFilesWithRelativePaths) {
    const auto root = std::filesystem::temp_directory_path() /
        ("geotrace-job-" + std::to_string(getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(root));
    struct Cleanup {
        std::filesystem::path root;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(root, error); }
    } cleanup{root};

    gdstk::Library lib{};
    lib.init("test", 1e-6, 1e-9);
    auto* cell = static_cast<gdstk::Cell*>(gdstk::allocate_clear(sizeof(gdstk::Cell)));
    cell->init("TOP");
    lib.cell_array.append(cell);
    auto* p = static_cast<gdstk::Polygon*>(gdstk::allocate_clear(sizeof(gdstk::Polygon)));
    *p = gdstk::rectangle({0.01, 0.03}, {0.14, 0.05}, gdstk::make_tag(1, 0));
    cell->polygon_array.append(p);
    const auto status = lib.write_gds((root / "layout.gds").c_str(), 199, nullptr);
    lib.free_all();
    ASSERT_EQ(status, gdstk::ErrorCode::NoError);

    auto image = blank();
    draw(image, {10,30,55,20});
    draw(image, {80,30,60,20});
    ASSERT_TRUE(cv::imwrite((root / "patch.png").string(), image));
    std::ofstream(root / "design.sp") << "R1 N A 1k\nR2 N B 1k\n";
    const auto manifest = root / "job.json";
    std::ofstream(manifest) << R"JSON({
      "gds":"layout.gds",
      "patches":[{"id":"sem","image":"patch.png","layer":[1,0],"landmarks":[
        {"pixel":[0,0],"dbu":[0,0]}, {"pixel":[160,0],"dbu":[160,0]},
        {"pixel":[0,120],"dbu":[0,120]}, {"pixel":[160,120],"dbu":[160,120]}
      ]}],
      "connectivity":{"netlist":"design.sp","conductors":[[1,0]],"complete_coverage":true,
        "anchors":[{"terminal":"R1:1","layer":[1,0],"point_dbu":[20,40]},
                   {"terminal":"R2:1","layer":[1,0],"point_dbu":[130,40]}]}
    })JSON";
    const Exports exports{root / "marked.gds", root / "images"};
    const auto report = runJob(manifest, exports);
    ASSERT_TRUE(report.markerLayer);
    const auto original = Layout::readGds(root / "layout.gds");
    const auto marked = Layout::readGds(exports.markedGds);
    EXPECT_EQ(marked.query({0, 0, 160, 120}, {metal}), original.query({0, 0, 160, 120}, {metal}));
    const auto overlays = marked.query({0, 0, 160, 120}, {{*report.markerLayer, 0}});
    EXPECT_EQ(GetBounds(overlays.at({*report.markerLayer, 0})).left, 65);
    EXPECT_EQ(GetBounds(overlays.at({*report.markerLayer, 0})).right, 80);
    const auto patchImage = cv::imread((exports.images / "patch-1.png").string());
    ASSERT_EQ(patchImage.size(), cv::Size(160, 120));
    const auto center = patchImage.at<cv::Vec3b>(40, 72);
    EXPECT_NE(center[0], center[2]);
    EXPECT_FALSE(cv::imread((exports.images / "whole-layout.png").string()).empty());
    EXPECT_THROW(runJob(manifest, exports), std::runtime_error);
    ASSERT_EQ(report.registrations.size(), 1);
    EXPECT_TRUE(contains(report, "open"));
    EXPECT_NE(toJson(report).find("\"kind\": \"open\""), std::string::npos);
}

TEST(Pipeline, AdaptivePairedDetectsBothPolaritiesAfterAffineDrift) {
    cv::Mat clean(64, 64, CV_8U, cv::Scalar(42));
    clean(cv::Rect(16, 8, 32, 48)).setTo(138);
    cv::Mat observed;
    clean.convertTo(observed, CV_8U, 0.6, 40);
    const auto input = [&](const cv::Mat& image) {
        Patch p;
        p.id = "pair";
        p.layer = metal;
        p.load = [image] { return image; };
        p.pairedReference = PairedReference{[clean] { return clean; }, {}, clean.size(), 90, 10};
        return p;
    };
    const LayerGeometry design{{metal, {box(16, 8, 48, 56)}}};
    Options options;
    options.pairedSeedSigma = 6;
    options.pairedGrowSigma = 3;
    EXPECT_TRUE(compare(design, {input(observed)}, {}, options).defects.empty());
    observed(cv::Rect(26, 20, 6, 6)).setTo(65);
    observed(cv::Rect(48, 30, 6, 6)).setTo(123);
    const auto report = compare(design, {input(observed)}, {}, options);
    ASSERT_EQ(report.defects.size(), 2);
    EXPECT_TRUE(contains(report, "missing_structure"));
    EXPECT_TRUE(std::ranges::any_of(report.defects, [](const auto& defect) {
        return defect.bounds.left >= 48 && defect.areaDbu2 > 0;
    }));

    auto weak = clean.clone();
    weak(cv::Rect(25, 20, 8, 8)).setTo(129);
    weak(cv::Rect(27, 22, 4, 4)).setTo(108);
    weak(cv::Rect(35, 35, 4, 4)).setTo(129); // A weak island without a seed.
    options.pairedSeedSigma = 6;
    options.pairedGrowSigma = 0;
    const auto seeds = compare(design, {input(weak)}, {}, options);
    options.pairedGrowSigma = 4;
    const auto grown = compare(design, {input(weak)}, {}, options);
    ASSERT_EQ(seeds.defects.size(), 1);
    ASSERT_EQ(grown.defects.size(), 1);
    EXPECT_GT(grown.defects[0].areaDbu2, seeds.defects[0].areaDbu2);

    auto halo = weak.clone();
    halo(cv::Rect(3, 20, 10, 10)).setTo(70);
    halo(cv::Rect(5, 22, 6, 6)).setTo(142);
    const auto broad = compare(design, {input(halo)}, {}, options);
    options.pairedAddedPeakFraction = 0.65;
    const auto trimmed = compare(design, {input(halo)}, {}, options);
    ASSERT_EQ(broad.defects.size(), 2);
    ASSERT_EQ(trimmed.defects.size(), 2);
    EXPECT_LT(trimmed.defects[0].areaDbu2, broad.defects[0].areaDbu2);
    EXPECT_EQ(trimmed.defects[1].areaDbu2, broad.defects[1].areaDbu2);

}

TEST(Pipeline, AdaptiveBridgeRecoversContactsAndSuppressesEdgeHalos) {
    cv::Mat clean(64, 64, CV_8U, cv::Scalar(42));
    clean(cv::Rect(8, 8, 12, 48)).setTo(138);
    clean(cv::Rect(44, 8, 12, 48)).setTo(138);
    auto observed = clean.clone();
    observed(cv::Rect(20, 28, 24, 4)).setTo(138);
    observed(cv::Rect(20, 28, 2, 4)).setTo(105);
    observed(cv::Rect(42, 28, 2, 4)).setTo(105);
    observed(cv::Rect(18, 28, 2, 4)).setTo(110);
    Patch p;
    p.id = "bridge";
    p.layer = metal;
    p.load = [observed] { return observed; };
    p.pairedReference = PairedReference{[clean] { return clean; }, {}, clean.size(), 90, 10};
    const LayerGeometry design{{metal, {box(8, 8, 20, 56), box(44, 8, 56, 56)}}};
    Options options;
    options.pairedSeedSigma = 6;
    options.pairedGrowSigma = 4.5;
    options.pairedAddedPeakFraction = 0.65;
    options.pairedBridgeRadius = 2;
    const auto report = compare(design, {p}, {}, options);
    ASSERT_EQ(report.defects.size(), 1);
    EXPECT_TRUE(contains(report, "potential_bridge"));
}

TEST(Pipeline, V3CompensatesPairedTranslationAndKeepsNominalCoordinates) {
    cv::Mat clean(64,64,CV_8U,cv::Scalar(42));
    clean(cv::Rect(10,8,16,48)).setTo(150);
    clean(cv::Rect(38,8,12,36)).setTo(150);
    auto observe=[&](cv::Mat source) {
        cv::Mat shifted;
        cv::warpAffine(source,shifted,cv::Matx23d{1,0,2,0,1,-1},source.size(),
                       cv::INTER_LINEAR,cv::BORDER_REFLECT_101);
        return shifted;
    };
    auto shifted=observe(clean);
    Patch p;
    p.id="v3";
    p.layer=metal;
    p.load=[&shifted] { return shifted; };
    p.pairedReference=PairedReference{[clean] { return clean; },{},clean.size(),90,10};
    LayerGeometry design{{metal,{box(10,8,26,56),box(38,8,50,44)}}};
    Options options;
    options.pairedSeedSigma=6;
    options.pairedGrowSigma=4.5;
    options.pairedAddedPeakFraction=.65;
    options.pairedBridgeRadius=2;
    options.pairedV3Stage=1;
    auto control=compare(design,{p},{},options);
    EXPECT_TRUE(control.defects.empty());
    ASSERT_TRUE(control.registrations.front().second.pairedDisplacement);
    const auto displacement=*control.registrations.front().second.pairedDisplacement;
    EXPECT_NEAR(displacement.x,2,.25);
    EXPECT_NEAR(displacement.y,-1,.25);
    auto broken=clean.clone();
    broken(cv::Rect(10,28,16,6)).setTo(42);
    shifted=observe(broken);
    auto defect=compare(design,{p},{},options);
    EXPECT_TRUE(contains(defect,"broken_line"));
    ASSERT_EQ(defect.defects.size(),1);
    EXPECT_NEAR(defect.defects.front().bounds.top,28,2);
    EXPECT_NEAR(defect.defects.front().bounds.bottom,34,2);
}

TEST(Pipeline, V3ReportsUnidentifiableShiftAlongAnInvariantWire) {
    cv::Mat clean(64,64,CV_8U,cv::Scalar(42));
    clean(cv::Rect(20,0,12,64)).setTo(150);
    auto first=clean.clone(),second=clean.clone();
    first(cv::Rect(20,20,12,2)).setTo(42);
    second(cv::Rect(20,26,12,2)).setTo(42);
    cv::Mat observedA,observedB;
    cv::warpAffine(first,observedA,cv::Matx23d{1,0,0,0,1,3},first.size(),cv::INTER_NEAREST,cv::BORDER_REFLECT_101);
    cv::warpAffine(second,observedB,cv::Matx23d{1,0,0,0,1,-3},second.size(),cv::INTER_NEAREST,cv::BORDER_REFLECT_101);
    ASSERT_EQ(cv::norm(observedA,observedB,cv::NORM_INF),0);
    Patch p;
    p.id="ambiguous";
    p.layer=metal;
    p.load=[observedA]{return observedA;};
    p.pairedReference=PairedReference{[clean]{return clean;},{},clean.size(),90,10};
    Options options;
    options.pairedSeedSigma=6;
    options.pairedGrowSigma=4.5;
    options.pairedV3Stage=4;
    const auto report=compare({{metal,{box(20,0,32,64)}}},{p},{},options);
    EXPECT_TRUE(report.registrations.front().second.pairedFitAmbiguous);
    EXPECT_NE(toJson(report).find("review_required"),std::string::npos);
}

TEST(Pipeline, ProductionPairedRequiresIndependentMeasurementEvidence) {
    cv::Mat clean(64,64,CV_8U,cv::Scalar(42));
    clean(cv::Rect(15,8,12,48)).setTo(150);
    cv::Mat blank=cv::Mat::zeros(clean.size(),CV_8U);
    Options options;
    options.pairedSeedSigma=6; options.pairedGrowSigma=4.5; options.pairedV3Stage=6;
    for(const auto& identical : {blank,clean}) {
        Patch p;
        p.id="duplicate"; p.layer=metal;
        p.load=[identical]{return identical;};
        p.pairedReference=PairedReference{[identical]{return identical;},{},identical.size(),90,10};
        const auto report=compare({{metal,{box(15,8,27,56)}}},{p},{},options);
        EXPECT_TRUE(report.registrations.front().second.pairedInputUnverified);
        EXPECT_TRUE(report.registrations.front().second.core.empty());
        EXPECT_NE(toJson(report).find("review_required"),std::string::npos);
    }
}

TEST(Pipeline, V3RefinesSmallInteriorRemovalWithReferenceOptics) {
    auto render=[](const cv::Mat& occupancy) {
        cv::Mat blurred,dx,dy,edge,gray;
        float coefficients[]{1.f/16,4.f/16,6.f/16,4.f/16,1.f/16};
        const cv::Mat kernel(1,5,CV_32F,coefficients);
        cv::sepFilter2D(occupancy,blurred,CV_32F,kernel,kernel);
        cv::Sobel(blurred,dx,CV_32F,1,0,1);
        cv::Sobel(blurred,dy,CV_32F,0,1,1);
        cv::magnitude(dx,dy,edge);
        cv::Mat signal=42+96*blurred+102*edge+12*dx;
        signal.convertTo(gray,CV_8U);
        return gray;
    };
    cv::Mat occupancy(64,64,CV_32F,cv::Scalar(0));
    occupancy(cv::Rect(10,8,44,48)).setTo(1);
    const auto clean=render(occupancy);
    occupancy(cv::Rect(28,28,4,4)).setTo(0);
    const auto observed=render(occupancy);
    Patch p;
    p.id="small-removal";
    p.layer=metal;
    p.load=[observed]{return observed;};
    p.pairedReference=PairedReference{[clean]{return clean;},{},clean.size(),90,10};
    LayerGeometry design{{metal,{box(10,8,54,56)}}};
    Options options;
    options.pairedSeedSigma=6;
    options.pairedGrowSigma=4.5;
    options.pairedAddedPeakFraction=.65;
    options.pairedBridgeRadius=2;
    options.pairedV3Stage=3;
    options.toleranceDbu=0;
    options.minAreaDbu2=1;
    const auto result=compare(design,{p},{},options);
    ASSERT_EQ(result.defects.size(),1);
    EXPECT_TRUE(contains(result,"missing_structure"));
    EXPECT_EQ(result.defects.front().bounds.left,28);
    EXPECT_EQ(result.defects.front().bounds.right,32);
    EXPECT_EQ(result.defects.front().bounds.top,28);
    EXPECT_EQ(result.defects.front().bounds.bottom,32);
    EXPECT_NE(toJson(result).find("measurement_status"),std::string::npos);
    occupancy(cv::Rect(42,40,4,4)).setTo(0);
    const auto two=render(occupancy);
    p.load=[two]{return two;};
    const auto multiple=compare(design,{p},{},options);
    ASSERT_EQ(multiple.defects.size(),2);
    EXPECT_TRUE(std::ranges::all_of(multiple.defects,[](const auto& d){return d.kind=="missing_structure";}));
}

TEST(Pipeline, V3ForwardSearchLocatesDefectInIndependentlyBlurredPair) {
    auto render=[](const cv::Mat& occupancy,double blur) {
        cv::Mat dx,dy,edge,signal,gray;
        cv::Sobel(occupancy,dx,CV_32F,1,0,1);
        cv::Sobel(occupancy,dy,CV_32F,0,1,1);
        cv::magnitude(dx,dy,edge);
        signal=42+96*occupancy+102*edge+12*dx;
        signal.convertTo(gray,CV_8U);
        cv::GaussianBlur(gray,gray,{},blur);
        return gray;
    };
    cv::Mat occupancy(64,64,CV_32F,cv::Scalar(0));
    occupancy(cv::Rect(8,8,21,48)).setTo(1);
    occupancy(cv::Rect(39,10,15,38)).setTo(1);
    auto clean=render(occupancy,1);
    auto control=render(occupancy,2);
    occupancy(cv::Rect(15,26,6,6)).setTo(0);
    auto observed=render(occupancy,2);
    auto addNoise=[](cv::Mat image,int seed) {
        cv::Mat noise(image.size(),CV_16S),output;
        cv::RNG random(seed);
        random.fill(noise,cv::RNG::NORMAL,0,3);
        cv::add(image,noise,output,cv::noArray(),CV_8U);
        return output;
    };
    clean=addNoise(clean,10);
    observed=addNoise(observed,11);
    control=addNoise(control,12);
    Patch p;
    p.id="blurred";
    p.layer=metal;
    p.load=[&observed]{return observed;};
    p.pairedReference=PairedReference{[clean]{return clean;},{},clean.size(),90,10};
    LayerGeometry design{{metal,{box(8,8,29,56),box(39,10,54,48)}}};
    Options options;
    options.pairedSeedSigma=6;
    options.pairedGrowSigma=4.5;
    options.pairedAddedPeakFraction=.65;
    options.pairedBridgeRadius=2;
    options.pairedV3Stage=4;
    options.toleranceDbu=0;
    options.minAreaDbu2=1;
    auto result=compare(design,{p},{},options);
    ASSERT_EQ(result.defects.size(),1);
    EXPECT_TRUE(contains(result,"missing_structure"));
    EXPECT_NEAR(result.defects.front().bounds.left,15,2);
    EXPECT_NEAR(result.defects.front().bounds.right,21,2);
    EXPECT_NEAR(result.defects.front().bounds.top,26,2);
    EXPECT_NEAR(result.defects.front().bounds.bottom,32,2);
    observed=control;
    EXPECT_TRUE(compare(design,{p},{},options).defects.empty());
}

TEST(SemSynth, ImportsPairedPatchesAndFindsConnectivityChanges) {
    const auto root = std::filesystem::temp_directory_path() /
        ("geotrace-semsynth-" + std::to_string(getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(root));
    struct Cleanup {
        std::filesystem::path root;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(root, error); }
    } cleanup{root};
    std::filesystem::create_directory(root / "sem");
    std::filesystem::create_directory(root / "clean");
    const auto layout = root / "original.gds";
    const auto writeLayout = [](const std::filesystem::path& file,
                                const std::vector<std::pair<double, double>>& spans) {
        gdstk::Library lib{};
        lib.init("test", 1e-6, 1e-9);
        auto* cell = static_cast<gdstk::Cell*>(gdstk::allocate_clear(sizeof(gdstk::Cell)));
        cell->init("TOP");
        lib.cell_array.append(cell);
        for (const auto& [left, right] : spans) {
            auto* p = static_cast<gdstk::Polygon*>(gdstk::allocate_clear(sizeof(gdstk::Polygon)));
            *p = gdstk::rectangle({left, 0.07}, {right, 0.09}, gdstk::make_tag(1, 0));
            cell->polygon_array.append(p);
        }
        const auto status = lib.write_gds(file.c_str(), 199, nullptr);
        lib.free_all();
        return status;
    };
    ASSERT_EQ(writeLayout(layout, {{0.01, 0.14}}), gdstk::ErrorCode::NoError);

    std::ofstream(root / "config.json") << R"JSON({
      "top_cell":"TOP","layer":1,"datatype":0,"dbu_per_pixel":1,
      "imaging":{"background":16,"material_contrast":214}
    })JSON";
    std::ofstream(root / "manifest.csv")
        << "col,row,x_min_dbu,y_min_dbu,x_max_dbu,y_max_dbu,nm_per_pixel,changed_pixels,sem,clean,mask\n"
           "0,0,0,0,80,120,1,0,sem/0_0.png,clean/0_0.png,mask/0_0.png\n"
           "1,0,80,0,160,120,1,0,sem/1_0.png,clean/1_0.png,mask/1_0.png\n";

    auto clean = blank();
    draw(clean, {10,30,130,20});
    draw(clean, {25,93,25,12}); // Common imaging artifact, outside the design.
    const auto save = [&](std::string_view channel, const cv::Mat& data) {
        const auto folder = root / channel;
        return cv::imwrite((folder / "0_0.png").string(), data({0,0,80,120})) &&
               cv::imwrite((folder / "1_0.png").string(), data({80,0,80,120}));
    };
    ASSERT_TRUE(save("clean", clean));
    ASSERT_TRUE(save("sem", clean));
    EXPECT_TRUE(runSemSynthJob(layout, root).defects.empty());

    auto edited = clean.clone();
    edited(cv::Rect{70,30,20,20}).setTo(16);
    ASSERT_TRUE(save("sem", edited));
    const auto report = runSemSynthJob(layout, root);
    ASSERT_EQ(report.defects.size(), 1);
    EXPECT_EQ(report.defects[0].kind, "broken_line");
    EXPECT_EQ(report.defects[0].bounds.left, 70);
    EXPECT_EQ(report.defects[0].bounds.right, 90);
    EXPECT_EQ(report.defects[0].bounds.top, 70);
    EXPECT_EQ(report.defects[0].bounds.bottom, 90);

    const auto second = root / "second-layer";
    std::filesystem::create_directories(second / "clean");
    std::filesystem::create_directories(second / "sem");
    std::filesystem::copy_file(root / "manifest.csv", second / "manifest.csv");
    std::ofstream(second / "config.json") << R"JSON({
      "top_cell":"TOP","layer":2,"datatype":0,"dbu_per_pixel":1,
      "imaging":{"background":16,"material_contrast":214}
    })JSON";
    const auto noMaterial = blank();
    auto added = blank();
    draw(added, {20,30,10,12});
    for (int col = 0; col < 2; ++col) {
        const auto name = std::to_string(col) + "_0.png";
        const cv::Rect roi{col * 80, 0, 80, 120};
        ASSERT_TRUE(cv::imwrite((second / "clean" / name).string(), noMaterial(roi)));
        ASSERT_TRUE(cv::imwrite((second / "sem" / name).string(), added(roi)));
    }
    const auto batch = root / "batch.json";
    std::ofstream(batch) << R"JSON({"datasets":[".","second-layer"]})JSON";
    const auto batched = runSemSynthBatch(layout, batch);
    EXPECT_EQ(batched.registrations.size(), 4);
    ASSERT_EQ(batched.defects.size(), 2);
    EXPECT_TRUE(contains(batched, "broken_line"));
    EXPECT_TRUE(contains(batched, "unexpected_structure"));

    const auto separated = root / "separated.gds";
    ASSERT_EQ(writeLayout(separated, {{0.01, 0.07}, {0.09, 0.14}}), gdstk::ErrorCode::NoError);
    auto baseline = blank();
    draw(baseline, {10,30,60,20});
    draw(baseline, {90,30,50,20});
    // Beam blur makes one pixel beyond each original endpoint look occupied.
    draw(baseline, {70,35,1,10});
    draw(baseline, {89,35,1,10});
    auto bridged = baseline.clone();
    draw(bridged, {70,35,20,10});
    ASSERT_TRUE(save("clean", baseline));
    ASSERT_TRUE(save("sem", bridged));
    std::ofstream(root / "circuit.sp") << "R1 LEFT A 1k\nR2 RIGHT B 1k\n";
    const auto settings = root / "settings.json";
    std::ofstream(settings) << R"JSON({
      "options":{"threads":2},
      "connectivity":{"netlist":"circuit.sp","conductors":[[1,0]],"complete_coverage":true,
        "anchors":[{"terminal":"R1:1","layer":[1,0],"point_dbu":[20,80]},
                   {"terminal":"R2:1","layer":[1,0],"point_dbu":[130,80]}]}
    })JSON";
    const auto shortReport = runSemSynthJob(separated, root, settings);
    EXPECT_TRUE(contains(shortReport, "potential_bridge"));
    EXPECT_TRUE(contains(shortReport, "short"));

    // CSV dimensions must match both image channels.
    ASSERT_TRUE(cv::imwrite((root / "clean/0_0.png").string(), clean({0,0,79,120})));
    EXPECT_THROW(runSemSynthJob(layout, root), std::runtime_error);
}

TEST(Connectivity, ReportsCombinedCutsAndBridgesInOneRun) {
    const LayerGeometry design{{metal, {box(10,20,145,36), box(10,60,45,80),
                                       box(60,60,95,80), box(110,60,145,80)}}};
    auto image = blank();
    draw(image, {10,20,30,16});
    draw(image, {55,20,40,16});
    draw(image, {110,20,35,16});
    draw(image, {10,60,135,20});
    draw(image, {20,90,10,12});
    Connectivity c;
    c.conductors = {metal};
    c.anchors = {{"R1:1", metal, {20,28}}, {"R2:1", metal, {130,28}},
                 {"R3:1", metal, {20,70}}, {"R4:1", metal, {130,70}}};
    c.netlist.terminalsByNet = {{"LINE", {"R1:1","R2:1"}}, {"LEFT",{"R3:1"}}, {"RIGHT",{"R4:1"}}};
    c.completeCoverage = true;

    const auto report = compare(design, {patch(image)}, c);
    const auto count = [&](std::string_view kind) {
        return std::ranges::count_if(report.defects, [kind](const auto& defect) {
            return defect.kind == kind;
        });
    };
    EXPECT_EQ(count("broken_line"), 2);
    EXPECT_EQ(count("potential_bridge"), 2);
    EXPECT_EQ(count("unexpected_structure"), 1);
    const auto json = toJson(report);
    EXPECT_NE(json.find("\"kind\": \"open\""), std::string::npos);
    EXPECT_NE(json.find("\"kind\": \"short\""), std::string::npos);
}
