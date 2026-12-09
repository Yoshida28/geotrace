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
