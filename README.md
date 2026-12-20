# GeoTrace V3H

GeoTrace is a C++20 tool for finding semiconductor layout defects in SEM images. It compares nominal GDSII geometry with registered SEM patches, finds missing or added material, and reports changes such as broken lines, potential bridges, and unexpected structures. It reads SEMSynth datasets directly and can combine multiple layers in one run.

## V3H release

V3H is the hardened, opt-in paired detector (stage 6). It checks invalid and duplicate image pairs, estimates bounded similarity transformations, compensates smooth radiometric drift, and reports inspection and electrical-verification status. It retains the earlier analytical stages for reproducibility.

```sh
build/geotrace --semsynth original.gds dataset/ v3h.json > report.json
```

A report with `measurement_status: review_required` is unresolved, including when its findings array is empty. `electrical_verification_complete: false` likewise requires additional evidence. V3H is a research qualification candidate and has not been validated for autonomous production inspection or physical SEM captures. See [V3H validation results](docs/v3h-validation.md) and the [reference guide](docs/reference.md#v3h-paired-inspection).

## Wallace tree results

GeoTrace found all three injected defects across **128 synthetic SEM patches** from Metal 2 and Metal 3 of a 4-bit Wallace tree multiplier. Each patch was sampled at **10 nm per pixel**.

![Full Wallace tree layout with three numbered defect markers](evidence/wallace-tree/images/whole-layout.png)

| Marker | Finding | Layer | Annotated patch |
| --- | --- | --- | --- |
| 1 | Potential bridge | Metal 2 · 13/0 | [Patch 13](evidence/wallace-tree/images/patch-13.png) |
| 2 | Broken line | Metal 2 · 13/0 | [Patch 5](evidence/wallace-tree/images/patch-5.png) |
| 3 | Unexpected material | Metal 3 · 15/0 | [Patch 65](evidence/wallace-tree/images/patch-65.png) |

An unchanged Metal 2 control yielded **zero findings** across 64 patches. In a separate validation of the induced cut, the detected region measured **70 × 280 nm** against a **70 × 300 nm** ground-truth mask, yielding **93.3% intersection over union**. The Wallace tree run used geometric inspection. Electrical verification requires mapped terminals and sufficient coverage of the relevant layers.

[Technical report (PDF)](evidence/wallace-tree/GeoTrace_Wallace_Tree_Findings.pdf) · [Defect report (JSON)](evidence/wallace-tree/report.json) · [Patch index](evidence/wallace-tree/images/index.json) · [Control report](evidence/wallace-tree/control-report.json) · [Cut validation](evidence/wallace-tree/validation.json)

## Build and test

On macOS with Homebrew and a C++20 toolchain:

```sh
git clone https://github.com/Yoshida28/geotrace.git
cd geotrace
brew install cmake tbb boost opencv clipper2 qhull nlohmann-json googletest
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CMake fetches and verifies the pinned Gdstk source. An offline build can use a local copy with `-DFETCHCONTENT_SOURCE_DIR_GDSTK=/path/to/gdstk-0.9.61`. The tests generate their own fixtures, including a paired SEMSynth-format dataset, and check that GeoTrace preserves the nominal geometry and aligns the exported marks. GeoTrace needs no Python runtime.

## Run an inspection

Supply the original GDSII and a completed SEMSynth export containing `config.json`, `manifest.csv`, and the paired `clean/` and `sem/` images.

```sh
build/geotrace --semsynth original.gds dataset/ > report.json
```

For a multilayer inspection, list the dataset directories in a batch JSON file. Paths are relative to that file and all datasets must share the same original layout and top cell.

```json
{
  "datasets": ["metal2", "metal3"],
  "options": {"threads": 4}
}
```

```sh
build/geotrace --semsynth-batch original.gds batch.json \
  --marked-gds marked.gds --images annotated > report.json
```

| Option | Output |
| --- | --- |
| Default | JSON with defect types, layers, polygons, bounds, and registration |
| `--marked-gds marked.gds` | A GDSII copy with defect rectangles on an unused layer |
| `--images annotated` | A whole-layout PNG, numbered SEM images for affected patches, and an image index |
| `--no-json` | Suppress the JSON report when you choose a GDS or image export |

Use new paths for the GDS and image exports. Marker numbers refer to positions in the JSON `defects` array, starting at 1. Use `marked_gds_layer` to find the annotation layer in a layout viewer.

### Reproduce the Wallace tree batch

The [run configuration](examples/wallace-tree/) holds the settings used for the published evidence. Reproducing this run requires the original Wallace tree GDSII and the SEMSynth executable. With those paths set as `ORIGINAL_GDS` and `SEMSYNTH`, run the following from the repository root.

```sh
example=examples/wallace-tree
run=$(mktemp -d)
cp "$example/batch.json" "$run/batch.json"

"$SEMSYNTH" run "$ORIGINAL_GDS" "$example/metal2-config.json" "$run/metal2" \
  --fit --patches 64 \
  --disconnect 274550 41000 274550 49000 274050 43500 275050 46500 \
  --connect 274550 57000 272650 57000 900

"$SEMSYNTH" run "$ORIGINAL_GDS" "$example/metal3-config.json" "$run/metal3" \
  --fit --patches 64 --add 30000 30000 31800 32000

build/geotrace --semsynth-batch "$ORIGINAL_GDS" "$run/batch.json" \
  --marked-gds "$run/marked.gds" --images "$run/annotated" > "$run/report.json"
```

## How it works

GeoTrace derives the pixel-to-GDS transform from the SEMSynth manifest. It compares occupancy in the paired images, converts material changes to polygons, and merges findings across patch boundaries. A spatial index narrows geometry queries and oneTBB schedules independent tiles. The image exporter reopens affected patches for annotation.

Electrical verification compares connectivity before and after reconstruction when you supply a supported SPICE netlist, terminal locations, and applicable conductor and contact rules. The standalone JSON job mode also supports landmark or feature-based registration. See the [configuration and integration reference](docs/reference.md) for these options, the C++ API, and benchmark instructions.

The published findings are from controlled synthetic images. Detectability depends on imaging contrast, sampling, covered layers, and the analysis thresholds.
