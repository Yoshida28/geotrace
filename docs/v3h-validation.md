# GeoTrace V3H validation

V3H extends the stage-5 GeoTrace V3 candidate with acquisition integrity checks, bounded similarity fitting, robust spatial radiometric compensation, conservative large-field handling, and explicit electrical-verification completeness. It has no trainable neural weights. All qualification results below are from synthetic SEM image pairs.

## Matched qualification results

| Track | Frozen V3 mask F1 | V3H mask F1 |
| --- | ---: | ---: |
| Wallace-tree nominal, 375 sites | 0.960 | 0.960 |
| Wallace-tree 87 independent-acquisition conditions | 0.802 | 0.802 |
| Wallace-tree 17 novel acquisition faults | 0.265 | 0.303 |
| Independent 400-site bitwise/barrel-shifter nominal | 0.978 | 0.978 |
| Independent 87-condition stress grid | 0.798 | 0.798 |
| Independent 17 novel faults with fresh acquisition seed | 0.215 | 0.261 |

Mask-instance F1 uses IoU ≥ 0.50, includes every site and averages equally across conditions for the stress tracks. The paired site-bootstrap improvement in novel-fault F1 is +0.038 (95% CI +0.033 to +0.043) on Wallace and +0.046 (+0.041 to +0.051) in the independent two-family test. Historical CNN training included these layout families.

On the Wallace 17-fault challenge, known positives with no finding and no review flag declined from 530 to 20 of 4,250 positive exposures. The three frozen Siamese CNN checkpoints average 545 such positives, with mean mask F1 0.107. V3H flags all blank-pair and duplicate-reference cases for review. Its review count increases from 3,605 to 5,154 of 6,375 fault exposures, so the reduction in silent misses depends partly on abstention. Novel-fault control findings decrease from 1,103 to 839 of 2,125 control exposures.

The final build replayed 39,375 conductor and 7,200 multilayer via site-condition cases with identical counts and decisions to the earlier stage-6 run. All 24 native, six Python and 22 CLI integrity tests passed.

## Remaining limitations

Only 32 of 87 historical Wallace conditions meet the 0.90 F1 engineering target. Nonrigid scan distortion, dropped rows, severe blur, anisotropic PSF, large-field specificity and degraded-image latency remain unresolved. Independent nominal via mask F1 is 0.957, but complete electrical verification is withheld on all 1,200 independently acquired stacks. Duplicate or unverified frames also increase review burden on nominal cases. Reliable scan identity and calibration would be needed to resolve these safely.

The larger-field stress screening (12 exposures at 640×640) achieved F1 0.156; all were marked for review. Independent larger-field screening achieved F1 0.308 over 12 exposures. The median 64×64 degraded native inspection time was 4.80 ms, above the existing relative runtime gate. These are CPU measurements excluding physical image acquisition and manufacturing integration.

V3H remains a research qualification candidate. No physical or instrument-calibrated SEM pairs were available, and autonomous production readiness remains unestablished. The original stage-5 configuration is retained in `v3.json` for comparison. The new frozen stage-6 configuration is `v3h.json`.
