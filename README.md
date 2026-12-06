# Crosswalk and Pedestrian-Signal Detection (v1): Group-Aware Evaluation & Error Analysis

## Summary
A single-stage detector for crosswalks and red/green pedestrian signals in eye-level images, evaluated on group-aware splits, with a separate measure of the safety-critical error of reading red as green.

- **Goal:** detect crosswalks and the lit colour of pedestrian signals for a walking-assist prototype, and measure how often a red signal is reported as green.
- **Data and split:** 8,291 images (6,247 / 1,163 / 881). An audit found consecutive shots of the same place on both sides of the split, so images were re-split by group (same walk, video or folder, nearby frame numbers, near-duplicate hashes) before any test run.
- **Results (test, 3 seeds(0,1,2) , evaluated once):** mAP50 0.870 ± 0.006; red reported as green on 0.36% of red test signals (5 of 1,410 over three seeds, all from two images with suspected label errors).
- **Speed:** 12.2 ms per image on a Colab T4 GPU (FP32, batch 1, 640 px, incl. pre/post-processing), about 80 images/s. Not measured on a phone or edge device.
- **Main bottleneck found:** on validation, 51% of missed signals were localization misses (detected, but IoU < 0.50), not wrong colours.

## Demo

<p align="center">
  <img src="figures/demo_v1.gif" width="400" alt="v1 detector on a phone video of a Korean intersection: crosswalk and red/green pedestrian-signal boxes">
</p>

Qualitative demo on a phone video of a Korean intersection; this video was not used for training or evaluation. Detections are drawn frame by frame by the released v1 weights (YOLO26s, 640 px, seed 0) deployed in a Roboflow Workflow at confidence 0.35; people and the license plate are blurred.

### Research Motivation & Questions
When near-identical frames from one walk fall on both sides of a split, test scores can overstate performance on new places, and aggregate mAP weights all errors equally. In assistive navigation, misclassifying a red signal as green poses a severe safety risk. This study addresses two core questions:
1. **Generalization:** How well does the detector generalize to unseen walks and intersections under group-aware splitting?
2. **Safety-Critical Failure Rate:** When a pedestrian signal is red, how often does the detector falsely report green (`red_as_green`)?

**v1 Key Findings (YOLO26s, 640 px, 3 seeds, single-round test evaluation on 881 images):**
- Achieves **mAP50 0.870 ± 0.006** and **mAP50-95 0.520 ± 0.004**.
- False green reports on red signals (`red_as_green`) occurred in only **0.36 ± 0.12%** of test instances (all from two test images whose ground truth is suspected to be wrong; labels were not changed after the test run).
- The validation-to-test drop is larger in mAP50-95 (0.600 → 0.520) than in mAP50 (0.900 → 0.870); together with the validation failure breakdown below, this suggests localization error as one likely cause.

---

### Dataset & Leakage-Free Splitting Protocol
Annotated in Roboflow and exported in YOLO format. The final dataset (**ds_v4**) comprises **8,291 images (6,247 train / 1,163 valid / 881 test)** aggregated from Korean (AI Hub, custom eye-level captures) and international (PTL/ImVisible, Roboflow Universe) sources.

- **Conservative Annotation Policy:** Boxes cover the entire signal head (including dark countdown timers). Ambiguous signals (e.g., severe glare or distance) are left unlabeled so predictions count as false positives, preventing overconfident assertions. Full rules: [`docs/labeling_rules.md`](docs/labeling_rules.md).
- **Group-Aware Stratified Splitting:** Because continuous walks yield near-identical frames, images were clustered by folder/video origin, sequence proximity (gap ≤ 30), timestamp proximity (≤ 30 min), and perceptual hashing (`src/data/resplit_groups.py`).
- **Pre-Test Sensitivity Subsets:** Four test subsets (`no_seq`, `no_aug`, `clean`, `korea`) were frozen prior to test evaluation to audit potential sequence or augmentation leakage.

<details>
<summary><b>View Dataset Source Breakdown & Split History (ds_v1 → ds_v4)</b></summary>

#### Box & Image Distribution

| Split | Images | Crosswalk | Green | Red |
| --- | ---: | ---: | ---: | ---: |
| Train | 6,247 | 7,996 | 3,022 | 2,259 |
| Valid | 1,163 | 1,636 | 594 | 456 |
| Test | 881 | 1,338 | 341 | 470 |

#### Source Families

| Source or collection | Filename family | Train | Valid | Test |
| --- | --- | ---: | ---: | ---: |
| Own phone photos, Korea | `IMG_` (own) | 0 | 25 | 48 |
| Roboflow Universe, *Pedestrian Traffic Lights Final* (China subset) | `IMG_` (1750–2223) | 257 | 0 | 0 |
| Roboflow Universe, *Crosswalk&pedestrian light* | `KakaoTalk_20250331_` | 171 | 0 | 0 |
| Roboflow Universe, *Pedestrian Traffic Lights Final* | `KakaoTalk_20230802/03_` | 3 | 27 | 0 |
| KakaoTalk images, origin unconfirmed | `KakaoTalk_2022…`, `_20241120_`, `_202607…` | 3 | 17 | 39 |
| AI Hub pedestrian data, Korea | `MP_SEL_`, `MP_KSC_` | 1,499 | 321 | 324 |
| AI Hub stereo data, Korea | `ZED*` | 368 | 95 | 81 |
| PTL dataset, China | `heon_`, `john_`, `sam_` | 2,608 | 572 | 242 |
| Mixed web images, origin partly unconfirmed | `gpl-`, `Cross`, `Strisce`, numeric | 1,173 | 105 | 139 |
| Other families | various | 165 | 1 | 8 |
| **Total** | | **6,247** | **1,163** | **881** |

#### Split Evolution
- **Oct:** Discarded initial random split due to cross-split frame leakage.
- **Nov 14–20:** Removed 533 cross-export duplicates; audited chained clusters (`ds_v2`) and applied source-stratified group splitting (`ds_v3`).
- **Nov 20 (Pre-Test):** Removed 572 watermarked stock frames (`rpl`) for licensing and quality compliance, yielding `ds_v4`.
</details>

---

### Experimental Setup & Model Selection
- **Training:** Ultralytics 8.4.216, COCO-pretrained weights, 640 px, 50 epochs, batch 16 (Colab L4). Default online augmentations (mosaic disabled last 10 epochs, mild HSV jitter ±5° hue).
- **Architecture Selection (ds_v3 valid):** YOLO26s (mAP50 0.864) outperformed YOLO26n (0.855) and YOLO11s (0.837), achieving the highest green recall.
- **Resolution Ablation:** Training at 1280 px (one seed, validation only) did not improve green/red recall (0.828 → 0.815 / 0.874 → 0.868) and did not meet the pre-set criteria, so it was not run on the test set.

---

### Evaluation Results & Error Analysis

#### Quantitative Results (Mean ± Std across Seeds 0, 1, 2)

| Metric | Valid (1,163) | Test `full` (881) | Test `clean` (789) | Test `korea` (492) |
| --- | ---: | ---: | ---: | ---: |
| **mAP50** | 0.900 ± 0.004 | **0.870 ± 0.006** | 0.877 ± 0.003 | 0.862 ± 0.003 |
| **mAP50-95** | 0.600 ± 0.004 | **0.520 ± 0.004** | 0.523 ± 0.004 | 0.492 ± 0.007 |
| **Green Miss** | 12.2 ± 1.1% | **12.2 ± 0.3%** | - | 16.9 ± 0.9% |
| **Red Miss** | 9.9 ± 1.0% | **12.0 ± 0.3%** | - | 14.0 ± 0.6% |
| **`red_as_green`** | 0.44% | **0.36 ± 0.12%** | - | **0.0%** |

![Confusion matrix, test full, seed 0](figures/cm_test_full_s0_conf025_counts.png)

#### Failure Mode Breakdown (Validation, Seed 0, 1,050 signal boxes)
- **Localization vs. Classification:** Of all missed signals (conf ≥ 0.25, IoU ≥ 0.50), **51%** (70 of 136) were localization mismatches (IoU 0.10–0.50), **43%** were true misses or low-confidence detections, and **5%** were colour errors. Visual review suggests that many localization mismatches sit at the countdown-timer boundary, where some training labels box only the lit lamp; this is a hypothesis to be tested by the v2 relabel, not a measured share.
- **Test Integrity:** All 5 `red_as_green` instances across 3 seeds originated from two test images (`john_IMG_1009`, `sam_IMG_1301`) with suspected ground-truth annotation errors. To preserve single-round test integrity, labels were not altered post-evaluation.

![Representative validation cases](figures/examples_valid_s0.jpg)

---

### Methodological Limitations
1. **Experimental Rigor vs. Label Noise:** Post-hoc failure analysis revealed inconsistent countdown-timer boxes and unlabeled perpendicular signals. Rather than tuning on the test set, v1 was frozen as a baseline; targeted relabeling is scheduled for v2.
2. **Heuristic Grouping:** While sequence/hash clustering reduced leakage (`full` vs. `clean` mAP50 delta < 0.01), heuristic grouping cannot guarantee 100% distinct intersections.
3. **Small sample of colour errors:** `red_as_green` rests on two images, so 0.36% indicates that wrong-colour reports are rare on this test set, not a reliable rate estimate.
4. **Not a safety system:** v1 is a research prototype evaluated on still images, not a validated aid for crossing decisions.

---

### Research Roadmap (planned, not yet run)
v1 points to two problems: localization misses at the signal boundary and the asymmetric cost of colour errors. The planned next steps are:
1. **Label consistency (data-centric):** relabel countdown-timer heads and missing side signals under one rule, then re-score v1 and the retrained model on the same frozen Korean test set, to measure how much of the localization miss rate comes from labels.
2. **Safety-aware operating point:** green-confidence threshold vs. `red_as_green` and green-miss trade-off on validation, followed by a calibration check.
3. **Temporal consistency and countdown reading:** frame-level smoothing on video and OCR of the countdown timer.

A short write-up of the controlled data ablations (label quality vs. resolution vs. data size) is planned after these experiments.

