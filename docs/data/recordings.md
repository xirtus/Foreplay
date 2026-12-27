# Open Motion Recordings — License Audit & Wave 1 CMU Measurements (#1016)

Wave 1 inventory for `xirtus/Foreplay#1016`: primary-source license audit sorted into three heaps, sign-up forms awaiting Andreas, full `codepawl/cmu-mocap-glb` `skeleton/` corpus sizing, and real `foreplay-rehearsal --study` measurements on 316 representative non-breakdance CMU takes (after adding CMU ASF/AMC bone-name support to `crates/foreplay-rehearsal/src/fit.rs`).

No raw dataset files are committed to this repository; temporary downloads were deleted after measurement.

## 1. License Audit (Three Heaps)

Every classification cites the primary source URL checked on 2026-12-27 and quotes the deciding license sentence verbatim. Training and shipping into Instinct uses **Heap 1 only**.

### Heap 1 — Free (any use, or credit only)

| Collection | What | Access / Size | Primary URL | Deciding Sentence |
|---|---|---|---|---|
| **CMU Graphics Lab Mocap** | 2,426 takes (10.54 h, 2,276,379 frames @ 60 fps): idle/style, dance, basketball, soccer, football, baseball, golf (`63`, `64`), climb, sit, stretch, sneak, drink, swim, boxing, martial arts. | HF `skeleton/` GLB mirror: **1.198 GB** total (no login; live `mocap.cs.cmu.edu` timed out 2026-12-27, verified via Wayback snapshot). | [mocap.cs.cmu.edu (Wayback 2025-01-01)](https://web.archive.org/web/20250101000000/http://mocap.cs.cmu.edu/), [codepawl/cmu-mocap-glb](https://huggingface.co/datasets/codepawl/cmu-mocap-glb) | "This dataset of motions is free for all uses." (Credit note in mirror `LICENSES.md`: "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.") |
| **100STYLE** (Ian Mason) | >4M frames, 100 locomotion styles (`BR`, `BW`, `FR`, `FW`, `ID` idle, `SR`, `SW`, `TR1-3`), 60 fps, 28-bone Xsens BVH. | Zenodo `100STYLE.zip` = **1,468.5 MB** (`100Style-Labelled-Data.zip` = 14,751.6 MB), open access (`cc-by-4.0`). | [ianxmason.com/100style](https://www.ianxmason.com/100style/), [Zenodo 8127870](https://zenodo.org/records/8127870) | "This work is licensed under a Creative Commons Attribution 4.0 International License." |
| **AIST++ annotations only** (Google LLC) | 1,408 dance motion sequences (7.4-48.0 s), 10 genres, 30 subjects (3D keypoints & SMPL joint rotations). **Excludes source videos & music** (see Heap 2). | Motion Data Only = **306 MB**, 3D Keypoints = 834 MB, Complete = 2.3 GB. API code: Apache-2.0. | [google.github.io/aistplusplus_dataset/factsfigures.html](https://google.github.io/aistplusplus_dataset/factsfigures.html) | "The annotations are licensed by Google LLC under CC BY 4.0 license." |

**Trained model weights (separate from recorded mocap; not committed to git):**

| Model | Purpose | Primary URL | Deciding Sentence / Caveat |
|---|---|---|---|
| **NVIDIA Kimodo-SOMA-RP-v1.2** | Text/keyframe/path to 30-joint SOMA motion (fills gaps; verify contacts). | [nvidia/Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2), [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | "This model is ready for commercial use." / "NVIDIA claims no ownership rights in outputs." Needs Meta Llama 3 8B Instruct terms (Andreas accepts himself). **Do not use** `Kimodo-SMPLX-RP-v1` (gated separately). |
| **NVIDIA GEM-X** | Single-person video to 77-joint SOMA motion (for Andreas's own videos only). | [nvidia/GEM-X](https://huggingface.co/nvidia/GEM-X) | "This model is ready for commercial or non-commercial use." (Code: Apache-2.0.) |
| **NVIDIA EgoHand-v1** | Hand pose checkpoint paired with GEM-X. | [nvidia/EgoHand-v1](https://huggingface.co/nvidia/EgoHand-v1) | "This model is ready for commercial or non-commercial use." (`openmdw-1.1`.) |

### Heap 2 — Non-commercial / research only (hold for Andreas; do NOT train/ship into Instinct)

| Collection | What Free Heap Lacks | Access | Primary URL | Deciding Sentence |
|---|---|---|---|---|
| **AIST Dance Video DB** (videos/music) | Source multi-view video & music behind AIST++. | Application form | [aistdancedb.ongaaccel.jp/terms_of_use](https://aistdancedb.ongaaccel.jp/terms_of_use/) | "If AIST Dance DB itself or any output developed or obtained through its use (including results, models, systems, and technologies) is subsequently incorporated into, deployed in, or otherwise used for the provision, operation, or offering of any product or service, you must contact M-aistdancedb-cl-ml@aist.go.jp and enter into a commercial license agreement with AIST before such use." |
| **Bandai Namco Research Motiondataset (1 & 2)** | Expressive daily life, fighting, stylized locomotion BVHs. | Direct GitHub | [BandaiNamcoResearchInc/...Motiondataset](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) | "Attribution-NonCommercial 4.0 International" (`dataset/.../LICENSE`; Blender helper code is MIT). |
| **FS-Jump3D** | Figure skating jump takeoff, rotation & landing on ice (`c3d` 302.6 MB, `json` 505.2 MB, videos 8.84 GB). | Direct GDrive | [ryota-skating/FS-Jump3D](https://github.com/ryota-skating/FS-Jump3D) | "NonCommercial — You may not use the material for commercial purposes." (CC BY-NC-SA 4.0.) |
| **Driveline OpenBiomechanics (OBP)** | High-speed baseball pitching & hitting biomechanics (C3D, POI CSVs). | Direct GitHub / Releases | [drivelineresearch/openbiomechanics](https://github.com/drivelineresearch/openbiomechanics) | "While the license is clear that this data cannot be used for commercial purposes (...) Any employee or contractor employed by, associated with, or a significant shareholder of a professional sports organization or financial analysis firm is forbidden to use The OpenBiomechanics Project data for any use whatsoever." (CC BY-NC-SA 4.0 + exclusion; code is MIT.) |
| **SFU Motion Capture Database** | ~47 motions: vaulting, kendo, wushu, dance, sports. | Direct web | [mocap.cs.sfu.ca](https://mocap.cs.sfu.ca/) | "This dataset of motions is free for research purposes. The data cannot be used for commercial products or resale, unfortunately." |
| **LAFAN1** (Ubisoft La Forge) | Long game locomotion, aiming, jumps, transitions. | Direct GitHub | [ubisoft-laforge-animation-dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt) | "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International Public License" (CC BY-NC-ND 4.0). |
| **ZeroEGGS** (Ubisoft La Forge) | Expressive speech-gesture BVHs. | Direct GitHub | [ubisoft-laforge-ZeroEGGS](https://github.com/ubisoft/ubisoft-laforge-ZeroEGGS/blob/main/License.md) | "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International Public License" (CC BY-NC-ND 4.0). |
| **Motorica Dance Dataset** | 6 h @ 120 fps OptiTrack, 8 dance styles (incl. locking, popping, krump, jazz, fingers). | Direct / external links | [simonalexanderson/MotoricaDanceDataset](https://github.com/simonalexanderson/MotoricaDanceDataset) | "Use for commercial purposes is not permitted without prior written consent. This includes, without limitation, incorporation in a commercial product, use in a commercial service, or training machine-learning algorithms for commercial purposes." |
| **AthletePose3D** | Multi-sport 3D poses (integrates FS-Jump3D). | License page link | [calvinyeungck/AthletePose3D](https://github.com/calvinyeungck/AthletePose3D/tree/main/license) | "Any other use, in particular any use for commercial purposes, is prohibited. This includes, without limitation, incorporation in a commercial product, use in a commercial service, or production of other artefacts for commercial purposes including, for example, 3D models, movies, or video games." |
| **SportsPose** (DTU) | >176,000 dynamic 3D poses, 24 subjects, 5 sports. | Academic email request | [christianingwersen.github.io/SportsPose/download.html](https://christianingwersen.github.io/SportsPose/download.html) | "Licenses free of charge are limited to academic use only." |
| **Inter-X** | Two-person interactions across 40 action categories. | Google Form request | [liangxuy/Inter-X](https://github.com/liangxuy/Inter-X) | "Please fill out this form to request authorization to download Inter-X for research purposes." |
| **Trinity Speech-Gesture** | Speech-gesture BVHs. | Signed agreement (live site timed out; verified via Wayback) | [trinityspeechgesture.scss.tcd.ie (Wayback 2024-06-01)](https://web.archive.org/web/20240601000000/https://trinityspeechgesture.scss.tcd.ie/) | "Dataset Copyright License for non-commercial scientific research purposes" |
| **Motion-X / Motion-X++** (IDEA) | Whole-body SMPL-X + facial expressions + text descriptions. | Request / HF | [IDEA-Research/Motion-X](https://github.com/IDEA-Research/Motion-X/blob/main/LICENSE) | "Any other use, in particular any use for commercial, pornographic, military, or surveillance, purposes is prohibited." |
| **Harmony4D** *(ambiguous — held pending clarification)* | Close two-person grappling and dancing interactions. | HF dataset tree | [Jyun-Ting/Harmony4D](https://huggingface.co/datasets/Jyun-Ting/Harmony4D), [jyuntins/harmony4d](https://github.com/jyuntins/harmony4d) | HF metadata declares `license: mit`, **but** NeurIPS 2024 supplementary checklist specifies "For research Purpose" (website CC BY-SA 4.0). Do not train until authors confirm in writing. |
| **PFERD** *(raw data terms blocked)* | Equine 3D motion capture (horses). | Harvard Dataverse returned HTTP 403 via curl (stopped per rule 4). | [Celiali/PFERD](https://github.com/Celiali/PFERD), [hSMAL license](https://sites.google.com/view/cv4horses/license) | Code: CC BY-NC-SA 4.0 ("NonCommercial — You may not use the material for commercial purposes."). hSMAL model: "Software Copyright License for non-commercial scientific research purposes". Raw Dataverse `doi:10.7910/DVN/2EXONE` terms unverified (403). |
| **BEAT** *(raw data terms unverified)* | 120 fps conversational BVH + facial blendshapes + audio. | GitHub / external download | [PantoMatrix/BEAT](https://github.com/PantoMatrix/BEAT), [pantomatrix.github.io/BEAT](https://pantomatrix.github.io/BEAT/) | Repo `LICENSE` and website footer state "Licensed under the Apache-2.0 license." Raw recording download/consent terms not yet verified separately; held in Heap 2 pending Wave 2+ check. |

### Heap 3 — Closed / bars commercial motion-generation training (do NOT train)

| Collection | What | Access | Primary URL | Deciding Sentence |
|---|---|---|---|---|
| **AMASS** (and **HumanML3D** derived from it) | 41 h unified mocap (28 h captioned in HumanML3D). | Registration | [amass.is.tue.mpg.de/license.html](https://amass.is.tue.mpg.de/license.html), [EricGuo5513/HumanML3D](https://github.com/EricGuo5513/HumanML3D) | "This license also prohibits the use of the Dataset to train methods/algorithms/neural networks/etc. for commercial use of any kind." (HumanML3D repo code is MIT, but cannot redistribute AMASS data.) |
| **WorldPose** (ETH Zurich / FIFA 2022) | Multi-person global 3D World Cup soccer poses. | Institutional email required | [worldpose.ait.ethz.ch](https://worldpose.ait.ethz.ch/) | "This prohibition includes using the DATASET for the partial or total training of neural networks or other artificial intelligence systems for commercial use." |
| **BONES-SEED** (Bones Studio) | 142,220 takes, 114 GB (gated; HTTP 401 unauthenticated). | Form completed by Andreas; awaiting written permission | [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) | Per `#1016` (behind gate, section 6): measuring/testing/classification allowed locally; **no generative training** (`Family`, `instinct.bin`, `.fipack`) until Bones Studio grants written permission. Confidential — nothing in public repos. Zero bytes downloaded in Wave 1. |
| **Mixamo** (Adobe) | Rigged character animations (`mixamorig*`). | Account | `crates/foreplay-rehearsal/src/rights.rs` | Enforced in code: `mixamorig` skeletons default to `Right::Study` ("Adobe's Mixamo terms rule out training on it"). |

### Forms / Sign-ups Left for Andreas (none filled by agents)

- **BONES-SEED:** already requested; awaiting written yes for generative training.
- **Meta Llama 3 8B Instruct:** needed if running Kimodo's text encoder locally/on Colab (Kimodo-SOMA-RP-v1.2 outputs allow commercial use).
- **Inter-X:** Google Form authorization (two-person interactions, research only).
- **SportsPose:** academic-address email request to DTU (5 dynamic sports, academic only).
- **WorldPose:** institutional email request (FIFA World Cup soccer, bars commercial NN training).
- **Trinity Speech-Gesture:** signed agreement (speech gestures, non-commercial research).
- **AIST Dance Video DB:** application form (only needed for source video/music; AIST++ annotations alone are CC BY 4.0).

## 2. Full CMU `skeleton/` Corpus Sizing (`codepawl/cmu-mocap-glb`)

- **Total clips:** 2426 (10.54 h, 60 fps bare 31-joint source skeleton GLBs)
- **Total `skeleton/` size:** **1.198 GB** (well under 2 GB; full download deferred while keeping Mac ~200 GB free)
- **Upstream `retarget_ok`:** 2067/2426 passed (359 flagged for foot slide >2 cm/s beyond source, shoulder height, or knee bend)
- **Breakdance excluded (`#969` ownership):** 67 clips (`85_*`, `87_*`, `88_*`, `89_04`, `90_*`) — **0 downloaded or touched**
- **Ice hockey / tennis / golf-by-name:** 0 `hockey`, 0 `tennis`, 0 `golf` by title — **confirmed subjects `63` and `64` (31 takes) are golf** (`Swing`, `Putt`, `Picking up Ball`, `Placing Ball`, `Placing Tee`).

## 3. Wave 1 Sample Measurement (`foreplay-rehearsal --study`)

Downloaded **316** non-breakdance `skeleton/` GLBs (**155 MiB** on disk, **5,139.1 s** metadata / **5,146.7 s** resampled at 30 fps) with `rights.txt` = `open`.

**Tool fix included in this PR:** `foreplay-rehearsal` previously rejected all 316 CMU `skeleton/*.glb` files (`no move of a person found`) because `crates/foreplay-rehearsal/src/fit.rs` did not recognize CMU ASF/AMC bone names (`lclavicle`/`rclavicle`, `lhumerus`/`rhumerus`, `lradius`/`rradius`, `lwrist`/`rwrist`, `lfemur`/`rfemur`, `ltibia`/`rtibia`, `ltoes`/`rtoes`, `lowerback`, `upperback`, `thorax`, `lowerneck`, `upperneck`). Adding those names made **316/316** fit in **8 s** on CPU.

Exact command run (outside git repo):
```sh
rehearse /tmp/cmu-1016/clips /tmp/cmu-1016/out --study
```

Headline output:
- `316 files, 316 moves`
- `316 moves on our skeleton, joints within 5.6 cm on average. 2 kinds of skeleton.`
- `316 may train and be given away, 0 may train but stay private, 0 are measured only.`
- Time-weighted `near_ours` (fraction of frames within `0.12 m/joint` of `measure::Ours`): **64.3%**
- Upstream `retarget_ok=false` in this 316-take sample: **52/316**
- `LeftHand`/`RightHand` account for **245/316** peak `strain > 2.0` rows (136 `LeftHand`, 109 `RightHand`) — likely wrist-axis/collinear `lhand->lfingers` sensitivity in `fit.rs` (`Habit::of`); verify in Wave 2 before treating hand strain as bad captures.
- Subject `141` shows elevated `fit_off_cm` (mean **9.5 cm**, max **10.8 cm** on `141_29-random-walk_skeleton`) — likely actor proportion mismatch.
- `63_01-swing` and `64_01-swing` have identical duration/metrics (`3.77 s`, `near=0.05`, `fit=4.2 cm`, `hands=3.8/3.9 m/s`) — duplicate capture.
- Note on foot-slide cleanliness: `moves.tsv` reports `left_planted`/`right_planted` (fraction of frames <0.25 m/s) rather than planted foot-slide speed in cm/s, so the per-take cleanliness column combines upstream `metadata.jsonl` `retarget_issue` (which checks ball-of-foot sliding >2 cm/s beyond source), `fit_off_cm >= 8 cm`, and `strain > 2.0`.
- Known CMU trap (from `#1016`): standing ankles sit ~6 cm too far back (`reach.rs` strips `BACK`).

### Category Summary (worst `near_ours` first)

| Category | Takes | Seconds | `near_ours` | Mean `fit_off_cm` | Mean Lean (°) | Planted L / R | Peak Limb v (m/s) | `strain > 2.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| swimming | 3 | 45.2 | 0.20 | 7.1 | 11.7 | 0.96 / 0.85 | 3.0 | 3 |
| sitting (subj 13, 79) | 6 | 192.5 | 0.30 | 6.8 | 11.2 | 0.85 / 0.82 | 2.3 | 6 |
| climbing | 10 | 352.5 | 0.32 | 4.5 | 16.0 | 0.56 / 0.56 | 6.7 | 10 |
| golf/swing (subj 63, 64) | 31 | 130.4 | 0.33 | 4.3 | 19.0 | 0.91 / 0.90 | 5.2 | 29 |
| dance: ballet (subj 5) | 11 | 80.5 | 0.37 | 5.4 | 12.3 | 0.59 / 0.52 | 8.7 | 10 |
| idle/style (subj 140) | 8 | 86.9 | 0.44 | 6.0 | 39.4 | 0.92 / 0.87 | 2.4 | 8 |
| sneaking | 17 | 227.7 | 0.53 | 6.2 | 17.6 | 0.68 / 0.67 | 7.9 | 3 |
| dance: charleston | 8 | 34.3 | 0.56 | 5.1 | 9.8 | 0.49 / 0.47 | 6.8 | 8 |
| martial arts | 5 | 203.8 | 0.58 | 4.7 | 10.8 | 0.97 / 0.95 | 3.8 | 5 |
| idle/style (subj 141) | 34 | 146.9 | 0.59 | 9.5 | 7.7 | 0.34 / 0.32 | 11.3 | 34 |
| drinking | 16 | 377.3 | 0.60 | 4.8 | 5.9 | 0.94 / 0.94 | 7.2 | 14 |
| dance: salsa | 12 | 409.6 | 0.66 | 5.4 | 5.4 | 0.63 / 0.63 | 7.2 | 12 |
| baseball | 4 | 33.8 | 0.66 | 4.1 | 10.2 | 0.70 / 0.85 | 11.7 | 4 |
| idle/style (subj 137) | 42 | 954.2 | 0.66 | 5.9 | 14.0 | 0.83 / 0.80 | 4.7 | 20 |
| football | 6 | 150.5 | 0.71 | 5.2 | 9.3 | 0.75 / 0.74 | 8.1 | 6 |
| soccer | 6 | 28.1 | 0.72 | 4.1 | 8.5 | 0.68 / 0.64 | 9.7 | 6 |
| basketball | 35 | 696.9 | 0.74 | 5.2 | 6.9 | 0.78 / 0.78 | 15.6 | 34 |
| boxing | 7 | 304.4 | 0.80 | 4.5 | 7.1 | 0.49 / 0.47 | 10.1 | 3 |
| jumping | 15 | 48.4 | 0.88 | 5.3 | 7.3 | 0.77 / 0.78 | 4.9 | 5 |
| idle/style (subj 40) | 11 | 578.9 | 0.92 | 5.4 | 6.1 | 0.67 / 0.69 | 4.3 | 7 |
| running | 15 | 19.6 | 0.99 | 4.4 | 4.1 | 0.12 / 0.12 | 11.7 | 12 |
| walking | 14 | 44.1 | 1.00 | 3.4 | 4.3 | 0.47 / 0.47 | 3.6 | 9 |

### All 316 Measured Takes

| Take | Activity | Seconds | `near_ours` | `fit_off_cm` | Speed (m/s) | Planted L/R | Cleanliness / Flags |
|---|---|---:|---:|---:|---:|---:|---|
| `05_11-dance-sideways-steps-pirouette` | dance: ballet (subj 5) | 4.97 | 0.00 | 5.5 | 0.09 | 0.54/0.46 | strain=13.5(RightArm) |
| `137_25-motorcycle` | idle/style (subj 137) | 1.33 | 0.00 | 6.9 | 0.01 | 0.95/0.95 | clean |
| `64_11-putt` | golf/swing (subj 63, 64) | 4.97 | 0.00 | 3.7 | 0.01 | 0.99/0.99 | strain=6.8(LeftHand) |
| `64_13-putt` | golf/swing (subj 63, 64) | 3.67 | 0.00 | 3.9 | 0.01 | 0.98/0.98 | strain=5.9(LeftHand) |
| `64_15-putt` | golf/swing (subj 63, 64) | 3.50 | 0.00 | 3.6 | 0.01 | 0.98/0.98 | strain=7.2(LeftHand) |
| `140_03-get-up-laying-on-side` | idle/style (subj 140) | 8.57 | 0.02 | 6.4 | 0.06 | 0.88/0.76 | upstream:shoulders sit 0.0419 m above their rest height, strain=8.6(LeftLeg) |
| `140_09-get-up-from-ground-laying-on-back` | idle/style (subj 140) | 6.83 | 0.02 | 6.4 | 0.11 | 0.95/0.80 | strain=13.6(RightArm) |
| `64_03-swing` | golf/swing (subj 63, 64) | 3.73 | 0.04 | 4.3 | 0.05 | 0.98/0.96 | strain=15.3(LeftHand) |
| `64_05-swing` | golf/swing (subj 63, 64) | 3.27 | 0.04 | 4.4 | 0.07 | 0.98/0.96 | strain=8.2(LeftHand) |
| `64_07-swing` | golf/swing (subj 63, 64) | 3.17 | 0.04 | 4.4 | 0.07 | 0.96/0.92 | strain=8.6(LeftHand) |
| `64_09-swing` | golf/swing (subj 63, 64) | 3.80 | 0.04 | 4.5 | 0.06 | 0.96/0.92 | strain=8.6(LeftHand) |
| `63_01-swing` | golf/swing (subj 63, 64) | 3.77 | 0.05 | 4.2 | 0.06 | 0.98/0.95 | strain=8.2(RightHand) |
| `64_01-swing` | golf/swing (subj 63, 64) | 3.77 | 0.05 | 4.2 | 0.06 | 0.98/0.95 | strain=8.2(RightHand) |
| `64_12-putt` | golf/swing (subj 63, 64) | 4.23 | 0.05 | 3.8 | 0.01 | 0.98/0.98 | strain=7.3(LeftHand) |
| `64_04-swing` | golf/swing (subj 63, 64) | 3.47 | 0.06 | 4.1 | 0.06 | 0.98/0.91 | strain=7.9(LeftHand) |
| `64_08-swing` | golf/swing (subj 63, 64) | 3.07 | 0.07 | 4.4 | 0.07 | 0.98/0.96 | strain=8.1(LeftHand) |
| `64_14-putt` | golf/swing (subj 63, 64) | 4.70 | 0.07 | 3.6 | 0.01 | 0.99/0.99 | strain=7.4(LeftHand) |
| `120_12-mickey-sneaking-walk` | sneaking | 8.73 | 0.08 | 5.2 | 0.55 | 0.63/0.65 | upstream:shoulders sit 0.0882 m above their rest height |
| `64_02-swing` | golf/swing (subj 63, 64) | 4.13 | 0.08 | 4.2 | 0.06 | 0.98/0.94 | strain=9.2(RightHand) |
| `64_10-swing` | golf/swing (subj 63, 64) | 4.70 | 0.08 | 4.3 | 0.04 | 0.98/0.95 | strain=8.0(LeftHand) |
| `80_72-swimming` | swimming | 18.13 | 0.08 | 7.8 | 0.00 | 0.88/1.00 | upstream:31 frames with a knee bent backwards that the source does not have, strain=9.1(LeftForeArm) |
| `120_13-mickey-sneaking-walk` | sneaking | 8.37 | 0.09 | 5.1 | 0.58 | 0.68/0.58 | upstream:shoulders sit 0.078 m above their rest height |
| `120_10-mickey-sneaking-walk` | sneaking | 10.23 | 0.10 | 3.7 | 0.45 | 0.73/0.69 | upstream:shoulders sit 0.0696 m above their rest height |
| `120_11-mickey-sneaking-walk` | sneaking | 10.37 | 0.10 | 5.1 | 0.48 | 0.74/0.68 | upstream:shoulders sit 0.085 m above their rest height |
| `137_30-old-man-coffee-mug` | idle/style (subj 137) | 29.33 | 0.10 | 7.7 | 0.09 | 0.91/0.90 | upstream:shoulders sit 0.0648 m above their rest height |
| `140_04-get-up-laying-on-side` | idle/style (subj 140) | 9.23 | 0.12 | 6.7 | 0.08 | 0.80/0.76 | strain=13.6(RightArm) |
| `140_08-get-up-from-ground-laying-on-back` | idle/style (subj 140) | 7.50 | 0.12 | 6.4 | 0.10 | 0.94/0.96 | strain=13.7(RightArm) |
| `141_15-range-of-motion` | idle/style (subj 141) | 9.73 | 0.14 | 10.0 | 0.00 | 0.62/0.48 | upstream:feet slide 0.1606 m/s more than the source, fit>=8cm, strain=22.5(RightShin) |
| `120_14-mickey-sneaking-walk` | sneaking | 10.73 | 0.15 | 5.1 | 0.46 | 0.74/0.71 | upstream:shoulders sit 0.0737 m above their rest height |
| `137_34-range-of-motion` | idle/style (subj 137) | 7.50 | 0.15 | 5.5 | 0.01 | 0.84/0.78 | strain=5.3(LeftHand) |
| `141_28-slap-hands-throw-it-back` | idle/style (subj 141) | 3.00 | 0.16 | 9.5 | 0.02 | 0.66/0.47 | fit>=8cm, strain=7.9(RightHand) |
| `05_04-dance-sideways-arabesque-folding-arms-bending-ba` | dance: ballet (subj 5) | 10.03 | 0.17 | 5.2 | 0.19 | 0.74/0.73 | strain=6.4(RightForeArm) |
| `13_09-drink-soda` | drinking | 9.20 | 0.17 | 4.4 | 0.00 | 0.99/0.98 | clean |
| `140_02-get-up-face-down` | idle/style (subj 140) | 7.83 | 0.17 | 6.2 | 0.11 | 0.91/0.83 | upstream:shoulders sit 0.0664 m above their rest height; 3 frames with a knee bent backwards that the source does not have, strain=10.8(LeftHand) |
| `141_29-random-walk` | idle/style (subj 141) | 9.73 | 0.17 | 10.8 | 0.10 | 0.20/0.20 | fit>=8cm, strain=6.2(RightShin) |
| `141_34-run` | idle/style (subj 141) | 2.63 | 0.17 | 10.6 | 1.83 | 0.28/0.32 | upstream:feet slide 0.037 m/s more than the source, fit>=8cm, strain=6.3(RightShin) |
| `137_33-old-man-walk` | idle/style (subj 137) | 25.57 | 0.18 | 7.6 | 0.20 | 0.75/0.72 | upstream:shoulders sit 0.0698 m above their rest height |
| `01_10-playground-climb-swing-lean-back-drop` | climbing | 27.23 | 0.20 | 4.1 | 0.01 | 0.44/0.45 | strain=8.0(RightHand) |
| `05_03-dance-sideways-arabesque-turn-step-folding-arms` | dance: ballet (subj 5) | 3.63 | 0.20 | 5.8 | 0.31 | 0.47/0.48 | strain=14.0(RightArm) |
| `13_06-sit-on-stepstool-hands-against-chin-elbow-out-st` | sitting (subj 13, 79) | 36.80 | 0.20 | 7.6 | 0.02 | 0.87/0.80 | strain=4.2(RightHand) |
| `141_01-run` | idle/style (subj 141) | 0.63 | 0.20 | 9.8 | 6.17 | 0.00/0.00 | fit>=8cm, strain=5.0(LeftHand) |
| `80_28-drinking-and-smoking` | drinking | 20.37 | 0.20 | 6.8 | 0.00 | 1.00/1.00 | strain=8.8(RightHand) |
| `01_09-playground-climb-hang-hold-self-up-with-arms-str` | climbing | 35.37 | 0.22 | 5.1 | 0.01 | 0.38/0.41 | strain=8.7(LeftHand) |
| `06_08-basketball-sideways-dribble` | basketball | 2.87 | 0.23 | 7.2 | 1.12 | 0.37/0.36 | upstream:shoulders sit 0.0718 m above their rest height; feet slide 0.0278 m/s more than the source, strain=5.3(LeftHand) |
| `01_08-playground-climb-sit-dangle-legs-rock-back-lower` | climbing | 21.77 | 0.24 | 5.0 | 0.08 | 0.46/0.42 | strain=11.3(RightHand) |
| `141_18-peek-a-boo` | idle/style (subj 141) | 3.27 | 0.24 | 9.3 | 0.04 | 0.61/0.74 | fit>=8cm, strain=9.6(LeftHand) |
| `80_40-drinking-from-bottle` | drinking | 15.27 | 0.24 | 7.3 | 0.00 | 1.00/1.00 | strain=7.8(RightHand) |
| `137_07-chicken-wait` | idle/style (subj 137) | 39.83 | 0.26 | 8.2 | 0.01 | 0.85/0.83 | upstream:shoulders sit 0.0564 m above their rest height, fit>=8cm |
| `13_05-sit-on-stepstool-hands-against-chin-fidget-stand` | sitting (subj 13, 79) | 36.73 | 0.26 | 7.6 | 0.02 | 0.87/0.80 | strain=8.7(LeftHand) |
| `140_01-get-up-face-down` | idle/style (subj 140) | 6.93 | 0.26 | 6.3 | 0.12 | 0.97/0.90 | upstream:shoulders sit 0.0782 m above their rest height, strain=10.8(LeftHand) |
| `02_07-swordplay` | martial arts | 18.80 | 0.27 | 3.5 | 0.00 | 0.99/1.00 | strain=7.1(LeftHand) |
| `05_10-dance-glissade-devant-glissade-derriere-attitude` | dance: ballet (subj 5) | 6.83 | 0.27 | 5.2 | 0.05 | 0.74/0.40 | strain=14.0(RightArm) |
| `13_04-sit-on-stepstool-chin-in-hand` | sitting (subj 13, 79) | 39.70 | 0.27 | 7.2 | 0.01 | 0.86/0.84 | strain=4.5(LeftHand) |
| `64_06-swing` | golf/swing (subj 63, 64) | 4.43 | 0.27 | 4.3 | 0.03 | 0.98/0.92 | strain=7.7(LeftHand) |
| `79_03-swimming` | swimming | 14.07 | 0.27 | 6.8 | 0.00 | 1.00/1.00 | strain=9.6(LeftHand) |
| `01_03-playground-climb-hang-swing` | climbing | 37.60 | 0.28 | 4.4 | 0.01 | 0.60/0.63 | strain=11.9(RightHand) |
| `79_02-swimming` | swimming | 12.97 | 0.28 | 6.7 | 0.00 | 0.99/0.56 | strain=7.7(LeftHand) |
| `05_06-dance-cartwheel-like-start-pirouettes-jete` | dance: ballet (subj 5) | 7.40 | 0.29 | 6.8 | 0.42 | 0.39/0.41 | upstream:feet slide 0.0653 m/s more than the source, strain=10.0(RightLeg) |
| `137_31-old-man-pick-up` | idle/style (subj 137) | 28.10 | 0.29 | 7.8 | 0.07 | 0.88/0.87 | upstream:shoulders sit 0.0746 m above their rest height |
| `141_17-sit-on-stool` | idle/style (subj 141) | 4.70 | 0.30 | 10.0 | 0.10 | 0.38/0.33 | upstream:feet slide 0.0381 m/s more than the source, fit>=8cm, strain=6.2(RightShin) |
| `06_09-basketball-sideways-dribble` | basketball | 2.53 | 0.32 | 7.3 | 1.35 | 0.29/0.32 | upstream:shoulders sit 0.0802 m above their rest height; feet slide 0.0254 m/s more than the source, strain=5.8(LeftHand) |
| `103_04-charleston-side-by-side-female` | dance: charleston | 4.23 | 0.33 | 4.8 | 0.03 | 0.48/0.49 | strain=5.2(RightHand) |
| `13_03-sit-on-high-stool-stand-up` | sitting (subj 13, 79) | 31.00 | 0.33 | 6.2 | 0.03 | 0.84/0.85 | strain=4.7(RightHand) |
| `93_04-charleston-side-by-side-female` | dance: charleston | 4.23 | 0.33 | 4.8 | 0.03 | 0.48/0.49 | strain=5.2(RightHand) |
| `01_06-playground-climb-sit-dangle-legs-descend` | climbing | 42.80 | 0.34 | 4.1 | 0.01 | 0.57/0.58 | strain=13.8(RightHand) |
| `01_07-playground-climb-sit-dangle-legs-jump-down` | climbing | 40.37 | 0.34 | 4.4 | 0.02 | 0.51/0.44 | strain=8.7(LeftHand) |
| `139_15-sneak-sideways` | sneaking | 9.00 | 0.34 | 7.3 | 0.04 | 0.57/0.61 | clean |
| `13_02-sit-on-high-stool-stand-up` | sitting (subj 13, 79) | 29.00 | 0.34 | 6.1 | 0.02 | 0.80/0.80 | strain=5.9(LeftHand) |
| `01_05-playground-climb-go-under` | climbing | 36.50 | 0.35 | 4.8 | 0.01 | 0.64/0.65 | strain=10.7(RightHand) |
| `01_11-playground-climb-hang-lean-over-jump-down` | climbing | 38.80 | 0.35 | 4.5 | 0.02 | 0.66/0.65 | strain=11.4(RightHand) |
| `120_08-mickey-sneaky-walk` | sneaking | 10.03 | 0.35 | 3.1 | 0.44 | 0.79/0.73 | upstream:shoulders sit 0.0437 m above their rest height |
| `143_41-sneak` | sneaking | 9.77 | 0.35 | 5.2 | 0.01 | 0.57/0.55 | upstream:shoulders sit 0.0409 m above their rest height |
| `137_32-old-man-wait` | idle/style (subj 137) | 41.83 | 0.36 | 7.8 | 0.00 | 0.96/0.97 | upstream:shoulders sit 0.0735 m above their rest height |
| `05_05-dance-quasi-cou-de-pied-raised-leg-above-hip-hei` | dance: ballet (subj 5) | 7.67 | 0.37 | 6.0 | 0.27 | 0.60/0.38 | strain=14.4(RightLeg) |
| `137_13-drunk-coffee-mug` | idle/style (subj 137) | 24.73 | 0.37 | 5.4 | 0.13 | 0.85/0.84 | clean |
| `141_14-punch-and-kick` | idle/style (subj 141) | 4.83 | 0.37 | 9.7 | 0.11 | 0.26/0.26 | fit>=8cm, strain=15.2(RightShin) |
| `141_16-wave-hello` | idle/style (subj 141) | 2.53 | 0.37 | 9.1 | 0.01 | 0.80/0.80 | fit>=8cm, strain=8.7(RightShin) |
| `64_19-placing-tee` | golf/swing (subj 63, 64) | 3.10 | 0.38 | 4.1 | 0.07 | 0.88/0.88 | upstream:shoulders sit 0.0747 m above their rest height, strain=2.9(LeftHand) |
| `01_02-playground-climb` | climbing | 36.23 | 0.39 | 5.7 | 0.09 | 0.64/0.65 | strain=10.9(RightHand) |
| `137_06-chicken-pick-up` | idle/style (subj 137) | 13.60 | 0.39 | 6.9 | 0.18 | 0.81/0.75 | strain=2.1(RightHand) |
| `64_20-placing-tee` | golf/swing (subj 63, 64) | 4.90 | 0.41 | 5.0 | 0.02 | 0.83/0.92 | upstream:shoulders sit 0.0766 m above their rest height, strain=3.2(RightLeg) |
| `79_38-drinking-water` | drinking | 9.03 | 0.41 | 5.1 | 0.00 | 0.99/0.99 | strain=5.7(RightHand) |
| `05_07-dance-small-jetes-attitude-arabesque-shifted-axi` | dance: ballet (subj 5) | 9.97 | 0.42 | 4.8 | 0.35 | 0.58/0.50 | strain=3.5(RightForeArm) |
| `05_08-dance-rond-de-jambe-in-the-air-jete-turn` | dance: ballet (subj 5) | 6.03 | 0.42 | 5.6 | 0.59 | 0.38/0.40 | strain=14.6(RightLeg) |
| `01_04-playground-climb` | climbing | 35.83 | 0.44 | 3.4 | 0.02 | 0.71/0.71 | strain=9.3(RightHand) |
| `06_13-basketball-low-fast-free-style-dribble-dribble-t` | basketball | 40.90 | 0.44 | 7.9 | 0.06 | 0.43/0.46 | upstream:shoulders sit 0.0453 m above their rest height, strain=15.7(LeftHand) |
| `141_12-dance-twist` | idle/style (subj 141) | 4.77 | 0.44 | 10.0 | 0.13 | 0.17/0.21 | upstream:feet slide 0.0659 m/s more than the source, fit>=8cm, strain=7.7(LeftHand) |
| `32_07-basketball-signals` | basketball | 26.03 | 0.44 | 5.1 | 0.00 | 1.00/1.00 | strain=4.4(RightHand) |
| `79_91-football` | football | 8.33 | 0.44 | 5.0 | 0.00 | 0.99/0.99 | strain=25.4(LeftShin) |
| `05_02-dance-expressive-arms-pirouette` | dance: ballet (subj 5) | 9.40 | 0.45 | 5.1 | 0.15 | 0.75/0.85 | strain=14.0(RightArm) |
| `103_05-charleston-side-by-side-male` | dance: charleston | 4.57 | 0.45 | 5.4 | 0.01 | 0.56/0.47 | strain=3.6(LeftForeArm) |
| `93_05-charleston-side-by-side-male` | dance: charleston | 4.57 | 0.45 | 5.4 | 0.01 | 0.56/0.47 | strain=3.6(LeftForeArm) |
| `142_22-sneaky` | sneaking | 43.53 | 0.46 | 7.0 | 0.00 | 0.72/0.68 | clean |
| `64_16-placing-tee` | golf/swing (subj 63, 64) | 5.20 | 0.46 | 4.7 | 0.01 | 0.99/0.81 | upstream:shoulders sit 0.0807 m above their rest height, strain=2.9(LeftHand) |
| `120_09-mickey-sneaking-walk` | sneaking | 10.67 | 0.47 | 2.7 | 0.41 | 0.76/0.70 | clean |
| `141_02-run` | idle/style (subj 141) | 0.97 | 0.47 | 9.3 | 4.26 | 0.03/0.07 | upstream:feet slide 0.0291 m/s more than the source, fit>=8cm, strain=4.0(RightShin) |
| `124_04-basketball-free-throw` | basketball | 6.07 | 0.48 | 5.2 | 0.00 | 0.94/0.96 | strain=6.8(RightHand) |
| `34_02-football-throw-catch-jump-around-2-subjects-subj` | football | 21.43 | 0.48 | 7.3 | 0.01 | 0.66/0.63 | strain=17.2(LeftHand) |
| `05_09-dance-glissade-devant-glissade-derriere-attitude` | dance: ballet (subj 5) | 9.57 | 0.49 | 4.8 | 0.08 | 0.82/0.63 | strain=13.4(RightArm) |
| `64_17-placing-tee` | golf/swing (subj 63, 64) | 4.47 | 0.49 | 4.9 | 0.06 | 0.92/0.90 | upstream:shoulders sit 0.0587 m above their rest height, strain=8.6(RightHand) |
| `64_21-placing-ball` | golf/swing (subj 63, 64) | 3.67 | 0.49 | 4.5 | 0.08 | 0.88/0.91 | strain=2.8(LeftHand) |
| `79_40-drinking-a-soda` | drinking | 14.47 | 0.49 | 4.9 | 0.00 | 1.00/1.00 | strain=6.3(RightHand) |
| `32_03-basketball-signals` | basketball | 27.00 | 0.50 | 4.5 | 0.00 | 1.00/1.00 | strain=5.3(RightHand) |
| `64_18-placing-tee` | golf/swing (subj 63, 64) | 4.00 | 0.50 | 5.0 | 0.05 | 0.87/0.85 | upstream:shoulders sit 0.05 m above their rest height, strain=2.8(RightLeg) |
| `137_14-drunk-pick-up` | idle/style (subj 137) | 18.90 | 0.51 | 6.6 | 0.11 | 0.87/0.84 | clean |
| `141_13-stretch-and-yawn` | idle/style (subj 141) | 3.10 | 0.51 | 9.3 | 0.11 | 0.83/0.83 | fit>=8cm, strain=19.3(RightShin) |
| `14_37-drink-soda` | drinking | 4.30 | 0.51 | 4.1 | 0.00 | 0.98/0.98 | clean |
| `137_02-cat-pick-up` | idle/style (subj 137) | 18.10 | 0.52 | 6.0 | 0.14 | 0.83/0.80 | upstream:shoulders sit 0.0471 m above their rest height, strain=4.4(RightHand) |
| `33_02-football-throw-catch-jump-around-2-subjects-subj` | football | 21.43 | 0.52 | 3.5 | 0.11 | 0.41/0.45 | strain=13.1(RightHand) |
| `60_01-salsa-dance` | dance: salsa | 37.40 | 0.52 | 5.7 | 0.05 | 0.63/0.66 | strain=8.8(LeftHand) |
| `124_07-baseball-swing` | baseball | 10.83 | 0.53 | 3.9 | 0.01 | 0.85/0.93 | strain=4.9(LeftHand) |
| `28_05-basketball-signals` | basketball | 27.07 | 0.53 | 5.9 | 0.00 | 0.99/1.00 | strain=14.0(LeftArm) |
| `02_08-swordplay` | martial arts | 12.53 | 0.54 | 3.4 | 0.01 | 0.99/0.90 | strain=5.5(RightHand) |
| `124_05-basketball-jump-shot` | basketball | 6.60 | 0.54 | 3.8 | 0.06 | 0.75/0.76 | clean |
| `02_09-swordplay` | martial arts | 8.63 | 0.55 | 3.8 | 0.01 | 0.92/0.88 | strain=7.2(RightHand) |
| `103_03-charleston-01` | dance: charleston | 3.70 | 0.55 | 5.5 | 0.04 | 0.61/0.52 | strain=4.5(RightHand) |
| `13_01-sit-on-high-stool-stand-up` | sitting (subj 13, 79) | 19.30 | 0.55 | 5.9 | 0.02 | 0.84/0.84 | strain=3.9(RightHand) |
| `64_25-placing-ball` | golf/swing (subj 63, 64) | 5.17 | 0.55 | 4.3 | 0.01 | 0.99/0.79 | strain=2.8(LeftHand) |
| `86_02-walk-squats-run-stretch-jumps-punches-and-drinki` | drinking | 88.50 | 0.55 | 5.5 | 0.01 | 0.79/0.78 | strain=8.3(LeftHand) |
| `93_03-charleston-01` | dance: charleston | 3.70 | 0.55 | 5.5 | 0.04 | 0.61/0.52 | strain=4.5(RightHand) |
| `06_14-basketball-crossover-dribble-shoot` | basketball | 4.03 | 0.57 | 6.0 | 0.02 | 0.76/0.60 | strain=8.1(LeftHand) |
| `60_09-salsa-dance` | dance: salsa | 42.93 | 0.57 | 4.9 | 0.06 | 0.56/0.60 | strain=11.8(RightHand) |
| `13_08-unscrew-bottlecap-drink-soda-screw-on-bottlecap` | drinking | 13.40 | 0.58 | 4.5 | 0.01 | 1.00/1.00 | strain=6.1(LeftHand) |
| `64_28-picking-up-ball` | golf/swing (subj 63, 64) | 4.33 | 0.58 | 4.2 | 0.05 | 0.71/0.81 | strain=6.4(LeftHand) |
| `139_14-sneak-sideways` | sneaking | 8.27 | 0.59 | 9.1 | 0.05 | 0.54/0.60 | fit>=8cm, strain=2.1(RightHand) |
| `141_20-waiting` | idle/style (subj 141) | 6.40 | 0.59 | 8.9 | 0.05 | 0.18/0.34 | fit>=8cm, strain=21.9(RightShin) |
| `60_08-salsa-dance` | dance: salsa | 57.03 | 0.59 | 5.4 | 0.01 | 0.58/0.61 | strain=16.2(LeftLeg) |
| `141_08-steop-on-walk-down` | idle/style (subj 141) | 2.80 | 0.60 | 9.5 | 1.42 | 0.14/0.18 | fit>=8cm, strain=6.2(RightShin) |
| `141_09-step-over` | idle/style (subj 141) | 1.97 | 0.60 | 9.4 | 2.04 | 0.14/0.05 | upstream:feet slide 0.0671 m/s more than the source, fit>=8cm, strain=8.0(RightShin) |
| `137_37-sexy-lady-wait` | idle/style (subj 137) | 42.67 | 0.61 | 5.4 | 0.01 | 0.93/0.90 | strain=7.1(LeftHand) |
| `15_12-wash-windows-basketball-dribble-lay-up-shot-pass` | basketball | 75.73 | 0.61 | 3.3 | 0.00 | 0.99/0.99 | strain=14.4(LeftHand) |
| `60_11-salsa-dance` | dance: salsa | 35.17 | 0.61 | 7.6 | 0.01 | 0.66/0.67 | strain=12.4(LeftHand) |
| `12_04-tai-chi` | martial arts | 148.37 | 0.62 | 8.7 | 0.01 | 0.96/0.98 | fit>=8cm, strain=12.2(LeftHand) |
| `141_04-jump-distances` | idle/style (subj 141) | 4.60 | 0.62 | 9.1 | 1.02 | 0.30/0.31 | fit>=8cm, strain=13.4(RightShin) |
| `64_23-placing-ball` | golf/swing (subj 63, 64) | 4.37 | 0.62 | 4.7 | 0.02 | 0.79/0.85 | strain=2.1(LeftHand) |
| `02_05-punch-strike` | martial arts | 15.47 | 0.63 | 3.9 | 0.00 | 1.00/1.00 | strain=5.9(RightHand) |
| `06_07-basketball-backward-dribble` | basketball | 4.83 | 0.63 | 6.4 | 0.92 | 0.57/0.59 | strain=5.2(LeftHand) |
| `10_03-soccer-kick-ball` | soccer | 3.03 | 0.63 | 4.0 | 0.91 | 0.58/0.56 | strain=3.9(LeftHand) |
| `28_01-basketball-signals` | basketball | 26.73 | 0.63 | 5.9 | 0.00 | 0.99/1.00 | strain=11.1(LeftForeArm) |
| `60_10-salsa-dance` | dance: salsa | 19.97 | 0.63 | 5.3 | 0.04 | 0.64/0.67 | upstream:4 frames with a knee bent backwards that the source does not have, strain=25.4(RightShin) |
| `124_01-baseball-pitch` | baseball | 5.40 | 0.64 | 4.1 | 0.11 | 0.57/0.77 | strain=5.1(RightHand) |
| `124_02-baseball-pitch` | baseball | 11.03 | 0.64 | 3.8 | 0.08 | 0.57/0.74 | strain=10.0(RightHand) |
| `137_10-dinosaur-pick-up` | idle/style (subj 137) | 18.73 | 0.64 | 7.4 | 0.15 | 0.90/0.88 | upstream:shoulders sit 0.0473 m above their rest height, strain=2.9(LeftHand) |
| `139_32-sneaking` | sneaking | 15.80 | 0.64 | 9.6 | 0.15 | 0.68/0.69 | upstream:shoulders sit 0.0433 m above their rest height, fit>=8cm |
| `14_04-drink-soda-screw-on-bottlecap` | drinking | 6.37 | 0.64 | 3.9 | 0.01 | 0.99/0.99 | strain=3.9(LeftHand) |
| `14_05-unscrew-bottlecap-drink-soda` | drinking | 7.10 | 0.64 | 4.0 | 0.00 | 0.99/0.99 | strain=3.0(LeftHand) |
| `64_22-placing-ball` | golf/swing (subj 63, 64) | 4.43 | 0.64 | 4.1 | 0.00 | 0.98/0.76 | strain=9.1(LeftHand) |
| `141_19-walk` | idle/style (subj 141) | 9.97 | 0.65 | 9.9 | 0.16 | 0.16/0.18 | upstream:1 frames with a knee bent backwards that the source does not have, fit>=8cm, strain=6.7(RightShin) |
| `86_04-walking-stretching-punching-chopping-and-drinkin` | drinking | 84.00 | 0.65 | 5.8 | 0.01 | 0.86/0.82 | strain=10.3(RightHand) |
| `137_01-cat-coffee-mug` | idle/style (subj 137) | 18.07 | 0.66 | 5.8 | 0.20 | 0.87/0.87 | clean |
| `137_39-strong-man-coffee-mug` | idle/style (subj 137) | 24.47 | 0.66 | 4.6 | 0.14 | 0.90/0.86 | clean |
| `60_07-salsa-dance` | dance: salsa | 34.53 | 0.66 | 5.6 | 0.03 | 0.62/0.56 | strain=14.0(RightHand) |
| `64_24-placing-ball` | golf/swing (subj 63, 64) | 4.83 | 0.66 | 4.3 | 0.05 | 0.83/0.91 | strain=3.0(RightHand) |
| `10_05-soccer-kick-ball` | soccer | 3.67 | 0.67 | 4.0 | 0.83 | 0.59/0.56 | strain=9.8(LeftHand) |
| `137_41-strong-man-wait` | idle/style (subj 137) | 43.30 | 0.67 | 4.6 | 0.00 | 0.97/0.97 | strain=6.0(LeftHand) |
| `141_30-random-walk` | idle/style (subj 141) | 6.03 | 0.67 | 10.3 | 0.04 | 0.04/0.03 | fit>=8cm, strain=5.3(RightShin) |
| `64_29-picking-up-ball` | golf/swing (subj 63, 64) | 4.87 | 0.67 | 4.1 | 0.02 | 0.75/0.82 | strain=3.1(LeftHand) |
| `64_30-picking-up-ball` | golf/swing (subj 63, 64) | 5.17 | 0.67 | 4.2 | 0.01 | 0.74/0.85 | strain=2.6(LeftHand) |
| `10_06-soccer-kick-ball` | soccer | 4.80 | 0.68 | 4.0 | 0.79 | 0.53/0.63 | strain=13.3(LeftHand) |
| `137_11-dinosaur-wait` | idle/style (subj 137) | 41.10 | 0.68 | 6.9 | 0.03 | 0.90/0.88 | upstream:shoulders sit 0.0436 m above their rest height, strain=3.4(LeftHand) |
| `137_15-drunk-wait` | idle/style (subj 137) | 44.87 | 0.68 | 4.8 | 0.01 | 0.88/0.85 | strain=14.0(LeftArm) |
| `141_22-high-five` | idle/style (subj 141) | 1.67 | 0.68 | 9.1 | 2.06 | 0.14/0.06 | fit>=8cm, strain=5.6(LeftShin) |
| `27_06-basketball-signals` | basketball | 23.93 | 0.68 | 4.1 | 0.00 | 1.00/1.00 | strain=2.7(LeftHand) |
| `60_02-salsa-dance` | dance: salsa | 35.03 | 0.68 | 5.4 | 0.05 | 0.63/0.67 | strain=9.6(LeftHand) |
| `60_05-salsa-dance` | dance: salsa | 28.00 | 0.68 | 4.9 | 0.01 | 0.64/0.67 | strain=9.2(LeftHand) |
| `64_27-picking-up-ball` | golf/swing (subj 63, 64) | 4.77 | 0.68 | 4.2 | 0.05 | 0.76/0.82 | clean |
| `10_02-soccer-kick-ball` | soccer | 4.93 | 0.69 | 3.8 | 0.29 | 0.76/0.74 | strain=4.6(LeftHand) |
| `64_26-picking-up-ball` | golf/swing (subj 63, 64) | 4.70 | 0.69 | 4.2 | 0.03 | 0.73/0.82 | clean |
| `06_15-basketball-dribble-shoot` | basketball | 4.57 | 0.70 | 5.8 | 0.05 | 0.71/0.80 | strain=14.9(LeftHand) |
| `137_35-sexy-lady-coffee-mug` | idle/style (subj 137) | 20.80 | 0.70 | 5.1 | 0.18 | 0.89/0.87 | strain=3.7(LeftHand) |
| `13_19-forward-jump` | jumping | 3.57 | 0.70 | 6.0 | 0.39 | 0.79/0.80 | strain=3.6(LeftHand) |
| `141_24-around-the-world-high-five-low` | idle/style (subj 141) | 2.20 | 0.70 | 9.0 | 1.97 | 0.14/0.18 | fit>=8cm, strain=6.2(RightShin) |
| `141_25-walk` | idle/style (subj 141) | 5.13 | 0.70 | 9.7 | 0.03 | 0.19/0.16 | fit>=8cm, strain=6.1(RightShin) |
| `124_06-basketball-lay-up` | basketball | 5.80 | 0.71 | 3.8 | 0.70 | 0.57/0.63 | strain=5.7(RightHand) |
| `137_05-chicken-coffee-mug` | idle/style (subj 137) | 14.70 | 0.71 | 6.9 | 0.25 | 0.87/0.82 | upstream:shoulders sit 0.0409 m above their rest height |
| `13_13-forward-jump` | jumping | 3.70 | 0.71 | 6.0 | 0.33 | 0.78/0.78 | clean |
| `13_17-boxing` | boxing | 40.37 | 0.71 | 5.0 | 0.01 | 0.32/0.27 | clean |
| `13_18-boxing` | boxing | 25.03 | 0.71 | 5.0 | 0.02 | 0.48/0.52 | clean |
| `141_10-toss-and-catch` | idle/style (subj 141) | 4.27 | 0.72 | 9.3 | 0.04 | 0.52/0.48 | fit>=8cm, strain=15.4(RightShin) |
| `141_11-throw-and-catch` | idle/style (subj 141) | 5.73 | 0.72 | 9.4 | 0.05 | 0.50/0.51 | fit>=8cm, strain=16.5(RightShin) |
| `137_08-chicken-walk` | idle/style (subj 137) | 16.17 | 0.73 | 6.9 | 0.33 | 0.70/0.64 | clean |
| `137_24-graceful-lady-walk` | idle/style (subj 137) | 9.97 | 0.73 | 4.9 | 0.54 | 0.61/0.59 | clean |
| `137_36-sexy-lady-pick-up` | idle/style (subj 137) | 21.33 | 0.73 | 6.1 | 0.13 | 0.91/0.90 | strain=5.0(LeftHand) |
| `137_09-dinosaur-coffee-mug` | idle/style (subj 137) | 20.60 | 0.74 | 5.4 | 0.18 | 0.89/0.85 | strain=3.0(LeftHand) |
| `60_12-salsa-dance` | dance: salsa | 28.20 | 0.74 | 5.0 | 0.01 | 0.63/0.61 | strain=11.5(LeftHand) |
| `06_06-basketball-backward-dribble` | basketball | 3.37 | 0.75 | 6.3 | 1.13 | 0.48/0.45 | strain=4.8(LeftHand) |
| `140_06-idle` | idle/style (subj 140) | 29.70 | 0.76 | 4.7 | 0.01 | 0.95/0.94 | strain=2.8(LeftHand) |
| `15_13-boxing` | boxing | 77.77 | 0.76 | 3.9 | 0.00 | 0.86/0.85 | strain=11.1(RightHand) |
| `17_10-boxing` | boxing | 23.23 | 0.76 | 4.9 | 0.04 | 0.35/0.38 | strain=11.1(RightForeArm) |
| `31_01-basketball-signals` | basketball | 33.00 | 0.76 | 6.3 | 0.00 | 1.00/1.00 | strain=3.0(LeftHand) |
| `60_06-salsa-dance` | dance: salsa | 29.57 | 0.76 | 5.0 | 0.03 | 0.60/0.58 | strain=9.7(RightHand) |
| `141_06-jump-twist` | idle/style (subj 141) | 5.47 | 0.77 | 9.2 | 0.02 | 0.38/0.39 | upstream:feet slide 0.0295 m/s more than the source, fit>=8cm, strain=13.6(LeftArm) |
| `22_13-a-passes-soda-to-b-both-drink-2-subjects-subject` | drinking | 7.70 | 0.77 | 3.9 | 0.00 | 0.99/0.99 | strain=5.2(LeftHand) |
| `29_02-basketball-signals` | basketball | 26.03 | 0.77 | 3.2 | 0.00 | 1.00/1.00 | strain=4.4(RightHand) |
| `124_03-basketball-shoot` | basketball | 8.03 | 0.78 | 3.6 | 0.02 | 0.74/0.83 | strain=6.1(RightHand) |
| `137_22-graceful-lady-pick-up` | idle/style (subj 137) | 13.70 | 0.78 | 5.5 | 0.19 | 0.87/0.84 | strain=2.9(LeftHand) |
| `30_07-basketball-signals` | basketball | 26.33 | 0.78 | 5.1 | 0.00 | 1.00/0.97 | strain=5.6(RightHand) |
| `11_01-soccer-kick-ball` | soccer | 5.00 | 0.79 | 5.1 | 0.61 | 0.69/0.57 | strain=3.1(RightArm) |
| `13_07-unscrew-bottlecap-drink-soda` | drinking | 12.13 | 0.79 | 4.5 | 0.00 | 0.98/0.99 | strain=5.1(LeftHand) |
| `13_32-forward-jump` | jumping | 2.83 | 0.79 | 5.8 | 0.44 | 0.76/0.76 | strain=2.2(LeftHand) |
| `141_05-jump-sideways` | idle/style (subj 141) | 1.93 | 0.79 | 9.1 | 0.07 | 0.36/0.40 | fit>=8cm, strain=9.2(RightShin) |
| `60_04-salsa-dance` | dance: salsa | 31.20 | 0.79 | 5.2 | 0.06 | 0.67/0.65 | strain=11.0(RightHand) |
| `10_01-soccer-kick-ball` | soccer | 6.70 | 0.80 | 3.8 | 0.24 | 0.91/0.77 | strain=8.9(LeftHand) |
| `139_11-run-to-sneak` | sneaking | 2.70 | 0.80 | 6.9 | 1.41 | 0.51/0.59 | clean |
| `13_42-jump` | jumping | 3.37 | 0.80 | 6.1 | 0.05 | 0.74/0.76 | strain=2.0(LeftHand) |
| `141_26-curtsey` | idle/style (subj 141) | 3.33 | 0.80 | 9.4 | 0.58 | 0.19/0.19 | fit>=8cm, strain=21.8(RightShin) |
| `143_22-catch-and-throw-football` | football | 9.13 | 0.80 | 5.1 | 0.06 | 0.63/0.61 | strain=2.3(LeftHand) |
| `56_05-vignettes-walk-drink-water-run-jog-jump-wipe-win` | drinking | 61.37 | 0.80 | 5.7 | 0.02 | 0.69/0.69 | strain=12.3(RightHand) |
| `60_03-salsa-dance` | dance: salsa | 30.53 | 0.80 | 5.0 | 0.05 | 0.68/0.64 | strain=11.3(RightHand) |
| `137_40-strong-man-pick-up` | idle/style (subj 137) | 17.00 | 0.82 | 5.4 | 0.17 | 0.87/0.86 | clean |
| `33_01-football-throw-catch-2-subjects-subject-a` | football | 45.10 | 0.82 | 3.6 | 0.00 | 0.93/0.83 | strain=33.1(LeftHand) |
| `34_01-football-throw-catch-2-subjects-subject-b` | football | 45.10 | 0.82 | 6.5 | 0.00 | 0.88/0.91 | strain=33.8(LeftHand) |
| `41_11-basketball-signals` | basketball | 26.30 | 0.82 | 5.1 | 0.00 | 0.96/1.00 | strain=9.7(RightHand) |
| `137_03-cat-wait` | idle/style (subj 137) | 54.53 | 0.83 | 5.2 | 0.01 | 0.90/0.87 | strain=4.2(LeftHand) |
| `137_21-graceful-lady-coffee-mug` | idle/style (subj 137) | 15.97 | 0.83 | 4.7 | 0.22 | 0.89/0.86 | clean |
| `137_26-normal-coffee-mug` | idle/style (subj 137) | 13.13 | 0.83 | 5.0 | 0.26 | 0.85/0.85 | strain=2.3(RightHand) |
| `13_11-forward-jump` | jumping | 3.50 | 0.83 | 5.7 | 0.36 | 0.80/0.82 | clean |
| `141_21-shrug` | idle/style (subj 141) | 2.30 | 0.83 | 8.6 | 0.02 | 0.93/0.71 | fit>=8cm, strain=3.3(LeftHand) |
| `141_33-walk-sideways-foot-to-foot` | idle/style (subj 141) | 8.87 | 0.83 | 8.8 | 0.02 | 0.35/0.32 | fit>=8cm, strain=7.0(RightShin) |
| `30_01-basketball-signals` | basketball | 26.97 | 0.83 | 5.1 | 0.00 | 1.00/0.98 | strain=5.9(RightHand) |
| `40_12-basketball-signals` | idle/style (subj 40) | 70.33 | 0.83 | 5.0 | 0.00 | 1.00/0.96 | strain=11.5(RightHand) |
| `62_12-hard-days-drink` | drinking | 16.43 | 0.83 | 3.0 | 0.01 | 0.87/0.87 | upstream:1 frames with a knee bent backwards that the source does not have, strain=9.0(LeftHand) |
| `137_23-graceful-lady-wait` | idle/style (subj 137) | 37.93 | 0.84 | 4.2 | 0.01 | 0.90/0.91 | clean |
| `137_27-normal-pick-up` | idle/style (subj 137) | 9.70 | 0.84 | 5.6 | 0.26 | 0.83/0.79 | clean |
| `141_07-walk-up-and-over` | idle/style (subj 141) | 2.50 | 0.84 | 9.4 | 1.37 | 0.27/0.21 | fit>=8cm, strain=5.7(RightShin) |
| `141_31-walk-backwards` | idle/style (subj 141) | 5.63 | 0.84 | 9.9 | 0.05 | 0.30/0.24 | fit>=8cm, strain=7.4(RightShin) |
| `31_05-basketball-signals` | basketball | 26.53 | 0.84 | 6.2 | 0.00 | 1.00/0.97 | strain=3.9(RightHand) |
| `41_10-basketball-signals` | basketball | 32.60 | 0.84 | 5.1 | 0.00 | 0.97/1.00 | strain=7.5(RightHand) |
| `137_17-gangly-teen-coffee-mug` | idle/style (subj 137) | 16.27 | 0.85 | 5.6 | 0.21 | 0.84/0.81 | strain=2.3(RightHand) |
| `13_41-jump` | jumping | 3.10 | 0.85 | 6.2 | 0.06 | 0.72/0.74 | clean |
| `14_03-boxing` | boxing | 46.17 | 0.85 | 4.3 | 0.01 | 0.42/0.32 | clean |
| `16_07-forward-jump` | jumping | 3.53 | 0.85 | 4.6 | 0.35 | 0.77/0.78 | clean |
| `137_18-gangly-teen-pick-up` | idle/style (subj 137) | 11.67 | 0.86 | 5.6 | 0.24 | 0.85/0.79 | strain=2.4(LeftArm) |
| `141_03-run` | idle/style (subj 141) | 1.93 | 0.86 | 9.3 | 2.94 | 0.36/0.41 | upstream:feet slide 0.0306 m/s more than the source, fit>=8cm, strain=10.2(RightShin) |
| `14_02-boxing` | boxing | 45.23 | 0.86 | 4.2 | 0.00 | 0.42/0.36 | strain=4.0(RightHand) |
| `23_13-a-passes-soda-to-b-both-drink-2-subjects-subject` | drinking | 7.70 | 0.86 | 3.7 | 0.01 | 0.99/0.99 | strain=6.9(RightHand) |
| `40_06-climb-step-over-sit-on-jump-over-stepstool` | idle/style (subj 40) | 54.90 | 0.86 | 5.8 | 0.01 | 0.64/0.64 | strain=10.2(RightHand) |
| `139_33-sneaking` | sneaking | 25.00 | 0.87 | 8.2 | 0.12 | 0.72/0.74 | fit>=8cm |
| `16_05-forward-jump` | jumping | 2.50 | 0.87 | 4.5 | 0.43 | 0.73/0.75 | clean |
| `29_07-basketball-signals` | basketball | 26.27 | 0.87 | 3.3 | 0.00 | 1.00/1.00 | strain=3.7(RightHand) |
| `40_08-climb-step-over-jump-over-stepstool` | idle/style (subj 40) | 58.03 | 0.87 | 5.6 | 0.01 | 0.61/0.67 | strain=2.6(LeftLeg) |
| `86_14-bouncing-basketball-shooting-basketball-dribble` | basketball | 50.50 | 0.87 | 5.7 | 0.02 | 0.62/0.58 | upstream:feet slide 0.0234 m/s more than the source, strain=9.7(RightHand) |
| `137_16-drunk-walk` | idle/style (subj 137) | 12.80 | 0.88 | 5.1 | 0.41 | 0.62/0.60 | clean |
| `139_31-sneaking` | sneaking | 17.57 | 0.88 | 7.7 | 0.12 | 0.65/0.67 | strain=2.1(RightHand) |
| `103_08-xtra-fancy-charleston` | dance: charleston | 4.67 | 0.89 | 4.7 | 0.10 | 0.32/0.39 | upstream:feet slide 0.0258 m/s more than the source, strain=6.7(RightHand) |
| `137_12-dinosaur-walk` | idle/style (subj 137) | 16.43 | 0.89 | 5.8 | 0.32 | 0.65/0.62 | strain=3.2(LeftHand) |
| `14_01-boxing` | boxing | 46.63 | 0.89 | 4.0 | 0.01 | 0.56/0.60 | clean |
| `40_10-wait-for-bus` | idle/style (subj 40) | 51.80 | 0.89 | 5.3 | 0.01 | 0.83/0.83 | strain=10.4(RightHand) |
| `93_08-xtra-fancy-charleston` | dance: charleston | 4.67 | 0.89 | 4.7 | 0.10 | 0.32/0.39 | upstream:feet slide 0.0258 m/s more than the source, strain=6.7(RightHand) |
| `40_07-climb-step-over-jump-over-stepstool` | idle/style (subj 40) | 57.37 | 0.90 | 5.6 | 0.01 | 0.60/0.64 | clean |
| `13_39-jump` | jumping | 2.97 | 0.91 | 6.4 | 0.02 | 0.76/0.79 | clean |
| `141_32-walk-sideways-cross-legs` | idle/style (subj 141) | 7.43 | 0.91 | 8.9 | 0.04 | 0.29/0.23 | fit>=8cm, strain=6.7(RightShin) |
| `124_08-baseball-bunt` | baseball | 6.57 | 0.92 | 4.6 | 0.03 | 0.80/0.97 | strain=2.6(LeftHand) |
| `137_28-normal-wait` | idle/style (subj 137) | 31.03 | 0.92 | 5.1 | 0.01 | 0.90/0.86 | strain=2.6(LeftHand) |
| `139_29-sneaking` | sneaking | 17.57 | 0.92 | 6.9 | 0.02 | 0.73/0.74 | clean |
| `16_06-forward-jump` | jumping | 3.43 | 0.92 | 4.4 | 0.37 | 0.82/0.82 | strain=2.9(RightHand) |
| `40_09-climb-step-over-jump-over-stepstool` | idle/style (subj 40) | 43.10 | 0.92 | 5.6 | 0.01 | 0.60/0.64 | strain=2.7(RightHand) |
| `09_08-run` | running | 1.10 | 0.94 | 4.6 | 3.22 | 0.03/0.09 | upstream:feet slide 0.0222 m/s more than the source, strain=3.2(RightHand) |
| `09_10-run` | running | 1.13 | 0.94 | 4.6 | 1.84 | 0.06/0.12 | strain=3.0(RightHand) |
| `137_19-gangly-teen-wait` | idle/style (subj 137) | 44.37 | 0.94 | 5.6 | 0.01 | 0.83/0.81 | strain=5.9(LeftHand) |
| `26_02-basketball-signals` | basketball | 50.50 | 0.94 | 3.4 | 0.00 | 1.00/0.97 | strain=4.5(LeftHand) |
| `27_02-basketball-signals` | basketball | 29.73 | 0.94 | 4.0 | 0.00 | 0.99/1.00 | strain=2.1(RightHand) |
| `40_11-wait-for-bus` | idle/style (subj 40) | 50.20 | 0.94 | 5.3 | 0.01 | 0.81/0.81 | strain=10.4(RightHand) |
| `141_23-shake-hands` | idle/style (subj 141) | 2.17 | 0.97 | 9.1 | 0.84 | 0.35/0.22 | fit>=8cm, strain=12.9(RightShin) |
| `137_38-sexy-lady-walk` | idle/style (subj 137) | 16.87 | 0.98 | 5.7 | 0.30 | 0.75/0.68 | clean |
| `139_34-sneaking` | sneaking | 9.37 | 0.98 | 7.2 | 0.31 | 0.82/0.83 | strain=2.3(RightHand) |
| `140_07-idle` | idle/style (subj 140) | 10.33 | 0.98 | 4.6 | 0.01 | 0.99/0.99 | strain=2.4(RightHand) |
| `06_10-basketball-forward-dribble-90-degree-left-turns` | basketball | 9.30 | 0.99 | 6.0 | 0.36 | 0.70/0.72 | strain=5.8(LeftHand) |
| `06_12-basketball-forward-dribble-90-degree-right-turns` | basketball | 10.20 | 0.99 | 5.7 | 0.39 | 0.68/0.72 | strain=12.2(LeftHand) |
| `02_01-walk` | walking | 2.90 | 1.00 | 3.6 | 1.16 | 0.55/0.43 | clean |
| `02_02-walk` | walking | 2.50 | 1.00 | 3.7 | 1.61 | 0.47/0.39 | clean |
| `02_03-run-jog` | running | 1.47 | 1.00 | 3.6 | 2.55 | 0.14/0.14 | upstream:feet slide 0.0215 m/s more than the source, strain=6.0(RightHand) |
| `05_01-walk` | dance: ballet (subj 5) | 5.00 | 1.00 | 4.8 | 0.89 | 0.49/0.53 | clean |
| `06_01-walk` | walking | 4.13 | 1.00 | 4.9 | 1.00 | 0.51/0.48 | strain=5.7(LeftHand) |
| `06_02-basketball-forward-dribble` | basketball | 6.03 | 1.00 | 5.3 | 0.78 | 0.64/0.64 | strain=5.6(LeftHand) |
| `06_03-basketball-forward-dribble` | basketball | 4.43 | 1.00 | 5.5 | 0.91 | 0.54/0.53 | strain=6.2(LeftHand) |
| `06_04-basketball-forward-dribble` | basketball | 3.33 | 1.00 | 5.1 | 1.29 | 0.46/0.43 | strain=9.6(LeftHand) |
| `06_05-basketball-forward-dribble` | basketball | 3.23 | 1.00 | 5.3 | 1.16 | 0.45/0.46 | strain=6.5(LeftHand) |
| `06_11-basketball-forward-dribble-90-degree-right-turns` | basketball | 9.57 | 1.00 | 5.6 | 0.41 | 0.67/0.72 | strain=5.3(LeftHand) |
| `07_01-walk` | walking | 2.67 | 1.00 | 3.2 | 1.39 | 0.39/0.52 | strain=3.3(RightHand) |
| `07_02-walk` | walking | 2.77 | 1.00 | 3.2 | 1.36 | 0.41/0.51 | strain=2.5(LeftHand) |
| `07_03-walk` | walking | 3.50 | 1.00 | 3.3 | 1.05 | 0.50/0.52 | strain=2.1(RightHand) |
| `07_04-slow-walk` | walking | 3.77 | 1.00 | 3.4 | 0.96 | 0.49/0.54 | strain=2.8(RightHand) |
| `07_05-slow-walk` | walking | 4.33 | 1.00 | 3.3 | 1.00 | 0.57/0.45 | strain=2.9(RightHand) |
| `07_06-walk` | walking | 3.50 | 1.00 | 3.2 | 1.28 | 0.49/0.48 | clean |
| `07_07-walk` | walking | 3.20 | 1.00 | 3.3 | 1.36 | 0.41/0.52 | strain=2.4(RightHand) |
| `07_08-walk` | walking | 3.03 | 1.00 | 3.3 | 1.41 | 0.45/0.47 | clean |
| `07_09-walk` | walking | 2.57 | 1.00 | 3.2 | 1.55 | 0.47/0.40 | clean |
| `07_10-walk` | walking | 2.53 | 1.00 | 3.3 | 1.66 | 0.47/0.41 | strain=2.3(LeftHand) |
| `07_11-walk` | walking | 2.67 | 1.00 | 3.3 | 1.70 | 0.42/0.42 | strain=2.0(RightHand) |
| `09_01-run` | running | 1.27 | 1.00 | 4.5 | 3.34 | 0.11/0.11 | strain=3.5(RightHand) |
| `09_02-run` | running | 1.10 | 1.00 | 4.5 | 3.35 | 0.09/0.09 | upstream:feet slide 0.045 m/s more than the source, strain=3.1(RightHand) |
| `09_03-run` | running | 1.10 | 1.00 | 4.5 | 3.26 | 0.06/0.03 | upstream:feet slide 0.0384 m/s more than the source, strain=3.0(RightHand) |
| `09_04-run` | running | 1.17 | 1.00 | 4.6 | 3.41 | 0.11/0.06 | strain=3.4(RightHand) |
| `09_05-run` | running | 1.23 | 1.00 | 4.6 | 3.25 | 0.11/0.11 | strain=5.3(RightHand) |
| `09_06-run` | running | 1.20 | 1.00 | 4.5 | 3.45 | 0.06/0.08 | strain=3.9(RightHand) |
| `09_07-run` | running | 1.17 | 1.00 | 4.5 | 3.26 | 0.14/0.06 | upstream:feet slide 0.0236 m/s more than the source, strain=2.3(RightHand) |
| `09_09-run` | running | 1.30 | 1.00 | 4.6 | 3.27 | 0.13/0.08 | upstream:feet slide 0.0238 m/s more than the source, strain=6.2(LeftHand) |
| `09_11-run` | running | 1.40 | 1.00 | 4.6 | 3.34 | 0.10/0.10 | upstream:feet slide 0.0382 m/s more than the source, strain=3.4(RightHand) |
| `137_04-cat-walk` | idle/style (subj 137) | 16.17 | 1.00 | 4.9 | 0.33 | 0.71/0.66 | strain=2.5(LeftHand) |
| `137_20-gangly-teen-walk` | idle/style (subj 137) | 13.40 | 1.00 | 5.4 | 0.40 | 0.65/0.62 | clean |
| `137_29-normal-walk` | idle/style (subj 137) | 9.43 | 1.00 | 5.3 | 0.55 | 0.60/0.56 | clean |
| `137_42-strong-man-walk` | idle/style (subj 137) | 18.20 | 1.00 | 4.9 | 0.30 | 0.69/0.63 | clean |
| `13_40-jump` | jumping | 2.70 | 1.00 | 6.1 | 0.02 | 0.73/0.75 | clean |
| `141_27-mope` | idle/style (subj 141) | 4.67 | 1.00 | 8.8 | 0.55 | 0.41/0.45 | fit>=8cm, strain=8.6(LeftShin) |
| `16_01-jump` | jumping | 2.70 | 1.00 | 4.4 | 0.02 | 0.79/0.78 | clean |
| `16_02-jump` | jumping | 3.90 | 1.00 | 4.3 | 0.00 | 0.83/0.85 | clean |
| `16_03-high-jump` | jumping | 3.43 | 1.00 | 4.6 | 0.05 | 0.73/0.75 | clean |
| `16_04-high-jump` | jumping | 3.20 | 1.00 | 4.4 | 0.05 | 0.75/0.75 | strain=2.1(LeftHand) |
| `16_08-run-jog-sudden-stop` | running | 2.03 | 1.00 | 4.1 | 1.53 | 0.49/0.49 | clean |
| `16_35-run-jog` | running | 1.37 | 1.00 | 3.9 | 2.72 | 0.12/0.10 | clean |
| `16_36-run-jog` | running | 1.60 | 1.00 | 3.8 | 2.62 | 0.10/0.12 | upstream:feet slide 0.022 m/s more than the source |
| `40_02-navigate-walk-forward-backward-on-a-diagonal` | idle/style (subj 40) | 41.63 | 1.00 | 5.4 | 0.04 | 0.58/0.61 | clean |
| `40_03-navigate-walk-forward-backward-on-a-diagonal` | idle/style (subj 40) | 51.60 | 1.00 | 5.4 | 0.02 | 0.58/0.59 | clean |
| `40_04-navigate-walk-forward-backward-on-a-diagonal` | idle/style (subj 40) | 49.17 | 1.00 | 5.4 | 0.03 | 0.56/0.58 | clean |
| `40_05-navigate-walk-forward-backward-on-a-diagonal` | idle/style (subj 40) | 50.73 | 1.00 | 5.4 | 0.00 | 0.57/0.58 | strain=2.2(LeftHand) |

## 4. Next Steps

1. **Wave 1b (Colab):** set up `Kimodo-SOMA-RP-v1.2` (once Andreas accepts Meta Llama 3 terms), convert 10 takes (incl. 3 hockey), run `rehearse --study` beside CMU walk/soccer/basketball takes.
2. **Wave 2 (idle & daily life):** download `100STYLE.zip` (1.47 GB, CC BY 4.0) for idles/transitions and combine with CMU `137`, `140`, `141`, `40`, `13`, `79`; investigate `LeftHand`/`RightHand` peak strain and `subj 141` `fit_off_cm` in `fit.rs`.
3. **Wave 3 (ball sports & golf):** build `Family` modules for golf (`63`/`64`, `near_ours=0.33`), basketball (`0.74`), soccer (`0.72`), football (`0.71`), baseball (`0.66`).
4. **Wave 4 (dance):** AIST++ *annotations only* (306 MB, CC BY 4.0; never videos/music) + CMU salsa/charleston/ballet (`0.37`-`0.66`).
5. **Wave 5 (ice hockey):** compare `hockey.rs` against published kinematics (no open hockey mocap found yet; FS-Jump3D/AthletePose3D are Heap 2).
6. **Remaining CMU `skeleton/` takes:** 2,043 non-breakdance takes (~1.0 GB) remain unmeasured; measure in batches under 1 GB temp disk and delete immediately after.

## 5. Wave 2 — Idle & Daily Life (`100STYLE` `ID` + CMU `137, 140, 141, 40, 13, 79`)

Credits for Heap 1 sources measured in Wave 2 (no raw dataset files committed; temp downloads deleted after measurement):
- **100STYLE:** `"The 100STYLE Dataset - Ian Mason"`, CC BY 4.0 (`https://creativecommons.org/licenses/by/4.0/`), fetched from `codepawl/100style-glb` `skeleton/` (Zenodo `8127870` `100STYLE.zip` throttled at ~90 KB/s, cancelled and deleted immediately). Skipped `TR` transitions (`303.25 MB`) to stay lean on disk.
- **CMU Graphics Lab Mocap:** `"The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."` (via `codepawl/cmu-mocap-glb` `skeleton/`; 0 breakdance takes).

**Tool fix included in Wave 2 PR:** `crates/foreplay-rehearsal/src/fit.rs` now recognizes `100STYLE`/Xsens skeletons (`Chest..Chest4`, `Collar -> Shoulder (upper arm) -> Elbow -> Wrist`, `Hip -> Knee -> Ankle -> Toe`) while keeping existing CMU, Mixamo, and UE mappings unchanged.

Exact command run (outside git repo):
```sh
rehearse /tmp/idles-1016 /tmp/idles-1016-out --study
```

Headline output:
- `332 files, 332 moves` (**100/100** `100STYLE` `ID`, **232/232** `CMU`)
- `332 moves on our skeleton, joints within 5.9 cm on average. 2 kinds of skeleton.`
- `332 may train and be given away, 0 may train but stay private, 0 are measured only.`
- Runtime: **6 s** on CPU.

### Wave 2 Summary & Root-Cause Findings

| Set | Takes | Seconds | Sec-weighted `near_ours` | Mean `fit_off_cm` | Planted L/R avg | `strain > 2.0` (Hand peak) |
|---|---:|---:|---:|---:|---:|---:|
| `100STYLE` `ID` (all 100 styles) | 100 | 1364.0 | 0.641 | 5.41 | 98.8% | 32/100 (0/32) |
| `CMU` (`137, 140, 141, 40, 13, 79`) | 232 | 4046.3 | 0.548 | 6.07 | 79.9% | 194/232 (139/194) |

**Root-cause diagnoses verified directly against the GLB node geometry:**
1. **`LeftHand`/`RightHand` peak strain is CMU-specific (`139/194` = 71.6% vs. `0/32` = 0.0% on `100STYLE`):** CMU splits the forearm across animated `lradius` -> `lwrist` (`0.194 m`) -> `lhand` (`0.097 m`, total `0.291 m` matching humerus `0.292 m`). Mapping `hand = lhand` inherits `lwrist` forearm roll relative to `lradius`, inflating wrist `comfort::Body::pain`. Clean fix for Wave 2b: decompose or damp forearm roll on `lwrist` in `fit.rs` before re-measuring CMU wrist strain.
2. **CMU subject `141` `fit_off_cm` (9.5 cm mean, 10.8 cm max) is actor-proportion mismatch, not corrupt mocap:** measured rest lengths show `subj 141` has `root_y = 0.834 m`, `leg = 0.747 m`, `arm = 0.430 m` (vs. adult `subj 13` `1.061 / 0.888 / 0.513 m`, `subj 40` `1.007 / 0.872 / 0.485 m`, `subj 79` `1.025 / 0.848 / 0.472 m`) with nearly adult-sized hands (`0.093 m` vs `0.097 m`). Meanwhile single-actor `100STYLE` sits tightly at `5.41 cm` mean (`5.9 cm` max).
3. **Idle gaps (`near_ours < 0.50`):** **32/100** `100STYLE` `ID` takes score `0.00` (`ArmsFolded`, `ArmsAboveHead`, `OnPhoneLeft/Right`, `BentForward`, `LeanBack/Left/Right`, `Old`, `HandsBetweenLegs`, `Balance`, `ShieldedLeft/Right`, etc.), while **62/100** score `>= 0.90` (`Neutral`, `Akimbo`, `HandsInPockets`, `LookUp`, `Proud`, `Depressed`, `Angry`). Note `100STYLE` takes include leading/trailing T-pose margins; trim via upstream `Frame_Cuts.csv` before training a `Family`.

### CMU Per-Subject Breakdown

| Subject | Takes | Seconds | `near_ours` | Mean `fit_off_cm` | Planted avg | `strain > 2.0` (Hand peak) |
|---|---:|---:|---:|---:|---:|---:|
| `subj 13` | 42 | 908.2 | 0.35 | 5.5 | 77% | 30/42 (30) |
| `subj 140` | 8 | 86.9 | 0.44 | 6.0 | 90% | 8/8 (4) |
| `subj 79` | 95 | 1371.2 | 0.44 | 5.3 | 98% | 95/95 (76) |
| `subj 141` | 34 | 146.9 | 0.59 | 9.5 | 33% | 34/34 (5) |
| `subj 137` | 42 | 954.2 | 0.66 | 5.9 | 82% | 20/42 (18) |
| `subj 40` | 11 | 578.9 | 0.92 | 5.4 | 68% | 7/11 (6) |

### All 100 `100STYLE` `ID` Takes (CC BY 4.0 — Ian Mason)

| Take | Seconds | `near_ours` | `fit_off_cm` | Lean (°) | Planted L/R | Peak Strain |
|---|---:|---:|---:|---:|---:|---|
| `Aeroplane_ID` | 14.53 | 0.00 | 5.2 | 2 | 1.00/1.00 | 6.84 (LeftForeArm) |
| `ArmsAboveHead_ID` | 17.33 | 0.00 | 5.1 | 8 | 1.00/1.00 | 0.59 (LeftForeArm) |
| `ArmsFolded_ID` | 17.33 | 0.00 | 5.7 | 11 | 1.00/1.00 | 1.09 (RightShoulder) |
| `Balance_ID` | 14.07 | 0.00 | 5.1 | 4 | 1.00/1.00 | 2.05 (LeftForeArm) |
| `BeatChest_ID` | 15.17 | 0.00 | 5.6 | 5 | 1.00/1.00 | 0.58 (LeftForeArm) |
| `BentForward_ID` | 12.30 | 0.00 | 5.1 | 62 | 0.99/0.99 | 0.34 (RightShoulder) |
| `Chicken_ID` | 8.80 | 0.00 | 4.9 | 24 | 0.99/0.99 | 1.56 (RightHand) |
| `GracefulArms_ID` | 10.80 | 0.00 | 5.3 | 3 | 0.99/0.99 | 3.51 (LeftForeArm) |
| `HandsBetweenLegs_ID` | 11.13 | 0.00 | 4.8 | 71 | 0.99/0.99 | 0.73 (RightShin) |
| `InTheDark_ID` | 16.67 | 0.00 | 5.4 | 11 | 1.00/1.00 | 8.27 (RightForeArm) |
| `LawnMower_ID` | 14.17 | 0.00 | 5.6 | 12 | 1.00/1.00 | 0.31 (RightHand) |
| `LeanBack_ID` | 10.63 | 0.00 | 5.3 | 43 | 0.99/0.99 | 3.50 (LeftShoulder) |
| `LeanLeft_ID` | 17.53 | 0.00 | 5.4 | 18 | 1.00/1.00 | 0.96 (LeftShoulder) |
| `LeanRight_ID` | 17.10 | 0.00 | 5.4 | 24 | 1.00/1.00 | 2.58 (LeftShoulder) |
| `Old_ID` | 24.13 | 0.00 | 5.2 | 24 | 1.00/1.00 | 0.25 (LeftShoulder) |
| `OnPhoneLeft_ID` | 15.87 | 0.00 | 5.6 | 8 | 1.00/1.00 | 0.80 (LeftHand) |
| `OnPhoneRight_ID` | 16.97 | 0.00 | 5.7 | 7 | 1.00/1.00 | 2.01 (LeftShoulder) |
| `OnToesBentForward_ID` | 9.90 | 0.00 | 5.0 | 50 | 0.99/0.99 | 0.57 (RightShoulder) |
| `RaisedLeftArm_ID` | 15.83 | 0.00 | 5.4 | 7 | 1.00/1.00 | 3.87 (LeftForeArm) |
| `RaisedRightArm_ID` | 16.70 | 0.00 | 5.3 | 4 | 1.00/1.00 | 5.72 (RightForeArm) |
| `Roadrunner_ID` | 9.10 | 0.00 | 4.8 | 22 | 0.99/0.99 | 1.93 (LeftShoulder) |
| `Rocket_ID` | 11.93 | 0.00 | 4.9 | 54 | 0.99/0.99 | 1.66 (RightForeArm) |
| `ShieldedLeft_ID` | 9.97 | 0.00 | 4.8 | 11 | 0.99/0.99 | 1.50 (RightShoulder) |
| `ShieldedRight_ID` | 9.37 | 0.00 | 4.9 | 12 | 0.99/0.99 | 0.58 (LeftShoulder) |
| `Star_ID` | 13.90 | 0.00 | 5.1 | 4 | 1.00/1.00 | 1.64 (LeftForeArm) |
| `Superman_ID` | 12.00 | 0.00 | 5.2 | 24 | 0.99/0.99 | 2.54 (LeftShoulder) |
| `Sweep_ID` | 12.23 | 0.00 | 4.6 | 53 | 0.99/0.99 | 0.52 (LeftLeg) |
| `Swimming_ID` | 12.70 | 0.00 | 5.3 | 8 | 0.99/0.99 | 0.82 (LeftForeArm) |
| `Teapot_ID` | 12.73 | 0.00 | 5.3 | 7 | 0.99/0.99 | 3.20 (LeftForeArm) |
| `WhirlArms_ID` | 12.93 | 0.00 | 5.2 | 9 | 0.99/0.99 | 13.88 (LeftArm) |
| `WildArms_ID` | 17.63 | 0.00 | 5.3 | 3 | 1.00/1.00 | 3.34 (LeftShoulder) |
| `Zombie_ID` | 17.50 | 0.00 | 5.2 | 13 | 1.00/1.00 | 1.11 (RightForeArm) |
| `Swat_ID` | 12.67 | 0.03 | 5.4 | 13 | 0.99/0.99 | 0.80 (LeftHand) |
| `PendulumHands_ID` | 13.30 | 0.36 | 5.1 | 6 | 0.99/0.99 | 1.18 (LeftForeArm) |
| `Flapping_ID` | 10.77 | 0.53 | 5.3 | 9 | 0.99/0.99 | 5.51 (RightForeArm) |
| `Dinosaur_ID` | 13.03 | 0.59 | 5.8 | 18 | 0.99/0.99 | 1.95 (RightHand) |
| `SwingArmsRound_ID` | 15.20 | 0.68 | 5.4 | 7 | 1.00/1.00 | 3.28 (LeftArm) |
| `Morris_ID` | 13.13 | 0.73 | 5.6 | 5 | 0.99/0.99 | 2.51 (LeftShoulder) |
| `ArmsBehindBack_ID` | 17.60 | 0.97 | 5.4 | 7 | 1.00/1.00 | 3.30 (LeftShoulder) |
| `Waving_ID` | 12.90 | 0.97 | 5.5 | 10 | 0.99/0.99 | 1.99 (LeftShoulder) |
| `Akimbo_ID` | 11.97 | 1.00 | 5.4 | 3 | 0.99/0.99 | 0.96 (RightHand) |
| `Angry_ID` | 13.13 | 1.00 | 5.5 | 4 | 0.99/0.99 | 2.61 (LeftShoulder) |
| `ArmsBySide_ID` | 12.67 | 1.00 | 5.6 | 8 | 0.99/0.99 | 2.25 (LeftForeArm) |
| `BentKnees_ID` | 15.20 | 1.00 | 5.4 | 6 | 1.00/1.00 | 1.74 (LeftShoulder) |
| `BigSteps_ID` | 14.13 | 1.00 | 5.5 | 8 | 1.00/1.00 | 0.60 (RightShoulder) |
| `BouncyLeft_ID` | 11.70 | 1.00 | 5.5 | 5 | 0.97/0.99 | 2.79 (LeftShoulder) |
| `BouncyRight_ID` | 9.33 | 1.00 | 5.5 | 3 | 0.99/0.98 | 2.81 (LeftShoulder) |
| `Cat_ID` | 17.97 | 1.00 | 5.6 | 8 | 1.00/1.00 | 1.27 (LeftShoulder) |
| `CrossOver_ID` | 13.10 | 1.00 | 5.7 | 7 | 0.99/0.99 | 1.53 (LeftShoulder) |
| `Crouched_ID` | 11.40 | 1.00 | 5.5 | 16 | 0.99/0.99 | 1.33 (RightForeArm) |
| `CrowdAvoidance_ID` | 12.47 | 1.00 | 5.5 | 8 | 0.99/0.99 | 12.84 (LeftArm) |
| `Depressed_ID` | 13.70 | 1.00 | 5.1 | 3 | 1.00/1.00 | 2.18 (LeftShoulder) |
| `DragLeftLeg_ID` | 15.73 | 1.00 | 5.6 | 10 | 1.00/1.00 | 1.36 (RightShoulder) |
| `DragRightLeg_ID` | 10.83 | 1.00 | 5.5 | 10 | 0.99/0.99 | 0.60 (LeftShoulder) |
| `Drunk_ID` | 12.20 | 1.00 | 5.4 | 11 | 0.87/0.99 | 1.90 (RightShoulder) |
| `DuckFoot_ID` | 15.67 | 1.00 | 5.5 | 10 | 1.00/1.00 | 1.69 (LeftShoulder) |
| `Elated_ID` | 8.00 | 1.00 | 5.5 | 4 | 0.99/0.99 | 1.42 (LeftShoulder) |
| `FairySteps_ID` | 8.73 | 1.00 | 5.6 | 6 | 0.99/0.99 | 0.91 (LeftShoulder) |
| `FlickLegs_ID` | 13.33 | 1.00 | 5.4 | 8 | 0.99/0.99 | 0.42 (RightShoulder) |
| `Followed_ID` | 13.40 | 1.00 | 5.5 | 9 | 1.00/1.00 | 2.45 (LeftShoulder) |
| `HandsInPockets_ID` | 19.10 | 1.00 | 5.3 | 7 | 1.00/1.00 | 0.94 (LeftShoulder) |
| `Heavyset_ID` | 16.30 | 1.00 | 5.3 | 6 | 1.00/1.00 | 0.29 (LeftShoulder) |
| `HighKnees_ID` | 10.10 | 1.00 | 5.5 | 10 | 0.99/0.99 | 1.16 (LeftShoulder) |
| `KarateChop_ID` | 10.70 | 1.00 | 5.8 | 9 | 0.99/0.99 | 1.45 (RightShoulder) |
| `Kick_ID` | 16.07 | 1.00 | 5.5 | 6 | 1.00/1.00 | 1.12 (LeftShoulder) |
| `LeftHop_ID` | 13.07 | 1.00 | 5.6 | 5 | 0.99/0.99 | 0.52 (LeftShoulder) |
| `LegsApart_ID` | 16.77 | 1.00 | 5.4 | 9 | 1.00/1.00 | 1.08 (RightForeArm) |
| `LimpLeft_ID` | 11.77 | 1.00 | 5.5 | 9 | 0.99/0.99 | 1.05 (LeftShoulder) |
| `LimpRight_ID` | 13.00 | 1.00 | 5.5 | 7 | 0.99/0.99 | 1.26 (RightForeArm) |
| `LookUp_ID` | 16.87 | 1.00 | 5.6 | 13 | 1.00/1.00 | 1.34 (LeftShoulder) |
| `Lunge_ID` | 9.53 | 1.00 | 5.5 | 10 | 0.99/0.99 | 1.23 (LeftShoulder) |
| `March_ID` | 10.10 | 1.00 | 5.6 | 9 | 0.99/0.99 | 2.04 (LeftShoulder) |
| `Monk_ID` | 15.13 | 1.00 | 5.6 | 4 | 1.00/1.00 | 0.65 (LeftShoulder) |
| `Neutral_ID` | 15.03 | 1.00 | 5.5 | 7 | 1.00/1.00 | 1.34 (LeftShoulder) |
| `OnHeels_ID` | 14.90 | 1.00 | 5.7 | 3 | 0.91/0.91 | 2.14 (LeftForeArm) |
| `OnToesCrouched_ID` | 6.73 | 1.00 | 5.5 | 11 | 0.99/0.99 | 1.51 (RightShoulder) |
| `Penguin_ID` | 11.37 | 1.00 | 5.6 | 8 | 0.99/0.99 | 1.91 (LeftShoulder) |
| `PigeonToed_ID` | 24.97 | 1.00 | 5.6 | 7 | 1.00/1.00 | 1.48 (LeftShoulder) |
| `Proud_ID` | 7.40 | 1.00 | 5.6 | 9 | 0.99/0.99 | 2.02 (RightShoulder) |
| `Punch_ID` | 12.57 | 1.00 | 5.9 | 9 | 0.99/0.99 | 0.11 (LeftShoulder) |
| `Quail_ID` | 11.87 | 1.00 | 5.5 | 18 | 0.99/0.99 | 0.31 (RightShoulder) |
| `RightHop_ID` | 14.63 | 1.00 | 5.6 | 8 | 1.00/1.00 | 0.68 (LeftShoulder) |
| `Robot_ID` | 14.60 | 1.00 | 5.7 | 7 | 1.00/1.00 | 1.20 (RightShoulder) |
| `Rushed_ID` | 8.30 | 1.00 | 5.4 | 2 | 0.99/0.99 | 0.62 (RightShoulder) |
| `Skip_ID` | 10.93 | 1.00 | 5.5 | 9 | 0.99/0.99 | 1.22 (LeftShoulder) |
| `SlideFeet_ID` | 14.13 | 1.00 | 5.6 | 9 | 1.00/1.00 | 1.23 (LeftShoulder) |
| `SpinAntiClock_ID` | 14.27 | 1.00 | 5.5 | 3 | 0.75/0.74 | 1.45 (LeftShoulder) |
| `SpinClock_ID` | 13.70 | 1.00 | 5.4 | 2 | 0.68/0.79 | 1.22 (LeftShoulder) |
| `StartStop_ID` | 10.30 | 1.00 | 5.4 | 6 | 0.99/0.99 | 1.54 (LeftShoulder) |
| `Stiff_ID` | 16.77 | 1.00 | 5.7 | 9 | 1.00/1.00 | 2.07 (LeftForeArm) |
| `Strutting_ID` | 10.63 | 1.00 | 5.3 | 21 | 0.99/0.99 | 1.48 (LeftShoulder) |
| `SwingShoulders_ID` | 23.03 | 1.00 | 5.2 | 6 | 1.00/1.00 | 2.46 (LeftShoulder) |
| `Tiptoe_ID` | 19.77 | 1.00 | 5.7 | 8 | 1.00/1.00 | 3.67 (LeftShoulder) |
| `TogetherStep_ID` | 14.50 | 1.00 | 5.5 | 9 | 1.00/1.00 | 2.19 (LeftShoulder) |
| `TwoFootJump_ID` | 6.37 | 1.00 | 5.5 | 9 | 0.99/0.99 | 1.20 (RightShoulder) |
| `WalkingStickLeft_ID` | 16.30 | 1.00 | 5.6 | 7 | 1.00/1.00 | 1.45 (LeftShoulder) |
| `WalkingStickRight_ID` | 14.63 | 1.00 | 5.6 | 6 | 1.00/1.00 | 0.84 (LeftShoulder) |
| `WideLegs_ID` | 11.37 | 1.00 | 5.4 | 7 | 0.99/0.99 | 0.48 (LeftShoulder) |
| `WiggleHips_ID` | 21.80 | 1.00 | 5.5 | 10 | 1.00/1.00 | 2.36 (LeftShoulder) |
| `WildLegs_ID` | 12.43 | 1.00 | 5.3 | 6 | 0.99/0.99 | 0.66 (RightForeArm) |

### All 232 CMU Wave 2 Takes (`137, 140, 141, 40, 13, 79`)

| Take | Subj | Seconds | `near_ours` | `fit_off_cm` | Planted L/R | Peak Strain |
|---|---:|---:|---:|---:|---:|---|
| `137_25-motorcycle` | 137 | 1.33 | 0.00 | 6.9 | 0.95/0.95 | 0.05 (LeftHand) |
| `140_03-get-up-laying-on-side` | 140 | 8.57 | 0.02 | 6.4 | 0.88/0.76 | 8.64 (LeftLeg) |
| `140_09-get-up-from-ground-laying-on-back` | 140 | 6.83 | 0.02 | 6.4 | 0.95/0.80 | 13.60 (RightArm) |
| `13_12-jump-up-to-grab-reach-for-tiptoe` | 13 | 28.63 | 0.03 | 3.9 | 0.63/0.67 | 1.86 (LeftHand) |
| `13_22-wash-windows` | 13 | 41.37 | 0.05 | 4.5 | 0.99/0.99 | 7.19 (RightHand) |
| `13_21-wash-windows` | 13 | 45.37 | 0.06 | 4.7 | 0.98/0.97 | 11.53 (LeftHand) |
| `13_23-sweep-floor` | 13 | 33.50 | 0.07 | 5.4 | 0.87/0.83 | 11.19 (RightHand) |
| `13_10-jump-up-to-grab-reach-for-tiptoe` | 13 | 20.00 | 0.08 | 4.6 | 0.64/0.63 | 4.10 (LeftHand) |
| `13_24-sweep-floor` | 13 | 33.63 | 0.08 | 5.2 | 0.76/0.75 | 10.71 (LeftHand) |
| `13_25-sweep-floor` | 13 | 33.43 | 0.08 | 5.3 | 0.71/0.67 | 11.16 (LeftHand) |
| `79_72-crying` | 79 | 15.90 | 0.09 | 6.3 | 1.00/1.00 | 8.13 (RightHand) |
| `137_30-old-man-coffee-mug` | 137 | 29.33 | 0.10 | 7.7 | 0.91/0.90 | 1.68 (RightHand) |
| `13_20-wash-windows` | 13 | 47.70 | 0.11 | 4.8 | 0.97/0.95 | 11.27 (RightHand) |
| `79_67-no-movie` | 79 | 21.07 | 0.11 | 5.9 | 1.00/1.00 | 11.12 (LeftHand) |
| `140_04-get-up-laying-on-side` | 140 | 9.23 | 0.12 | 6.7 | 0.80/0.76 | 13.61 (RightArm) |
| `140_08-get-up-from-ground-laying-on-back` | 140 | 7.50 | 0.12 | 6.4 | 0.94/0.96 | 13.72 (RightArm) |
| `141_15-range-of-motion` | 141 | 9.73 | 0.14 | 10.0 | 0.62/0.48 | 22.47 (RightShin) |
| `79_48-elephant` | 79 | 21.07 | 0.14 | 7.0 | 1.00/1.00 | 12.30 (RightHand) |
| `137_34-range-of-motion` | 137 | 7.50 | 0.15 | 5.5 | 0.84/0.78 | 5.32 (LeftHand) |
| `13_29-jumping-jacks-side-twists-bend-over-squats` | 13 | 38.30 | 0.15 | 5.4 | 0.83/0.83 | 3.19 (LeftHand) |
| `79_58-bird` | 79 | 14.17 | 0.15 | 6.8 | 1.00/1.00 | 6.27 (RightHand) |
| `79_93-weight-lifting` | 79 | 19.00 | 0.15 | 4.4 | 1.00/1.00 | 25.38 (LeftShin) |
| `141_28-slap-hands-throw-it-back` | 141 | 3.00 | 0.16 | 9.5 | 0.66/0.47 | 7.92 (RightHand) |
| `13_09-drink-soda` | 13 | 9.20 | 0.17 | 4.4 | 0.99/0.98 | 1.01 (RightHand) |
| `140_02-get-up-face-down` | 140 | 7.83 | 0.17 | 6.2 | 0.91/0.83 | 10.75 (LeftHand) |
| `141_29-random-walk` | 141 | 9.73 | 0.17 | 10.8 | 0.20/0.20 | 6.19 (RightShin) |
| `141_34-run` | 141 | 2.63 | 0.17 | 10.6 | 0.28/0.32 | 6.31 (RightShin) |
| `79_95-rowing` | 79 | 15.77 | 0.17 | 4.8 | 1.00/1.00 | 25.38 (LeftShin) |
| `137_33-old-man-walk` | 137 | 25.57 | 0.18 | 7.6 | 0.75/0.72 | 0.04 (Spine2) |
| `79_01-chopping-wood` | 79 | 9.80 | 0.18 | 5.7 | 0.99/0.99 | 25.38 (LeftShin) |
| `79_04-digging` | 79 | 15.17 | 0.18 | 7.9 | 1.00/0.53 | 8.09 (RightHand) |
| `79_68-cold` | 79 | 19.70 | 0.18 | 5.8 | 1.00/1.00 | 9.41 (LeftHand) |
| `79_79-putting-on-headphones` | 79 | 14.03 | 0.18 | 5.1 | 1.00/1.00 | 25.38 (LeftShin) |
| `79_32-writing-on-a-chalkboard` | 79 | 16.10 | 0.19 | 4.8 | 1.00/0.93 | 4.97 (RightHand) |
| `13_06-sit-on-stepstool-hands-against-chin-elbow-out-st` | 13 | 36.80 | 0.20 | 7.6 | 0.87/0.80 | 4.25 (RightHand) |
| `141_01-run` | 141 | 0.63 | 0.20 | 9.8 | 0.00/0.00 | 5.03 (LeftHand) |
| `79_61-cow` | 79 | 18.20 | 0.20 | 7.1 | 1.00/1.00 | 5.09 (LeftHand) |
| `79_62-chicken` | 79 | 14.10 | 0.20 | 6.0 | 1.00/1.00 | 5.18 (LeftHand) |
| `79_26-planting-a-tree` | 79 | 17.23 | 0.21 | 8.0 | 1.00/0.75 | 8.99 (LeftHand) |
| `79_47-chicken` | 79 | 20.60 | 0.21 | 7.0 | 1.00/1.00 | 7.37 (RightHand) |
| `79_81-brushing-teeth` | 79 | 15.70 | 0.21 | 4.8 | 1.00/0.90 | 25.38 (LeftShin) |
| `79_49-monkey` | 79 | 17.33 | 0.22 | 7.8 | 1.00/1.00 | 8.55 (LeftHand) |
| `79_84-combing-hair` | 79 | 14.63 | 0.23 | 3.8 | 1.00/0.98 | 25.27 (LeftShin) |
| `141_18-peek-a-boo` | 141 | 3.27 | 0.24 | 9.3 | 0.61/0.74 | 9.62 (LeftHand) |
| `79_22-range-of-motion` | 79 | 14.67 | 0.25 | 6.2 | 0.93/0.91 | 8.68 (LeftHand) |
| `79_41-sipping-coffee` | 79 | 18.50 | 0.25 | 4.8 | 1.00/0.99 | 5.81 (RightHand) |
| `79_46-bear` | 79 | 21.63 | 0.25 | 5.8 | 1.00/1.00 | 4.37 (RightHand) |
| `137_07-chicken-wait` | 137 | 39.83 | 0.26 | 8.2 | 0.85/0.83 | 0.27 (LeftArm) |
| `13_05-sit-on-stepstool-hands-against-chin-fidget-stand` | 13 | 36.73 | 0.26 | 7.6 | 0.87/0.80 | 8.69 (LeftHand) |
| `140_01-get-up-face-down` | 140 | 6.93 | 0.26 | 6.3 | 0.97/0.90 | 10.82 (LeftHand) |
| `79_83-shaving` | 79 | 20.00 | 0.26 | 4.8 | 1.00/0.97 | 22.44 (LeftShin) |
| `79_94-flexing` | 79 | 15.60 | 0.26 | 6.3 | 1.00/1.00 | 25.38 (LeftShin) |
| `13_04-sit-on-stepstool-chin-in-hand` | 13 | 39.70 | 0.27 | 7.2 | 0.86/0.84 | 4.54 (LeftHand) |
| `79_03-swimming` | 79 | 14.07 | 0.27 | 6.8 | 1.00/1.00 | 9.55 (LeftHand) |
| `79_39-sipping-martinee` | 79 | 13.50 | 0.27 | 5.5 | 1.00/0.85 | 6.54 (RightHand) |
| `79_60-chicken` | 79 | 13.37 | 0.27 | 7.3 | 1.00/1.00 | 3.73 (RightHand) |
| `79_02-swimming` | 79 | 12.97 | 0.28 | 6.7 | 0.99/0.56 | 7.67 (LeftHand) |
| `137_31-old-man-pick-up` | 137 | 28.10 | 0.29 | 7.8 | 0.88/0.87 | 0.33 (LeftHand) |
| `79_66-movie-and-trial-dont-match` | 79 | 12.00 | 0.29 | 7.1 | 0.99/0.99 | 25.38 (LeftShin) |
| `79_71-sad` | 79 | 18.00 | 0.29 | 4.9 | 1.00/0.88 | 6.24 (LeftHand) |
| `141_17-sit-on-stool` | 141 | 4.70 | 0.30 | 10.0 | 0.38/0.33 | 6.20 (RightShin) |
| `79_63-tiger` | 79 | 18.23 | 0.30 | 6.9 | 1.00/1.00 | 6.00 (RightHand) |
| `13_03-sit-on-high-stool-stand-up` | 13 | 31.00 | 0.33 | 6.2 | 0.84/0.85 | 4.71 (RightHand) |
| `79_69-very-happy` | 79 | 13.63 | 0.33 | 4.3 | 1.00/1.00 | 7.05 (LeftHand) |
| `79_82-putting-on-deoderant` | 79 | 12.80 | 0.33 | 4.1 | 0.99/0.91 | 25.38 (LeftShin) |
| `79_85-typing-on-a-laptop` | 79 | 17.50 | 0.33 | 4.3 | 1.00/0.98 | 25.37 (LeftShin) |
| `13_02-sit-on-high-stool-stand-up` | 13 | 29.00 | 0.34 | 6.1 | 0.80/0.80 | 5.87 (LeftHand) |
| `79_24-putting-on-button-up-sweater` | 79 | 12.43 | 0.34 | 4.2 | 0.99/0.90 | 6.30 (RightHand) |
| `79_90-washing` | 79 | 22.67 | 0.34 | 4.6 | 1.00/1.00 | 25.13 (LeftShin) |
| `79_92-frisbee` | 79 | 10.67 | 0.34 | 5.3 | 0.99/0.99 | 25.38 (LeftShin) |
| `13_26-direct-traffic-wave` | 13 | 25.27 | 0.35 | 4.5 | 0.78/0.82 | 9.54 (LeftHand) |
| `13_31-jumping-jacks-side-twists-bend-over-jog` | 13 | 25.17 | 0.35 | 5.1 | 0.74/0.75 | 3.12 (LeftHand) |
| `79_13-mixing-batter` | 79 | 11.10 | 0.35 | 4.3 | 0.99/0.99 | 5.29 (RightHand) |
| `79_43-painting` | 79 | 16.47 | 0.35 | 4.8 | 1.00/1.00 | 9.49 (RightHand) |
| `79_87-raking` | 79 | 13.20 | 0.35 | 6.4 | 0.99/0.99 | 11.49 (RightHand) |
| `79_96-shooting-a-gun` | 79 | 9.33 | 0.35 | 3.8 | 0.99/0.99 | 25.02 (RightShin) |
| `137_32-old-man-wait` | 137 | 41.83 | 0.36 | 7.8 | 0.96/0.97 | 0.94 (LeftHand) |
| `137_13-drunk-coffee-mug` | 137 | 24.73 | 0.37 | 5.4 | 0.85/0.84 | 0.51 (RightForeArm) |
| `141_14-punch-and-kick` | 141 | 4.83 | 0.37 | 9.7 | 0.26/0.26 | 15.16 (RightShin) |
| `141_16-wave-hello` | 141 | 2.53 | 0.37 | 9.1 | 0.80/0.80 | 8.71 (RightShin) |
| `79_88-swatting-at-a-fly` | 79 | 15.13 | 0.37 | 4.8 | 1.00/1.00 | 25.38 (LeftShin) |
| `79_89-holding-a-baby` | 79 | 14.77 | 0.37 | 5.5 | 1.00/1.00 | 25.38 (LeftShin) |
| `79_65-horse` | 79 | 10.90 | 0.38 | 6.7 | 0.99/0.99 | 5.05 (RightHand) |
| `79_86-shooting-bow-and-arrow` | 79 | 11.37 | 0.38 | 4.7 | 0.99/0.99 | 25.38 (LeftShin) |
| `137_06-chicken-pick-up` | 137 | 13.60 | 0.39 | 6.9 | 0.81/0.75 | 2.10 (RightHand) |
| `79_23-putting-on-a-jacket` | 79 | 12.20 | 0.39 | 4.5 | 0.99/0.89 | 7.61 (RightHand) |
| `79_31-writing-on-a-chalkboard` | 79 | 9.67 | 0.39 | 4.3 | 0.99/0.95 | 3.32 (RightHand) |
| `79_42-eating-soup` | 79 | 13.23 | 0.40 | 4.2 | 0.99/0.99 | 7.29 (RightHand) |
| `79_51-chipmunk` | 79 | 14.27 | 0.40 | 6.4 | 1.00/1.00 | 5.97 (RightHand) |
| `79_55-sweeping` | 79 | 10.70 | 0.40 | 5.7 | 0.99/0.99 | 9.72 (LeftHand) |
| `13_16-laugh` | 13 | 19.00 | 0.41 | 4.8 | 0.73/0.66 | 7.54 (RightHand) |
| `79_21-putting-on-a-pull-over` | 79 | 13.63 | 0.41 | 5.4 | 1.00/0.91 | 7.63 (RightHand) |
| `79_36-answering-the-phone` | 79 | 8.67 | 0.41 | 4.4 | 0.99/0.91 | 5.57 (RightHand) |
| `79_38-drinking-water` | 79 | 9.03 | 0.41 | 5.1 | 0.99/0.99 | 5.65 (RightHand) |
| `79_64-penguin` | 79 | 18.00 | 0.41 | 4.9 | 1.00/0.65 | 5.55 (RightHand) |
| `141_12-dance-twist` | 141 | 4.77 | 0.44 | 10.0 | 0.17/0.21 | 7.66 (LeftHand) |
| `79_53-dog` | 79 | 12.47 | 0.44 | 4.5 | 0.99/0.99 | 6.20 (RightHand) |
| `79_91-football` | 79 | 8.33 | 0.44 | 5.0 | 0.99/0.99 | 25.38 (LeftShin) |
| `13_33-climb-ladder` | 13 | 12.53 | 0.45 | 6.3 | 0.75/0.70 | 3.47 (LeftHand) |
| `79_50-mouse` | 79 | 12.27 | 0.45 | 7.3 | 0.99/0.99 | 7.09 (RightHand) |
| `79_29-putting-on-a-dress` | 79 | 11.33 | 0.46 | 5.1 | 0.99/0.89 | 7.96 (RightHand) |
| `79_78-taking-a-movie` | 79 | 21.20 | 0.46 | 4.9 | 1.00/0.96 | 8.63 (LeftHand) |
| `13_27-direct-traffic-wave-point` | 13 | 34.77 | 0.47 | 4.5 | 0.85/0.78 | 11.13 (RightHand) |
| `13_28-direct-traffic-wave-point` | 13 | 34.37 | 0.47 | 4.5 | 0.84/0.85 | 10.74 (RightHand) |
| `141_02-run` | 141 | 0.97 | 0.47 | 9.3 | 0.03/0.07 | 4.04 (RightShin) |
| `79_25-moving-heavy-box` | 79 | 10.07 | 0.48 | 5.8 | 0.99/0.99 | 6.06 (RightHand) |
| `79_77-vacuuming` | 79 | 19.10 | 0.48 | 5.9 | 0.97/0.96 | 9.64 (RightHand) |
| `13_34-climb-ladder` | 13 | 11.83 | 0.49 | 6.2 | 0.74/0.72 | 16.53 (RightHand) |
| `79_07-lost-marker` | 79 | 5.50 | 0.49 | 5.6 | 0.99/0.99 | 2.95 (RightHand) |
| `79_40-drinking-a-soda` | 79 | 14.47 | 0.49 | 4.9 | 1.00/1.00 | 6.31 (RightHand) |
| `137_14-drunk-pick-up` | 137 | 18.90 | 0.51 | 6.6 | 0.87/0.84 | 1.25 (RightHand) |
| `141_13-stretch-and-yawn` | 141 | 3.10 | 0.51 | 9.3 | 0.83/0.83 | 19.31 (RightShin) |
| `137_02-cat-pick-up` | 137 | 18.10 | 0.52 | 6.0 | 0.83/0.80 | 4.42 (RightHand) |
| `79_06-hand-shake` | 79 | 9.87 | 0.52 | 4.9 | 0.99/0.97 | 5.09 (RightHand) |
| `79_54-snake` | 79 | 19.47 | 0.52 | 6.4 | 1.00/0.87 | 7.00 (RightHand) |
| `79_57-fish` | 79 | 16.13 | 0.53 | 5.4 | 1.00/1.00 | 8.62 (LeftHand) |
| `79_33-chug-a-beer` | 79 | 9.70 | 0.54 | 4.2 | 0.99/0.99 | 6.18 (RightHand) |
| `79_70-laughing` | 79 | 12.73 | 0.54 | 5.6 | 0.99/0.99 | 7.94 (LeftHand) |
| `13_01-sit-on-high-stool-stand-up` | 13 | 19.30 | 0.55 | 5.9 | 0.84/0.84 | 3.87 (RightHand) |
| `79_75-channel-surfing` | 79 | 21.53 | 0.55 | 4.4 | 1.00/1.00 | 7.28 (RightHand) |
| `13_15-laugh` | 13 | 19.87 | 0.56 | 5.0 | 0.66/0.66 | 6.38 (LeftHand) |
| `79_44-washing-a-window` | 79 | 14.27 | 0.56 | 4.3 | 1.00/0.99 | 6.48 (RightHand) |
| `79_56-t-rex` | 79 | 14.33 | 0.56 | 7.2 | 1.00/1.00 | 4.77 (RightHand) |
| `13_08-unscrew-bottlecap-drink-soda-screw-on-bottlecap` | 13 | 13.40 | 0.58 | 4.5 | 1.00/1.00 | 6.10 (LeftHand) |
| `13_30-jumping-jacks-side-twists-squats-jog` | 13 | 20.57 | 0.58 | 5.5 | 0.72/0.72 | 1.30 (RightForeArm) |
| `79_37-dialing-phone` | 79 | 10.07 | 0.58 | 4.3 | 0.99/0.93 | 5.31 (LeftHand) |
| `141_20-waiting` | 141 | 6.40 | 0.59 | 8.9 | 0.18/0.34 | 21.89 (RightShin) |
| `79_52-prairie-dog` | 79 | 15.00 | 0.59 | 7.2 | 1.00/0.99 | 6.18 (RightHand) |
| `141_08-steop-on-walk-down` | 141 | 2.80 | 0.60 | 9.5 | 0.14/0.18 | 6.25 (RightShin) |
| `141_09-step-over` | 141 | 1.97 | 0.60 | 9.4 | 0.14/0.05 | 7.99 (RightShin) |
| `79_28-putting-on-a-ball-cap` | 79 | 6.83 | 0.60 | 3.6 | 0.99/0.98 | 5.49 (RightHand) |
| `137_37-sexy-lady-wait` | 137 | 42.67 | 0.61 | 5.4 | 0.93/0.90 | 7.08 (LeftHand) |
| `13_14-laugh` | 13 | 20.23 | 0.61 | 5.1 | 0.69/0.60 | 7.19 (LeftHand) |
| `79_45-bear` | 79 | 14.40 | 0.61 | 5.7 | 1.00/1.00 | 5.24 (RightHand) |
| `141_04-jump-distances` | 141 | 4.60 | 0.62 | 9.1 | 0.30/0.31 | 13.45 (RightShin) |
| `79_80-using-a-palm-pilot` | 79 | 16.47 | 0.63 | 4.0 | 1.00/0.99 | 24.85 (LeftShin) |
| `137_10-dinosaur-pick-up` | 137 | 18.73 | 0.64 | 7.4 | 0.90/0.88 | 2.93 (LeftHand) |
| `141_19-walk` | 141 | 9.97 | 0.65 | 9.9 | 0.16/0.18 | 6.69 (RightShin) |
| `137_01-cat-coffee-mug` | 137 | 18.07 | 0.66 | 5.8 | 0.87/0.87 | 1.29 (RightHand) |
| `137_39-strong-man-coffee-mug` | 137 | 24.47 | 0.66 | 4.6 | 0.90/0.86 | 0.89 (LeftHand) |
| `137_41-strong-man-wait` | 137 | 43.30 | 0.67 | 4.6 | 0.97/0.97 | 5.97 (LeftHand) |
| `141_30-random-walk` | 141 | 6.03 | 0.67 | 10.3 | 0.04/0.03 | 5.27 (RightShin) |
| `137_11-dinosaur-wait` | 137 | 41.10 | 0.68 | 6.9 | 0.90/0.88 | 3.38 (LeftHand) |
| `137_15-drunk-wait` | 137 | 44.87 | 0.68 | 4.8 | 0.88/0.85 | 14.03 (LeftArm) |
| `141_22-high-five` | 141 | 1.67 | 0.68 | 9.1 | 0.14/0.06 | 5.56 (LeftShin) |
| `79_74-upset` | 79 | 15.43 | 0.68 | 5.3 | 1.00/1.00 | 6.95 (RightHand) |
| `79_35-fishing` | 79 | 19.93 | 0.69 | 4.7 | 1.00/1.00 | 7.63 (RightHand) |
| `137_35-sexy-lady-coffee-mug` | 137 | 20.80 | 0.70 | 5.1 | 0.89/0.87 | 3.70 (LeftHand) |
| `13_19-forward-jump` | 13 | 3.57 | 0.70 | 6.0 | 0.79/0.80 | 3.63 (LeftHand) |
| `141_24-around-the-world-high-five-low` | 141 | 2.20 | 0.70 | 9.0 | 0.14/0.18 | 6.18 (RightShin) |
| `141_25-walk` | 141 | 5.13 | 0.70 | 9.7 | 0.19/0.16 | 6.06 (RightShin) |
| `137_05-chicken-coffee-mug` | 137 | 14.70 | 0.71 | 6.9 | 0.87/0.82 | 0.01 (RightArm) |
| `13_13-forward-jump` | 13 | 3.70 | 0.71 | 6.0 | 0.78/0.78 | 1.21 (LeftHand) |
| `13_17-boxing` | 13 | 40.37 | 0.71 | 5.0 | 0.32/0.27 | 1.54 (LeftHand) |
| `13_18-boxing` | 13 | 25.03 | 0.71 | 5.0 | 0.48/0.52 | 1.14 (LeftForeArm) |
| `79_27-planting-a-plant` | 79 | 14.73 | 0.71 | 4.5 | 1.00/0.99 | 9.51 (LeftHand) |
| `141_10-toss-and-catch` | 141 | 4.27 | 0.72 | 9.3 | 0.52/0.48 | 15.40 (RightShin) |
| `141_11-throw-and-catch` | 141 | 5.73 | 0.72 | 9.4 | 0.50/0.51 | 16.47 (RightShin) |
| `79_30-pushing-a-swing` | 79 | 13.37 | 0.72 | 5.8 | 1.00/1.00 | 9.97 (LeftHand) |
| `137_08-chicken-walk` | 137 | 16.17 | 0.73 | 6.9 | 0.70/0.64 | 0.20 (RightArm) |
| `137_24-graceful-lady-walk` | 137 | 9.97 | 0.73 | 4.9 | 0.61/0.59 | 0.39 (LeftHand) |
| `137_36-sexy-lady-pick-up` | 137 | 21.33 | 0.73 | 6.1 | 0.91/0.90 | 4.96 (LeftHand) |
| `137_09-dinosaur-coffee-mug` | 137 | 20.60 | 0.74 | 5.4 | 0.89/0.85 | 2.99 (LeftHand) |
| `79_05-sewing` | 79 | 16.37 | 0.74 | 4.0 | 1.00/0.98 | 9.52 (RightHand) |
| `79_34-fishing` | 79 | 12.50 | 0.74 | 4.2 | 0.99/0.99 | 9.66 (LeftHand) |
| `79_59-cat` | 79 | 14.20 | 0.75 | 6.2 | 1.00/1.00 | 6.69 (RightHand) |
| `140_06-idle` | 140 | 29.70 | 0.76 | 4.7 | 0.95/0.94 | 2.75 (LeftHand) |
| `141_06-jump-twist` | 141 | 5.47 | 0.77 | 9.2 | 0.38/0.39 | 13.61 (LeftArm) |
| `79_17-playing-violin` | 79 | 13.43 | 0.77 | 4.1 | 1.00/0.98 | 5.08 (RightHand) |
| `137_22-graceful-lady-pick-up` | 137 | 13.70 | 0.78 | 5.5 | 0.87/0.84 | 2.92 (LeftHand) |
| `79_10-chopping-onions` | 79 | 11.73 | 0.78 | 4.1 | 0.99/0.96 | 6.88 (RightHand) |
| `13_07-unscrew-bottlecap-drink-soda` | 13 | 12.13 | 0.79 | 4.5 | 0.98/0.99 | 5.09 (LeftHand) |
| `13_32-forward-jump` | 13 | 2.83 | 0.79 | 5.8 | 0.76/0.76 | 2.20 (LeftHand) |
| `141_05-jump-sideways` | 141 | 1.93 | 0.79 | 9.1 | 0.36/0.40 | 9.17 (RightShin) |
| `13_42-jump` | 13 | 3.37 | 0.80 | 6.1 | 0.74/0.76 | 2.05 (LeftHand) |
| `141_26-curtsey` | 141 | 3.33 | 0.80 | 9.4 | 0.19/0.19 | 21.79 (RightShin) |
| `137_40-strong-man-pick-up` | 137 | 17.00 | 0.82 | 5.4 | 0.87/0.86 | 0.32 (RightLeg) |
| `79_16-buying-something` | 79 | 12.03 | 0.82 | 3.8 | 0.99/0.99 | 7.52 (RightHand) |
| `137_03-cat-wait` | 137 | 54.53 | 0.83 | 5.2 | 0.90/0.87 | 4.21 (LeftHand) |
| `137_21-graceful-lady-coffee-mug` | 137 | 15.97 | 0.83 | 4.7 | 0.89/0.86 | 0.88 (LeftHand) |
| `137_26-normal-coffee-mug` | 137 | 13.13 | 0.83 | 5.0 | 0.85/0.85 | 2.29 (RightHand) |
| `13_11-forward-jump` | 13 | 3.50 | 0.83 | 5.7 | 0.80/0.82 | 1.34 (LeftHand) |
| `141_21-shrug` | 141 | 2.30 | 0.83 | 8.6 | 0.93/0.71 | 3.28 (LeftHand) |
| `141_33-walk-sideways-foot-to-foot` | 141 | 8.87 | 0.83 | 8.8 | 0.35/0.32 | 6.97 (RightShin) |
| `40_12-basketball-signals` | 40 | 70.33 | 0.83 | 5.0 | 1.00/0.96 | 11.46 (RightHand) |
| `137_23-graceful-lady-wait` | 137 | 37.93 | 0.84 | 4.2 | 0.90/0.91 | 1.59 (LeftHand) |
| `137_27-normal-pick-up` | 137 | 9.70 | 0.84 | 5.6 | 0.83/0.79 | 0.24 (RightHand) |
| `141_07-walk-up-and-over` | 141 | 2.50 | 0.84 | 9.4 | 0.27/0.21 | 5.73 (RightShin) |
| `141_31-walk-backwards` | 141 | 5.63 | 0.84 | 9.9 | 0.30/0.24 | 7.40 (RightShin) |
| `79_08-boxing` | 79 | 7.40 | 0.84 | 5.2 | 0.99/0.99 | 3.83 (RightHand) |
| `79_14-making-dough` | 79 | 12.23 | 0.84 | 4.5 | 0.99/0.92 | 9.29 (LeftHand) |
| `137_17-gangly-teen-coffee-mug` | 137 | 16.27 | 0.85 | 5.6 | 0.84/0.81 | 2.28 (RightHand) |
| `13_41-jump` | 13 | 3.10 | 0.85 | 6.2 | 0.72/0.74 | 0.80 (LeftHand) |
| `137_18-gangly-teen-pick-up` | 137 | 11.67 | 0.86 | 5.6 | 0.85/0.79 | 2.43 (LeftArm) |
| `141_03-run` | 141 | 1.93 | 0.86 | 9.3 | 0.36/0.41 | 10.23 (RightShin) |
| `40_06-climb-step-over-sit-on-jump-over-stepstool` | 40 | 54.90 | 0.86 | 5.8 | 0.64/0.64 | 10.19 (RightHand) |
| `40_08-climb-step-over-jump-over-stepstool` | 40 | 58.03 | 0.87 | 5.6 | 0.61/0.67 | 2.60 (LeftLeg) |
| `137_16-drunk-walk` | 137 | 12.80 | 0.88 | 5.1 | 0.62/0.60 | 1.36 (LeftArm) |
| `137_12-dinosaur-walk` | 137 | 16.43 | 0.89 | 5.8 | 0.65/0.62 | 3.20 (LeftHand) |
| `40_10-wait-for-bus` | 40 | 51.80 | 0.89 | 5.3 | 0.83/0.83 | 10.45 (RightHand) |
| `40_07-climb-step-over-jump-over-stepstool` | 40 | 57.37 | 0.90 | 5.6 | 0.60/0.64 | 1.35 (LeftHand) |
| `79_18-playing-drums` | 79 | 13.43 | 0.90 | 4.3 | 1.00/0.92 | 16.82 (RightHand) |
| `13_39-jump` | 13 | 2.97 | 0.91 | 6.4 | 0.76/0.79 | 0.82 (LeftHand) |
| `141_32-walk-sideways-cross-legs` | 141 | 7.43 | 0.91 | 8.9 | 0.29/0.23 | 6.69 (RightShin) |
| `79_12-eating-dinner` | 79 | 17.10 | 0.91 | 4.0 | 1.00/0.99 | 7.22 (LeftHand) |
| `137_28-normal-wait` | 137 | 31.03 | 0.92 | 5.1 | 0.90/0.86 | 2.56 (LeftHand) |
| `40_09-climb-step-over-jump-over-stepstool` | 40 | 43.10 | 0.92 | 5.6 | 0.60/0.64 | 2.73 (RightHand) |
| `137_19-gangly-teen-wait` | 137 | 44.37 | 0.94 | 5.6 | 0.83/0.81 | 5.86 (LeftHand) |
| `13_37-climb-3-steps` | 13 | 12.33 | 0.94 | 5.5 | 0.67/0.68 | 2.37 (LeftHand) |
| `40_11-wait-for-bus` | 40 | 50.20 | 0.94 | 5.3 | 0.81/0.81 | 10.41 (RightHand) |
| `79_20-hanging-a-picture` | 79 | 12.47 | 0.94 | 4.0 | 0.99/0.99 | 9.08 (LeftHand) |
| `141_23-shake-hands` | 141 | 2.17 | 0.97 | 9.1 | 0.35/0.22 | 12.90 (RightShin) |
| `79_73-scared` | 79 | 14.80 | 0.97 | 5.8 | 0.99/1.00 | 8.57 (LeftHand) |
| `79_76-driving` | 79 | 20.93 | 0.97 | 4.8 | 1.00/1.00 | 6.09 (RightHand) |
| `137_38-sexy-lady-walk` | 137 | 16.87 | 0.98 | 5.7 | 0.75/0.68 | 0.73 (LeftArm) |
| `140_07-idle` | 140 | 10.33 | 0.98 | 4.6 | 0.99/0.99 | 2.40 (RightHand) |
| `79_15-eating-a-sandwich` | 79 | 14.60 | 0.98 | 3.6 | 1.00/1.00 | 3.83 (LeftHand) |
| `137_04-cat-walk` | 137 | 16.17 | 1.00 | 4.9 | 0.71/0.66 | 2.53 (LeftHand) |
| `137_20-gangly-teen-walk` | 137 | 13.40 | 1.00 | 5.4 | 0.65/0.62 | 1.72 (LeftArm) |
| `137_29-normal-walk` | 137 | 9.43 | 1.00 | 5.3 | 0.60/0.56 | 0.17 (LeftArm) |
| `137_42-strong-man-walk` | 137 | 18.20 | 1.00 | 4.9 | 0.69/0.63 | 0.65 (LeftArm) |
| `13_35-climb-3-steps` | 13 | 10.03 | 1.00 | 5.6 | 0.62/0.66 | 1.20 (LeftHand) |
| `13_36-climb-3-steps` | 13 | 11.53 | 1.00 | 5.6 | 0.70/0.63 | 0.69 (LeftHand) |
| `13_38-climb-3-steps` | 13 | 10.40 | 1.00 | 5.7 | 0.70/0.62 | 2.47 (LeftHand) |
| `13_40-jump` | 13 | 2.70 | 1.00 | 6.1 | 0.73/0.75 | 0.67 (LeftHand) |
| `141_27-mope` | 141 | 4.67 | 1.00 | 8.8 | 0.41/0.45 | 8.55 (LeftShin) |
| `40_02-navigate-walk-forward-backward-on-a-diagonal` | 40 | 41.63 | 1.00 | 5.4 | 0.58/0.61 | 1.47 (LeftHand) |
| `40_03-navigate-walk-forward-backward-on-a-diagonal` | 40 | 51.60 | 1.00 | 5.4 | 0.58/0.59 | 1.95 (LeftHand) |
| `40_04-navigate-walk-forward-backward-on-a-diagonal` | 40 | 49.17 | 1.00 | 5.4 | 0.56/0.58 | 1.69 (LeftHand) |
| `40_05-navigate-walk-forward-backward-on-a-diagonal` | 40 | 50.73 | 1.00 | 5.4 | 0.57/0.58 | 2.17 (LeftHand) |
| `79_09-slicing-bread` | 79 | 14.00 | 1.00 | 4.0 | 1.00/0.98 | 6.75 (RightHand) |
| `79_19-playing-piano` | 79 | 11.53 | 1.00 | 4.4 | 0.99/0.97 | 6.86 (LeftHand) |

## 6. Wave 3 — Ball Sports & Golf (CMU, post-`Side::fore_twist`)

Re-measured all **82** non-breakdance CMU ball-sports takes (`34 MiB`, `64_01-swing` duplicate excluded, `rights.txt = open`, credit `NSF EIA-0196217` via `codepawl/cmu-mocap-glb` `skeleton/`) on `origin/master` (`15150d9fa`, including PR `#1043` `Side::fore_twist`). Temp files and `/tmp/target-1016-w3` deleted immediately after measurement.

Exact command run (outside git repo):
```sh
rehearse /tmp/sports-1016 /tmp/sports-1016-out --study
```

Headline output:
- `82 files, 82 moves`
- `82 moves on our skeleton, joints within 4.7 cm on average. 1 kinds of skeleton.`
- `82 may train and be given away, 0 may train but stay private, 0 are measured only.`
- Runtime: **10 s** on CPU; total **1106.3 s** (18.4 min); sec-weighted `near_ours`: **69.0%**.
- `strain > 2.0`: **75/82** (`LeftHand`/`RightHand` peak: **68/75** = 90.7%).

### Per-Sport Summary (worst `near_ours` first)

| Sport | Takes | Seconds | `near_ours` | Mean `fit_off_cm` | Mean Lean (°) | Planted L / R | Peak Limb v (m/s) | `strain > 2.0` (Hand peak) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| golf | 30 | 126.6 | 0.336 | 4.27 | 19.2 | 0.91 / 0.90 | 5.2 | 27/30 (25) |
| baseball | 4 | 33.8 | 0.659 | 4.10 | 10.2 | 0.70 / 0.85 | 11.7 | 4/4 (3) |
| football | 6 | 150.5 | 0.707 | 5.17 | 9.3 | 0.75 / 0.74 | 8.1 | 5/6 (4) |
| soccer | 6 | 28.1 | 0.723 | 4.12 | 8.5 | 0.68 / 0.64 | 9.7 | 6/6 (5) |
| basketball | 36 | 767.3 | 0.745 | 5.22 | 6.8 | 0.79 / 0.79 | 15.6 | 33/36 (31) |

### `Side::fore_twist` A/B Result vs. Wave 1 Baseline (PR `#1035` -> PR `#1043`)

- **All 82 paired takes:** `strain > 2.0` dropped **`79/82` -> `75/82`**, `LeftHand`/`RightHand` peaks dropped **`73/82` (89.0%) -> `68/82` (82.9%)**, median strain (on the 79 Wave 1 `strain > 2.0` takes) dropped **`6.40` -> `5.88`** (`63` improved, `7` worsened, `9` unchanged). Largest drops: `33_01-football` (`33.10 -> 28.08`, `-5.02`), `124_04-basketball-free-throw` (`6.80 -> 4.21`, `-2.59`), `124_03-basketball-shoot` (`6.10 -> 3.54`, `-2.56`), `124_06-basketball-lay-up` (`5.70 -> 3.31`, `-2.39`).
- **Clean paired subset (`n=72`, excluding 7 upstream hand-flipped takes below):** mean peak strain **`6.64` -> `5.87`**, median **`5.90` -> `5.24`** (**62 improved, 1 worsened, 9 unchanged**).
- **Why 6 outliers jumped `+17` to `+19.7` (`34_02`, `06_13`, `64_03`, `15_12`, `33_02`, `34_01`) — exact upstream defect exposed:** scanning all 82 GLBs for `|q.w| < 0.2` on `lhand`/`rhand` (180° inverted hand frame) matched **exactly 7/82 takes** (those 6 + `33_01`). The pre-`fore_twist` code masked the 180° flip by transferring it into `world[FORE]`; `Side::fore_twist` now exposes these 7 corrupt-hand takes so Wave 3 training can quarantine them:
  - Full-take flips (quarantine): `64_03-swing` (`L:222/222`), `06_13-basketball-low-fast-free-style-dribble-dribble-t` (`L:2439/2453`), `34_02-football-throw-catch-jump-around-2-subjects-subj` (`L:1278/1285`).
  - Partial flips (inspect/trim frames): `34_01-football-throw-catch-2-subjects-subject-b` (`L:167/2704`), `33_01-football-throw-catch-2-subjects-subject-a` (`L:13/2704`), `15_12-wash-windows-basketball-dribble-lay-up-shot-pass` (`L:3/4543,R:1/4543`), `33_02-football-throw-catch-jump-around-2-subjects-subj` (`R:3/1285`).

### Existing `foreplay-motion` Target APIs Mapped for Wave 3 `Family` Integration

- `soccer.rs`: `Footballer::new(build, at, yaw, skill, seed)`, `step(dt, Want, &mut Ball, ours, &[Goal], &mut Playing) -> Touch`; helpers `pass`/`drive`.
- `hoops.rs`: `Hooper::new(build, skill, seed)`, `step(dt, Moving, Want, &mut Ball, ours, Option<&Hoop>, &mut Playing) -> Touch`; `Practice::step(dt, me, ball, hoop) -> Want`.
- `footbag.rs`: `Hacker::step(dt, Want, &mut Ball, ours, home, middle, &mut Playing) -> Touch`; `lob`.
- `dance.rs`: `Dance::new(Style, [Build; 2], Floor, Beat, seed)` + `at(seconds, &mut Together)` (couples dancing — coordinate with `#969`).
- No `golf`, `baseball`, or `football` modules exist yet in `foreplay-motion`.

### All 82 Measured Ball-Sports Takes

| Take | Sport | Seconds | `near_ours` | `fit_off_cm` | Speed (m/s) | Hands L/R (m/s) | Planted L/R | Peak Strain | Flags |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `124_07-baseball-swing` | baseball | 10.83 | 0.53 | 3.9 | 0.01 | 5.5/6.1 | 0.85/0.93 | 4.44 (LeftHand) | clean |
| `124_01-baseball-pitch` | baseball | 5.40 | 0.64 | 4.1 | 0.11 | 4.3/11.7 | 0.57/0.77 | 3.43 (RightArm) | clean |
| `124_02-baseball-pitch` | baseball | 11.03 | 0.64 | 3.8 | 0.08 | 4.4/10.3 | 0.57/0.74 | 9.61 (RightHand) | clean |
| `124_08-baseball-bunt` | baseball | 6.57 | 0.92 | 4.6 | 0.03 | 2.0/2.5 | 0.80/0.97 | 2.48 (LeftHand) | clean |
| `06_08-basketball-sideways-dribble` | basketball | 2.87 | 0.23 | 7.2 | 1.12 | 0.8/2.0 | 0.37/0.36 | 4.90 (LeftHand) | clean |
| `06_09-basketball-sideways-dribble` | basketball | 2.53 | 0.32 | 7.3 | 1.35 | 0.7/2.0 | 0.29/0.32 | 5.18 (LeftHand) | clean |
| `06_13-basketball-low-fast-free-style-dribble-dribble-t` | basketball | 40.90 | 0.44 | 7.9 | 0.06 | 3.7/3.6 | 0.43/0.46 | 35.36 (LeftHand) | hand_180_flip(L:2439/2453) |
| `32_07-basketball-signals` | basketball | 26.03 | 0.44 | 5.1 | 0.00 | 3.3/3.5 | 1.00/1.00 | 2.47 (LeftHand) | clean |
| `124_04-basketball-free-throw` | basketball | 6.07 | 0.48 | 5.2 | 0.00 | 2.8/3.2 | 0.94/0.96 | 4.21 (RightHand) | clean |
| `32_03-basketball-signals` | basketball | 27.00 | 0.50 | 4.5 | 0.00 | 2.9/3.1 | 1.00/1.00 | 3.01 (RightHand) | clean |
| `28_05-basketball-signals` | basketball | 27.07 | 0.53 | 5.9 | 0.00 | 2.8/3.2 | 0.99/1.00 | 13.99 (LeftArm) | clean |
| `124_05-basketball-jump-shot` | basketball | 6.60 | 0.54 | 3.8 | 0.06 | 5.6/4.1 | 0.75/0.76 | 1.70 (LeftHand) | clean |
| `06_14-basketball-crossover-dribble-shoot` | basketball | 4.03 | 0.57 | 6.0 | 0.02 | 3.3/3.7 | 0.76/0.60 | 7.84 (LeftHand) | clean |
| `15_12-wash-windows-basketball-dribble-lay-up-shot-pass` | basketball | 75.73 | 0.61 | 3.3 | 0.00 | 3.5/5.5 | 0.99/0.99 | 32.09 (RightHand) | hand_180_flip(L:3/4543,R:1/4543) |
| `06_07-basketball-backward-dribble` | basketball | 4.83 | 0.63 | 6.4 | 0.92 | 1.2/2.4 | 0.57/0.59 | 5.12 (LeftHand) | clean |
| `28_01-basketball-signals` | basketball | 26.73 | 0.63 | 5.9 | 0.00 | 8.6/15.6 | 0.99/1.00 | 9.97 (LeftForeArm) | clean |
| `27_06-basketball-signals` | basketball | 23.93 | 0.68 | 4.1 | 0.00 | 1.9/2.0 | 1.00/1.00 | 1.62 (LeftHand) | clean |
| `06_15-basketball-dribble-shoot` | basketball | 4.57 | 0.70 | 5.8 | 0.05 | 3.6/3.5 | 0.71/0.80 | 14.77 (LeftHand) | clean |
| `124_06-basketball-lay-up` | basketball | 5.80 | 0.71 | 3.8 | 0.70 | 5.5/4.8 | 0.57/0.63 | 3.31 (RightHand) | clean |
| `06_06-basketball-backward-dribble` | basketball | 3.37 | 0.75 | 6.3 | 1.13 | 0.7/2.1 | 0.48/0.45 | 4.57 (LeftHand) | clean |
| `31_01-basketball-signals` | basketball | 33.00 | 0.76 | 6.3 | 0.00 | 2.2/2.3 | 1.00/1.00 | 2.80 (LeftHand) | clean |
| `29_02-basketball-signals` | basketball | 26.03 | 0.77 | 3.2 | 0.00 | 2.0/2.4 | 1.00/1.00 | 3.20 (LeftHand) | clean |
| `124_03-basketball-shoot` | basketball | 8.03 | 0.78 | 3.6 | 0.02 | 2.9/3.1 | 0.74/0.83 | 3.54 (RightHand) | clean |
| `30_07-basketball-signals` | basketball | 26.33 | 0.78 | 5.1 | 0.00 | 3.1/3.3 | 1.00/0.97 | 3.07 (RightHand) | clean |
| `41_11-basketball-signals` | basketball | 26.30 | 0.82 | 5.1 | 0.00 | 3.1/3.2 | 0.96/1.00 | 7.54 (RightHand) | clean |
| `30_01-basketball-signals` | basketball | 26.97 | 0.83 | 5.1 | 0.00 | 2.6/2.9 | 1.00/0.98 | 3.65 (RightHand) | clean |
| `40_12-basketball-signals` | basketball | 70.33 | 0.83 | 5.0 | 0.00 | 3.6/3.6 | 1.00/0.96 | 11.91 (RightHand) | clean |
| `31_05-basketball-signals` | basketball | 26.53 | 0.84 | 6.2 | 0.00 | 2.6/2.8 | 1.00/0.97 | 2.36 (LeftHand) | clean |
| `41_10-basketball-signals` | basketball | 32.60 | 0.84 | 5.1 | 0.00 | 3.0/2.9 | 0.97/1.00 | 5.65 (LeftHand) | clean |
| `29_07-basketball-signals` | basketball | 26.27 | 0.87 | 3.3 | 0.00 | 2.4/2.5 | 1.00/1.00 | 2.17 (RightHand) | clean |
| `86_14-bouncing-basketball-shooting-basketball-dribble` | basketball | 50.50 | 0.87 | 5.7 | 0.02 | 3.5/5.1 | 0.62/0.58 | 7.55 (RightHand) | clean |
| `26_02-basketball-signals` | basketball | 50.50 | 0.94 | 3.4 | 0.00 | 3.1/3.1 | 1.00/0.97 | 4.19 (LeftHand) | clean |
| `27_02-basketball-signals` | basketball | 29.73 | 0.94 | 4.0 | 0.00 | 2.3/2.4 | 0.99/1.00 | 0.70 (LeftHand) | clean |
| `06_10-basketball-forward-dribble-90-degree-left-turns` | basketball | 9.30 | 0.99 | 6.0 | 0.36 | 1.7/2.3 | 0.70/0.72 | 5.49 (LeftHand) | clean |
| `06_12-basketball-forward-dribble-90-degree-right-turns` | basketball | 10.20 | 0.99 | 5.7 | 0.39 | 1.7/2.4 | 0.68/0.72 | 11.81 (LeftHand) | clean |
| `06_02-basketball-forward-dribble` | basketball | 6.03 | 1.00 | 5.3 | 0.78 | 1.5/1.8 | 0.64/0.64 | 5.31 (LeftHand) | clean |
| `06_03-basketball-forward-dribble` | basketball | 4.43 | 1.00 | 5.5 | 0.91 | 1.2/2.3 | 0.54/0.53 | 5.99 (LeftHand) | clean |
| `06_04-basketball-forward-dribble` | basketball | 3.33 | 1.00 | 5.1 | 1.29 | 2.3/0.7 | 0.46/0.43 | 7.42 (LeftHand) | clean |
| `06_05-basketball-forward-dribble` | basketball | 3.23 | 1.00 | 5.3 | 1.16 | 1.4/2.0 | 0.45/0.46 | 6.29 (LeftHand) | clean |
| `06_11-basketball-forward-dribble-90-degree-right-turns` | basketball | 9.57 | 1.00 | 5.6 | 0.41 | 1.3/2.1 | 0.67/0.72 | 5.07 (LeftHand) | clean |
| `79_91-football` | football | 8.33 | 0.44 | 5.0 | 0.00 | 2.8/5.1 | 0.99/0.99 | 25.38 (LeftShin) | clean |
| `34_02-football-throw-catch-jump-around-2-subjects-subj` | football | 21.43 | 0.48 | 7.3 | 0.01 | 3.4/3.1 | 0.66/0.63 | 36.94 (LeftHand) | hand_180_flip(L:1278/1285) |
| `33_02-football-throw-catch-jump-around-2-subjects-subj` | football | 21.43 | 0.52 | 3.5 | 0.11 | 3.5/4.1 | 0.41/0.45 | 30.32 (RightHand) | hand_180_flip(R:3/1285) |
| `143_22-catch-and-throw-football` | football | 9.13 | 0.80 | 5.1 | 0.06 | 7.4/4.5 | 0.63/0.61 | 0.69 (LeftHand) | clean |
| `33_01-football-throw-catch-2-subjects-subject-a` | football | 45.10 | 0.82 | 3.6 | 0.00 | 3.6/4.2 | 0.93/0.83 | 28.08 (LeftHand) | hand_180_flip(L:13/2704) |
| `34_01-football-throw-catch-2-subjects-subject-b` | football | 45.10 | 0.82 | 6.5 | 0.00 | 2.7/3.4 | 0.88/0.91 | 38.35 (LeftHand) | hand_180_flip(L:167/2704) |
| `64_11-putt` | golf | 4.97 | 0.00 | 3.7 | 0.01 | 0.2/0.2 | 0.99/0.99 | 6.68 (LeftHand) | clean |
| `64_13-putt` | golf | 3.67 | 0.00 | 3.9 | 0.01 | 0.2/0.2 | 0.98/0.98 | 5.88 (LeftHand) | clean |
| `64_15-putt` | golf | 3.50 | 0.00 | 3.6 | 0.01 | 0.1/0.2 | 0.98/0.98 | 6.81 (LeftHand) | clean |
| `64_03-swing` | golf | 3.73 | 0.04 | 4.3 | 0.05 | 4.4/4.6 | 0.98/0.96 | 34.00 (LeftHand) | hand_180_flip(L:222/222) |
| `64_05-swing` | golf | 3.27 | 0.04 | 4.4 | 0.07 | 3.9/4.0 | 0.98/0.96 | 7.65 (LeftHand) | clean |
| `64_07-swing` | golf | 3.17 | 0.04 | 4.4 | 0.07 | 4.3/4.5 | 0.96/0.92 | 8.23 (LeftHand) | clean |
| `64_09-swing` | golf | 3.80 | 0.04 | 4.5 | 0.06 | 4.4/4.7 | 0.96/0.92 | 8.56 (LeftHand) | clean |
| `63_01-swing` | golf | 3.77 | 0.05 | 4.2 | 0.06 | 3.8/3.9 | 0.98/0.95 | 7.93 (LeftHand) | clean |
| `64_12-putt` | golf | 4.23 | 0.05 | 3.8 | 0.01 | 0.2/0.2 | 0.98/0.98 | 6.96 (LeftHand) | clean |
| `64_04-swing` | golf | 3.47 | 0.06 | 4.1 | 0.06 | 4.6/4.8 | 0.98/0.91 | 7.48 (LeftHand) | clean |
| `64_08-swing` | golf | 3.07 | 0.07 | 4.4 | 0.07 | 4.6/4.8 | 0.98/0.96 | 7.78 (LeftHand) | clean |
| `64_14-putt` | golf | 4.70 | 0.07 | 3.6 | 0.01 | 0.2/0.2 | 0.99/0.99 | 6.98 (LeftHand) | clean |
| `64_02-swing` | golf | 4.13 | 0.08 | 4.2 | 0.06 | 4.2/4.5 | 0.98/0.94 | 8.00 (LeftHand) | clean |
| `64_10-swing` | golf | 4.70 | 0.08 | 4.3 | 0.04 | 4.9/5.2 | 0.98/0.95 | 7.87 (LeftHand) | clean |
| `64_06-swing` | golf | 4.43 | 0.27 | 4.3 | 0.03 | 4.3/4.4 | 0.98/0.92 | 7.38 (LeftHand) | clean |
| `64_19-placing-tee` | golf | 3.10 | 0.38 | 4.1 | 0.07 | 0.7/1.4 | 0.88/0.88 | 2.73 (LeftHand) | clean |
| `64_20-placing-tee` | golf | 4.90 | 0.41 | 5.0 | 0.02 | 0.5/0.8 | 0.83/0.92 | 3.23 (RightLeg) | clean |
| `64_16-placing-tee` | golf | 5.20 | 0.46 | 4.7 | 0.01 | 0.5/1.6 | 0.99/0.81 | 2.91 (LeftHand) | clean |
| `64_17-placing-tee` | golf | 4.47 | 0.49 | 4.9 | 0.06 | 0.4/1.2 | 0.92/0.90 | 6.17 (RightHand) | clean |
| `64_21-placing-ball` | golf | 3.67 | 0.49 | 4.5 | 0.08 | 0.3/1.4 | 0.88/0.91 | 2.28 (LeftHand) | clean |
| `64_18-placing-tee` | golf | 4.00 | 0.50 | 5.0 | 0.05 | 0.8/0.9 | 0.87/0.85 | 2.82 (RightLeg) | clean |
| `64_25-placing-ball` | golf | 5.17 | 0.55 | 4.3 | 0.01 | 1.3/2.3 | 0.99/0.79 | 2.21 (LeftHand) | clean |
| `64_28-picking-up-ball` | golf | 4.33 | 0.58 | 4.2 | 0.05 | 0.9/1.4 | 0.71/0.81 | 6.39 (LeftHand) | clean |
| `64_23-placing-ball` | golf | 4.37 | 0.62 | 4.7 | 0.02 | 0.8/1.3 | 0.79/0.85 | 1.98 (LeftHand) | clean |
| `64_22-placing-ball` | golf | 4.43 | 0.64 | 4.1 | 0.00 | 2.3/1.8 | 0.98/0.76 | 7.96 (LeftHand) | clean |
| `64_24-placing-ball` | golf | 4.83 | 0.66 | 4.3 | 0.05 | 0.4/1.3 | 0.83/0.91 | 2.24 (LeftHand) | clean |
| `64_29-picking-up-ball` | golf | 4.87 | 0.67 | 4.1 | 0.02 | 0.7/1.9 | 0.75/0.82 | 2.32 (LeftHand) | clean |
| `64_30-picking-up-ball` | golf | 5.17 | 0.67 | 4.2 | 0.01 | 0.7/1.4 | 0.74/0.85 | 2.55 (LeftHand) | clean |
| `64_27-picking-up-ball` | golf | 4.77 | 0.68 | 4.2 | 0.05 | 0.9/2.0 | 0.76/0.82 | 1.66 (LeftHand) | clean |
| `64_26-picking-up-ball` | golf | 4.70 | 0.69 | 4.2 | 0.03 | 0.8/1.7 | 0.73/0.82 | 1.84 (LeftHand) | clean |
| `10_03-soccer-kick-ball` | soccer | 3.03 | 0.63 | 4.0 | 0.91 | 4.1/2.5 | 0.58/0.56 | 3.49 (LeftHand) | clean |
| `10_05-soccer-kick-ball` | soccer | 3.67 | 0.67 | 4.0 | 0.83 | 3.5/2.6 | 0.59/0.56 | 8.28 (LeftHand) | clean |
| `10_06-soccer-kick-ball` | soccer | 4.80 | 0.68 | 4.0 | 0.79 | 4.3/2.9 | 0.53/0.63 | 13.07 (LeftHand) | clean |
| `10_02-soccer-kick-ball` | soccer | 4.93 | 0.69 | 3.8 | 0.29 | 4.3/2.6 | 0.76/0.74 | 4.52 (LeftHand) | clean |
| `11_01-soccer-kick-ball` | soccer | 5.00 | 0.79 | 5.1 | 0.61 | 3.9/3.3 | 0.69/0.57 | 3.14 (RightArm) | clean |
| `10_01-soccer-kick-ball` | soccer | 6.70 | 0.80 | 3.8 | 0.24 | 3.6/2.8 | 0.91/0.77 | 7.17 (LeftHand) | clean |

## 7. Wave 4 — Dance (CMU Non-Breakdance + AIST++ Annotations + Wave 6 Heap-1 Finds)

Measured all **85** pure CMU non-breakdance dance takes (`57 MiB` GLBs, `61 MiB` total, `rights.txt = open`, credit `NSF EIA-0196217` via `codepawl/cmu-mocap-glb` `skeleton/`; breakdance `85_*`, `87_*`, `88_*`, `89_04`, `90_*` excluded, **0 touched**; `twist` false positives on `13`/`14`/`141`/`143` excluded) on `origin/master` (`02a7a25c8`, post-`Side::fore_twist`). Temp files and `/tmp/target-1016-w4` deleted immediately after measurement.

Exact command run (outside git repo):
```sh
rehearse /tmp/dance-1016 /tmp/dance-1016-out --study
```

Headline output:
- `85 files, 85 moves`
- `85 moves on our skeleton, joints within 5.4 cm on average. 1 kinds of skeleton.`
- `85 may train and be given away, 0 may train but stay private, 0 are measured only.`
- Runtime: **7 s** on CPU; total **1916.8 s** (31.9 min); sec-weighted `near_ours`: **60.7%**.
- `strain > 2.0`: **81/85** (`LeftHand`/`RightHand` peak: **58/81**; `RightArm`/`RightLeg` dominate ballet/arabesque & jetes).

### Per-Genre Summary (worst `near_ours` first)

| Genre | Takes | Seconds | `near_ours` | Mean `fit_off_cm` | Mean Lean (°) | Planted L/R | Peak Limb v (m/s) | `strain > 2.0` (Hand) | Hand-Flip Takes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| whirl/dance (55) | 2 | 33.3 | 0.038 | 5.25 | 9.0 | 0.60/0.60 | 2.3 | 0/2 (0) | 0 |
| mickey dance (120) | 3 | 32.6 | 0.167 | 3.90 | 11.0 | 0.60/0.63 | 6.2 | 2/3 (2) | 1 |
| ballet/expressive (5/49) | 29 | 242.1 | 0.412 | 5.44 | 10.8 | 0.72/0.67 | 8.7 | 29/29 (11) | 0 |
| other | 3 | 22.0 | 0.524 | 6.67 | 7.7 | 0.63/0.66 | 6.0 | 3/3 (3) | 0 |
| charleston (93/103) | 9 | 37.7 | 0.578 | 5.08 | 9.6 | 0.49/0.48 | 6.8 | 9/9 (7) | 0 |
| salsa (pairs, 60/61) | 30 | 1031.3 | 0.633 | 5.91 | 6.7 | 0.62/0.59 | 7.2 | 30/30 (27) | 6 |
| vignettes w/ dance (15) | 3 | 454.9 | 0.706 | 3.27 | 7.0 | 0.97/0.97 | 6.5 | 3/3 (3) | 2 |
| chicken dance (pairs, 18-21) | 4 | 47.1 | 0.741 | 3.75 | 5.2 | 0.99/0.99 | 2.2 | 4/4 (4) | 0 |
| general dance (111/113) | 2 | 15.8 | 0.935 | 5.75 | 5.5 | 0.66/0.66 | 3.3 | 1/2 (1) | 0 |

### Hand-Flip Quarantine (`|q.w| < 0.2` on `lhand`/`rhand`, 9/85 takes)

- **Full-take flip (quarantine):** `60_03-salsa-dance` (`R:1687/1830`, 92.2% flipped).
- **Partial-frame flips (inspect/trim before training):** `60_09-salsa-dance` (`L:6/2575,R:20/2575`), `60_07-salsa-dance` (`R:18/2071`), `120_05-mickey-dance` (`L:9/677`), `61_06-salsa-dance` (`L:5/1772`), `61_07-salsa-dance` (`L:4/2071`), `15_12-wash-windows-basketball-dribble-lay-up-shot-pass` (`L:3/4543,R:1/4543`), `61_11-salsa-dance` (`L:3/2108`), `15_05-wash-windows-paint-hand-signals-dance-egyptian-w` (`R:1/11474`).

### `AIST++` Annotations & `dance.rs` Coverage Gap

- **`dance.rs` (`Style::ALL`, 9 couple/ballroom/Latin styles):** `Waltz`, `VienneseWaltz`, `Foxtrot`, `Quickstep`, `Tango`, `Rumba`, `ChaCha`, `Jive`, `Salsa` (couples dancing owned/coordinated with `#969`). Of those 9, CMU only has **Salsa** (`60`/`61`, partner pairs); it has zero ballroom, zero Latin besides salsa, and zero street-dance styles outside breakdancing (`#969`).
- **`AIST++` annotations only (`CC BY 4.0`, Google LLC):** exact release link verified at `https://github.com/google/aistplusplus_dataset/releases/download/v1.0/motions.zip` (**306 MB**, SMPL PKL format — **not downloaded in Wave 4** to stay `< 100 MiB` and because `foreplay-rehearsal` needs an SMPL->BVH/GLB converter first). **Never** download AIST Dance Video DB source videos or music (Heap 2).

### Bonus Wave 6 Heap-1 GLB Candidates Discovered

Checked `LICENSES.md` directly on HuggingFace (verify upstream repos before training):
- **`codepawl/rocketbox-motions-glb`** — **MIT License** (`https://github.com/microsoft/Microsoft-Rocketbox`, Gonzalez-Franco et al. 2020).
- **`codepawl/parkour-mocap-glb`** — **Apache-2.0** (`https://huggingface.co/datasets/YaojieShen/hhtools_parkour_mocap`, Quaternius CC0 character).
- **`codepawl/sign-language-mocap-glb`** — **CC0-1.0** (`https://huggingface.co/datasets/StudioGaltMocap/sign-language-mocap-archive`, Zenodo `doi:10.5281/zenodo.24183343`, Quaternius CC0 mannequin).

### All 85 Measured Dance Takes

| Take | Genre | Seconds | `near_ours` | `fit_off_cm` | Lean (°) | Planted L/R | Peak Strain | Flags |
|---|---|---:|---:|---:|---:|---:|---|---|
| `05_11-dance-sideways-steps-pirouette` | ballet/expressive (5/49) | 4.97 | 0.00 | 5.5 | 11 | 0.54/0.46 | 13.47 (RightArm) | clean |
| `49_12-dance-lean-forward-bring-back-leg-forward-archin` | ballet/expressive (5/49) | 9.47 | 0.00 | 5.8 | 16 | 0.99/0.88 | 4.29 (RightHand) | clean |
| `49_22-dance-lean-back-on-bent-leg-balance-bend-elbow-b` | ballet/expressive (5/49) | 10.77 | 0.10 | 4.9 | 11 | 0.99/0.99 | 4.04 (RightHand) | clean |
| `49_11-dance-fold-in-from-side-arabesque-curl-inwards` | ballet/expressive (5/49) | 10.00 | 0.15 | 5.9 | 15 | 0.99/0.92 | 5.13 (RightHand) | clean |
| `49_17-dance-lean-forward-bring-back-leg-forward-archin` | ballet/expressive (5/49) | 6.27 | 0.15 | 5.7 | 11 | 0.99/0.82 | 4.13 (RightHand) | clean |
| `05_04-dance-sideways-arabesque-folding-arms-bending-ba` | ballet/expressive (5/49) | 10.03 | 0.17 | 5.2 | 14 | 0.74/0.73 | 6.42 (RightForeArm) | clean |
| `49_09-dance-arms-held-high-side-arabesque` | ballet/expressive (5/49) | 16.00 | 0.17 | 4.2 | 3 | 1.00/1.00 | 5.70 (RightHand) | clean |
| `05_03-dance-sideways-arabesque-turn-step-folding-arms` | ballet/expressive (5/49) | 3.63 | 0.20 | 5.8 | 17 | 0.47/0.48 | 14.02 (RightArm) | clean |
| `49_14-dance-lean-forward-bring-back-leg-forward-archin` | ballet/expressive (5/49) | 5.20 | 0.21 | 5.8 | 8 | 0.99/0.78 | 3.82 (RightHand) | clean |
| `49_13-dance-fold-in-from-side-arabesque-curl-inwards` | ballet/expressive (5/49) | 4.40 | 0.24 | 5.8 | 4 | 0.98/0.83 | 4.26 (RightHand) | clean |
| `05_10-dance-glissade-devant-glissade-derriere-attitude` | ballet/expressive (5/49) | 6.83 | 0.27 | 5.2 | 14 | 0.74/0.40 | 13.96 (RightArm) | clean |
| `05_06-dance-cartwheel-like-start-pirouettes-jete` | ballet/expressive (5/49) | 7.40 | 0.29 | 6.8 | 21 | 0.39/0.41 | 10.02 (RightLeg) | clean |
| `05_15-dance-retire-derriere-attitude-arabesque` | ballet/expressive (5/49) | 4.53 | 0.31 | 5.0 | 9 | 0.38/0.46 | 9.46 (RightLeg) | clean |
| `05_16-dance-coupe-dessous-jete-en-tourant` | ballet/expressive (5/49) | 4.40 | 0.33 | 6.7 | 13 | 0.19/0.13 | 12.77 (RightLeg) | clean |
| `05_05-dance-quasi-cou-de-pied-raised-leg-above-hip-hei` | ballet/expressive (5/49) | 7.67 | 0.37 | 6.0 | 11 | 0.60/0.38 | 14.40 (RightLeg) | clean |
| `05_07-dance-small-jetes-attitude-arabesque-shifted-axi` | ballet/expressive (5/49) | 9.97 | 0.42 | 4.8 | 11 | 0.58/0.50 | 3.54 (RightForeArm) | clean |
| `05_08-dance-rond-de-jambe-in-the-air-jete-turn` | ballet/expressive (5/49) | 6.03 | 0.42 | 5.6 | 12 | 0.38/0.40 | 14.63 (RightLeg) | clean |
| `05_19-dance-attitude-arabesque-jete-en-tourant-bending` | ballet/expressive (5/49) | 7.20 | 0.42 | 5.1 | 13 | 0.61/0.51 | 13.36 (RightArm) | clean |
| `05_02-dance-expressive-arms-pirouette` | ballet/expressive (5/49) | 9.40 | 0.45 | 5.1 | 10 | 0.75/0.85 | 14.01 (RightArm) | clean |
| `05_13-dance-small-jetes-pirouette` | ballet/expressive (5/49) | 9.17 | 0.47 | 4.7 | 7 | 0.56/0.67 | 13.33 (RightArm) | clean |
| `05_17-dance-coupe-dessous-grand-jete-en-tourant` | ballet/expressive (5/49) | 8.73 | 0.48 | 5.4 | 11 | 0.55/0.57 | 11.13 (RightLeg) | clean |
| `05_09-dance-glissade-devant-glissade-derriere-attitude` | ballet/expressive (5/49) | 9.57 | 0.49 | 4.8 | 12 | 0.82/0.63 | 13.43 (RightArm) | clean |
| `05_14-dance-retire-derriere-attitude-arabesque` | ballet/expressive (5/49) | 5.37 | 0.49 | 5.1 | 8 | 0.38/0.48 | 14.33 (RightHand) | clean |
| `05_20-dance-attitude-arabesque-jete-en-tourant-bending` | ballet/expressive (5/49) | 9.17 | 0.59 | 5.3 | 10 | 0.60/0.72 | 12.58 (LeftLeg) | clean |
| `49_16-dance-fold-in-from-side-arabesque-curl-inwards` | ballet/expressive (5/49) | 9.50 | 0.68 | 5.6 | 4 | 0.99/0.92 | 5.80 (RightHand) | clean |
| `05_18-dance-attitude-arabesque-jete-en-tourant-bending` | ballet/expressive (5/49) | 15.27 | 0.72 | 5.2 | 9 | 0.81/0.71 | 9.66 (RightLeg) | clean |
| `05_12-dance-arms-held-high-pointe-tendue-a-terre-upper` | ballet/expressive (5/49) | 11.30 | 0.78 | 5.0 | 8 | 0.85/0.93 | 6.07 (RightForeArm) | clean |
| `49_10-dance-fold-in-from-side-arabesque-curl-inwards` | ballet/expressive (5/49) | 11.90 | 0.82 | 6.0 | 13 | 0.99/0.99 | 5.44 (RightHand) | clean |
| `49_15-static-dance-pose-folded-in-head-lowered-leg-ben` | ballet/expressive (5/49) | 7.93 | 1.00 | 5.8 | 8 | 0.99/0.99 | 5.29 (RightHand) | clean |
| `103_04-charleston-side-by-side-female` | charleston (93/103) | 4.23 | 0.33 | 4.8 | 8 | 0.48/0.49 | 3.32 (RightHand) | clean |
| `93_04-charleston-side-by-side-female` | charleston (93/103) | 4.23 | 0.33 | 4.8 | 8 | 0.48/0.49 | 3.32 (RightHand) | clean |
| `103_05-charleston-side-by-side-male` | charleston (93/103) | 4.57 | 0.45 | 5.4 | 10 | 0.56/0.47 | 3.32 (LeftForeArm) | clean |
| `93_05-charleston-side-by-side-male` | charleston (93/103) | 4.57 | 0.45 | 5.4 | 10 | 0.56/0.47 | 3.32 (LeftForeArm) | clean |
| `103_03-charleston-01` | charleston (93/103) | 3.70 | 0.55 | 5.5 | 14 | 0.61/0.52 | 2.60 (RightHand) | clean |
| `93_03-charleston-01` | charleston (93/103) | 3.70 | 0.55 | 5.5 | 14 | 0.61/0.52 | 2.60 (RightHand) | clean |
| `93_06-lindyhop2` | charleston (93/103) | 3.37 | 0.75 | 4.9 | 8 | 0.50/0.55 | 2.76 (RightHand) | clean |
| `103_08-xtra-fancy-charleston` | charleston (93/103) | 4.67 | 0.89 | 4.7 | 7 | 0.32/0.39 | 4.92 (RightHand) | clean |
| `93_08-xtra-fancy-charleston` | charleston (93/103) | 4.67 | 0.89 | 4.7 | 7 | 0.32/0.39 | 4.92 (RightHand) | clean |
| `19_15-chicken-dance-2-subjects-subject-b` | chicken dance (pairs, 18-21) | 12.83 | 0.68 | 4.3 | 4 | 0.99/0.99 | 10.30 (RightHand) | clean |
| `21_01-chicken-dance-2-subjects-subject-b` | chicken dance (pairs, 18-21) | 10.73 | 0.71 | 3.8 | 4 | 0.99/0.99 | 8.32 (RightHand) | clean |
| `18_15-chicken-dance-2-subjects-subject-a` | chicken dance (pairs, 18-21) | 12.83 | 0.73 | 3.5 | 7 | 0.99/0.99 | 5.58 (RightHand) | clean |
| `20_01-chicken-dance-2-subjects-subject-a` | chicken dance (pairs, 18-21) | 10.73 | 0.86 | 3.4 | 6 | 0.99/0.99 | 6.10 (RightHand) | clean |
| `111_05-dance` | general dance (111/113) | 7.73 | 0.92 | 6.9 | 7 | 0.71/0.70 | 3.74 (RightHand) | clean |
| `113_04-dance` | general dance (111/113) | 8.10 | 0.95 | 4.6 | 4 | 0.60/0.61 | 1.66 (RightHand) | clean |
| `120_05-mickey-dance` | mickey dance (120) | 11.30 | 0.02 | 3.9 | 14 | 0.62/0.72 | 29.39 (LeftHand) | hand_180_flip(L:9/677) |
| `120_07-mickey-dance` | mickey dance (120) | 9.30 | 0.24 | 4.0 | 9 | 0.62/0.64 | 1.64 (LeftArm) | clean |
| `120_06-mickey-dance` | mickey dance (120) | 11.97 | 0.25 | 3.8 | 10 | 0.56/0.54 | 7.64 (LeftHand) | clean |
| `143_35-macarena-dance` | other | 10.70 | 0.35 | 5.0 | 7 | 0.92/0.89 | 2.60 (RightHand) | clean |
| `141_12-dance-twist` | other | 4.77 | 0.44 | 10.0 | 9 | 0.17/0.21 | 5.04 (LeftHand) | clean |
| `143_34-chicken-dance` | other | 6.57 | 0.87 | 5.0 | 7 | 0.81/0.87 | 2.61 (RightHand) | clean |
| `61_09-salsa-dance` | salsa (pairs, 60/61) | 42.93 | 0.51 | 6.5 | 8 | 0.53/0.48 | 14.06 (RightHand) | clean |
| `61_13-salsa-dance` | salsa (pairs, 60/61) | 37.87 | 0.51 | 6.4 | 8 | 0.59/0.56 | 10.84 (RightHand) | clean |
| `61_15-salsa-dance` | salsa (pairs, 60/61) | 35.70 | 0.51 | 6.5 | 8 | 0.63/0.56 | 11.56 (LeftHand) | clean |
| `60_01-salsa-dance` | salsa (pairs, 60/61) | 37.40 | 0.52 | 5.7 | 4 | 0.63/0.66 | 8.49 (LeftHand) | clean |
| `61_07-salsa-dance` | salsa (pairs, 60/61) | 34.53 | 0.52 | 6.8 | 9 | 0.59/0.48 | 28.99 (LeftHand) | hand_180_flip(L:4/2071) |
| `61_14-salsa-dance` | salsa (pairs, 60/61) | 32.50 | 0.52 | 6.3 | 10 | 0.63/0.51 | 10.77 (RightHand) | clean |
| `61_12-salsa-dance` | salsa (pairs, 60/61) | 28.20 | 0.56 | 6.4 | 7 | 0.61/0.51 | 10.63 (RightHand) | clean |
| `60_09-salsa-dance` | salsa (pairs, 60/61) | 42.93 | 0.57 | 4.9 | 6 | 0.56/0.60 | 33.07 (LeftHand) | hand_180_flip(L:6/2575,R:20/2575) |
| `60_08-salsa-dance` | salsa (pairs, 60/61) | 57.03 | 0.59 | 5.4 | 6 | 0.58/0.61 | 16.17 (LeftLeg) | clean |
| `61_10-salsa-dance` | salsa (pairs, 60/61) | 19.97 | 0.59 | 6.0 | 7 | 0.62/0.58 | 9.62 (RightHand) | clean |
| `60_11-salsa-dance` | salsa (pairs, 60/61) | 35.17 | 0.61 | 7.6 | 10 | 0.66/0.67 | 14.66 (RightHand) | clean |
| `61_08-salsa-dance` | salsa (pairs, 60/61) | 57.03 | 0.61 | 7.1 | 8 | 0.58/0.54 | 17.90 (LeftHand) | clean |
| `61_04-salsa-dance` | salsa (pairs, 60/61) | 31.20 | 0.62 | 6.2 | 8 | 0.62/0.54 | 7.14 (RightHand) | clean |
| `60_10-salsa-dance` | salsa (pairs, 60/61) | 19.97 | 0.63 | 5.3 | 7 | 0.64/0.67 | 25.40 (RightShin) | clean |
| `61_11-salsa-dance` | salsa (pairs, 60/61) | 35.17 | 0.64 | 6.7 | 10 | 0.66/0.54 | 30.79 (LeftHand) | hand_180_flip(L:3/2108) |
| `60_13-salsa-dance` | salsa (pairs, 60/61) | 37.87 | 0.65 | 4.9 | 4 | 0.60/0.67 | 25.94 (RightHand) | clean |
| `61_01-salsa-dance` | salsa (pairs, 60/61) | 37.40 | 0.65 | 6.2 | 7 | 0.65/0.53 | 10.87 (RightHand) | clean |
| `60_07-salsa-dance` | salsa (pairs, 60/61) | 34.53 | 0.66 | 5.6 | 6 | 0.62/0.56 | 31.97 (RightHand) | hand_180_flip(R:18/2071) |
| `61_06-salsa-dance` | salsa (pairs, 60/61) | 29.57 | 0.66 | 6.7 | 8 | 0.61/0.53 | 33.03 (LeftHand) | hand_180_flip(L:5/1772) |
| `61_03-salsa-dance` | salsa (pairs, 60/61) | 30.53 | 0.67 | 6.5 | 9 | 0.65/0.58 | 11.31 (RightHand) | clean |
| `60_02-salsa-dance` | salsa (pairs, 60/61) | 35.03 | 0.68 | 5.4 | 5 | 0.63/0.67 | 9.00 (LeftHand) | clean |
| `60_05-salsa-dance` | salsa (pairs, 60/61) | 28.00 | 0.68 | 4.9 | 4 | 0.64/0.67 | 9.04 (LeftHand) | clean |
| `60_14-salsa-dance` | salsa (pairs, 60/61) | 32.50 | 0.69 | 5.1 | 4 | 0.64/0.65 | 11.06 (RightForeArm) | clean |
| `60_12-salsa-dance` | salsa (pairs, 60/61) | 28.20 | 0.74 | 5.0 | 4 | 0.63/0.61 | 11.06 (LeftHand) | clean |
| `60_15-salsa-dance` | salsa (pairs, 60/61) | 35.70 | 0.74 | 5.3 | 5 | 0.61/0.66 | 9.20 (LeftHand) | clean |
| `61_02-salsa-dance` | salsa (pairs, 60/61) | 35.03 | 0.74 | 6.3 | 7 | 0.59/0.50 | 11.19 (RightHand) | clean |
| `60_06-salsa-dance` | salsa (pairs, 60/61) | 29.57 | 0.76 | 5.0 | 5 | 0.60/0.58 | 8.65 (RightHand) | clean |
| `61_05-salsa-dance` | salsa (pairs, 60/61) | 28.00 | 0.76 | 6.3 | 9 | 0.63/0.55 | 12.05 (RightHand) | clean |
| `60_04-salsa-dance` | salsa (pairs, 60/61) | 31.20 | 0.79 | 5.2 | 4 | 0.67/0.65 | 9.60 (RightHand) | clean |
| `60_03-salsa-dance` | salsa (pairs, 60/61) | 30.53 | 0.80 | 5.0 | 4 | 0.68/0.64 | 33.29 (RightHand) | hand_180_flip(R:1687/1830) |
| `15_12-wash-windows-basketball-dribble-lay-up-shot-pass` | vignettes w/ dance (15) | 75.73 | 0.61 | 3.3 | 7 | 0.99/0.99 | 32.09 (RightHand) | hand_180_flip(L:3/4543,R:1/4543) |
| `15_04-wash-windows-paint-hand-signals-dance-egyptian-w` | vignettes w/ dance (15) | 187.93 | 0.70 | 3.2 | 7 | 0.97/0.97 | 10.93 (RightHand) | clean |
| `15_05-wash-windows-paint-hand-signals-dance-egyptian-w` | vignettes w/ dance (15) | 191.27 | 0.75 | 3.3 | 7 | 0.96/0.96 | 20.66 (RightHand) | hand_180_flip(R:1/11474) |
| `55_01-dance-whirl` | whirl/dance (55) | 15.07 | 0.00 | 5.2 | 9 | 0.53/0.54 | 0.60 (RightHand) | clean |
| `55_02-lambada-dance` | whirl/dance (55) | 18.20 | 0.07 | 5.3 | 9 | 0.67/0.66 | 0.99 (RightHand) | clean |

---

## 8. Wave 5 — Ice Hockey Kinematics vs. `ice.rs` / `hockey.rs` / `goalie.rs`

Two-pass local study performed off-repo (`/Users/xmacbookm5/Movies/hockey-study/`, **zero frames, clips, or source videos committed to git**): **5 films, 92 shots, 27 curated 720p clips** (`15 [measured]`, `34 [estimated]`, `5 [not visible]`). No open-licensed ice-hockey optical mocap archive was found in Heap 1 (only `HockeyAI`, MIT, 2D YOLO frames; `FS-Jump3D`/`AthletePose3D` remain Heap 2).

### Measured Reference vs. Live `foreplay-motion` (`ice.rs`)

| Mechanic | `hockey-study` Value | Tag | Live `ice.rs` Check | Status |
|---|---|---|---|---|
| Straight sprint CoM speed | `8.638 m/s` (`7.80–8.99 m/s` band, `0.4–0.6 m/s` ripple) | `[measured — Simi Shape]` | `a_race_goes_like_a_real_one` @ `8.6 m/s`, `hips 0.55–0.72`, `knee 85–112°`, `trunk 28–46°` | **MATCH** |
| Curved S-carve leg vs body lean | `29.9°` pelvis-to-skate, `22.8°` body (`7.1°` counter-angulation), `33.7°` shin | `[measured — EA NHL 19 0.0° grid]` | `a_hard_turn_leans_like_a_real_one` asserts full-body `24°–38°` & stick-side trunk angulation | **MATCH** |
| Aggressive hockey-stop lean | `38.2°` pelvis-to-skate, `37.3°` full-body (`0.9°` offset — whole mass committed) | `[measured — EA NHL 19 0.0° grid]` | `Skates::pose` adds `0.45 * stop * side` roll into turn | **MATCH** |
| Slap-shot follow-through | front knee `136.2°`, back knee `149.6°`, shaft `5.4°` below horizontal | `[measured — dryland ref]` | `hockey.rs` (dryland caveat: no blade slip) | **MATCH (ref)** |
| Planted blade hip relaxation | planted blade must never relax knee height | invariant | **`Skates::pose` Kintsugi fix:** gated `gone` to `0.0` while `self.edges[k].on` is true (ramps cleanly from `OFF=0.63`) | **FIXED** |

### `[not visible]` Quantities
- Blade hollow radius, blade-ice normal/lateral reaction force (`N`), ankle torque (`N·m`), puck exit velocity, carbon stick shaft flex (`75–110`), and blade-puck impact impulse (`N·s`).

---

## 9. Wave 6 — Verified Heap-1 Animated GLB Studies & License Traps

### Primary-Source License Verification & Live `rehearse --study` Results

All three Wave 4 `codepawl` finds were audited at their **primary upstream sources** and tested directly with `foreplay-rehearsal` (`rehearse --study`, temporary `/tmp/w6-1016/` deleted after run; zero raw bytes committed):

| Collection | Upstream License | Subdir Used | Total Clips | Sample Studied | Fitted | Time (s) | `fit_off_cm` (avg / max) | `near_ours` (sec-wtd) | `strain > 2` | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`codepawl/parkour-mocap-glb`** | **`Apache-2.0`** (`YaojieShen/hhtools_parkour_mocap`) | `motion/` (`~48.5 MiB` all 98!) | 98 | **98 (all)** | **98/98** | 995.9 s (16.6 m) | **3.38 / 3.90** | **0.761** | 60/98 | **Best fit of `#1016` so far!** UE5 69-node rig incl. fingers; 20 s total wall time. Highest `near_ours`: `box-vault-low-000` (`0.89`), `trapezoid-vault-low-049` (`0.89`). Lowest: `balance-beam-112` (`0.53`), `round-off-back-flip-149` (`0.60`, `strain=20.81`). |
| **`codepawl/rocketbox-motions-glb`** | **`MIT`** (`microsoft/Microsoft-Rocketbox`) | `skeleton/` (`22.0 MiB` / 30 clips) | 326 | 30 | **30/30** | 461.8 s (7.7 m) | **5.90 / 11.10** | **0.656** | 15/30 | 122-node `Bip01` **+ facial rig** (`LEyeBlinkTop`, `LInnerEyebrow`, `LMouthCorner`, `LMasseter`, `LCheek`). `near_ours=1.00`: `f-cell-phone-textmessage` (`strain=1.00`), `f-documentfile-idle` (`strain=0.14`), `f-drink-drinking`. Lowest: `f-crouch-gestic`/`f-crouch-idle` (`0.00`). |
| **`codepawl/sign-language-mocap-glb`** | **`CC0-1.0`** (`StudioGaltMocap/sign-language-mocap-archive`; HF mirror card says `other`) | `engine/` (5 clips) | 2,514 | 5 | **5/5** | 18.4 s | **4.36 / 4.40** | **0.540** | 1/5 | 67-node UE5 rig + full fingers, `98–99%` planted (`adhd-1`, `alaska-alt-2/3`, `albania-1/alt`). |

*(Note: `preview/*.glb` in `rocketbox-motions-glb` and `parkour-mocap-glb` are static preview meshes with `animations=[]`; always pull `skeleton/` for Rocketbox and `motion/` for Parkour.)*

### Additional Verified Heap-1 Zero-Auth Sources (Audited 2026-12-27)
- **Human body / sports / balance:** `ACCAD` Female1+Male1 (`CC BY 3.0`, 150 BVHs, `8.4 MiB`), `exptech/g1-moves` (`CC BY 4.0`, 59 karate+dance BVHs, `124.5 MiB`), `UMONS-TAICHI` (`CC BY 4.0`, Zenodo `2784581`), `Push-Recovery-OpenSource` (`CC BY 4.0`, Zenodo `10512652`), `CongreG8` multi-person (`CC BY 4.0`, Zenodo `4537811`), `AIST++ v1.0` GitHub releases (`CC BY 4.0`, `motions.zip` `78.7 MB` + `keypoints3d.zip` `876.1 MB`).
- **Faces (beyond `BEAT2` `Apache-2.0`):** `AI-SPEAK` Serbian ARKit-52 @ 60 fps (`CC BY 4.0`, Zenodo `20310208`, `314 MB`), `sanjuhs/audio-to-blendshapes-longer-dataset` 100 Hz 59-dim `.npy` (`MIT`, 6.27 h, `1.2 GB`), `Pain Facial Muscle Contraction` `Study2_Cohort.csv` (`CC BY 4.0`, Zenodo `22248953`, `13.4 MB`), `Spontaneous Mimicry` (`CC0-1.0`, Zenodo `7306475`, `1.77 GB`).
- **Species (`CC0-1.0`, Zenodo):** 3D Fish Forces & Torques (`4946144`, `1.08 GB`), Turtle Swimming 4 spp (`4994284`, `1.5 MB`), Hummingbird 3D Wing Kinematics (`5005914`, `1.2 MB`), Hawkmoth Wingstroke Vortex (`4768506`, `28.6 MB`), Budgerigar Gap Flight (`5146744`, `77.5 MB`), Birds Wingbeats in Flock (`5026107`, `605.9 MB`).

### Critical License Trap Catch (Hardened in `rights.rs`!)
- **`CORE4D` is `CC BY-NC 4.0` upstream** (`core4d.github.io` JSON-LD — even though a Hugging Face mirror tags it `mit`).
- **`TRUMANS`**, **`InterHuman` (`CC BY-NC-SA 4.0` upstream despite HF `mit` tag)**, **`CMRobot/MotionDecode` (NC)**, **`GENEA 2022/2023` (upstream `TalkingWithHands32M` NC)**, **`HUMOTO` (no license file, Mixamo rig)**, **`DD100`/`Duolando` (`S-Lab 1.0`)**, **`CoMPAS3D` (`CC BY-NC 4.0`)**, **`Noitom HiPHI` (NC)**, **`AI4Animation` dog (`CC BY-NC 4.0`)**, **`Animal3D` (`CC BY-NC 4.0`)**, **`DISFA`/`BP4D`/`MEAD`/`Multiface`/`ETH-XGaze`/`MOYO` (NC/academic)** are **now enforced as `Right::Study` caps in `crates/foreplay-rehearsal/src/rights.rs`**, and `&rights` is now threaded into `animal::study` and `swimmer::study` so `Right::Study` takes never leak into `share()` fitting.
- `rehearse` `rights.rs` also fails closed on missing/unreadable `rights.txt`, `..` traversal, symlink escapes into NC/outside dirs, case-insensitive `mixamorig`, negated `# verified-license` comments, and wildcard `*geno.fbx` exclusions.

---

## 10. Wave 7 — Full-Corpus Heap-1 Studies & `foreplay-rehearsal` Kintsugi Upgrades

### Two `foreplay-rehearsal` Fixes
1. **`read.rs` — `bvh_unit_scale()` auto-detection:** Previously `read_bvh` hardcoded `0.01` (`cm → m`), shrinking meter-scale BVHs (`exptech/g1-moves`) 100× too small. `bvh_unit_scale()` now inspects `HIERARCHY` offsets (`cm -> 0.01`, `in -> 0.0254`, `m -> 1.0`) with unit test `bvh_auto_scales_meters_cm_and_inches`.
2. **`measure.rs` — Contiguous `Ours::poses` layout:** Flattened `Ours::poses` from `Vec<Vec<Vec3>>` to `Vec<[Vec3; POSE_JOINTS]>` (`POSE_JOINTS = 10`, zero per-pose heap allocations) with early-exit `near_sum()` and direct `&[[Vec3; POSE_JOINTS]]` input to `beat()`.

### Live `rehearse --study` Results (Temporary `/tmp/w7-1016/` deleted after run; zero raw bytes committed)

| Collection | License | Files | Fitted | Time (s) | `fit_off_cm` (avg / max) | `near_ours` (sec-wtd) | `strain > 2` | Lowest `near_ours` | Highest `near_ours` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`codepawl/rocketbox-motions-glb`** (`skeleton/`) | **`MIT`** | 326 | **326/326** | 6,103.5 s (101.7 m) | **6.11 / 15.20** | **0.718** | 129/326 | `f-crouch-gestic`, `f-crouch-idle`, `f-sit-chair-breathe-01`, `f-sit-chair-gestic-shrug-01/02` (`0.00`) | `f-cell-phone-textmessage`, `f-documentfile-idle`, `f-drink-drinking`, `f-drink-idle`, `f-gestic-laugh-loud` (`1.00`) |
| **`ACCAD`** (`Female1` + `Male1`, cm) | **`CC BY 3.0`** | 150 | **81/150** | 650.6 s (10.8 m) | **5.29 / 6.10** | **0.684** | 81/81 | `Fe_Female1_A08_CrouchToLie`, `A09_LieT2`, `A10_LieToCrouch`, `A11_CrawlForward`, `A12_CrawlBackwards` (`0.00`) | `Fe_Female1_A01_Stand`, `A02_Sway`, `A02_SwayT2`, `A04_Look`, `A15_SkipToStand` (`1.00`) |
| **`exptech/g1-moves`** (first 10 BVHs, **meters**) | **`CC BY 4.0`** | 10 | **10/10** | 396.3 s (6.6 m) | **4.13 / 4.70** | **0.405** | 4/10 | `dance__B_DadDance` (`0.02`), `B_StretchDance` (`0.19`), `bonus__B_Fence2` (`0.24`), `B_SpiralDance` (`0.26`), `bonus__B_HandsUp` (`0.31`) | `bonus__B_HandsChop` (`0.76`), `bonus__B_Fence1` (`0.71`), `J_Dance0_StepTouch` (`0.55`), `B_WiggleDance` (`0.53`), `B_LongDance` (`0.46`) |

- **`ACCAD Male1` honest rejection (`69/150`):** All 81 `Female1` takes fitted at `5.29 cm`; all 69 `Male1` BVHs were cleanly rejected by `fit.rs`'s `off >= 0.2` guard because their rest-pose spine points horizontally along `+X` rather than `+Y` (legs point `-Y`). Kept un-hacked until a proper rest-pose frame-alignment rule is warranted.
- **Verification:** `cargo test -p foreplay-rehearsal --release --lib` passed (`34 passed; 0 failed`).
