# Calibrated front and profile fitting

The native Rust fitter turns paired front and profile landmark measurements into a proposed patch of existing Persona face controls. The request pins a GLB by SHA-256 and selects a node and primitive. The fitter reads their authored face morphs at rest and solves for weights within the same control bounds used by Persona. The proposal contains absolute control weights, the source receipt, per-landmark errors, and separate training and holdout results for each view.

## Fit a calibrated pair

1. Start with a neutral pose and a GLB whose editable face controls are present in Persona. Pick the controls to fit and use views of the same person with a matching expression.
2. Calibrate both views in the selected primitive's local coordinates. Use known capture calibration for photographs. Rectify lens distortion and carry the corrected focal length and principal point into each crop. Artists can also use orthographic views, with two orthogonal rows in pixels per metre and a pixel offset.
3. Identify corresponding source vertices and image landmarks. Record at least three fit landmarks per view. Use more landmarks than the controls need, and reserve distinct source vertices for validation in both views. A source vertex used for validation stays out of fitting in both views.
4. Save a `persona.face-landmarks/1` request with `source_sha256`, `node`, `primitive`, `controls`, `front`, and `profile`. Each view has `marks` and either the orthographic `projection` and `offset` or a `perspective` object. Each mark has `name`, `vertex`, `pixel`, and an optional `holdout` flag. The fixture command below produces a complete request you can inspect.

```sh
cargo run -p super-persona --example persona-face-fit -- \
  ./Character.glb ./Landmarks.json ./Face-proposal.json
```

Inspect both views and the held-out errors before previewing the patch. For a new character, add `reference_sha256` to the request with the approved `front` and `profile` image digests. In the [offline Wizard](offline-wizard.md), run **Fit calibrated landmarks** with the request or use **Attach face fit** with the CLI proposal. When applying to an existing published character, verify its source receipt, merge the proposed weights into the complete override map, and publish with the expected revision. The original vertices, rig, materials, groom and wardrobe remain in the source GLB.

A perspective view supplies `focal_length` (`[fx, fy]`) and `principal_point` (`[cx, cy]`) in rectified crop pixels. Its row-major `camera_from_source` 3×4 rigid transform maps the GLB primitive's local coordinates, in metres, into camera-right, image-down, camera-forward space. All fitted landmarks must have positive depth. The fitter holds these supplied camera values fixed and measures full perspective reprojection after shifting the vertices. Map each reviewed visible point to a source vertex and copy the exact image digests into `reference_sha256`.

For a difficult photo fit, the optional `authored_prior_pixels` penalizes an authored control displacement of one unit like a landmark residual of the stated pixel size. It keeps unsupported directions closer to the packaged control defaults. Omit the field for an unregularized fit. The fitter still checks landmark coverage and control rank before applying the prior, and excludes holdouts from optimization. The proposal keeps the prior value with the fitted weights and reports unpenalized pixel errors for both views.

## Detect candidate points from photos on macOS

```sh
swift scripts/detect-persona-photo-landmarks.swift \
  ./Front.jpg ./Profile.jpg > ./Photo-candidates.json
```

The detector runs locally using Apple's Vision framework. Its JSON records pixel coordinates from the top left of each EXIF-oriented image, the exact input digests, and candidate contours, eyes, brows, nose and lips. Use the reported region and point index when choosing correspondence. Out-of-crop points are recorded as null coordinates. A missing or multiple-face detection interrupts the operation with an error. [Apple Vision face landmarks](https://developer.apple.com/documentation/vision/vndetectfacelandmarksrequest) · [Image-space coordinate conversion](https://developer.apple.com/documentation/vision/vnfacelandmarkregion2d/pointsinimage%28imagesize%3A%29)

An offline test with two photographs verified orientation handling, out-of-crop coordinates and rejection of duplicate views, unreadable inputs and multiple faces. The detector proposed landmarks on the occluded side in profile. Review visibility and correspondence before creating the calibrated fit request.

### Check photographed correspondences before fitting

For a calibrated capture with overlapping views, add `supporting_cameras` to the request. It maps camera IDs to the same rectified perspective parameters used by the fit views. All camera transforms use the same source coordinate frame. Each mark adds a two-element `corroboration` array whose entries each contain a supporting `camera` ID and its observed `pixel`. Use separate camera positions for the two supporting observations and the candidate view.

Add an `evidence` object to a perspective view to enable validation. Its `foreground` contains the rectified image `width` and `rows`, with one row per image row and sorted `[start, end)` runs of foreground pixels. Set `maximum_support_error_pixels` and `maximum_candidate_error_pixels` for the measured capture resolution and repeatability. The fitter checks the mask, triangulates from the independent observations, and compares the measured candidate to its reprojection. Failed candidates stay out of both fitting and scoring. If an evidence-checked view falls below three training points or two holdouts, the fitter stops before optimization. The Wizard shows each view's excluded count alongside residuals and control limits.

## Verified on the clothed MHR starter

The fixture projects measured positions from five known authored head weights on the 126-joint, 117-morph starter. It introduces 0.15 pixels of deterministic measurement noise and withholds ten vertices from each view. The largest recovered control error was 0.01532.

| View | Fit marks RMS | Held-out marks RMS |
| --- | ---: | ---: |
| Front | 3.990 → 0.149 px | 4.080 → 0.159 px |
| Profile | 4.482 → 0.148 px | 4.226 → 0.157 px |

The same source rig also recovers the author-selected controls from close-range perspective projections. Its largest control error was 0.01788.

| View | Perspective fit RMS | Perspective holdout RMS |
| --- | ---: | ---: |
| Front | 4.237 → 0.148 px | 4.175 → 0.162 px |
| Profile | 3.869 → 0.148 px | 3.497 → 0.155 px |

The fixture also checks source digest validation, separated viewing axes, authored control lookup, control saturation, separation of the fit and holdout vertices, preservation of an unrelated authored default, and byte-preserving refusal to overwrite.

Foreplay Player reopened revisions zero and one after the project moved. Both kept the source skin and clip. The fitted revision applied all five weights. At matched front and profile cameras, a Metal render confirmed that 5,874 vertices moved while the torso below the chest and the shorts kept their positions.

```sh
cargo build -p super-persona --example persona-face-fit
python3 -B scripts/verify-persona-face-fit.py target/debug/examples/persona-face-fit \
  "/path/to/MHR Full Body Starter - Studio Shorts.glb" /tmp/persona-face-fit-proof
python3 -B scripts/verify-persona-face-fit.py target/debug/examples/persona-face-fit \
  "/path/to/MHR Full Body Starter - Studio Shorts.glb" /tmp/persona-perspective-fit-proof --perspective
```

## Real-camera QA

An anonymized HSRD-100 capture includes simultaneous photographs and paired RealityCapture XMP camera exports. The check used the exported absolute positions, rotations, focal lengths and lens coefficients to rectify crops locally. A separate alignment fit used eye canthi and bridge points to locate the neutral MHR head in the capture coordinate system. The camera calibration stayed fixed during shape fitting. HSRD-100 by Digital Reality Lab, licensed under CC BY 4.0. [Dataset and licence](https://huggingface.co/datasets/digitalrealitylab/HSRD-100) · [Capture and consent description](https://www.digitalrealitylab.com/blog/hsrd-100/) · [RealityScan XMP format](https://rshelp.capturingreality.com/en-US/tools/xmpalign.htm)

| Camera axis separation | Front holdout RMS | Profile holdout RMS | Controls at bounds |
| --- | ---: | ---: | ---: |
| 77.27° | 50.59 → 53.96 px | 40.56 → 44.43 px | 4 of 5 |
| 61.05° | 31.50 → 21.36 px | 53.91 → 55.01 px | 4 of 5 |

For the 77.27° pair, corresponding points from overlapping front views reprojected within 8.6 px. The profile lip candidates differed by 101–150 px from the same calibrated projections, and the profile foreground mask excluded the lower lip and chin candidates. The 61.05° camera had closer detector correspondence, but held-out profile error still rose. The native Wizard recorded a request for changes on the first fit and rejected publication. A positive real-photo fit still requires verified visible correspondence and an improvement on holdouts in both views.

Applying foreground masks and calibrated corroboration left the 77.27° profile with one training and zero holdout points, so the fitter returned no proposal. The 61.05° pair retained three front and four profile holdouts.

| Evidence-checked 61.05° pair | Front holdout RMS | Profile holdout RMS | Controls at bounds |
| --- | ---: | ---: | ---: |
| Four identity controls | 50.80 → 37.62 px | 50.85 → 40.29 px | 3 of 4 |
| Eight identity controls | 50.80 → 36.66 px | 50.85 → 39.75 px | 7 of 8 |

The remaining residuals and saturation led to a request for changes. The fitted weights did not enter a published character.

### Registered 61.05° repeat

The two previous failures mixed a coarse alignment based on the eyes with two incorrect source correspondences. The middle bridge used the central nose tip vertex, and the tip used a lateral vertex. The repeat used the dorsal bridge and the central tip for those two training marks. It refined one common source-to-capture registration with the training points and six separate registration anchors, then froze that transform for both the neutral and fitted measurements. Lens calibration, relative camera poses, photo bytes and all seven admitted holdouts were identical.

| Native Rust fit on the registered pair | Front holdout RMS | Profile holdout RMS | Controls at bounds |
| --- | ---: | ---: | ---: |
| Eight modes, unregularized | 18.60 → 14.55 px | 23.12 → 24.34 px | 4 of 8 |
| Eight modes, 16 px authored-default prior | 18.60 → 16.88 px | 23.12 → 21.56 px | 0 of 8 |

The registration improved the starting projection. The authored controls then improved the independent holdouts in both views. Six original correspondence exclusions still apply. A disposable Wizard project refused final assembly while the fit was pending. Separate fit and assembly approvals published the eight editable controls. Player loaded them with the original skin and clip after the project moved. The profile lower-lip error grew from 22.49 to 24.92 px, and the mouth-corner error still measured 28.10 px. This remains one calibrated capture with seven holdouts and needs visual review before use as an identity match.

The [local verification folder](../../port_mounts/persona-photo-authored-prior/) retains the exact request and proposal, the unregularized comparison, both synthetic receipts, a labeled photo overlay and the relocated QA scene. On Apple silicon, the archived fitter is pinned by `fitter_sha256` in `Verification.json`. It reproduces the archived proposal byte-for-byte.

```sh
proof=port_mounts/persona-photo-authored-prior
"$proof/persona-face-fit-verified" \
  "$proof/Relocated Wizard QA/assets/MHR wizard assembly.glb" \
  "$proof/Registered HSRD Request.json" ./New-registered-proposal.json
cmp ./New-registered-proposal.json "$proof/Registered HSRD Proposal.json"
target/debug/foreplay-player --scene "$proof/Relocated Wizard QA/Scene.fscn" \
  --headless --ticks 2
```

For a source build, run `cargo build --locked -p super-persona --example persona-face-fit` from the current checkout before substituting `target/debug/examples/persona-face-fit` for the archive. Older binaries can reject `corroboration` or `authored_prior_pixels` in the request.
