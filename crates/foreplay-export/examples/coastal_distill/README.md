# Coastal material distillation

This offline GPL-3.0-only example fits the M-008 runtime codec to the four 1024×1024 material sets in `templates/coastal-materials`. It checks all 12 JPEGs against the byte lengths, SHA-256 hashes and CC0 declarations in `attribution.json`. The runtime remains unchanged.

Run from the workspace root. Choose a new output directory each time.

```sh
cargo test --release --offline --locked -p foreplay-export --example coastal_distill
cargo run --release --offline --locked -p foreplay-export --example coastal_distill -- /tmp/coastal-fit
```

## Loading a packet

The example writes two independent alternatives per material. The single `*-1024.kan` packet represents the whole material. The `*-64.kan` file concatenates 256 local packets in row-major order. Each packet contains **380 little-endian u32 words** (1,520 bytes) with two half coefficients per word, low half first. There is no FNTC v1 header. Read packet `i` at byte offset `1520*i` as in `decode` in [main.rs](main.rs). Call `foreplay_core::console_symbolic_math::ChebyshevKanMaterial::from_packed_words` or bind one to six packets to `foreplay_render::ntc::KAN_DECODE_WGSL`. The tiled file requires application-side indexing or paging.

For a source texel `(x,y)` with origin at top left, let `t` be 1024 or 64 and use integer division for the packet index `i = (y/t)*(1024/t) + x/t`. Set `span` to 1.0 for the whole material or 0.75 locally. Call `sample(u,v,0.,0.)` with `u = 0.5 + span * (((x % t) + 0.5) / t - 0.5)` and compute `v` from y. The shorter local arc lets opposite edges differ. Neighboring tiles can have visible seams. UV derivatives refer to the packet coordinate system.

Diffuse lanes 1–3 carry JPEG code values divided by 255. OpenGL normal lanes 8–10 use signed components, and lane 11 carries roughness. Rock's ARM map supplies AO, roughness and metalness from RGB. Other materials default to AO 1 and metalness 0. Remaining lanes default to zero. Treat normal vectors as filtered data requiring normalization before shading. No height, wear or LOD response was measured.

## Held-out evaluation

The fitter uses eight fixed periodic projections and ridge regression on 33 output features per lane. It excludes the center 8×8 texels of every 16×16 source block, leaving 786,432 training and 262,144 held-out texels per material. The scorer reloads each saved packet through the CPU runtime. For each channel it averages SSIM over the 4,096 disjoint held-out windows using uniform weights, population covariance, L=1, K1=0.01 and K2=0.03. MAE averages absolute errors at native sample positions. Normal components are mapped back to UNORM scale. Overshoot is retained. The baseline is the training mean within the same packet footprint.

One local run of the **64×64 packet** configuration produced the following equal-weight RGB results. Each tiled payload occupies 389,120 bytes. Ratios exclude the diagnostic report. `report.json` records per-channel scores, aggregate scores over only measured channels, source and output digests, lengths and addressing for both budgets.

| Source | RGB SSIM / baseline | RGB MAE / baseline | Measured UNORM8 bytes ÷ payload | JPEG bytes ÷ payload |
|---|---:|---:|---:|---:|
| Rock | 0.61719 / 0.57165 | 0.03127 / 0.05205 | 24.25 | 4.40 |
| Willow bark | 0.53066 / 0.50784 | 0.02792 / 0.03127 | 18.86 | 6.66 |
| Forest ground | 0.21628 / 0.19002 | 0.06182 / 0.06435 | 18.86 | 6.48 |
| Sandstone | 0.56079 / 0.54855 | 0.02552 / 0.02792 | 18.86 | 3.81 |

The fit captures broad variation, especially rock color. Fine forest detail remains poorly modeled, and rock AO and roughness SSIM slightly regress against the mean. The single global packet gives little improvement over a constant on bark, forest and sandstone. This is a low-band approximation. No 4K inputs, BC7 comparison, PySR search, GPU timing, or graduation claim is involved.

## Paired residual study

The optional M-008/M-014 experiment shares the original training mask, fixtures and scoring code. It leaves the standard packets and the promoted Temple shader alone. A fresh run produced a byte-identical `report.json` to the earlier executable, including the hashes of all eight original packets or tile streams. Run the following from the workspace root with an unused output path.

```sh
cargo test --release --offline --locked -j2 -p foreplay-render --example coastal_gpu -p foreplay-export --example coastal_distill
cargo run --release --offline --locked -j2 -p foreplay-export --example coastal_distill -- /tmp/coastal-paired --paired
cargo run --release --offline --locked -j2 -p foreplay-render --example coastal_gpu -- /tmp/coastal-paired
```

**Most of the improvement comes from representing local texture variation explicitly.** Across the four sources the selected KAN hybrid raises mean tiled RGB SSIM from 0.48123 to 0.56960. At exactly the same payload size a bilinear base with the same residual representation achieves 0.57049. The single-packet result remains poor. These observations give no reason to promote this experiment over the current renderer.

| Base and residual | Bytes per material | RGB SSIM | RGB MAE | All measured SSIM | All measured MAE |
|---|---:|---:|---:|---:|---:|
| Original global KAN | 1,520 | 0.45221 | 0.04982 | 0.47834 | 0.05303 |
| Global KAN + residual | 1,520 | 0.45555 | 0.04384 | 0.48075 | 0.04708 |
| Global bilinear + residual | 1,520 | 0.45562 | 0.04379 | 0.48069 | 0.04693 |
| Original tiled KAN | 389,120 | 0.48123 | 0.03664 | 0.50196 | 0.04137 |
| Tiled KAN + fixed residual | 389,120 | 0.55692 | 0.03227 | 0.56807 | 0.03703 |
| Tiled bilinear + fixed residual | 389,120 | 0.56316 | 0.03216 | 0.57483 | 0.03687 |
| Tiled KAN + selected residual | 389,120 | 0.56960 | 0.03419 | 0.58352 | 0.03901 |
| Tiled bilinear + selected residual | 389,120 | 0.57049 | 0.03416 | 0.58541 | 0.03893 |

Each row averages the four material scores equally. The following held-out pairs give RGB SSIM / MAE. Optimizing SSIM can raise absolute error. In particular, the selected forest fit has higher MAE than both the original KAN and the training mean. The fixed version improves both RGB measures over the original on all four maps.

| Source | KAN + fixed | KAN + selected | Bilinear + selected |
|---|---:|---:|---:|
| Rock | 0.72308 / 0.02262 | 0.73834 / 0.02203 | 0.73847 / 0.02208 |
| Willow bark | 0.59944 / 0.02453 | 0.61227 / 0.02467 | 0.61349 / 0.02468 |
| Forest ground | 0.30496 / 0.05810 | 0.32543 / 0.06538 | 0.32651 / 0.06520 |
| Sandstone | 0.60020 / 0.02381 | 0.60235 / 0.02467 | 0.60348 / 0.02467 |

### Fitting and validation

[The solver](compare.rs) fits bilinear grid values by least squares with a penalty on squared differences between adjacent grid points. It subtracts the quantized base before fitting residuals. Fixed fits use a penalty of one per edge, scaled to 256 for a global image because each grid cell covers 256 times as many samples.

Selected fits compare penalties 1/16, 1/4, 1, 4 and 16 on training data only. For each tile row `r`, use column `(7r + 3) % 16` and reserve nine more 8×8 windows with each local origin coordinate in {12,28,44}. These disjoint validation windows lie between the actual test windows. Both the base and the residual exclude both sets during selection. The best mean SSIM across measured channels and both base types determines one shared penalty per source. The selected weight was 1/4 except for forest ground at 1/16. Final fits reuse the validation pixels and leave every test pixel out. `paired.json` includes validation scores, base-only ablations, per-channel results, lengths and digests.

### Actual footprint and limits

The experimental `.crs` packet has a 12-byte header, 594-byte base, nine FP16 scales and 896 residual bytes. The KAN version hardwires the shared first layer and stores one intercept and 32 nonconstant FP16 terms for each of nine lanes. The control uses an 8×8×9 byte grid plus nine FP16 scales. Both encode green residuals at eight bits and XY normal, roughness and AO residuals at four bits on a 16×16 grid. An 8×8 grid carries four-bit red-minus-green, blue-minus-green, normal Z and metal residuals. Both grids use bilinear interpolation with clamped borders. The [value decoder](../../../foreplay-render/examples/coastal_gpu/codec.rs) uses the standard KAN sampler on CPU. This experimental packet cannot be sent directly to the regular KAN shader.

The [GPU checker](../../../foreplay-render/examples/coastal_gpu/main.rs) requires a working adapter. It stages up to six packets per workgroup in 9,120 reflected bytes. Each tiled image still requires all 256 packets in backing storage and reads new pages as groups change. Only the global version fits one image in one packet. Across 24 candidates, Apple M5 Metal matched CPU predictions at 56,623,104 held-out channel values with peak absolute error below 0.000001 (gate 0.00005). This count includes default channels excluded from perceptual averages. The dispatch tests values only. No derivatives, GPU timing, comparative speedups or multi-backend certification are implied. At 2.96875 bits per pixel tiled, fine texture remains unresolved and the proposed 0.985 SSIM at 0.75 bits per pixel remains open.

For the measured run, SHA-256 of `report.json` was `3ccc563a2be18f8705ca507b6d6eafaaf47115a40226ef1a34dcbb6bf469bdb6` and SHA-256 of `paired.json` was `f38cde81d52365150097136e4c859c20c59ef592a1c413bc68b35cee0a98f417`. Each of the 12 KAN `base_only` score objects matched its corresponding original `runtime` object exactly. Hashes identify this run, as floating-point results can vary across platforms.
