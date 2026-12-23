# MatSynth causal relief capture after the height-lineage fix

**Date:** 2026-12-21  
**State:** corrected baseline, **not** an improvement claim. Prior relief captures are withdrawn.

This capture was regenerated after fixing `MatsynthLayer::sample`'s roughness-as-height wiring in
`crates/foreplay-player/src/bin/fernbank_island/rt_proving_ground.rs`. The tile now derives its
heights from `Material.height` (normalised to the material range and scaled by the caller's
`height_amp`), and roughness comes from the roughness output.

## Reproduction

```sh
cargo run -p foreplay-player --bin fernbank_island -- --rt-gaussian-relief /tmp/gaussian-relief-fixed
```

The output was copied here unchanged after the run on the local Apple M5 / Metal device.

| Field | Value |
|---|---:|
| Render | 320×240 |
| Tile size | 1.8 m |
| Tile grid | 16×16 → 112.5 mm/texel (still far below hero trim density) |
| Height amplitude parameter | 0.045 m |
| Authored height bounds | −0.02054567 … 0.010590174 m |
| Accepted pixels | 42,791 |
| Shared-depth max NDC error | 1.1920929e-7 |
| Gaussian-minus-macro ray distance RMS | 0.0123833503 m |
| Gaussian-minus-macro ray distance max | 0.023867369 m |

All hashes and the machine receipt are in `manifest.json` and `gaussian_relief_receipt.json`
(receipt SHA-256 `ae03430529ca1a45cb937cc42714033fcd5353c8367bd1859af84b68b8adbddd`).

## Important observation

After the height fix, HoloPrism and the 24-lobe Gaussian relief **do not agree visually**:
the full 320×240 PNG pair has LDR SSIM **0.818789** / PSNR **17.36 dB**, and the central 200×140
tile crop has SSIM **0.740734** / PSNR **14.69 dB** (ffmpeg ssim/psnr, sRGB PNGs). The old
comparison was built on the wrong signal (roughness), so this does not prove which representation
is wrong; it proves the prior parity claim cannot be carried forward. Retune/validate the
Gaussian fit and capture a reference before claiming relief parity again.

Files: `fernbank_holoprism.png`, `fernbank_gaussian.png`, their `.hdr` sources,
`fernbank_gaussian_depth_delta.png`, and `gaussian_relief_receipt.json`.
