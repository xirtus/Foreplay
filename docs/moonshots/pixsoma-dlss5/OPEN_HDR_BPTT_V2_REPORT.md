# PixSoma-Cine v2 Open-HDR BPTT Weights Report (`W5-F`)

## Summary
- **Goal:** Recover the lost `5,472 B` `fused-tiny` BPTT Open-HDR weights (`#1331`) and permanently embed verified weights + SHA-256 + open-data provenance in `crates/foreplay-render/src/rays_house/denoiser.rs`.
- **Compute Routing:** Checked `/Users/xmacbookm5/.local/bin/colab ls` / `colab sessions` — sibling VM `colab-ct39-fpinst08-ens5-w1024-t4` (T4) was active, so Colab was left untouched. Ran 140-epoch FP32 BPTT training locally on Apple M5 MPS (`torch-mps`, `179.9s`).
- **Verdict:** **PASS / EMBEDDED** — clears `B1_psnr_gain >= +1.50 dB` (`+3.09 dB`), `B2_zero_shot_cross_biome >= +1.00 dB` (`+3.75 dB`), `B5_sparse_seam <= 1.15x` (`1.021x`), `B1_temporal_flicker <= 1.15x` (`0.562x`), neutral-gray gain `[0.99201, 1.00317]` (`[0.97, 1.03]`), and `non_finite == 0`.

## Open-Data Provenance (`OPEN_SOURCE_LICENSE_LEDGER.json`, `allowed_for_training: true`)
- `Lez/wildrelight` (`CC-BY-4.0` — Lezhong Wang, Mehmet Onurcan Kaya, Siavash Bigdeli, Jeppe Revall Frisvad): 24 diverse `small-aligned/*/photo/*.exr` stills.
- `iimmortall/S2R-HDR` (`CC-BY-4.0` — iimmortall): 24 diverse `scene_*/img/*.exr` frames.
- Split: 48 interleaved 4-frame temporal sequences (`128x128` linear HDR, `noise_scale=0.05`, exact zero-bias active-pixel-only heteroscedastic noise with `mean_ratio == 1.000000`): 36 train (18 wildrelight + 18 S2R-HDR) / 12 disjoint held-out (6 wildrelight + 6 S2R-HDR).
- Zero SDR gameplay clips (`~/Movies/clips/`) and zero copyrighted feature films (`~/Downloads/rayshouse_training/`) were read or used.

## Training Recipe (`pixsoma_colab_train.py`)
```bash
python docs/moonshots/pixsoma-dlss5/pixsoma_colab_train.py \
  --arch fused-tiny --device mps --dataset wildrelight --data-dir /tmp/w5-open-hdr-pt \
  --epochs 140 --batch-size 4 --lr 2e-3 --log-mse-weight 0.5 --l1-weight 1.0 \
  --psnr-loss-weight 0.25 --gray-anchor-weight 0.25 --dynamic-noise-scale 0.05 \
  --crop-size 64 --random-flip --bptt --seed 42
```

## Measured Metrics (Previous Embedded Baseline vs. New BPTT v2)
| Gate / Metric | Gate | Previous `open_hdr_t4_trained()` | New BPTT v2 (Embedded) | Verdict |
| --- | --- | --- | --- | --- |
| `B1_psnr_gain` (`lam=1.0`) | `>= +1.50 dB` | `+1.06 dB` (`KILL`) | **`+3.09 dB`** (`39.85 -> 42.94 dB`) | **PASS** |
| `B1` (`lam=0.5` / `lam=0.0`) | monotone / `0.00` | — | `+2.15 dB` / `+0.00 dB` | **PASS** |
| `B1_temporal_flicker` | `<= 1.15x` | `0.778x` | **`0.562x`** (`0.02267 -> 0.01279`) | **PASS** |
| `B1` `edge_iou` (`raw -> pred`) | preserve edges | — | `0.9235 -> 0.9286` (`+0.51%` improved; abs drift `0.682%`) | Improved |
| `B2_zero_shot_cross_biome` (12 held-out) | `>= +1.00 dB` | `+1.52 dB` | **`+3.75 dB`** (`40.94 -> 44.69 dB`) | **PASS** |
| `B3_looped_vs_unshared` | `delta >= -0.50 dB` | — | `42.94` (1,368 p) vs `42.65` (1,910 p) (`+0.283 dB`) | **PASS** |
| `B4` `text_psnr` / `landmark_drift` / `non_finite` | `>= 28 dB` / `<= 0.02` / `0` | `non_finite=0` | `60.00 dB` / `0.000000` / **`0`** | **PASS** |
| `B5_sparse_seam` (cosine-feathered) | `<= 1.15x` | `1.013x` | **`1.021x`** (binary `1.041x`) | **PASS** |
| Neutral gray `[0.18, 0.50, 1.00]` gain | `[0.97, 1.03]` | `[0.9920, 0.9971]` | **`[0.99201, 1.00317]`** | **PASS** |
| Payload ABI | `5,472 B` (`1,368 × f32`) | `5,472 B` | `5,472 B` (`0` NaN/Inf/subnormal/`-0.0`) | **PASS** |

## Artifact Identity
- **Embedded Constant:** `PIXSOMA_V2_OPEN_HDR_T4_BITS` (`PixSomaV2Weights::open_hdr_t4_trained()`) in `crates/foreplay-render/src/rays_house/denoiser.rs`
- **Serialized Payload Size:** `5,472 B` (`1,368 × f32` IEEE-754 little-endian)
- **SHA-256:** `6d26eb18002281ab33db408f1951a835515a08a2ed00998feb8fb91cab87a57b`
