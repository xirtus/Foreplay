# Trajectory Note: Real Nature Wave 7 (Real Rendered Scene Proofs)

- **Date:** 2026-12-27
- **Worktree / Branch:** `gemini-real-nature-visuals` (`gemini/real-nature-visuals`, stacked cleanly off `gemini/real-nature-shared` `40378b190` — PR `#1001` left untouched)
- **Mode:** ENGINE R&D (`/maxvalue` + `/amok`)

## Delivered (Strictly Additive — Zero Edits to Existing Source Files)
1. **`RN-12` — `crates/foreplay-flora/examples/meadow_nature.rs`:**
   - Reuses headless `botanical_gallery/gpu.rs` (4× MSAA, 1536² PCF shadows, `Apple M5 / Metal`, zero windowing) + `GroundMap` + `PatchField` + `MouthKernel::cow` + `deposit_dung` + `RyegrassDroughtModel::MEASURED` (16×12 cells, 1.35M verts / 2.04M tris).
   - Zero warnings; `residual_bite = 0.000000 kg`, `residual_src = 0.000005 kg`.
   - Rendered & visually inspected all 4 PNGs: `meadow-graze-swath.png`, `meadow-drought-120h.png`, `meadow-drought-128h-rewater.png`, `meadow-drought-260h-dead.png`.
2. **`RN-11` — `crates/foreplay-fauna/examples/dolphin_inside_view.rs`:**
   - Fast CPU z-buffered opaque `Innards` + swallowed `salmon::grow()` + Fresnel glass-skin alpha-over pass driven by real `GutState::new(GutSpec::bottlenose_dolphin())` and `GutSpec::blue_whale()` (0 example warnings; `|residual_kg| <= 1.53e-5`).
   - Rendered & visually inspected both PNGs: `dolphin-inside-4panel.png` (1600×900: `t=0` swallow → `t=15m` forestomach → `t=60m` **+36% HIF 1.36× peak** → `t=180m` return `1.00×`) and `blue-whale-inside.png` (1000×520: 24 m blue whale clearly tagged **`2X SCALED GUESS (13/13 GUESS)`**).

## Verification
- `cargo run --release --offline -p foreplay-flora --example meadow_nature`: exit `0`, 0 warnings, 4 PNGs inspected via `read_file`
- `cargo run --release --offline -p foreplay-fauna --example dolphin_inside_view`: exit `0`, 0 warnings, 2 PNGs inspected via `read_file`
