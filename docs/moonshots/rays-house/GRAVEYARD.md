# Rays House `GRAVEYARD.md` (Failed / Killed Bets)

Recording dead ends prevents repeat wasted cycles:

1. **Naïve Teschner XOR Hash in `Soma-Hologram RT` (`(-1,-1) == (1,1)`):**
   - *Failure:* Sign-reflection collisions inflated RMSE to `0.178`.
   - *Resolution:* Replaced with per-axis avalanche mixing (`soma_mix_u32`) + XOR bank swizzle.
2. **L2-Mean Kaczmarz Refinement Paired with `median4` Readout:**
   - *Failure:* Refined RMSE *worsened* (`0.0338 → 0.0535`) because L2 mean steps polluted 3 clean banks toward 1 colliding outlier.
   - *Resolution:* Replaced with **median-aligned Kaczmarz** (`0.65 * med_err + 0.35 * slot_err`, skip `|med_err| < 1e-5`).
3. **16-Entry CWBVH8 Stack Without Overflow Proof:**
   - *Failure:* Audited as silent node-drop / false light-leak risk on deep skewed BLAS trees.
   - *Resolution:* Restored `CWBVH8_STACK_SIZE = 32u` while keeping octant-swizzled immediate-descent register optimization.
4. **Hero-Lane-Only Reflection Branch Choice (`pdfs[0]`) with 4-Lane MIS Weights:**
   - *Failure:* Failed `4,096`-sample thin-film energy conservation test (`mean_luma=1.00322`).
   - *Resolution:* Switched branch probability to exact 4-wavelength mixture `f_avg = (p0 + p1 + p2 + p3) * 0.25`.
5. **Serialized `if (tid == 0u)` Phase 1 Hash Update in `Haar-NRC`:**
   - *Failure:* `64×` GPU serialization stall.
   - *Resolution:* Replaced with 64-thread parallel collision-owner batch reduction (`workgroupBarrier()` in uniform control flow).
6. **Pseudo-Inverse "AgX" Quadratic on Quantized RGBA8 (`wavefront_restir.rs`):**
   - *Failure:* Destroyed HDR headroom above display white and injected color drift.
   - *Resolution:* Replaced with dedicated `Rgba16Float` linear HDR accumulation texture.

## Killed Bet — `Soma-JEPA Exp A` Bare Point-Hash `16 KiB` `f16x2` HRR Lobe (`2026-12-24`)
- **Hypothesis:** A `16,384 B` (`8,192 × f16`) bipolar point-hash HRR lobe + `median4` + 6-centroid Hopfield clean-up beats an equal-byte (`16,496 B`) PyTorch MLP on held-out multi-room light fields.
- **Measured Verdict (`suite_hash=d9aba71935da9d48`, strict 80/20 split, `uv run --with torch --with numpy`):** **`KILL`**
  - `lobe_rmse_fit = 0.11824` vs `mlp_rmse_fit = 0.11027`
  - `lobe_rmse_held = 0.22786` vs `mlp_rmse_held = 0.11757` (`MLP` `1.94×` better!)
  - `lobe_bake_ms = 25.85` vs `mlp_train_ms = 159.67` (**keep the `6.2×` faster bake!**)
  - `lobe_leaks_unclamped = 36` vs `mlp_leaks_unclamped = 54` (`0` leaks came purely from `.handbook` hard clamp)
- **Root Cause:** Discrete point-hashing has zero spatial continuity across unseen `(pos, normal)` keys.
- **Replacement Moonshot (Next Bet):** **Multi-Res Trilinear `f16x2` Hash Grid** (Instant-NGP style packed into exact `16 KiB` `var<workgroup>`) OR **Hybrid `.handbook` + `6.2×`-faster Online Hash Cache + Tiny `16 KiB` MLP / `ProtoJepa`** (using `Exp B` `SIGReg`/Welford & `Exp C` Hadamard-8 ZO / Null-Space Sleep, both **`KEEP`**).
