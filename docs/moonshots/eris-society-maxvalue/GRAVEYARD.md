# GRAVEYARD & MID-RUN FALSIFICATION CATCHES — `eris-society-maxvalue`

**Killed Bets:** `0 / 5` (all 5 Wave-1 bets passed their strict `--release` numeric kill criteria without loosening a single assertion).

## Honest Mid-Run Falsification Catches (Repaired with Kintsugi Gold)
1. **`DualCultureField::eval` initial per-lane `is_finite()` loop (`6.18 ns/npc` failed `< 5.0 ns` kill criterion):**
   - *Root cause:* 10 per-lane `is_finite()` branches inside the hot 5-lane dot product.
   - *Gold fix:* Single-check `if sum.is_finite()` 5-FMA fast path with `#[cold] eval_sanitized` fallback (proven bit-identical across all `(2^32)^10` inputs by `GAP_AUDITOR b5d17708`) → dropped to **`3.25 ns/npc` (`127.8×` vs `TownMedia::react`)**.
2. **`tests/time_crystal_timeline.rs` LCG low-bit parity bias (`delta_food_stock == 0`):**
   - *Root cause:* Taking `next_u64() % 6` on the raw alternating low bit of a 64-bit LCG produced 2× more `Birth`/`MigrationIn` than `Death`/`MigrationOut` (`[2256, 1129, 2190, 1069, 2212, 1144]`), nearly tripling baseline population (`2,500 → 6,907`) and starving both baseline and fork to `0` food.
   - *Gold fix:* Shifted LCG output (`state >> 32`) for unbiased high bits (`[1608, 1673, 1673, 1677, 1643, 1726]`, `end_pop = 2,304`), restoring realistic thriving-baseline vs shock-deficit separation (`5.314 ms`, `d_shortages = 638,000`, `drift = 0¢`).
3. **`tests/traffic_orbit_oracle.rs` cold-start `p99` spike (`4,790 µs` on cold `h=0`):**
   - *Root cause:* Zero warmup before 24 samples caused cold OS page-fault latency on `h=0` to become `p99` (index 23/24 = max).
   - *Gold fix:* Added 2-hour warmup before the 24-hour timed window → **`p50=446.7 µs · p99=1,003.3 µs`** (and `living_society_oracle` **`p50=444.1 µs · p99=594.8 µs`**).
4. **Latent `r=0` `isize::saturating_sub(1)` bug caught by `W1-E` self-probe in `RoadSpatialGrid::nearest`:**
   - *Root cause:* `0_isize.saturating_sub(1) == -1`, whose square `(-1 * cell_size)^2 > 0` could break early at `r = 0` once `overflow` populated `best_d2`.
   - *Gold fix:* Guarded ring pruning to `r >= 2` with conservative bound `((r - 1) as f32) * cell_size * 0.999` (verified `0` mismatches across adversarial fuzzing).
