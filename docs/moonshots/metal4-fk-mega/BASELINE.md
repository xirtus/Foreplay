# Baseline — Fused Metal 4 `MLP -> Ortho6D -> 22->222 GENNY Skin Palette`

## Target Platform & Hardware
- Host: MacBook Pro (`Mac17,2`), **Apple M5** (10 GPU cores, `MTLGPUFamilyApple10=1`, Metal 4, 16 GB LPDDR5X unified memory, `~153.6 GB/s` theoretical peak bandwidth).
- OS: macOS `27.0.1` (`26A434`), Xcode SDK `MacOSX27.3.sdk`.
- Base commit: `origin/astra/instinct-metal4-stack` (`919421273`, containing `#1150` + `#1185` + `#1155`).
- Measurement conditions: **heavy concurrent multi-agent host contention** (`uptime` load average `24.36–36.99`, `21–25` active `rustc`/bench processes). For honest paired comparison, `bench_instinct_metal4_fk_mega` measures `mlp_only_h` / `mlp_only_f` inside the exact same run alongside separate and fused passes.
  - Note: PR `#1155` `100style_cmu (256)` idle M5 MLP-only was `0.2503 ms` (`f16_out`) / `0.2528 ms` (`f32_out`). Under this session's contention, `bench_instinct_crowd_metal4` measured `0.9200 ms` (`f16_out`) / `0.9495 ms` (`f32_out`), and paired `mlp_only_h` inside `bench_instinct_metal4_fk_mega` measured `0.9208 ms` (`N=10,000`) / `0.1575 ms` (`N=1,024`).

## Real GENNY Skeleton (`foreplay_anatomy::generate_anatomy`)
- Exact bone count: **`222`** bones (verified `parent < i` topological order).
- Exact linked bone count matching `foreplay-motion/src/body.rs::GENNY`: **`32` unique slots** (`14` spine links incl. `sacrum`/`root` slot 0 + `2 × 9 = 18` limb links with `BodyDriver::copy_turns` rest alignment `R_s = W_src * align_s`, including forearm elbow-to-wrist, palm wrist-to-knuckle, and shin knee-to-ankle adjustments). This covers the unconstrained per-bone `copy_turns` + FK stage prior to comfort easing, joint limits, and IK.
- The remaining **`190` bones** (ribs, sternum, hands/fingers, tarsals, metatarsals, toes, skull/mandible/pelvis/scapula/patella/fibula) inherit their nearest linked ancestor's world-from-bind `3×4` affine **bit-identically** (`M_b == M_slot[b]`).
- Topological depths: `depth22 = 6` (`Spine1..Hand`), `depth32 = 13` (`sacrum..skull` / `carpal_proximal`).
- Prior baseline measurements below used `C_s * W_src * C_s^T` before aligning to `BodyDriver::copy_turns` (`W_src * align_s`); re-run `bench_instinct_metal4_fk_mega` on an idle M5 to refresh timings under the corrected retargeting formula.

## Memory & Physics Speed-of-Light Floor

| Output Layout | `N = 1,024` (3D Live Tier) | DRAM Write Floor (`153.6 GB/s`) | `N = 10,000` (Full Crowd) | DRAM Write Floor (`153.6 GB/s`) |
| --- | ---: | ---: | ---: | ---: |
| Intermediate `132 × f32` (W+R) | `1.08 MB` | `0.007 ms` | `10.56 MB` | `0.069 ms` |
| Intermediate `144 × f16` (W+R) | `0.59 MB` | `0.004 ms` | `5.76 MB` | `0.038 ms` |
| `22`-bone Instinct `3×4` affine (`48 B`) | `1.08 MB` | `0.007 ms` | `10.56 MB` | `0.069 ms` |
| **`32`-unique `GENNY` `3×4` + `222 B` LUT** | **`1.57 MB`** | **`0.010 ms`** | **`15.36 MB`** | **`0.100 ms`** |
| Dense `222`-bone `GENNY` `3×4` (`48 B`) | `10.91 MB` | `0.071 ms` | **`106.56 MB`** | **`0.694 ms`** |

> **Physics verdict:** Dense `10,000 × 222 × 48 B = 106.56 MB` **cannot** complete in `<= 0.40 ms` on Apple M5 (`153.6 GB/s` peak -> **`0.694 ms`** write-only floor). Compact `32`-unique `GENNY` + `222 B` `u8` indirection LUT cuts VRAM and DRAM writes by **`6.94×`** (`106.56 MB -> 15.36 MB`, `0.100 ms` floor) while remaining mathematically bit-identical for all `222` bones.

## Separate-Pass Baselines (`bench_instinct_metal4_fk_mega`, `20` warm + `60` timed, `Private` buffers)

| Model | `N` | Variant | `gpu_p50` | `gpu_p99` | `min` | Out MB | IntRW MB | `max_err` | `mean / max deg` | Gate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `100style_cmu (256)` | `1,024` | `base_sep_22` (`hacc`) | `0.2147 ms` | `0.2187 ms` | `0.2123 ms` | `1.08` | `1.08` | `0.01475` | `0.058° / 0.587°` | ERR (`>1e-2`) |
| `100style_cmu (256)` | `1,024` | `base_sep_32u` (`hacc`) | `0.2552 ms` | `0.2581 ms` | `0.2531 ms` | `1.57` | `1.08` | `0.01475` | `0.049° / 0.587°` | ERR (`>1e-2`) |
| `100style_cmu (256)` | `1,024` | `base_sep_222` (`hacc`) | `0.3302 ms` | `0.3363 ms` | `0.3235 ms` | `10.91` | `1.08` | `0.01475` | `0.053° / 0.587°` | ERR (`>1e-2`) |
| `100style_cmu (256)` | `1,024` | `sep_facc_32u` (`facc`) | **`0.2519 ms`** | `0.2571 ms` | `0.2495 ms` | `1.57` | `1.08` | **`0.00862`** | **`0.047° / 0.483°`** | **PASS** |
| `100style_cmu (256)` | `1,024` | `sep_facc_222` (`facc`) | **`0.3271 ms`** | `0.3384 ms` | `0.3189 ms` | `10.91` | `1.08` | **`0.00862`** | **`0.050° / 0.483°`** | **PASS** |
| `100style_cmu (256)` | `10,000` | `base_sep_22` (`hacc`) | `1.3840 ms` | `2.0768 ms` | `1.3683 ms` | `10.56` | `10.56` | `0.01475` | `0.058° / 0.587°` | ERR (`>1e-2`) |
| `100style_cmu (256)` | `10,000` | `base_sep_32u` (`hacc`) | `0.9367 ms` | `1.2335 ms` | `0.7585 ms` | `15.36` | `10.56` | `0.01475` | `0.049° / 0.587°` | ERR (`>1e-2`) |
| `100style_cmu (256)` | `10,000` | `base_sep_222` (`hacc`) | `1.5493 ms` | `1.7620 ms` | `1.3905 ms` | `106.56` | `10.56` | `0.01475` | `0.053° / 0.587°` | ERR (`>1e-2`) |
| `100style_cmu (256)` | `10,000` | `sep_facc_32u` (`facc`) | `0.5375 ms` | `0.7289 ms` | `0.5050 ms` | `15.36` | `10.56` | **`0.00862`** | **`0.047° / 0.483°`** | `>0.40`\* |
| `100style_cmu (256)` | `10,000` | `sep_facc_222` (`facc`) | `1.4846 ms` | `1.6461 ms` | `1.3297 ms` | `106.56` | `10.56` | **`0.00862`** | **`0.050° / 0.483°`** | `>0.40` |
| `v4_master (512)` | `1,024` | `base_sep_32u` (`hacc`) | `0.4315 ms` | `0.7465 ms` | `0.4263 ms` | `1.57` | `1.08` | `0.02195` | `0.104° / 1.648°` | ERR (`>1e-2`) |
| `v4_master (512)` | `1,024` | `base_sep_222` (`hacc`) | `0.5036 ms` | `0.5112 ms` | `0.4944 ms` | `10.91` | `1.08` | `0.02195` | `0.113° / 1.648°` | ERR (`>1e-2`) |
| `v4_master (512)` | `10,000` | `base_sep_32u` (`hacc`) | `1.0131 ms` | `1.1486 ms` | `0.9114 ms` | `15.36` | `10.56` | `0.02195` | `0.104° / 1.648°` | ERR (`>1e-2`) |
| `v4_master (512)` | `10,000` | `base_sep_222` (`hacc`) | `1.9476 ms` | `2.0756 ms` | `1.7586 ms` | `106.56` | `10.56` | `0.02195` | `0.113° / 1.648°` | ERR (`>1e-2`) |

\*Host contention note: load average `24.36–36.99` (`24` concurrent rustc/bench processes). Idle-GPU re-run recommended once host queue clears.
