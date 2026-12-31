# AMOK State: `eris-society-convergence` (Wave 2)

- **Worktree:** `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay-work/wt-society-wave2` (branch `gemini/eris-society-convergence-amok`, base `origin/master` `5c2a39314`).
- **Critical Path:** `S0 -> {W2-A || W2-B || W2-C || W2-D || W2-E} -> Single Locked --release Build/Test + Fresh GAP_AUDITOR -> review.html -> PR`

## Frozen Shared Contracts (S0)

### 1. `W2-A` Public Signatures (used by `society/mod.rs` and `W2-D`)
- `#[derive(Clone, Copy, Debug, Default, PartialEq)] #[repr(C)] pub struct CrowdAcousticProfile`:
  - `pub total_people: u32`
  - `pub happy: f32` (`0.0..=1.0`, matches `foreplay-audio::CrowdMoodHistogram::happy`)
  - `pub angry: f32` (`0.0..=1.0`, matches `angry`)
  - `pub panic: f32` (`0.0..=1.0`, matches `panic`)
  - `pub mourn: f32` (`0.0..=1.0`, matches `mourn`)
  - `pub density: f32` (`0.0..=1.0`, matches `density`)
  - `pub distance_m: f32` (`0.0..=2000.0`, matches `distance_m`)
  - `pub ambient_db_spl: f32` (closed-loop ambient floor in `DEFAULT_AMBIENT_DB..=82.0`)
  - `const _: () = assert!(std::mem::size_of::<CrowdAcousticProfile>() == 32);`
- `pub fn town_crowd_acoustic_profile(dual: &DualCultureField, mean_congestion: f32, barge_in_count: u32, total_people: u32, distance_m: f32) -> CrowdAcousticProfile`
- On `AcousticBroadcast`:
  - `pub const fn db_spl_1m(&self) -> f32` (maps `0=>WHISPER_DB_SPL`, `1=>CONVERSATION_DB_SPL`, `2=>SHOUT_DB_SPL`, `3=>SUNG_DB_SPL`, `_=>CONVERSATION_DB_SPL`)
  - `pub fn effective_range_m(&self, occluded: bool, crowd_ambient_db: f32) -> f32` (delegates to `crate::acoustic::hearing_range_m`)
  - `pub fn audibility_at(&self, distance_m: f32, occluded: bool, crowd_ambient_db: f32) -> f32` (delegates to `crate::acoustic::audibility`)
  - `pub fn alerts_listener_at(&self, distance_m: f32, occluded: bool, crowd_ambient_db: f32) -> bool` (`>= ALERT_AUDIBILITY_THRESHOLD`)
- On `AcousticRing`:
  - `pub fn filter_audible(&self, distance_m: f32, occluded: bool, crowd_ambient_db: f32, out: &mut AcousticRing) -> usize` (zero-alloc copy of audible packets with `audibility >= ALERT_AUDIBILITY_THRESHOLD`)

### 2. `W2-D` Frozen C-ABI v3 Additions (21 existing v1+v2 symbols UNCHANGED + 5 new v3 = 26 total)
- `eris_cartridge_dual_culture_for_town(ptr: *const ErisCityCartridge, town: u16, out_channels: *mut f32) -> i32` (writes 8 `f32` lanes via `write_unaligned`; returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_TOWN`, `ERIS_ERR_PANIC`)
- `eris_dual_culture_eval_5(channels: *const f32, profile: *const f32) -> f32` (`read_unaligned`, allows overlap/unaligned, returns `0.0` on null)
- `eris_dual_culture_eval_traits(channels: *const f32, skepticism: u8, social: u8, status: u8, impulsive: u8) -> f32` (`read_unaligned`, returns `0.0` on null)
- `eris_cartridge_town_ambient_db(ptr: *const ErisCityCartridge, town: u16, total_people: u32, distance_m: f32, out_ambient_db: *mut f32) -> i32` (rejects non-finite `distance_m` with `ERIS_ERR_INVALID_VALUE`, writes `SocietyState::town_acoustic_profile(...).ambient_db_spl`)
- `eris_cartridge_barge_in_count(ptr: *const ErisCityCartridge, town: u16, out_count: *mut u32) -> i32`

### 3. `W2-C` Public Signatures (re-exported by `society/mod.rs`)
- `pub struct QuarterSocietySnapshot`
- `pub struct CitySocietyBridge`

### 4. `W2-E` Public Signatures (re-exported by `society/mod.rs`)
- `pub struct ConvergenceScorecard`
