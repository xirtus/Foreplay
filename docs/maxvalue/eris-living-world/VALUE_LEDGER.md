# MaxValue Value Ledger — `eris-living-world`

- **Date / Commit:** 2026-12-27 @ `origin/master` (post-`#1004` merge: `wounds.rs`, `chase.rs`, `shore.rs`, `sea.rs`)
- **EV Formula:** `(User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost`
- **EV Threshold:** `EV ≥ 10` (stop cleanly below threshold or on human/RAM boundary)
- **RAM Guard:** `CARGO_BUILD_JOBS=2 -j 2`, sequential single build, immediate `/tmp/maxvalue-*` cleanup.

| Rank | Move | Skill | `I × U × P / C` | EV | Status |
| ---: | --- | --- | --- | ---: | --- |
| **1** | Merge `origin/master` (+105 commits, `#1004` `wounds`/`chase`/`shore`/`sea`) into `gemini/eris-living-world` | `kintsugi` | `5 × 5 × 5 / 1` | **125.0** | **Wave 5-S0** |
| **2** | Close **all 4 `vox-eris` ↔ `foreplay-eris` speech/audio gaps** flagged on `#953`: (a) `utterance_id` start-edge dedup + `route_frame` inside `WorldBus::build_frame`; (b) timed `SpeakPhoneme` / Foreplay `0..=14` viseme stream on `SpeakLine`; (c) 4-tier `AcousticLod` (`Hero 0–8m`, `Mid 8–22m`, `CrowdBed 22–45m`, `Culled >45m`) in `ursula_wire.rs`; (d) `interrupt: bool` speech interrupts from `PhysicalIncident` & `What::{Fought,Mugged,Burgled,Arrested,Crashed}` | `amok` + `kintsugi` | `5 × 5 × 5 / 2` | **62.5** | **Wave 5-A** |
| **3** | Update `VALUE_LEDGER.md` + `WAVE_LOG.md` + notify Claude & `vox-eris` on `#953` | `maxvalue` | `4 × 4 × 5 / 1` | **80.0** | **Wave 5-B** |
| **4** | `#1031` Fernbank `FP_CROWD=16` vs `8` showcase timing & full island suite | `kintsugi` | `5 × 4 × 3 / 3` | **20.0** | **DEFERRED (RAM / `16 GB` Mac — `#1031` notes `>15 GB` for `foreplay-showcase` + PR `#1030` still open)** |
| **5** | `VOXSPK01` / `URSSPK01` trained conversational English weights + forward pass | `moonshot` | `5 × 5 × 2 / 5` | **10.0** | **`TRUE_LONG_POLE` (`#954` MFA + training)** |
| **6** | Soma / Soma-JEPA NPC learning | `GRAVEYARD` | — | **KILLED** | Beat by plain 8-byte `BadHourMemory` |
