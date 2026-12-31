# Gap Ledger — `starlight-kotor` (FINAL: 0 OPEN P0 / 0 OPEN P1 / 0 OPEN P2)

| ID | Sev | Status | Description | Close Proof |
|---|---|---|---|---|
| G1 | P1 | **CLOSED** | `project.foreplay` only indexed 7/19 `.fscn` scenes | Indexed 19/19 scenes + `all_19_project_foreplay_scenes_exist_on_disk_and_parse_losslessly` |
| G2 | P1 | **CLOSED** | `main.rs` unwired from campaign/Harmonix/Sisko/SharedAnim + `let _ =` | `--playthrough` exercises full 17-world stack; 0 `let _ =` |
| G3 | P1 | **CLOSED** | `vibe.rs` polarity (±50) vs archetype (±35) mismatch | Unified `VIBE_POLARITY_THRESHOLD = 50` + ±35/±49/±50 tests |
| G4 | P1 | **CLOSED** | `build_party_skills()` covered only 6/14 companions | All 14/14 populated + `companions.2da.tsv` coverage test |
| G5 | P1 | **CLOSED** | 4 `.unwrap()` calls in `shared_anim.rs` `.fipack` parser | Checked `read_u32_le()` + exhaustive truncation/overflow test (0 `.unwrap()` in prod) |
| G6 | P1 | **CLOSED** | `wgpu`/`image`/`pollster`/`bytemuck` in `[dependencies]` | Moved to `[dev-dependencies]`; `cargo tree -e normal` = `ZERO_WGPU_OK` |
| G7 | P1 | **CLOSED** | `runtime_bridge.rs` missing `assets/` prefix; stale `MESHY_PLAN.md` | Aligned `res://assets/...` paths; `MESHY_PLAN.md` updated to 65 cr spent |
| G8 | P2 | **CLOSED** | Unwarmed bench without `black_box` or variance | Warmed `black_box` min/p50/p99 (`159,352 ticks/s`, `104 ms` 17-world cook, `876 us` SaveV3) |
| G9 | P2 | **CLOSED** | T-pose renders, Shot 06 name, missing Helios Dust & OBJ | `SharedAnimRuntime` idle skinning on Bramble & Dobrai, renamed Shot 06, added Shot 07, exported 1.01 MiB OBJ |
| G10 | P2 | **CLOSED** | Unbounded `SiskoHitDeliveryGate`, test `let _ =`, raw GLBs | 4096-cap FIFO eviction (10k test), 0 test `let _ =`, `.gitignore` added |
