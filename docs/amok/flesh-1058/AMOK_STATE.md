# AMOK_STATE — Foreplay `#1058` (100-Person Flesh & Cloth <= 2 ms)

| Wave / Slice | Repo / Branch | Status | Headline Verified Result |
|---|---|---|---|
| Wave 1 (`#1084`) | `xirtus/Foreplay` `master` @ `29ca769db` | **MERGED** | Full-vertex GPU `JiggleBatchGpu` (`23.62 ms` p50 TS, `0.083 mm` max err, `7/7` CI) |
| Wave 2 (`#1118`) | `xirtus/Foreplay` `master` @ `db0a8ee58` | **MERGED** | `ModalJiggleBatchGpu` (`0.869 ms` p50 TS, `272.4×` CPU, `9/9` invariants, `6/6` CI) |
| Wave 3 — `S5` | `xirtus/Foreplay` `gemini/flesh-modal-gpu-s5` | **VERIFIED** | Full GPU `Flesh` (`ModalJiggle + top-4 bulge + share[]`), **`0.918 ms` p50 / `1.988 ms` p99 TS** on M5 (`rigid = 0.000000 mm`, 0 P0/P1) |
| Wave 3 — `S6` | `xirtus/savile` **#19** (merged) | **MERGED** | `Tree::refit` + cached body BVH + zero-alloc `Scratch` in `Cloth::step` (GitHub CI `47 s` PASS, zero Mac Cargo) |
| Wave 3 — `S7` | `docs/amok/flesh-1058/review.html` | **BUILT** | Real 36,878-vert displacement heatmap + measured `TIMESTAMP_QUERY` chart |
