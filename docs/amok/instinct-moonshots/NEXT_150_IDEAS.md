# NEXT_150_IDEAS — Beyond Wave 12 & M1–M5

1. **Per-Style Sub-Trees for `Slab256Index`:** Partition 256+ clips into 8–16 semantic trees so sparse queries hit `p99 < 8 µs` without empty-subtree DFS wander.
2. **GPU `var<workgroup>` `FPINST03` (`fp16` / `i8`) Crowd Compute Pass:** Reuse `#1133`'s PixSoma fused WGSL pattern inside `foreplay-render` for `< 0.25 ms` 10k-agent inference.
3. **Wire `SpeculativeScheduler` directly into `foreplay-showcase` Crowd Loop:** Immediately eliminate `5.46×` `p99` frame-time spikes (`205.9 → 37.7 µs`) across 256+ NPCs.
4. **Suite 5 QAT + Whole-Subject Holdout (`#1050` `shake.py`):** Quantization-aware `i8` + `fp16` training on Colab T4 to eliminate `M1` `512`-wide PTQ outliers.
5. **NEON `sdot`/`vqtbl1q` Feature Flag (non-default, separate crate):** Keep `foreplay-motion` strictly `#![forbid(unsafe_code)]`, benchmark `i8` dot throughput vs `f32` on Apple M5 / RTX 3070 hosts.
