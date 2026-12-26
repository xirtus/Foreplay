# Soma-JEPA × RaysHouse × MatSynth × GCF-RCS × Polyamour — Unified Moonshot Blueprint

> **Mode:** ENGINE R&D (`/moonshot`, `MPL-2.0` runtime crates, zero new `unsafe`)  
> **Repos Synthesized:** `xirtus/soma` (v2 & `#70`), `ursula`, `pms-education/tools/jepa_opt` (`moan-vox`), `pms-physicalmodelingsynthesis`, `fp-engine` (`foreplay-render::rays_house`, `MatSynth`, `GCF-RCS`, `RelightableCausalSplat48`, `Polyamour`)  
> **Target:** Replace 90–98% of brute-force ray/path-tracing work with a single `16 KiB` workgroup-resident **Soma-JEPA Causal Field** that unifies optical transport, radiative moisture/thermal coupling, mechanical grip/rutting, acoustic modal damping, and relightable Gaussian splats.

---

## 1. The Thesis: Why Modern Ray & Path Tracers Hit a Wall

Modern real-time ray/path tracers (commercial engines' hardware-RT GI and many-light systems, ReSTIR PT, neural radiance caches) still spend 80–95% of every frame re-tracing coherent light transport through BVHs in VRAM and running separate, disconnected subsystems for materials, weather/wetness, fire/combustion, physics friction, and acoustics.

By combining breakthroughs from **Soma v2**, **Ursula / Vox / PMS**, and **Foreplay's live GPU GCF-RCS + MatSynth + Polyamour stack**, we turn the lighting cache into a **unified causal world model** that fits 100% inside a single `16 KiB` WebGPU `var<workgroup>` tile:

```mermaid
flowchart LR
    P["Polyamour SopDag / PolyCop\n(Procedural Height, Normal, UV)"] --> M["MatSynth + GCF-RCS\nWorldFieldCell32 (32 B)\nResponseCardGpu128 (128 B)"]
    M --> L["SomaJepaCausalLobe16K\n(8,192 x f16 in 16 KiB var<workgroup>)\n+ .handbook Hard Occlusion (0 leaks)"]
    L --> H["Hopfield / Symplectic Clean-Up\n+ Modal Cavity GI Eigenmodes\n+ 16 B ProtoJepaLightRig SLERP"]
    H --> G["Welford + Epps-Pulley SIGReg\nCausal JEPA Surprise Gate\n(<= 10% pixels fire real RT/PT)"]
    G --> Z["Hadamard-8 ZO Fast-Weights\n+ Silent-DOF Null-Space Sleep\n(< 1 ms FNV-1a Epoch Rollback)"]
    H --> C["WGSL Causal Field Step\nIrradiance -> Drying -> Friction mu\n-> Acoustic Q_damp -> Combustion Lights"]
    C --> S["RelightableCausalSplat48 (48 B)\n+ RaysHouse LightTree Injection"]
    S --> M
```

---

## 2. Cross-Repo Transfers Integrated

### From `xirtus/soma` (v2 & `#70`)
1. **Epps–Pulley Sketched `SIGReg` (`jepa_rollout.py`)**: $O(BDK)$ characteristic-function isotropic Gaussian regularizer over random unit-sphere slices — eliminates the slow EMA target encoder and guarantees well-conditioned L2/Mahalanobis latent distances.
2. **Welford Epistemic Surprise (`critic.py`)**: Streaming online mean/variance z-score gating so only truly novel/disoccluded pixels fire fallback RT/PT rays.
3. **Iterative Cross-Talk Cancellation (`_refine_bucket`) + Modern Hopfield Clean-Up (`query_settled`) + Damped Symplectic Stormer–Verlet Settler (`symplectic_egm.py`)**: Eliminates holographic hash interference in `1–2` deterministic steps with energy-bounded settling.
4. **Zero-Step `ProtoJepaHyperNet` (`16 B` light-rig coordinates) + SLERP Superposition**: Instant 0-frame lighting/atmosphere adaptation (e.g. storm cloud / time-of-day / torch ignition) without retraining or VRAM spikes.
5. **Zero-Backprop Hadamard-8 Zeroth-Order (ZO) Fast-Weights (`M6_r003`)**: Forward-only 8-point Walsh–Hadamard perturbation achieving `86.4%` of AdamW with `0` backward passes, safe inside live render loops.
6. **Silent-DOF Null-Space Sleep Folding (`M3_r002`, `-18.05%` self-healing error)**: Projects new engram updates orthogonal to the top-`k` protected Jacobian/feature subspace of converged rooms so fixing one caustic or doorway never regresses already-converged regions, pinned by FNV-1a manifest with `< 1 ms` atomic rollback.

### From `ursula`, `vox` (`pms-education/tools/jepa_opt`), and `pms-physicalmodelingsynthesis`
7. **Zero-Runtime-Byte Negative-Space Supervision (`InterHarmonicVoidLoss` → `ShadowVoidLoss` `E_sv`)**: Masks direct specular/sun peaks and penalizes log-radiance L1, spatial flatness, and multi-scale tilt inside indirect shadow troughs — catching energy-starved "vacuum voids" and dark-valley firefly "white hiss" that PSNR/L1 miss, at **0 B / 0 FLOPs** runtime cost.
8. **Pure-Rust `Soma-Rays-JEPA` Temporal-Surprise Microscope + J0 Falsification Controls**: 4-frame causal residual predictor (`z_{t-3:t} -> z_hat_{t+1}`) with built-in scientific controls (`full` vs `l1_only` vs `shuffled_frames` vs `untrained_random`) so every improvement is falsifiable.
9. **Parallel Modal Cavity Resonator Bank (`ModalBody` + unit-energy IR normalization → `ModalCavityGiBank`)**: Splits indoor/enclosed multi-bounce GI into exact 1–2 bounce direct/specular + a compact bank of cavity transport eigenmodes scaled by room volume & albedo $Q$-factor + unit-energy diffuse tail — instant noise-free infinite-bounce color bleeding without tracing 8+ bounces.

### From `fp-engine` (`MatSynth` + `GCF-RCS` + `RelightableCausalSplat48` + `Polyamour`)
10. **Closed-Loop Multi-Physics Causal Field**:
    - `Polyamour` procedural terrain/coupon geometry generates world height, normal, and curvature.
    - `SomaJepaCausalLobe16K` (`16 KiB` `f16x2` packed lobe + `.handbook` hard occluders) supplies O(1) visibility + GI irradiance + modal cavity bounce.
    - Live Apple M5 Metal WGSL compute kernel (`WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP`) couples that irradiance directly into `WorldFieldCell32` & `ResponseCardGpu128`:
      - Sunlit tiles dry monotonically (`wetness ↓`), raising mechanical tire/foot grip (`friction_mu ↑`) and shifting acoustic modal damping (`q_damp ↓`, crisper dry surface resonance).
      - Shaded `.handbook`-occluded tiles stay wet (`0.0` light leak, lower `friction_mu`, higher `q_damp`).
      - High-temperature fuel tiles ignite and inject dynamic `RaysHouseLight` combustion emitters back into `LightTree` and `RelightableCausalSplat48` (`48 B` relightable splats) on the very next frame.

---

## 3. Verification & Pre-Registered Falsification Gates

| Gate | Environment | Metric | Pass Criterion |
|---|---|---|---|
| **M5-1 (Lobe + Hopfield + .handbook)** | Local Apple M5 Metal (`--release`) | `16 KiB` `f16x2` recall RMSE, `.handbook` leak | `rmse < 0.05`, `.handbook` leak `== 0.0` |
| **M5-2 (Epps–Pulley SIGReg + Welford + J0)** | Local Apple M5 Metal (`--release`) | Steady-state fallback ray rate & J0 separation | Fallback rays `<= 10%`, `shuffled > 2x full` surprise |
| **M5-3 (Hadamard-8 ZO + Null-Space Sleep)** | Local Apple M5 Metal (`--release`) | Core-room retention & rollback latency | Core drift `< 0.02`, rollback `< 1000 µs` |
| **M5-4 (60-Frame Closed-Loop GPU Proof)** | Local Apple M5 Metal (`--release`) | `Polyamour -> SomaJepa -> GCF-RCS -> RelightableSplat48 -> LightTree` | Monotonic drying, `friction_mu ↑`, `q_damp ↓`, combustion light spawn, CPU/GPU parity |
| **Colab-A/B/C (`xirtus/soma#70`)** | Colab T4 (`<= 300s`, `AUTO_UNASSIGN=True`) | Equal-byte MLP/hash-grid vs `SomaJepaCausalLobe16K` + `SIGReg` + `Hadamard-8 ZO` + `Null-Space Sleep` | Pre-registered `KEEP`/`KILL` thresholds on held-out rooms & dynamic light rigs |
