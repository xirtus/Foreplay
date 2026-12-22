# UE 5.9 MetaSound, AudioGameplayVolume, Iris Netcode & Physical Modeling Synthesis (`PMS` / `Klank`) — Stage A Audit & Stage C Clean-Room Architecture

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Audited Read-Only Reference Sources (zero proprietary code or assets copied):**  
> - UE 5.9 `Metasound` Plugin: `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/Metasound/` (`245M`, `608` `.h`/`.cpp` files under `Source/`)  
> - UE 5.9 `AudioGameplayVolume` Plugin: `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/AudioGameplayVolume/` (`4.3M`, `32` `.h`/`.cpp` files under `Source/`)  
> - UE 5.9 `SignalProcessing` DSP Module: `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/SignalProcessing/Public/DSP/`  
> - UE 5.9 `Iris` Replication Runtime: `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Net/Iris/` (`4.4M`, `359` `.h`/`.cpp` files)  
> - Local `pms-physicalmodelingsynthesis`: `/Users/xmacbookm5/Projects/pms-physicalmodelingsynthesis/` (`145M`)  
> - Local `Klank`: `/Users/xmacbookm5/Projects/Klank/` (`43M`)  
> **Stage C Clean-Room Implementations (`MPL-2.0`):**  
> - Audio / Physical Foley & Sub-Buffer Scheduling: [physical_metasound.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-audio/src/physical_metasound.rs) (exported from [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-audio/src/lib.rs))  
> - Quantized Bitstream, Delta Replication & Spatial Prioritization: [iris_quantized.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-net/src/iris_quantized.rs) (exported from [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-net/src/lib.rs))

---

## 1. Executive Summary & Moonshot Thesis

This audit pairs **next-generation procedural physical audio synthesis** (UE 5.9 `Metasound` sample-accurate trigger graph + `AudioGameplayVolume` acoustic occlusion + `pms-physicalmodelingsynthesis` / `Klank` modal & waveguide DSP) with **next-generation bit-exact delta replication** (UE 5.9 `Iris` bitstream packing, quantized transforms, baseline changemasks, and spatial FOV prioritization).

### Why Zero-Sample Physical Foley Is a Foreplay Engine Moonshot

1. **`<= 128 KiB` Micro-Games & Instant WebGPU Launches:**
   - Pre-recorded `.wav`/`.ogg` sample packs immediately blow past micro-game and instant-load web bundle budgets (even a modest Foley library of footsteps, weapon clangs, glass shatters, rain, wind, and UI hits consumes `10–200 MB`).
   - Physical modeling synthesis replaces `.wav` assets with **0 bytes of audio asset payload**: a compact 8-mode second-order damped resonator bank, Karplus-Strong fractional-delay digital waveguide, stochastic Poisson raindrop bubble synthesizer, pink-noise gust wind model, and geometric occlusion filter require only a few kilobytes of pure Rust DSP code and zero heap allocations per audio block.
2. **Infinite Acoustic Variety for `200 GB` AAA Worlds:**
   - Even `200 GB` AAA titles with `32–64` round-robin `.wav` recordings per surface suffer from perceptible "machine-gunning" and lack continuous physical coupling to impact velocity, object mass/scale, strike sharpness, string pick position, or diffraction geometry.
   - Modal resonator banks + digital waveguides synthesize **continuously parameterized, unrepeatable Foley**: soft footsteps vs. heavy impacts scale high-mode transient hardness smoothly; small shards vs. large structural beams scale modal frequencies inversely by size; rain, wind, and obstacle edge diffraction adapt sample-accurately in real time without pre-baked variations.
3. **Sub-Buffer Precision + Iris Bandwidth Scaling:**
   - Paired with UE 5.9 `Metasound::FTrigger`-style sub-buffer trigger offsets, rapid automatic gunfire, `240 BPM` rhythm hits, and multi-shard glass fractures never quantize to coarse `10–20 ms` game frames.
   - On the network side, `Iris`-style bitpacking (`1..=32` bits), `48`-bit smallest-three quaternions, bounded fixed-point positions, dirty-field delta baselines, and FOV/starvation prioritization compress per-entity transform sync down from `62+` bytes to single-digit byte deltas—allowing high-action entities to stream at `60–120 Hz` while 1,000+ background actors gracefully trickle within strict byte-per-tick budgets.

---

## 2. Stage A Audit: UE 5.9 `Metasound`, `AudioGameplayVolume` & `SignalProcessing`

### 2.1 Audited UE 5.9 Audio Architecture

| UE 5.9 Module / Plugin | Inspected Source Paths & Key Symbols | Core Mechanism Audited |
|---|---|---|
| **`MetasoundGraphCore`** | `MetasoundOperatorSettings.h` (`FOperatorSettings`), `MetasoundAudioBuffer.h` (`FAudioBuffer`), `MetasoundExecutableOperator.h` (`TExecutableOperator`, `TExecutableDataType`) | Fixed SIMD-aligned block sizes (`GetNumFramesPerBlock()`, `GetSampleRate()`), pre-allocated `FAudioBuffer` slices (`Audio::FAlignedFloatBuffer`) that never resize at runtime, and stateless/resettable operator execution (`Execute()`, `Reset()`, `PostExecute()`). |
| **`MetasoundFrontend`** | `MetasoundTrigger.h`, `Private/MetasoundTrigger.cpp` (`FTrigger`) | Sample-accurate trigger container storing sorted block-relative frame offsets (`TriggeredFrames`), tracking `LastTriggerIndexInBlock`, advancing across blocks (`AdvanceBlock()`, `Advance()`), and segmenting DSP loops via `ExecuteBlock(InPreTrigger, InOnTrigger)` / `ExecuteFrames(StartFrame, EndFrame)`. |
| **`MetasoundStandardNodes`** | `MetasoundTriggerCompareNode.h` (`TTriggerCompareNodeOperator`), `Private/MetasoundTriggerRepeatNode.cpp` (`FTriggerRepeatOperator`) | Fractional sample accumulator (`SampleCounter += PeriodInSamples`, `StartOffset = RoundToInt32(SampleCounter)`) emitting sub-block triggers via `TriggerOut->TriggerFrame(StartOffset)` and subtracting `BlockSize` at block boundaries to remain phase-locked across buffers. |
| **`MetasoundGenerator`** | `MetasoundGenerator.h` (`FMetasoundGeneratorData`, `FParameterSetter`, `FParameterPackSetter`, `FOperatorPoolEntryID`) | Thread-safe parameter handoff (`TSet`/`TSortedMap` setters, SPSC/MPSC queues) feeding audio-thread operator execution without blocking or allocating in the render callback. |
| **`AudioGameplayVolume`** | `Public/AudioGameplayVolumeSubsystem.h` (`UAudioGameplayVolumeSubsystem`, `FAudioGameplayActiveSoundInfo`), `Public/FilterVolumeComponent.h` & `Private/FilterVolumeComponent.cpp` (`UFilterVolumeComponent`, `FProxyMutator_Filter`) | Audio-thread proxy mutators decoupling gameplay volumes from DSP execution: `FProxyMutator_Filter` propagates `ExteriorLPF`, `ExteriorLPFTime`, `InteriorLPF`, and `InteriorLPFTime` onto `FInteriorSettings` and `FAudioProxyActiveSoundParams` for smooth real-time occlusion filtering. |
| **`SignalProcessing`** | `Public/DSP/AllPassFractionalDelay.h` (`Audio::FAllPassFractionalDelay`), `BiQuadFilter.h`, `Delay.h`, `BufferOnePoleLPF.h`, `FeedbackDelayNetwork.h`, `EarlyReflectionsFast.h`, `LateReflectionsFast.h` | 1st-order allpass fractional delay (`Z1`, `Coefficients`, `IntegerDelays`, `FractionalDelays`), SIMD-aligned delay lines, and low-pass/biquad building blocks used inside UE's audio mixer and MetaSound nodes. |

### 2.2 Stage A Audit: Local `pms-physicalmodelingsynthesis` & `Klank` Physical DSP

Inspecting `/Users/xmacbookm5/Projects/pms-physicalmodelingsynthesis/` and `/Users/xmacbookm5/Projects/Klank/` confirms the clean-room numerical foundations required for stable, sample-rate-invariant physical synthesis in Rust:

1. **Modal Body & Percussion Resonators (`pms-strings/src/body.rs::ModalBody`, `Klank/src/klank.rs`):**
   - Parallel banks of 2nd-order resonant filters parameterized by modal frequencies $f_k$, quality factors $Q_k$ (or exponential pole radii $r_k$), and gains $a_k$, scaled inversely with physical size (`scale`) and dynamically brightness-modulated by strike energy/velocity.
   - `Klank` demonstrates zero-allocation, zero-asset synthesis of metallic bells, wood blocks, membranes, and shells using coupled modal resonators combined with short impulse + noise exciters.
2. **Digital Waveguide Strings & Exact Phase-Delay Tuning (`pms-dsp/src/delay.rs`, `pms-strings/src/string.rs`, `Klank/src/dsp.rs`):**
   - Power-of-two ring-buffered `DelayLine` with bitwise mask wrapping (`idx & mask`).
   - First-order Thiran allpass fractional delay:
     $$H_{\text{ap}}(z) = \frac{a + z^{-1}}{1 + a z^{-1}}, \quad a = \frac{1 - d}{1 + d}$$
     (and exact phase-matching trigonometric tuning at $\omega_0 = 2\pi f_0 / f_s$) compensating for the fractional remainder after subtracting integer ring delay and loop lowpass phase delay (`OnePole::phase_delay` via $\operatorname{atan2}(\alpha \sin \omega_0, 1 - \alpha \cos \omega_0) / \omega_0$).
   - Pick-position comb filtering (`x[n] - x[n - N_pick]`) suppresses harmonics at integer multiples of $1 / p$, imparting realistic pluck timbre (bridge-bright vs. warm neck pluck).

---

## 3. Stage A Audit: UE 5.9 `Iris` Replication Core

In UE 5.9, `Iris` lives under `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Net/Iris/` (`359` source files) and replaces legacy `UNetDriver` / `FBitWriter` property reflection with a flat, quantized, delta-compressed replication pipeline:

| UE 5.9 `Iris` Component | Inspected Headers & Implementations | Clean-Room Takeaways for `foreplay-net` |
|---|---|---|
| **Bit-Level Stream I/O** | `Public/Iris/Serialization/NetBitStreamWriter.h` (`FNetBitStreamWriter`), `NetBitStreamReader.h` (`FNetBitStreamReader`), `NetBitStreamUtil.h` (`FNetBitStreamWriteScope`, `FNetBitStreamRollbackScope`, `WritePackedUint64`), `Private/.../NetBitStreamWriter.cpp` | Arbitrary `1..=32`-bit packing/unpacking (`WriteBits` / `ReadBits`), overflow tracking (`IsOverflown()`, `GetBitsLeft()`), and rollback-safe sub-byte stream positioning without byte-padding waste. |
| **Quaternion Quantization** | `Public/Iris/Serialization/QuatNetSerializers.h` & `Private/.../QuatNetSerializers.cpp` (`FUnitQuatNetSerializerBase`, `FUnitQuatNetSerializer`, `FUnitQuat4fNetSerializer`) | Enforces unit-length normalization and sign consistency before quantization (`IsEqual` compares quantized representations to prevent sub-LSB churn). UE's `FUnitQuatNetSerializer` strips IEEE float exponents (`[1.0, 2.0)` rebasing) into 7-bit sign/zero flags + up to $3 \times 23$ significand bits (`7..76` bits). Foreplay adopts fixed **48-bit smallest-three packing** (`2`-bit largest component index + $3 \times 15$-bit signed components + `1` reserved flag bit = `6` bytes vs. `16` bytes raw `f32x4`, `< 1.5e-4` rad geodesic error / `< 7.5e-5` rad half-angle). |
| **Bounded Vector Quantization** | `Public/Iris/Serialization/PackedVectorNetSerializers.h` & `Private/.../PackedVectorNetSerializers.cpp` (`FPackedVectorNetSerializerBase`, `FVectorNetQuantize{,10,100,Normal}NetSerializer`) | Quantizes world coordinates to configurable fixed-point precision (`1`, `0.1`, `0.01`, or custom millimeter/centimeter bounds), transmitting only `XYZDiffersMask` components during delta serialization (`SerializeDelta` / `DeserializeDelta`). |
| **Delta Compression & Baselines** | `Private/Iris/ReplicationSystem/DeltaCompression/DeltaCompressionBaselineManager.h` (`FDeltaCompressionBaselineManager`, `MaxBaselineCount = 2`, `CreateBaseline`, `LostBaseline`, `GetBaseline`, `ChangeMaskStorageType`) | Tracks per-connection ACKed baseline snapshots and per-field changemask bits so unchanged fields emit zero payload bits—only a compact header changemask is sent when idle. |
| **Spatial & FOV Prioritization** | `Public/Iris/ReplicationSystem/Prioritization/NetObjectPrioritizer.h` (`UNetObjectPrioritizer`, `FNetObjectPrioritizationParams`), `FieldOfViewNetObjectPrioritizer.h` & `Private/.../FieldOfViewNetObjectPrioritizer.cpp` (`UFieldOfViewNetObjectPrioritizer`) | Evaluates inner/outer distance spheres, camera view-direction cone dot-product falloff, and outside fallback priority across batches of replicated actors, accumulating priority over ticks until sent so distant/rear entities never permanently starve under strict per-tick byte budgets. |

---

## 4. Stage C Clean-Room Design in Foreplay (`MPL-2.0`)

### 4.1 `foreplay-audio::physical_metasound` (`crates/foreplay-audio/src/physical_metasound.rs`)

Built with zero `unsafe`, zero heap allocations on per-block hot paths after setup, and full `Debug`/`Clone` compliance:

1. **`SurfaceMaterialModalPreset` & `ModalResonatorBank`:**
   - 6 calibrated physical surface/object presets (`TemperedSteel`, `HollowWood`, `ShatteredGlass`, `WetConcrete`, `CeramicTile`, `CarbonFiberBoard`), each specifying 8 modal frequency ratios, per-mode $Q$ / damping factors, modal amplitudes, base fundamental Hz, and material hardness.
   - Implements the 2nd-order damped modal resonator recurrence:
     $$y_k[n] = 2 r_k \cos(\omega_k) y_k[n-1] - r_k^2 y_k[n-2] + a_k x[n]$$
     driven by a hardness-shaped transient pulse whose duration and upper-mode tilt scale continuously with `strike_velocity` ($0.0\text{..}1.0$) and `size_scale` (inversely scaling pitch by object mass/dimension).
   - Output is softly bounded inside `[-1.0, 1.0]` with `energy()` and `is_silent()` introspection.
2. **`WaveguideStringVoice`:**
   - Pre-allocated power-of-two ring-buffered fractional delay line (`read`/`write` in `f64` loop precision for pitch stability, `f32` audio output), 1-pole loop damping lowpass filter, 1st-order allpass fractional delay tuned at exact fundamental phase delay $\omega_0 = 2\pi f_0 / f_s$, DC blocker, and pick-position comb filter (`pick_position` in `0.05..=0.95`).
   - Synthesizes taut steel cables, bowstrings, plucked harp/guitar cues, and sci-fi laser twangs deterministically with zero `.wav` assets.
3. **`ProceduralAtmosphereFoley` & `AcousticOcclusionState`:**
   - Deterministic XorShift64-seeded stochastic Poisson raindrop bubble/droplet generator (Minnaert upward-chirping resonant water droplets) + filtered rain bed + 3-pole Paul-Kellet pink-noise gusting wind + resonant bandpass whistling formant + engine/turbulence rumble layer.
   - `AcousticOcclusionState` + `compute_acoustic_occlusion_cutoff_hz()` implements UTD-inspired edge-diffraction angle/detour attenuation, multi-wall transmission loss, and portal openness (`0.0..=1.0`), monotonically reducing cutoff frequency and direct gain via a real-time one-pole LPF processor.
4. **`MetaSoundTriggerScheduler`:**
   - Pre-allocated sample-accurate event queue scheduling triggers at exact `sample_offset_in_block` indices (and cross-block `samples_until_trigger` horizons), executing block slices `[start..end)` cleanly around every sub-buffer trigger so rapid gunfire, `240 BPM` rhythms, and multi-shard glass shatter cascades exhibit zero frame-rate quantization jitter.

### 4.2 `foreplay-net::iris_quantized` (`crates/foreplay-net/src/iris_quantized.rs`)

Built with zero `unsafe`, explicit error handling (`IrisNetError`), and deterministic roundtrips:

1. **`BitPackWriter` & `BitPackReader`:**
   - Arbitrary `1..=32`-bit unsigned and signed two's-complement bit packing/unpacking, booleans, `u64` / variable-length integers, bit cursor queries, and strict bounds/overflow validation.
2. **`pack_quat_smallest_three_48`, `unpack_quat_smallest_three_48`, & `QuantizedVec3Bounds`:**
   - Exact 48-bit (6-byte) smallest-three quaternion codec (`2`-bit largest index + $3 \times 15$-bit centered symmetric components + `1`-bit flag) handling double-cover sign normalization and rejecting degenerate/non-finite inputs, achieving `< 1.5e-4` rad worst-case 3D rotation angle error (`< 2e-4` rad bound).
   - `QuantizedVec3Bounds` derives minimal bit widths per axis (`1..=32`) from `(min, max, precision)` for millimeter/centimeter bounded world coordinates.
3. **`ReplicatedTransformState`, `IrisSpatialPrioritizer`, `encode_delta_packet`, & `decode_delta_packet`:**
   - Quantized baseline comparison emits a compact 5-bit header (`has_baseline` + 4-bit field changemask: position, rotation, velocity, flags) plus entity ID and only changed fields—so unchanged baselines encode in header-only form.
   - `IrisSpatialPrioritizer` scores `1,000+` entities by inner/outer sphere radii, camera cone dot product, velocity delta magnitude, and linear starvation age (`ticks_since_last_sent`) to pack the highest-value updates inside strict byte-per-tick budgets without starving distant background actors.
