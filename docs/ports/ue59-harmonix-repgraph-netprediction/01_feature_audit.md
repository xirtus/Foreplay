# UE 5.9 `Harmonix`, `AudioGameplayVolume`, `ReplicationGraph` & `NetworkPrediction` — Stage A Audit & Stage C Clean-Room Architecture

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Audited Read-Only Reference Sources (zero proprietary code or assets copied):**  
> - UE 5.9 `Harmonix` Plugin (`HarmonixMidi`, `HarmonixMetasound`, `HarmonixDsp`): `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/Harmonix/Source/`  
> - UE 5.9 `AudioGameplayVolume` Plugin: `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/AudioGameplayVolume/Source/`  
> - UE 5.9 `ReplicationGraph` Plugin: `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/ReplicationGraph/Source/`  
> - UE 5.9 `NetworkPrediction` Plugin: `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/NetworkPrediction/Source/`  
> **Roadmap Items Covered:** `#071–#076` (Audio & Interactive Rhythm/Spatial Acoustics) and `#081–#083` (Spatial Replication Scalability & Fixed-Tick Rewind Netcode)  
> **Stage C Clean-Room Implementations (`MPL-2.0`):**  
> - Variable-Tempo SongMap, Rhythm Judge & Spatial Room/Portal Volumes: [harmonix_gameplay_volumes.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-audio/src/harmonix_gameplay_volumes.rs) (exported from [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-audio/src/lib.rs))  
> - 2D Spatial Dormancy Replication Grid & Generic Rewind Prediction Buffer: [repgraph_netprediction.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-net/src/repgraph_netprediction.rs) (exported from [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-net/src/lib.rs))

---

## 1. Executive Summary & Roadmap Coverage (`#071–#076`, `#081–#083`)

This audit complements [ue59-metasound-iris-and-pms/01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/ue59-metasound-iris-and-pms/01_feature_audit.md) by completing the remaining UE 5.9 audio-musical-spatial and replication-prediction subsystems under strict `MPL-2.0` licensing:

| Roadmap ID | UE 5.9 Reference Subsystem | Foreplay Crate & Module (`MPL-2.0`) | Clean-Room Capability |
|---|---|---|---|
| `#071` | `MetasoundStandardNodes` + `HarmonixDsp` | `foreplay-audio::physical_metasound` & `harmonix_gameplay_volumes` | Sub-buffer sample-accurate trigger execution & quantized transport alignment. |
| `#072` | `HarmonixMidi` (`FTempoMap`, `FBarMap`, `FSongMaps`) | `foreplay-audio::harmonix_gameplay_volumes` | `960 PPQ` conductor track supporting step changes + analytical closed-form BPM ramps and arbitrary meters (`4/4`, `3/4`, `7/8`), with bidirectional `audio_sample <-> microseconds <-> midi_tick <-> BarBeatTick`. |
| `#073` | `HarmonixMetasound` (`FMidiClock`, `MidiQuantizeTriggerNode`) | `foreplay-audio::harmonix_gameplay_volumes` + `imuse` | Sample-accurate beat/sixteenth/bar stinger launch scheduling (`next_quantized_launch_sample`) and latency-calibrated rhythm input hit-window judgment (`judge_rhythm_input`). |
| `#074` | `AudioGameplayVolume` (`UAudioGameplayVolumeSubsystem`, `UFilterVolumeComponent`, `UAttenuationVolumeComponent`, `UReverbVolumeComponent`) | `foreplay-audio::harmonix_gameplay_volumes` | Nested priority-sorted room AABBs/OBBs + doorway portal openness (`0.0..=1.0`) crossfading exterior LPF, exterior gain, and interior reverb wet-mix (`evaluate_listener_room_acoustics`). |
| `#075` | `AudioModulation` / `FProxyVolumeMutator` Interpolation | `foreplay-audio::harmonix_gameplay_volumes` & `imuse` | Exponential time-constant parameter smoothing (`AcousticRoomSmoother`) and intensity-driven bus/stem ducking without zipper noise. |
| `#076` | `AudioInsights` / `FMidiSongPos` Diagnostics | `foreplay-audio::harmonix_gameplay_volumes` & `procedural_synth` | Deterministic timing offset reporting (`RhythmHitJudgment` signed ms offset) and frame-accurate room/portal diagnostic snapshots. |
| `#081` | `Iris` Quantized Replication Core | `foreplay-net::iris_quantized` | Bitstream `1..=32`-bit packing, 48-bit smallest-three quaternions, baseline changemask deltas, and FOV prioritization. |
| `#082` | `ReplicationGraph` (`UReplicationGraphNode_GridSpatialization2D`, `AlwaysRelevant`, `DormancyNode`, `TearOff_ForConnection`) | `foreplay-net::repgraph_netprediction` | $O(k)$ 2D spatial cell bucketing, zero-CPU-scan `SpatialDormant` registry woken only on `flush_dormancy`, `AlwaysRelevant` channel, and once-per-client `TearOff` delivery (`ReplicationGraphGrid2D`). |
| `#083` | `NetworkPrediction` (`UNetworkPredictionWorldManager`, `TNetworkPredictionBuffer`, `TFixedRollbackService`, `TFixedSmoothingService`) | `foreplay-net::repgraph_netprediction` | Power-of-two generic fixed-tick prediction ring buffer (`NetworkPredictionBuffer<S, I>`), tolerance-gated replay over `(server_tick + 1)..=latest_predicted_tick`, and exponential visual error decay. |

---

## 2. Stage A Audit: UE 5.9 `Harmonix` (`HarmonixMidi` & `HarmonixMetasound`)

### 2.1 Inspected UE 5.9 Headers & Implementations

| UE 5.9 Class / Struct | Source File Inspected (Read-Only) | Key Architectural Mechanism |
|---|---|---|
| `Harmonix::Midi::Constants` | `HarmonixMidi/Public/HarmonixMidi/MidiConstants.h` | Defines `GTicksPerQuarterNoteInt = 960`, `MidiTempoToBPM(UsPerQuarterNote)`, `BPMToMidiTempo(Bpm)`, and `SubdivisionToMidiTicks`. |
| `FTempoInfoPoint` & `FTempoMap` | `HarmonixMidi/Public/HarmonixMidi/TempoMap.h`, `Private/HarmonixMidi/TempoMap.cpp` | Stores sorted `(StartTick, Ms, MidiTempo)` conductor points; implements piecewise-linear `TickToMs`, `MsToTick`, `TickToMsInternal`, and `MsToTickInternal` using sequential hint indices. |
| `FMusicTimestamp`, `FTimeSignature`, `FTimeSignaturePoint`, `FBarMap` | `HarmonixMidi/Public/HarmonixMidi/BarMap.h`, `Private/HarmonixMidi/BarMap.cpp` | Maps `FMusicTimestamp` (1-based `Bar` and `Beat`) and `(Bar, BeatInBar, TickInBeat)` <-> raw MIDI ticks across arbitrary meter changes (`4/4`, `3/4`, `7/8`, etc.), computing ticks per beat as `(4 * TPQ) / Denominator`. |
| `ISongMapEvaluator`, `FSongMaps`, `EMidiClockSubdivisionQuantization` | `HarmonixMidi/Public/HarmonixMidi/SongMaps.h` | Unifies `FTempoMap`, `FBarMap`, `FBeatMap`, `FSectionMap`, and `FChordProgressionMap` behind a single evaluator with `QuantizeTickToNearestSubdivision`. |
| `FMidiSongPos` | `HarmonixMidi/Public/HarmonixMidi/MidiSongPos.h` | Snapshot struct holding `SecondsFromBarOne`, `Tempo`, `TimeSigNumerator`, `TimeSigDenominator`, `BeatsIncludingCountIn`, and `FMusicTimestamp`. |
| `HarmonixMetasound::FMidiClock` | `HarmonixMetasound/Public/HarmonixMetasound/DataTypes/MidiClock.h` | Sample-accurate audio-block clock advancing MIDI ticks across `StartFrame..StartFrame+NumFrames`, dispatching sub-block tempo/time-signature/loop events. |
| `HarmonixMetasound::Nodes::MidiQuantizeTriggerNode` | `HarmonixMetasound/Public/HarmonixMetasound/Nodes/MidiQuantizeTriggerNode.h` | Quantizes incoming gameplay/rhythm triggers against `MidiClock`, `Quantization` subdivision, and timing `Tolerance`. |

### 2.2 Clean-Room Improvements in `foreplay-audio::harmonix_gameplay_volumes`

1. **Exact Analytical Tempo Ramps (Beyond Step-Only `FTempoInfoPoint`):**
   - Standard MIDI `FTempoMap` represents discrete step changes (`TempoCurve::Step`). For continuous accelerando / ritardando ramps (`TempoCurve::LinearRamp { end_tick, end_bpm }`) where $\text{BPM}(u) = B_0 + k u$ over tick offset $u \in [0, \Delta T]$, Foreplay integrates instantaneous microseconds-per-tick in closed form:
     $$\Delta t(u) = \frac{60\,000\,000}{\text{PPQ} \cdot k} \ln\!\left(1 + \frac{k u}{B_0}\right), \qquad u(\Delta t) = \frac{B_0}{k}\left(\exp\!\left(\frac{\text{PPQ} \cdot k \cdot \Delta t}{60\,000\,000}\right) - 1\right)$$
   - Using `ln_1p` and `exp_m1` avoids catastrophic cancellation when $|k u / B_0| \ll 1$, guaranteeing machine-precision `audio_sample <-> microseconds <-> midi_tick <-> BarBeatTick` roundtrips with zero iterative root-finding.
2. **Latency-Calibrated Rhythm Judgment (`judge_rhythm_input`) & Strict-Next Quantized Stinger Launch (`next_quantized_launch_sample`):**
   - Computes `signed_offset_ms = (input_time_ms - calibration_offset_ms) - chart_note_ms` so positive hardware latency offsets shift early/late windows symmetrically, classifying hits into `Perfect`, `Great`, `Good`, `EarlyMiss`, or `LateMiss`.
   - `HarmonixSongMap::next_quantized_launch_sample` finds the next `NextSixteenth`, `NextEighth`, `NextBeat`, or `NextBar` sample strictly after `current_sample`, invariant across mid-song BPM and meter shifts.

---

## 3. Stage A Audit: UE 5.9 `AudioGameplayVolume`

### 3.1 Inspected UE 5.9 Headers & Implementations

| UE 5.9 Class / Struct | Source File Inspected (Read-Only) | Key Architectural Mechanism |
|---|---|---|
| `UAudioGameplayVolumeSubsystem`, `FAudioProxyMutatorSearchObject`, `FAudioProxyMutatorSearchResult`, `FAudioGameplayActiveSoundInfo` | `AudioGameplayVolume/Public/AudioGameplayVolumeSubsystem.h`, `Private/AudioGameplayVolumeSubsystem.cpp` | Spatial query iterates active proxy volumes (`ContainsPosition`), collects mutators, sorts by `(MutatorName, Priority DESC)` (`A->Priority > B->Priority`), and applies only the highest-priority mutator per mutator group. |
| `UAudioGameplayVolumeProxy`, `UAGVPrimitiveComponentProxy`, `UAGVConditionProxy` | `AudioGameplayVolume/Public/AudioGameplayVolumeProxy.h` | Decouples geometric containment tests (`ContainsPosition(FVector)`) on the audio thread from gameplay actors. |
| `UAudioGameplayVolumeMutator`, `FProxyVolumeMutator`, `FAudioProxyActiveSoundParams` | `AudioGameplayVolume/Public/AudioGameplayVolumeMutator.h`, `Private/AudioGameplayVolumeMutator.cpp` | Blends `InteriorVolume`, `ExteriorVolume`, `InteriorLPF`, and `ExteriorLPF` between sound-side and listener-side interior states (`UpdateInteriorValues`). |
| `UFilterVolumeComponent` / `FProxyMutator_Filter` | `AudioGameplayVolume/Public/FilterVolumeComponent.h`, `Private/FilterVolumeComponent.cpp` | Supplies `ExteriorLPF`, `ExteriorLPFTime`, `InteriorLPF`, `InteriorLPFTime`. |
| `UAttenuationVolumeComponent` / `FProxyMutator_Attenuation` | `AudioGameplayVolume/Public/AttenuationVolumeComponent.h`, `Private/AttenuationVolumeComponent.cpp` | Supplies `ExteriorVolume`, `ExteriorTime`, `InteriorVolume`, `InteriorTime`. |
| `UReverbVolumeComponent` / `FProxyMutator_Reverb` | `AudioGameplayVolume/Public/ReverbVolumeComponent.h`, `Private/ReverbVolumeComponent.cpp` | Activates priority-sorted `FReverbSettings` (`Volume`, `FadeTime`) on the audio device. |
| `FAudioGameplayVolumeListener` | `AudioGameplayVolume/Public/AudioGameplayVolumeListener.h`, `Private/AudioGameplayVolumeListener.cpp` | Tracks listener volume entry/exit timestamps (`InteriorLPFEndTime`, `ExteriorLPFEndTime`) and priority filtering (`au.AudioGameplayVolumes.FilterListenerMutatorsByPriority`). |

### 3.2 Clean-Room Room & Portal Design

Foreplay's `AcousticRoomVolume`, `AcousticPortalOpening`, `evaluate_listener_room_acoustics`, and `AcousticRoomSmoother` extend UE 5.9's priority-sorted volume model with explicit doorway portal coupling:
- Supports nested `AcousticVolumeBounds::Aabb` and `AcousticVolumeBounds::Obb` (quaternion-oriented boxes) sorted by descending `priority` (breaking ties by smaller bounding volume, then `volume_id`).
- Couples portals matching `room_id` via `openness` (`0.0` sealed door -> full room `exterior_lpf_hz`, `exterior_gain`, and `reverb_wet_mix`; `1.0` open doorway -> perceptual log-Hz LPF opening toward adjacent room or `20_000.0` Hz open air, linear gain opening, and smooth reverb wet-mix crossfade).

---

## 4. Stage A Audit: UE 5.9 `ReplicationGraph`

### 4.1 Inspected UE 5.9 Headers & Implementations

| UE 5.9 Class / Struct | Source File Inspected (Read-Only) | Key Architectural Mechanism |
|---|---|---|
| `UReplicationGraphNode`, `UReplicationGraphNode_ActorList`, `UReplicationGraphNode_ActorListFrequencyBuckets` | `ReplicationGraph/Public/ReplicationGraph.h`, `Private/ReplicationGraph.cpp` | Persistent node graph replacing per-connection $O(N_{\text{clients}} \times N_{\text{actors}})$ `IsNetRelevantFor` scans with shared gather lists. |
| `UReplicationGraphNode_GridSpatialization2D` & `UReplicationGraphNode_GridCell` | `ReplicationGraph/Public/ReplicationGraph.h`, `Private/ReplicationGraph.cpp` | Maps world coordinates into 2D `CellSize` buckets (`CellX`, `CellY`), separating `DynamicNode` and `DormancyNode` inside each cell so connections only visit overlapping cells. |
| `UReplicationGraphNode_DormancyNode`, `UReplicationGraphNode_ConnectionDormancyNode` | `ReplicationGraph/Public/ReplicationGraph.h`, `Private/ReplicationGraph.cpp` | Dormant static/sleeping actors sit outside dynamic per-frame gather scans and replicate only when `UReplicationGraph::FlushNetDormancy` fires `DormancyFlush`. |
| `UReplicationGraphNode_AlwaysRelevant`, `UReplicationGraphNode_AlwaysRelevant_ForConnection` | `ReplicationGraph/Public/ReplicationGraph.h`, `Public/BasicReplicationGraph.h` | Always-relevant global actors (game state, bosses) and connection-owned actors bypass distance culling. |
| `UReplicationGraphNode_TearOff_ForConnection`, `FTearOffActorInfo` | `ReplicationGraph/Public/ReplicationGraph.h`, `Private/ReplicationGraph.cpp` | `NotifyActorTearOff` queues torn-off actors into per-connection lists, tracking `bHasReppedOnce` so each client receives at most one final packet before handing off to client simulation/physics. |
| `FGlobalActorReplicationInfo`, `FConnectionReplicationActorInfo` | `ReplicationGraph/Public/ReplicationGraphTypes.h` | Stores global `bWantsToBeDormant`, `LastFlushNetDormancyFrame`, and per-connection `bDormantOnConnection` / `bTearOff` state. |

### 4.2 Clean-Room $O(k)$ `ReplicationGraphGrid2D`

Foreplay's `ReplicationGraphGrid2D` routes actors by `RepActorRoutingClass`:
- `AlwaysRelevant`: always gathered for every client.
- `SpatialDynamic`: stored directly inside `(cell_x, cell_y)` dynamic cell lists and updated in $O(1)$ on movement.
- `SpatialDormant`: kept in a separate dormant store (`RepDormancyState`) with **zero** cell-iteration overhead while sleeping; `flush_dormancy(actor_id)` stages only the woken actor into `dirty_dormant_cells[(cx, cy)]` so `gather_relevant_actors_for_client` delivers it once per relevant client in $O(k)$.
- `TearOff`: bucketed spatially and tracked per `(client_id, actor_id)` so each client receives the spawn/tear-off packet **exactly once**, regardless of how many subsequent gather frames execute.

---

## 5. Stage A Audit: UE 5.9 `NetworkPrediction`

### 5.1 Inspected UE 5.9 Headers & Implementations

| UE 5.9 Class / Struct | Source File Inspected (Read-Only) | Key Architectural Mechanism |
|---|---|---|
| `TNetworkPredictionBuffer<ElementType>`, `TNetworkSimAuxBuffer` | `NetworkPrediction/Public/NetworkPredictionBuffer.h` | Power-of-two circular frame ring (`IndexMask = Num - 1`) storing per-frame state & input snapshots with $O(1)$ modulo indexing. |
| `FNetSimTimeStep`, `FServiceTimeStep`, `FFixedTickState`, `FVariableTickState` | `NetworkPrediction/Public/NetworkPredictionTickState.h` | Separates deterministic fixed-step simulation time (`FixedStepMS`, `PendingFrame`, `ConfirmedFrame`, `Offset`) from real-time interpolation accumulator (`UnspentTimeMS`). |
| `IFixedRollbackService`, `TFixedRollbackService<ModelDef>` | `NetworkPrediction/Public/Services/NetworkPredictionService_Rollback.inl` | `QueryRollback` compares predicted `(SyncState, AuxState)` against received authoritative server state via `ShouldReconcile`; on mismatch, `PreStepRollback` restores the authoritative frame (`RestoreFrame`) and `StepRollback` re-simulates stored local inputs forward to `PendingFrame`. |
| `IFixedSmoothingService`, `TFixedSmoothingService<ModelDef>` | `NetworkPrediction/Public/Services/NetworkPredictionService_Smooth.inl` | Maintains presentation state separate from deterministic sim ticks (`UpdateSmoothing`, `FinalizeSmoothingFrame`) so visual presentation never snaps abruptly. |
| `UNetworkPredictionWorldManager`, `FNetworkPredictionDriverBase` | `NetworkPrediction/Public/NetworkPredictionWorldManager.h`, `Private/NetworkPredictionWorldManager.cpp`, `Public/NetworkPredictionDriver.h` | Orchestrates `ProduceInputPhase`, `SimulationTick`, `ReconcileSimulationsPostNetworkUpdate`, and `FinalizeFramePhase` while delegating tolerance checks (`ShouldReconcile`) to user simulation types. |

### 5.2 Clean-Room Generic Rewind & Exponential Visual Decay

Foreplay's `PredictedTickEntry<S, I>` and `NetworkPredictionBuffer<S, I>` provide a type-safe, zero-`unsafe` generic prediction buffer:
- Power-of-two circular buffer storing `(tick, state: S, input: I)` in $O(1)$ per tick without heap allocations during simulation or rewind.
- `reconcile_with_server`: invokes user `states_within_tolerance(&predicted, &server_state)`. When within tolerance, returns immediately with **`0` replayed ticks**. When mispredicted, snaps `server_tick` to `server_state`, deterministically replays stored inputs `(server_tick + 1)..=latest_predicted_tick`, and accumulates the spatial correction delta into `visual_smoothing_offset: [f32; 3]` (unless exceeding a teleport threshold).
- `decay_visual_smoothing(dt_secs)` exponentially decays `visual_smoothing_offset` by $e^{-\lambda \cdot \Delta t}$ so rendered camera/mesh positions converge smoothly without frame snaps.
