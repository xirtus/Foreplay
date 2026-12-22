# MotionBricks review and Foreplay's rigging moonshot program

**2026-12-19 · agent-reviewed research and architecture report**

Companion to the [Handcraft rigging integration report](handcraft-rigging-integration.md).

**Verdict:** MotionBricks is a strong real-time **body-motion in-betweener and authoring pattern**, not a rigging system. Its immediate value is as an optional offline motion source and a way to author approach/contact/recovery between a few target poses. Its larger strategic value is conceptual: separate *what motion must satisfy* from *which solver generates it*. Foreplay can beat the 5.9-class stack on flexibility only by turning that idea into one constraint-first animation layer, with deterministic solvers and a verifier around every generative proposal. A 2 ms generator alone is not a world-class rigging platform.

This report combines a delegated agent review of the MotionBricks project page, paper, repository, runtime and model documentation with a check of Foreplay's existing animation modules. "UE 5.9-class" below means the combined Unreal stack: Control Rig/PBIK, IK Retargeter, Pose Search/Chooser, Motion Warping, Contextual Animation, MetaHuman/RigLogic and DeformerGraph. There is no single "UE AI" feature to compare against, and claims of superiority need measured comparisons against that whole stack.

## What MotionBricks actually is

Sources: [project page](https://nvlabs.github.io/motionbricks/), [paper](https://arxiv.org/html/2604.24833v1), [repository at v0.2.0](https://github.com/NVlabs/motionbricks/tree/54fc563aeaaf819a753d72cc9fdc6713989cdd43), [SOMA model card](https://github.com/NVlabs/motionbricks/blob/54fc563aeaaf819a753d72cc9fdc6713989cdd43/docs/soma_model.md).

| Question | What the release establishes |
| --- | --- |
| **Task** | Pose-conditioned motion in-betweening. From the four most recent committed poses (0.1 s at 30 Hz) and one to four future target poses, generate a short transition to those targets. One target pose means "arrive and stop"; more poses carry arrival velocity, acceleration and momentum. |
| **Output** | 6–16 motion tokens of four poses each, 24–64 raw frames. The runtime trims three frames at each end, leaving 18–58 valid frames at 30 Hz, about 0.6–1.9 s. The model chooses duration unless token counts are constrained. Longer motion is produced by chaining from the poses actually shown. |
| **Architecture** | A pose VQ-VAE/tokenizer (about 23.4 M parameters), a masked-transformer pose model (136.5 M) and a root model (40.4 M), about 200 M total. The paper calls out multi-head tokenization, root/pose disentangling and coarse-to-fine root refinement. |
| **Inputs** | Numeric pose tensors: root position/heading/velocity/height, 29 non-root joint positions and 6D rotations for 30 joints, plus masks. No text, image, audio or scene-geometry input. The application chooses and places the target poses. |
| **Skeleton** | A fixed 30-joint SOMA body layout (the G1 robot is a second layout). It does not predict articulated fingers. Its runtime lets a larger skeleton carry extra joints, but those joints are not generated. Another character needs an explicit retargeting bridge. |
| **Physics and contact** | Kinematic, not dynamic. It predicts four heel/toe foot-contact confidences per frame. The Smart Primitive runtime optionally adds two-bone SOMA hand/foot IK pins. Collision avoidance, self-collision resolution, balance, forces and arbitrary props remain the application's job. |
| **Speed** | The paper reports 2 ms latency and 15,000 generated-frames/s on an RTX 5090: throughput, not rendered game FPS. The shipped v0.2.0 docs measure TensorRT *plan-only* GPU time on an RTX 4090 Windows machine: SOMA 2.50 ms FP32 or 1.28 ms mixed FP16 at batch 1. Those numbers exclude input preparation, output decode, endpoint correction and retargeting. |
| **Release** | Python, Warp, Newton and TensorRT runtime; ONNX exporter; ONNX models; SafeTensors checkpoints; demos and editors. The SOMA ONNX is about 723 MB FP32 or 363 MB mixed FP16. The release documentation says a training pipeline is not included. The paper's Unreal Engine 5 demo is a custom integration, not a shipped UE plugin in this repository. |
| **License boundary** | Code is Apache-2.0; NVIDIA-authored docs/media are CC-BY-4.0. Model weights use the NVIDIA Open Model Agreement, not an open-source license. Listed sample motion clips use a separate NVIDIA Sample Data Evaluation License. BONES-SEED motion data has its own eligibility/redistribution restrictions. These are three different approvals, not one "Apache model" checkbox. |

### Read the headline carefully

- "350,000 motion skills" on the page is a corpus of roughly **350,000 clips**, with about 9,300 distinct skills by the paper's count. It is not 350,000 independently reusable abilities.
- The exported SOMA and G1 ONNX model cards say a complete benchmark of the shipped ONNX models is **not provided**, and they do not establish equal quality for FP32 and mixed FP16. The paper's author-run preference and precision results are evidence, not a Foreplay acceptance test.
- The dataset lacks articulated finger and object-motion data, continuous terrain coverage and many rare interactions. The paper itself lists object interactions, physical plausibility, self-collision and retargeting as limitations.
- It does **not** solve the hard parts of a game rig: arbitrary skeletons, hand articulation, contact-rich props, collision, cloth, face, authoring intent, deterministic rollback or a non-NVIDIA runtime.

The defensible novelty is the complete fast loop around a variable set of pose constraints, plus the reusable Smart Primitive pattern around it. The underlying pieces—in-betweening, discrete motion tokens, masked transformers, root/pose separation and pose-conditioned generation—each have prior art. Treat MotionBricks as a strong implementation and research reference, not as a magical universal animation model.

## Where it fits in Foreplay

MotionBricks should be one interchangeable source behind Foreplay's own motion contract:

```text
gameplay / editor / AI planner
        ↓
MotionIntent: placed goal poses, contacts, root guide, timing and priorities
        ↓
choose a source / backend
  clips + PoseSearch | procedural + PBIK | MotionBricks body proposal
        ↓
retarget to Foreplay's 54-bone canonical skeleton
        ↓
Handcraft finger layer → PBIK and contact correction → verification
        ↓
commit Skeleton3D pose + skin matrices; record the pose actually shown
```

The commit/record step matters: MotionBricks asks for the last four poses actually shown. If Foreplay retargets, adds finger layers or solves IK after generation, the next request must use the corrected body pose, not the raw generated buffer.

### Existing Foreplay pieces it complements

| Existing piece | Role in the hybrid stack |
| --- | --- |
| [`PoseSearchDatabase`](../../crates/foreplay-core/src/ik_motion.rs) and the [Chooser/PoseSearch audit](../ports/ue59-chooser-posesearch/01_feature_audit.md) | Choose the next motion from curated clips and gameplay context. The current `PoseSearchDatabase` is a small brute-force feature matcher (velocity, 200 ms trajectory and foot offsets). MotionBricks adds generated transitions; it does not replace the selection problem. |
| [`locomotion_crafter.rs`](../../crates/foreplay-core/src/locomotion_crafter.rs) | Layered blend, additive pose extraction, phase sync, stride/orientation warping and slope foot plant. These are the deterministic correctives that can turn a generated body proposal into a usable character motion. |
| [`controlrig_deformer.rs`](../../crates/foreplay-core/src/controlrig_deformer.rs) | PBIK, spline IK, spring chains, dual-quaternion skinning and lattice/morph deformers. Full body/contact repair belongs here, not in a generative model. |
| [`motion_warping.rs`](../../crates/foreplay-core/src/motion_warping.rs) and [`metahuman_contextual.rs`](../../crates/foreplay-core/src/metahuman_contextual.rs) | Warp approach trajectories, place two-bone IK endpoints and coordinate contextual multi-actor/prop interactions. |
| [`mannequins.rs`](../../crates/foreplay-assets/src/mannequins.rs) and [`glb.rs`](../../crates/foreplay-assets/src/glb.rs) | A 54-bone canonical representation and glTF loading. SOMA-30 must be mapped through an explicit retarget profile; indices are not interchangeable. |
| [Handcraft overlay plan](handcraft-rigging-integration.md) | Supplies 15-joint finger articulation, grip shape corrections and contact timing after the body/wrist is placed. MotionBricks cannot supply those fingers. |
| [`persona_anim_rig.rs`](../../crates/foreplay-core/src/persona_anim_rig.rs), [`rig_eval.rs`](../../crates/foreplay-persona/src/rig_eval.rs) | Animation budget/LOD and face/rig evaluation. A body generator belongs in the budget as an optional source, not in every character's critical path. |

### Three adoption levels

1. **Offline generator and baker (start here).** Run MotionBricks in an isolated authoring environment on an NVIDIA workstation. Give it target poses sampled from existing clips, generate 10–100 variants, inspect them, retarget, fit the hands, verify contacts, and bake accepted results as ordinary content-addressed clips. Ship those clips on every platform. This tests the motion value without adding Python, TensorRT, CUDA or a 363 MB model to the game runtime. It also gives a reproducible provenance record: source model hash, request, chosen token count, backend/precision and verifier result.
2. **Runtime sidecar for hero characters (only after the bake pilot wins).** Run the reference engine in a separate process/service on machines that have a supported GPU; expose a narrow request/reply boundary. Generate only when targets change or the buffer is low, play the buffered 30 Hz result from the engine, and fall back to the deterministic clip/PoseSearch path on timeout. This is an optional capability, not an MPL-runtime dependency. A whole-body NPC crowd should not depend on it.
3. **Portable model runtime (research bet).** Export and benchmark ONNX outside TensorRT, investigate a smaller/distilled body in-betweener and a platform-neutral execution path. Require measured p95/p99 and quality across Foreplay's Linux, macOS, Windows and WebGPU targets. Do not promise portability from the existence of an ONNX file alone; NVIDIA's tested path and numbers are TensorRT on NVIDIA hardware.

### What to borrow even if the model never ships

- Four committed context poses, one-to-four placed target poses, explicit masks, allowed duration, soft/hard targets and an inspectable root trajectory.
- The record-what-you-show loop and lazy replanning: generate when the goal changes or the buffer runs low, not every frame. The paper reports that too-frequent replanning can hurt discrete-token quality.
- Smart Primitive content: a transform hierarchy of target-pose nodes, interaction trigger boxes, pivots that align a sequence to the approach, and ordered target sequences. Its Python editor is explicitly an example, not a production tool, but the data model is reusable.
- "Pose-keyframe anchoring": target joint values stay fixed while only the root placement changes. That gives one authored sequence many approach angles.

## What "better than UE 5.9-class" can actually mean

Unreal's stack is mature at imperative procedural rigging, per-pair retargeting, curated motion matching, contextual animation, facial rigs and GPU deformers. We will not beat it by producing a prettier demo or by writing a second PBIK. The opening is that those are several separate authoring worlds with several separate solvers. Foreplay's existing architecture already points the other way: a canonical skeleton, IR-owned scene data, a common `SkeletonModifierStack`, PBIK, deformation and a physics crate. The opportunity is to make **intent, constraints, verification and provenance common** across them.

The five most valuable walls to attack:

1. **Animation graphs and action variants grow combinatorially.** More speeds, styles, directions, objects, characters and entrances mean more clips, transitions and graph cases. MotionBricks reduces the per-variation authoring through target poses, but it still has fixed layouts and limited data.
2. **Graph, IK, collision and physics use different definitions of "contact."** A foot pin, an interaction box, a hit event and a physics contact are often unrelated. A single contact constraint model can let every backend reason about the same thing.
3. **Retargeting is usually a per-character manual pair.** IK Retargeters and offline rigs are effective but cost setup and tuning. MotionBricks itself calls its fast runtime retargeting lower quality and accurate offline retargeting expensive. Source rigs also have different topologies.
4. **Body, fingers, face and props are separate systems.** Most body generators do not predict fingers; most hand libraries do not choose the whole-body approach; face rigs and gaze often run independently. One shared interaction plan can unify them.
5. **Generative quality and trust are different axes.** A few milliseconds of GPU inference is not a shipped-game result. Portable hardware, deterministic replay, contact correctness, editable output and fallback paths decide whether a studio can use it.

## Five moonshots, in priority order

These are bets, not existing features. Each starts with an offline proof so the risky part is measured before runtime integration.

### 1. Constraint-native Motion Intent Graph and compiler

Make a typed **MotionIntentGraph** the main animation authoring object in `foreplay-ir`; keep the existing animation graph and clips as backends. A node would describe, for example: "be at this world/pivot-relative goal pose in 0.7–1.1 s", "left palm contacts this surface from 0.4–0.9 s", "root follows this velocity field", "style resembles this sample", "cancel if possession changes". Contacts have regions/manifolds and tolerances, not just named bones. Edges express phase ordering, soft/hard constraints, fallback and interruption. Priorities and budgets are part of the data.

The compiler emits a request for whichever backend is available: a PoseSearch query, a MotionBricks target window, a Handcraft finger layer, a PBIK/contact target set, or a procedural fallback. The editor, Rust/TS/GDScript, Visual Graph and MCP all author the same IR through `EditorCommand`.

**Why it could leap:** ControlRig, PoseSearch, StateTree and Contextual Animation are powerful individually, but they are distinct authoring surfaces. A single typed constraint contract makes backend choice an implementation detail, makes behaviors portable across characters, and lets an agent inspect *why* a motion was chosen. This is the architecture that turns the other moonshots from separate tools into a platform. **First proof:** author "sit from any approach, hold, stand and cancel" once; compile it first to existing clips plus IK and then to a MotionBricks/Handcraft backend. The same intent must survive both. The hard risk is a weak constraint semantics or a scheduler that becomes as complex as the graphs it replaces.

### 2. Certified in-betweener: MotionBricks proposes, Foreplay proves

Put MotionBricks behind the MotionIntentGraph as an optional body generator. A request contains four committed context poses and one to four placed targets. Ask for several length/target variants, then run a deterministic certification pass before accepting one: target pose error, foot-plant agreement, foot slide, finger/prop penetration, self-collision, joint-limit violations, root/velocity continuity and hand-off to the next action. PBIK, motion warping and `FullBodyPbikSolver` can repair small residuals. If the residual stays over budget, reject the candidate or fall back to clips.

Every accepted window gets a small **MotionCertificate**: request hash, model and backend versions, chosen token count, per-constraint residuals, whether repair was applied and the fallback result. The certificate is a regression artifact, not a promise of physical truth. A runtime can cache accepted windows; a replay can use the baked result. This "proposal → repair → certify → commit" loop is a stronger product than raw inference because it addresses exactly what MotionBricks leaves to the application: contact, physical plausibility, collision and character-specific retargeting.

**Why it could leap:** pose in-betweening systems generate candidates; a game engine needs a verdict. Making verification and bake/replay first-class could give MotionBricks-like speed while keeping Foreplay's deterministic, testable motion. **First proof:** an offline bake of three actions (a vault, a sit/stand pair and an avoidance sequence), 100 requests each, with per-constraint failure rates and a held-out target set. **Kill gate:** if hand repair cost or contact failures erase the authoring/latency gain, keep the model offline-only.

### 3. Contact-preserving, morphology-agnostic retarget compiler

Replace the assumption that a retarget is a fixed pair of bone-name maps with a compiled retarget between a **motion role graph** and a target skeleton. The motion describes root trajectory, support/contact endpoints, end-effector world targets, swing arcs and style; the target rig supplies lengths, topology, joint limits and rest frames. A solver can then optimize the retarget with contact residuals weighted heavily, instead of copying local rotations limb by limb. Existing `OwnSkinRetargeter` calibration, `Skeleton3D` rest frames, PBIK and the Handcraft mesh fitter are the substrate. For a new non-humanoid rig or extra limbs, roles can be declared structurally rather than inferred from names.

Store a `RetargetCertificate` per target: per-contact error, penetration, foot drift, reach failures and authored scale adaptations. A target profile is content-addressed and invalidated when skeleton, skin weights or proportions change.

**Why it could leap:** IK Retargeter-style per-pair setup is a large production cost, and MotionBricks is fixed to SOMA. A reusable role-and-contact retargeter would let one motion bank serve child, giant, armored, four-armed or long-limbed characters without hand-building a pair for each. **First proof:** retarget 20 authored/labelled actions across five deliberately different humanoids without per-pair tweaks; measure contact error against a hand-tuned baseline. The research risk is topology generalization. Start with humanoids plus optional extra limbs before claiming arbitrary creatures.

### 4. One contact field for animation, physics, hand fitting and cloth

Make contacts a shared queryable field: support surfaces, grasp regions, contact normals, penetration margins and friction class, each with a time window and priority. Foot locks, palm contact, finger pads, props, cloth and ragdoll joints can all be constrained against the same geometry. Use cheap capsule/signed-distance proxies in the hot loop and refine with the real mesh/BVH when it matters. MotionBricks' four predicted foot-contact values become an initial guess; Foreplay's checker and solver decide the committed pose.

This is where the hand work becomes more than a decorative overlay: Handcraft's measured per-digit radii and the fitter's collision corrections can be represented as contact patches, then recomputed when a prop's shape or the character's hand mesh changes. That is also the thread that ties animation to [controlrig_deformer.rs](../../crates/foreplay-core/src/controlrig_deformer.rs), cloth and the physics crate without making any one of them the owner of truth.

**Why it could leap:** Unreal has strong separate tools for IK, deformation, collision and physics; a common contact model can make their seams explicit instead of tuning around them. **First proof:** a seated hand-on-knee pose, a two-hand carry and a handrail catch, tested for multiple simultaneous contacts and contact loss. **Hard risk:** contact solving cost and over-constraining motion. Use a prioritized constraint set with an explicit "no feasible motion" result; never silently pass a failed pose.

### 5. Body ↔ hands ↔ face co-synthesis from one interaction plan

Make one plan coordinate the parts. "Pick up a cup" names the target prop, approach region, grasp identity, carry path and release condition. The plan selects a body/wrist trajectory, asks Handcraft for the suited finger layer and fit, sets gaze/face state through the RigLogic/contextual face stack, and gives all of them one timeline. The body model never needs to predict fingers; it only needs to put the wrist in a pose the hand fitter can certify. When physics takes the cup, the hand and face plan responds to the actual state, not the original animation.

This is the most direct answer to "our hands": a hand library plus a body generator plus a face rig is not enough unless one plan makes them touch the same thing at the same time. **First proof:** a single cup pickup/set-down with contact evaluated at the palm, all five fingertips and the prop across the full sequence; then a two-hand object carry. **Longer bet:** build an OwnSkin-native 54-bone body/hand tokenizer trained on our canonical representation. Do not assume the public MotionBricks checkpoint can simply be fine-tuned for this; the SOMA training pipeline is not part of the release and finger/object data is scarce.

### Supporting tool: a motion memory and editor copilot, not another solver

A cross-rig pose/semantic index over our clips, typed intents and validated bakes could let an editor ask "find approaches to this ledge at this speed and body type" and receive ranked candidates, then synthesize only the missing bridge. Search, generation and validation would share the same MotionIntentGraph. An MCP/agent interface can propose a plan and must run the same verifier before presenting it. This is a force multiplier, not the foundation; do not let a language model write opaque bone transforms directly.

## Tools worth making visible in the editor

- **Motion Loom:** a time-based intent editor with target poses, pivots, contact windows and weak/strong constraints. It can show several generated candidates over the same timeline, but only lets a certified candidate become the committed clip.
- **Pose pallet:** sample one or four poses from any clip, place them on a surface/pivot, change body scale and see the reach/contact envelope before generating. This is the usability lesson to take from MotionBricks' Smart Primitive Editor.
- **Residual inspector:** per-contact gap, penetration, foot slide, root drift, joint limit and reach error as heatmaps and numbers. A green evaluator badge must be backed by the certificate, not by a screenshot.
- **One-click bake with provenance:** turn an accepted runtime window into an ordinary clip, with a manifest recording the source model version, target profile, fit and verification. That makes AI-generated content reviewable and shippable on platforms without the model.
- **Counterfactual replay:** change one goal or body size and regenerate only the affected segment, keeping surrounding clips and contacts locked. This is where the graph-based approach becomes tangibly faster than re-authoring an animation graph.

## Sequence and proof gates

1. **Offline bake pilot (no runtime changes).** On a supported NVIDIA machine, run MotionBricks on one target character with three actions. Record model/backend provenance, retarget, apply Handcraft or simple finger targets, verify and bake. Compare against existing clips on target error, contact, foot slide, collisions, authoring time and artist preference. If no NVIDIA machine is available, stop at the contract and offline pipeline design; do not block the core work.
2. **MotionIntentGraph v0 + deterministic compiler.** Add a small typed intent schema in `foreplay-ir` and compile it to existing clip playback, warping and IK. This must be useful with **no model at all**. Gate: one sit/stand interaction authored once works through the editor, script and MCP paths with identical results.
3. **Certified in-betweener adapter.** Add MotionBricks as an offline-only backend for the same intent, then run repeated requests, length variations, seeds/precisions and long chains. Gate: an explicit per-action pass threshold, offline p95 bake cost and a clean fallback. Only now decide whether a runtime sidecar is worth pursuing.
4. **Retarget and contact compiler.** Generalize the hand/retarget profiles into the role/contact system and test across multiple skeletons. Gate: contact-preserving retarget quality with less per-pair authoring than the baseline.
5. **Co-synthesis and editor surface.** Unify body, Handcraft, face and props against one plan; ship Motion Loom/residual inspector after the data model is stable. Gate: a full interaction passes on the real target with one clock, deterministic replay and no hidden solver overrides.

## Acceptance metrics to settle arguments

Use numbers that survive a skeptical review:

| Area | Minimum evidence before claiming an advantage |
| --- | --- |
| **Goal accuracy** | Per-target position/orientation error; percent of requests that reach the target; timing-window misses. Report distributions, not one cherry-picked clip. |
| **Contact** | Contact-window gap and penetration in mm, foot slide in mm/s, number of unintended support losses, self-collision count. Report per action and per character. |
| **Continuity** | Root/velocity discontinuity at every replan and transition; per-bone angle or quaternion pop; loop seam error. Chain at least 50 generations and measure drift. |
| **Runtime** | End-to-end p95/p99 latency including retarget, IK, Handcraft, verification and copies; VRAM/RSS; throughput at **heterogeneous** batches, not repeated copies of one request; energy if relevant. |
| **Portability** | Same quality threshold on supported non-NVIDIA targets, or an explicit "offline baked only" label. A fallback path must be exercised in tests. |
| **Determinism** | Same version + same request + same seed/precision either yields bit-identical output or a declared tolerance; replay after seek, pause and network re-entry is stable. |
| **Authoring** | Time to first acceptable result, number of manual fixes and coverage across characters/styles, compared on the same task with the existing graph/PoseSearch workflow. |

The most dangerous vanity metrics are the paper's 15,000 generated frames/s, a single "ms latency" number and a human preference score on the authors' data. None measures end-to-end performance or correctness in Foreplay.

## Risks and non-goals

- **Licensing:** the Apache-2.0 code is easy to evaluate. The model weights are under the NVIDIA Open Model Agreement, sample clips are evaluation-only, and BONES-SEED has separate eligibility and redistribution restrictions. Treat model redistribution, fine-tuning and shipping generated content as separate legal reviews. Do not copy sample motions into game content without checking their terms.
- **No universal transfer:** a SOMA-trained model does not become a 54-bone, finger-aware, arbitrary-proportion solution by renaming joints. Retargeting and shape variation are part of the product.
- **No physical guarantee:** foot-contact labels are predictions, not constraints. Kinematic generation can self-intersect or violate balance. The verifier and fallback are required, not optional polish.
- **Unstable generation:** precision, backend, token choices and chained context can change results. Avoid per-frame replanning, cache/bake accepted windows and retain a deterministic fallback.
- **Training gap:** the current release does not include the SOMA training pipeline. Any style adaptation or Foreplay-specific fine-tuning needs data rights, training code and a separate program.
- **Not the first purchase:** the cheapest, highest-value experiments are the offline bake and the deterministic intent compiler. Do not put a Python/TensorRT runtime into the MPL engine core before those prove value.

## Source ledger

MotionBricks, pinned at commit `54fc563aeaaf819a753d72cc9fdc6713989cdd43` (v0.2.0):

- [project page](https://nvlabs.github.io/motionbricks/) · [paper HTML](https://arxiv.org/html/2604.24833v1) · [paper abstract](https://arxiv.org/abs/2604.24833) · [README](https://github.com/NVlabs/motionbricks/blob/54fc563aeaaf819a753d72cc9fdc6713989cdd43/README.md)
- [runtime API](https://github.com/NVlabs/motionbricks/blob/54fc563aeaaf819a753d72cc9fdc6713989cdd43/docs/runtime_api.md) · [ONNX inference and performance](https://github.com/NVlabs/motionbricks/blob/54fc563aeaaf819a753d72cc9fdc6713989cdd43/docs/onnx_inference.md) · [SOMA model card and limitations](https://github.com/NVlabs/motionbricks/blob/54fc563aeaaf819a753d72cc9fdc6713989cdd43/docs/soma_model.md)
- [Smart Primitive editor/data model](https://github.com/NVlabs/motionbricks/blob/54fc563aeaaf819a753d72cc9fdc6713989cdd43/docs/smart_primitive_editor.md) · [checkpoint directory](https://huggingface.co/nvidia/MotionBricks/tree/main/soma) · [BONES-SEED dataset](https://huggingface.co/datasets/bones-studio/seed)

Foreplay anchors: [`ik_motion.rs`](../../crates/foreplay-core/src/ik_motion.rs) · [`locomotion_crafter.rs`](../../crates/foreplay-core/src/locomotion_crafter.rs) · [`controlrig_deformer.rs`](../../crates/foreplay-core/src/controlrig_deformer.rs) · [`motion_warping.rs`](../../crates/foreplay-core/src/motion_warping.rs) · [`metahuman_contextual.rs`](../../crates/foreplay-core/src/metahuman_contextual.rs) · [`mannequins.rs`](../../crates/foreplay-assets/src/mannequins.rs)
