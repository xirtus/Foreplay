# UE 5.9 `Chooser` & `PoseSearch` Plugins — Stage A Feature Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Source UE 5.9 Plugins (Read-Only):**  
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Chooser`  
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Animation/PoseSearch`  
> **Stage C Runtime Implementation:** [chooser.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/chooser.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs) (`MPL-2.0`)  
> **Audit Scope:** Plugin manifests (`Chooser.uplugin`, `PoseSearch.uplugin`), runtime headers and implementations in `Chooser/Source/Chooser/**` and `PoseSearch/Source/Runtime/**` (zero `.uasset`/proprietary UE source copied into Foreplay).

---

## 1. Executive Summary & Plugin Footprint

Unreal Engine 5.9 pairs two tightly cooperating animation/gameplay selection plugins:

1. **`Chooser` (`235` source files across `Chooser`, `ChooserUncooked`, `ChooserEditor`, `ProxyTable`, `ProxyTableUncooked`, `ProxyTableEditor`):** A data-driven, column-filtered decision table (`UChooserTable`) that evaluates a heterogeneous `FChooserEvaluationContext` through composable filter/cost/output columns (`FChooserColumnBase`), selects leaf assets or recurses into nested sub-choosers (`FNestedChooser` / `FEvaluateChooser`), and falls back to `FallbackResult` when no row succeeds.
2. **`PoseSearch` (`206` source files across `PoseSearch`, `PoseSearchEditor`):** UE5's Motion Matching framework (`UPoseSearchSchema`, `UPoseSearchDatabase`, `FAnimNode_MotionMatching`), which indexes animation poses into normalized feature vectors queried via `BruteForce`, `PCAKDTree` (`FKDTree`), `VPTree`, or `EventOnly`, and plugs directly into `UChooserTable` via `FPoseSearchColumn` so GameplayTags, locomotion speed, stance, and bool flags prune the search space *before* pose similarity scoring runs.

UE 5.9 also ships experimental UAF bridges (`Experimental/UAF/UAFChooser`, `Experimental/UAF/UAFPoseSearch`), confirming Epic's strategic split between **coarse contextual gating** (`ChooserTable`) and **fine-grained pose/cost selection** (`PoseSearch`).

---

## 2. Stage A: UE 5.9 `Chooser` Plugin Audit

### 2.1 Evaluation Pipeline (`UChooserTable::EvaluateChooser`)
Measured directly from `Chooser.h`, `Chooser.cpp`, `IObjectChooser.h`, `IChooserColumn.h`, and `ChooserIndexArray.h`:

- **Stack-Allocated Ping-Pong Filtering (`Chooser.cpp:755-836`):**
  - Allocates two `FChooserIndexArray` buffers (`Indices1`, `Indices2`) via `FMemory_Alloca` and a single 16-byte aligned per-column scratch region via `FMemory_Alloca_Aligned`, avoiding heap allocations on the hot path.
  - Populates `Indices1` with all non-disabled row indices `{Index, Cost = 0.0}`.
  - Iterates `ColumnsStructs` left-to-right: for each enabled column with `HasFilters()`, swaps `IndicesIn`/`IndicesOut` and calls `Column.Filter(Context, *IndicesIn, *IndicesOut, ColumnScratchArea)`.
  - If any column sets `HasCosts()`, `Algo::Sort(*IndicesOut)` orders surviving rows by ascending `Cost`.
- **Nested Sub-Tables & Fallback Semantics (`Chooser.cpp:841-959`):**
  - Iterates surviving rows in order, applies `Column.SetOutputs(...)`, and invokes `SelectedResult->ChooseMulti(Context, Callback)`.
  - `FObjectChooserBase::EIteratorStatus` (`Continue`, `Stop`, `Failed`): if a `FNestedChooser` or `FEvaluateChooser` returns `Failed` (no rows passed inside the child table and child had no `FallbackResult`), the parent chooser **continues** to the next surviving row rather than terminating early.
  - Only when `bAnyRowSucceeded == false` does the table evaluate `FallbackResult` (passing `ChooserColumn_SpecialIndex_Fallback = -2` to output columns).

### 2.2 Built-In Column Types
| C++ Column Struct | File | Filtering / Scoring Semantics |
|---|---|---|
| `FGameplayTagColumn` | `GameplayTagColumn.h/.cpp` | Checks `FGameplayTagContainer` via `All`/`Any`, `RowValueInInput`/`InputInRowValue`, `bMatchExact` (exact vs hierarchical), and `bInvertMatchingLogic` (veto/blocked tags). Empty row container passes unless inverted. |
| `FGameplayTagQueryColumn` | `GameplayTagQueryColumn.h` | Evaluates arbitrary boolean `FGameplayTagQuery` expressions against context tags. |
| `FFloatRangeColumn` | `FloatRangeColumn.h/.cpp` | Inclusive `[Min, Max]` check with optional `bNoMin`/`bNoMax`. When `bWrapInput` is enabled and `Max < Min` (e.g., `135°` to `-135°` rear sector), switches to `(Val >= Min \|\| Val <= Max)`. |
| `FFloatDistanceColumn` | `FloatDistanceColumn.h/.cpp` | Optional `MaxDistance` filter (with wrap-around distance) and additive normalized cost `CostMultiplier * min(Distance / MaxDistance, 1.0)`. |
| `FBoolColumn` | `BoolColumn.h/.cpp` | Tri-state cell (`MatchAny`, `false`, `true`) against a bound boolean context property. |
| `FEnumColumn` / `FMultiEnumColumn` | `EnumColumn.h/.cpp`, `MultiEnumColumn.h` | Single-enum (`MatchEqual`, `MatchNotEqual`, `MatchAny`) and 32-bit bitmask OR (`Value == 0 \|\| (Value & LeftHandSide)`). |
| `FRandomizeColumn` | `RandomizeColumn.h/.cpp` | Weighted random tie-breaking within `EqualCostThreshold` of the lowest-cost row, modulated by a ring-buffer `RecentlySelectedRows` repeat-penalty multiplier. |
| `FOutput*Column` | `Output{Bool,Enum,Float,GameplayTag,Name,Object,Struct}Column.*` | Writes winning row cell values back into `FChooserEvaluationContext` parameters (`SetOutputs`). |

**Observed UE 5.9 `Chooser` Quirks:**
- When a column's `InputValue` binding fails at runtime, `Filter()` falls back to `IndexListOut = IndexListIn` (passthrough) to avoid breaking live-editing previews (`GameplayTagColumn.cpp:106`, `FloatRangeColumn.cpp:112`, `BoolColumn.cpp:59`), which can silently mask missing context fields in production.
- `FGameplayTagColumn` requires separate column instances (with `bInvertMatchingLogic = true`) to express both required and blocked tag gates.

---

## 3. Stage A: UE 5.9 `PoseSearch` Plugin Audit

### 3.1 Schema, Database & Search Modes
Measured directly from `PoseSearchSchema.h`, `PoseSearchDatabase.h`, `PoseSearchCost.h`, `PoseSearchResult.h`, `KDTree.h`, `VPTree.h`, and `AnimNode_MotionMatching.h`:

- **`UPoseSearchSchema` (`PoseSearchSchema.h`):**
  - Defines `SampleRate` (default `30 Hz`), multi-role skeletons (`FPoseSearchRoledSkeleton` with `UMirrorDataTable` for runtime mirroring), and ordered `UPoseSearchFeatureChannel`s (`Pose`, `Position`, `Velocity`, `Heading`, `Trajectory`, `Curve`, `Phase`, `Distance`, `TimeToEvent`, `Group`, `PermutationTime`, `FilterCrashingLegs`, `Padding`).
  - `EPoseSearchDataPreprocessor::Normalize` normalizes feature channels by dataset standard deviation and unit-normalizes weights.
- **`UPoseSearchDatabase` (`PoseSearchDatabase.h`):**
  - Indexes `UAnimSequenceBase`, `UBlendSpace`, and `UMultiAnimAsset` entries (with `SamplingRange`, `bDisableReselection`, `EPoseSearchMirrorOption`).
  - Supports 4 search backends (`EPoseSearchMode`):
    1. `BruteForce`: exact linear scan over indexed poses.
    2. `PCAKDTree`: projects poses into PCA subspace (`NumberOfPrincipalComponents`) and queries a nanoflann KD-tree (`FKDTree`).
    3. `VPTree`: experimental vantage-point tree (`FVPTreeNode` / `FVPTreeResultSet`).
    4. `EventOnly`: restricts search to animation event frames.
- **`FPoseSearchCost` (`PoseSearchCost.h`):**
  - `TotalCost = DissimilarityCost + NotifyCostAddend + ContinuingPoseCostAddend + ContinuingInteractionCostAddend + ContinuingContextInteractionCostAddend` (biasing against rapid pose popping).
- **`FAnimNode_MotionMatching` (`AnimNode_MotionMatching.h`):**
  - Extends `FAnimNode_BlendStack_Standalone`, exposing `SetDatabaseToSearch` / `SetDatabasesToSearch` / `SetInterruptMode` so a Chooser Table evaluated in `OnUpdate` can dynamically swap databases or filter candidate animations per frame.

### 3.2 `FPoseSearchColumn` Chooser Bridge (`PoseSearchChooserColumn.h/.cpp`)
- `FPoseSearchColumn` acts as the final column in a `UChooserTable`:
  - Previous columns (`GameplayTag`, `FloatRange`, `Enum`, `Bool`) filter `IndexListIn` down to context-valid animation rows.
  - `FPoseSearchColumn::Filter` builds `FStackDatabaseToAssetIndexes` from the surviving rows, invokes `UPoseSearchLibrary::MotionMatch(...)` restricted to those candidate assets (`SetAssetIndexesToConsiderPerDatabase`), and emits `OutputStartTime`, `OutputMirror`, `OutputForceBlendTo`, and `OutputCost`.
- **Observed UE 5.9 `PoseSearch` Gaps (`@todo` / Experimental markers):**
  - `PoseSearchChooserColumn.cpp:253, 261`: `InsertAnimationAssetAt` and `RemoveAnimationAssetAt` are unimplemented `@todo` stubs.
  - `PoseSearchChooserColumn.h:105`: `FMapping` is duplicated inside every `FPoseSearchColumn` rather than stored once on `RootChooser`.
  - `PoseSearchChooserColumn.cpp:327`: `FPoseSearchHistory` fallback triggers a `MakeShareable(new FPoseHistory())` heap allocation on evaluation (`@todo: avoid allocations...`).

---

## 4. Stage C: Foreplay Clean-Room Architecture (`foreplay-abilities::chooser`)

Foreplay adapts UE 5.9's **Chooser Table** pattern as a deterministic, rollback-safe, `MPL-2.0` selector inside [chooser.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/chooser.rs), directly connected to `AbilitySystemComponent::effective_tags()`. Future `PoseSearch` feature-vector matching (PCA/KD-tree pose similarity over skeletal clips) lives cleanly downstream in the animation/rendering runtime, consuming the candidate list or winning database selected by `ChooserTable<T>`.

### 4.1 UE 5.9 to Foreplay Type Mapping
| UE 5.9 Symbol | Foreplay Clean-Room Symbol | Design Improvement |
|---|---|---|
| `FChooserEvaluationContext` | `ChooserContext` | Strongly-typed canonical fields (`tags` from `AbilitySystemComponent::effective_tags()`, `speed`, `angle_deg`, `slope_deg`, `water_depth`, `stance`, `weapon_family`, `surface`) plus `BTreeMap` extension slots—zero-alloc `O(1)` lookup for standard locomotion keys. |
| `FChooserColumnBase` (`FGameplayTagColumn`, `FFloatRangeColumn`, `FBoolColumn`, `FEnumColumn`/`FMultiEnumColumn`) | `ChooserColumnFilter` | Unified enum (`RequiredTags`, `BlockedTags`, `FloatRange { key, min, max }`, `BoolEquals { key, expected }`, `EnumOneOf { key, allowed }`) with deterministic hierarchical tag matching, explicit missing-key semantics (no silent passthrough bugs), and UE-style wrapped angle support when `min > max`. |
| Row + `ResultsStructs` + `FNestedChooser` + `FallbackResult` | `ChooserRow<T>`, `ChooserResult<T>`, `ChooserTable<T>` | Row-centric schema (`filters`, `priority: i32`, `weight: f32`, `enabled: bool`, `ChooserResult::{Value, Nested}`) eliminating UE's parallel `RowValues` array-length desync bugs. |
| `UChooserTable::EvaluateChooser` | `ChooserTable::evaluate_best` & `evaluate_all_matching` | `evaluate_best(&ChooserContext) -> Option<&T>` performs **zero heap allocations** (bounded rank-cursor scan + stack recursion into `Nested` tables and `fallback`, preserving strict total ordering: `priority desc -> weight desc -> row_index asc`). |

### 4.2 Determinism, Rollback & Licensing Boundaries
- **Zero Heap Allocations on `evaluate_best`:** No `Vec`, `String`, `Box`, or `BTreeMap` allocations occur during `evaluate_best`—even across nested sub-choosers and multi-column filters.
- **Deterministic Tie-Breaking:** `priority` (primary `i32`), `weight` (secondary `f32` with NaN-safe `total_cmp`), and declaration `row_index` (tertiary tie-breaker) guarantee bit-exact results across platforms and rollback resimulations.
- **Licensing (`MPL-2.0`):** Placed in `crates/foreplay-abilities` (`MPL-2.0`) with zero `GPL-3.0-only` dependencies.

### 4.3 Verification
Verified via `cargo test -p foreplay-abilities` and `cargo clippy -p foreplay-abilities --all-targets -- -D warnings`, covering:
- Multi-column tag + `speed` float range + `stance` enum selection (and `AbilitySystemComponent::effective_tags()` integration).
- `BlockedTags` hierarchical veto (including ancestor tag blocking descendant active tags).
- Priority and weight tie-breaking (`evaluate_best` and `evaluate_all_matching` ordering invariant).
- Nested sub-chooser evaluation, fallthrough when a nested sub-chooser yields no match, and table `fallback` resolution.
- Wrapped-angle `FloatRange` (`min > max`) and disabled row skipping.
