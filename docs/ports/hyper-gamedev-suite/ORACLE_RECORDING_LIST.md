# Windows UE 5.8 Oracle Recording Checklist — First 5 Wave 1A Specs

Status: **Awaiting first Windows oracle capture** (`0` runs indexed in
[oracle-evidence.md](oracle-evidence.md)). Run every scenario on the
**unmodified** UE 5.8 `GDS_Core` copy (editor BuildId `55116800`) from a
**fresh profile** per [oracle-runbook.md](oracle-runbook.md). Record evidence
under `port_mounts/oracle-runs/<run-id>/` and NEVER promote rows in
[parity.json](parity.json) until independent oracle bytes match
`crates/foreplay-sim/tests/hyper_spec_oracle.rs`.

## Common Capture Metadata (once per run)

- `manifest.json`: UE version, editor BuildId (`55116800`), Fab version,
  project copy path, capture mode (`PIE` / `standalone` / `packaged`),
  resolution, graphics settings, `modified: "none"`, `fresh_profile: true`.
- Video (OBS / Game Bar) at fixed `60` or `120` fps (record actual rate so
  frames convert cleanly to canonical `120 Hz` `SimTick`s).
- `Saved/Logs/` untouched + `notes.md` with exact event ordering.

---

## 1. Inventory (audit rows 19, 15, 20, 21 — `HYPER_SPEC.md` §1)

- **Map / exhibit:** Storage / wardrobe exhibit (authored chests + preserving
  bin + backpack).
- **Exact inputs to record:**
  1. Open player bag: confirm slot count (`36`?), base weight limit (`250.0`?),
     and default stack cap (`100`?).
  2. Add items past weight limit (`> 250.0`) and attempt overdraft remove:
     confirm **zero partial mutation** on rejection.
  3. Split a stack of `100` perishable food into `60 + 40`; wait until decay
     starts, then merge back: record whether merged stack keeps the **older**
     `age_ticks`.
  4. Hold 1 perishable item in bag vs 1 in preserving bin until front unit
     decays: record exact elapsed time (`1,000 s = 120,000 ticks` vs
     `4,000 s = 480,000 ticks`) and emitted byproduct.
  5. Attempt to transfer a **nested container** into a chest (must reject).
  6. Open every equipment slot (`E_Equipment_Slots`): capture exact **15-slot**
     list, `Masculine`/`Feminine` profile check, worn backpack `+100` weight /
     `+10` slot grant, and full-bag swap rejection.
  7. Open a seeded loot chest twice (confirm spent loot stays spent).
- **Resolves gaps:** `gap_spec1_equipment_slot_count_matches_hyper_15_slots`,
  `gap_spec1_inventory_tracks_perishable_age_and_merge_older_age`,
  multi-player concurrent container access & disconnect rollback.

## 2. Crafting (audit rows 22, 25 — `HYPER_SPEC.md` §2)

- **Map / exhibit:** **production** exhibit (sawmill/workbench + fuel station
  + primitive workbench).
- **Exact inputs to record:**
  1. Verify queue capacity: **personal/portable (`4`?)** vs **station (`6`?)**.
  2. **Normal run:** place `10` logs in station storage, queue `5` batches of
     `4` planks, bring station online, wait for batch 1 (`5 s = 600 ticks`?),
     then cancel. Record queue before/after batch 1, elapsed time, storage vs
     bag output, XP grant time, reserved inputs, and exact cancel refund
     (`8` logs, `4` planks kept).
  3. **Blocked-output run:** repeat with output storage full when batch 1
     finishes. Record whether progress **freezes** (no dropped output), exact
     **retry cadence** (`1 s = 120 ticks`?), and delivery once 1 slot frees.
  4. **Fuel run:** ignite logs/coal (`60 s = 7,200 ticks`), planks
     (`35 s = 4,200 ticks`), sticks (`15 s = 1,800 ticks`). Leave queue idle
     and record whether fuel keeps burning; let fuel hit `0` mid-batch and
     record whether `elapsed_ticks` freezes without reset.
  5. **Carried craft run:** enqueue personal recipe, verify inputs debit at
     **batch completion** (not upfront enqueue).
  6. **Lesson / Sprinkler run:** consume a lesson item twice (already-known
     must reject without consuming item); capture `Items.Farming.Tool.Sprinkler`
     row/unlock/output if present in your edition.
- **Resolves gaps:** `gap_spec2_crafting_blocked_output_must_retry_instead_of_dropping`,
  `gap_spec2_crafting_fuel_burner_pauses_and_burns_when_idle`,
  authoritative blocked-output retry cadence, `100 Hz` vs `120 Hz` duration
  rounding (`gap_spec5_duration_to_ticks_uses_half_up_rounding_at_120hz`).

## 3. Building Snap Sockets (audit rows 42, 43 — `HYPER_SPEC.md` §3)

- **Map / exhibit:** Building exhibit / flat terrain + slope + obstacle pad
  (`DT_Buildables` + `BP_Buildable_Base`).
- **Exact inputs to record:**
  1. Enter build mode (`Trace_Build_Distance = 10 m`), place grounded
     foundation, snap a wall/ceiling/ramp/stairs onto its sockets: record
     **capture radius**, **priority tie-break** when 2 sockets are close, and
     **`rotate_while_snapped` step angles**.
  2. Toggle `IA_OverrideToNoSnapping`: confirm free placement works and
     `snap_only` rejects without a socket (note: check all 32 `DT_Buildables`
     rows for any `snap_only = true`).
  3. Aim onto steep slope (`> max_angle`, incl. vertical wall for
     `Torch_Wall`) and overlapping obstacle: capture exact valid/invalid
     transitions and trace ray distance.
  4. Ghost lifecycle (`UnderConstruction` → `Try Add Resource` with
     `Global_Add_All_Available_Resources_On_Interact = true` → `Finished`).
  5. Build a spline `Defence_Wooden_Wall` (straight + bowed): record control
     point spacing, max length, segment count, and scaled resource cost.
  6. **Repair / Upgrade / Dismantle:** repair a damaged piece, upgrade tier
     (`Thatch → Wooden → Stone`), dismantle a **station/chest with active
     stock & reservations**, and dismantle with a **full player bag**.
     Record exact refund determinism and whether live stations block dismantle.
- **Resolves gaps:** `gap_spec3_building_dismantle_preserves_salvage_when_bag_full_and_blocks_live_station`,
  exact socket capture radius/tie-break, remaining 33 unextracted
  `F_Buildable_Info` fields (`13/46` currently extracted).

## 4. Stat Modifiers (audit rows 9, 11, 15, 16 — `HYPER_SPEC.md` §4)

- **Map / exhibit:** **`LI_Levels`** (fresh L1 profile + `250 XP` pickup) and
  equipment/attachment test stand.
- **Exact inputs to record:**
  1. On **fresh L1** profile, collect the **`250 XP`** pickup and keep the
     HUD open `>= 5 s`. Record frame times for displayed XP, level labels,
     skill point pool grants, and unlocks across thresholds **`50`**, **`68`**,
     **`107`**, settling at **`L4, 25 / 130`?** (plus `2.0 s = 240 ticks` HUD
     display snap vs instant guest settle).
  2. Verify **`Skill.Melee`** presence (`29` tracks in `AC_PS_LevelManager`
     vs `28` `Skill.*` persistent attributes in `AC_CH_Attribute_Manager_Base`).
  3. Combine **concurrent modifiers** targeting one attribute (base + equipped
     item + weapon attachment + active state effect + skill curve): record
     exact stacking order (`Add` before `Multiply`? `Override` precedence?).
  4. Unequip a `Maximum Health` / weight-granting accessory while above the
     new cap: record whether current value clamps immediately or flags
     over-cap.
  5. Capture numeric **`DT_Equipment` / `F_Ammo`** damage & attachment deltas
     if permitted on the private oracle log (do not commit raw Fab data).
- **Resolves gaps:** `gap_spec4_stat_modifiers_reject_or_clamp_non_finite_values`,
  concurrent modifier precedence, `Skill.Melee` mapping, `2.0x` XP factor
  application, `Items.Attachment.*` count (`37` vs `50`).

## 5. Survival Vitals (audit rows 9, 10, 4 — `HYPER_SPEC.md` §5)

- **Map / exhibit:** **`LI_Attributes`** (status pads + consumables +
  `LI_ActorHealth` props) and **swimming pool**.
- **Exact inputs to record:**
  1. Capture the **exact vitals list** (confirm **8** decoded meters +
     derived `Health`, vs audit §4's **10** with `Health`/`Magic` — record
     `Mana` vs `Magic` and `Weight`).
  2. Trigger **coincident pulse & expiry** (e.g., `Bleeding` at `5.0 s =
     600 ticks` if timer expires on pulse tick): confirm **pulse applies
     BEFORE expiry**.
  3. Apply `Wet` → let expire / remove active → confirm **`Damp` successor**
     fires. Remove an **absent** `Wet` → confirm strict **no-op** (no `Damp`).
  4. Apply `Bleeding` repeatedly (`N >= 10` fresh profiles/tries if practical)
     and record exact auto-recovery deadlines (`~10 s = 1,200 ticks` at 75% vs
     `~120 s = 14,400 ticks` at 25%) and save/reload persistence.
  5. Dive underwater until oxygen hits `0`, then surface: verify `100.0`
     start, **`-4.0 / s`** underwater drain, **`-4.0 Health / s`** at `0`
     oxygen, and **`+30.0 / s`** air regen.
  6. Cross **`Low Range Threshold`** downward and upward (`Energy`/`Food` = `5`;
     `Health`/`Hydration`/`Mana`/`Oxygen`/`Stamina` = `10`) and confirm
     low/zero effects attach and detach cleanly.
  7. Damage an **`LI_ActorHealth`** exhibit (`[50,100,25]` etc.) down to `0`
     and capture exact `HealthZero` event / prop destruction timing.
  8. Capture non-integer authored timer durations (e.g., `0.01 s`) to settle
     **half-up vs `.ceil()`** rounding at `120 Hz`.
- **Resolves gaps:** `gap_spec5_duration_to_ticks_uses_half_up_rounding_at_120hz`,
  `gap_spec5_vitals_authoritative_matches_scheduled_bleeding_auto_recovery`,
  `8` vs `10` vitals discrepancy, `Health On Revive` / `.Downed` flow.

---

## Mac Consumption Command (once evidence pack is copied)

```sh
python3 scripts/compare_hyper_reference.py \
  --native /tmp/hyper-reference/results.json \
  --original port_mounts/oracle-runs/<run-id>/traces/positions.json \
  --frame <name> --position-tolerance-m 0.05 --tick-tolerance 1
```

Then run (only after the Cargo slot is free):

```sh
cargo test -p foreplay-sim --test hyper_spec_oracle
cargo test -p foreplay-sim --test hyper_spec_oracle -- --ignored
```
