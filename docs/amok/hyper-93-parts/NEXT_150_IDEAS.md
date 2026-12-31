# Next 150% Ideas (Cross-Slice Backlog)

1. **Shared `foreplay-ir::finite_math` Substrate:** Promote the nearly identical `finite_math.rs` + canonical `Fnv1a64` helpers created independently in `foreplay-sim`, `foreplay-ai`, and `foreplay-fps` into a single `MPL-2.0` module in `foreplay-ir` (shared across `foreplay-sim`, `foreplay-ai`, `foreplay-fps`, `foreplay-rpg`, `foreplay-abilities`, `foreplay-core`).
2. **Direct `RepairableTraceHarness` Wiring on Wave 1–4 Sim/AI/FPS Sheets:** Expose parameter-override constructors on `HyperFPS`, `CombatSystem`, `WingsuitAerial`, and `EncounterDirector` so `hyper_oracle_diff` can automatically calibrate UE 5.8 constants on the very first Windows BuildId `55116800` recording drop.
3. **CI 93-Row Parity Dashboard Artifact:** Emit `hyper_oracle_diff --parity-json docs/ports/hyper-gamedev-suite/parity.json --parity-matrix` as a read-only artifact on PRs touching Hyper crates.
4. **Wave 5–9 Remaining 36 `foreplay-player` `hyper*` Bindings:** Add `OracleTrace` emitters to the 36 UI/session/map/save/replication modules inside `crates/foreplay-player/src/` (`hyper*` modules) once core gameplay tracks stabilize.
