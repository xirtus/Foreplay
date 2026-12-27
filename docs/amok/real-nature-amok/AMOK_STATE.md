# AMOK State — Real Nature Wave 3

**Slug:** `real-nature-amok`  
**Branch:** `gemini/real-nature-shared` (merged with `origin/master` incl. `#960`, `#971`, `#973`, `#978`, `#980`)  
**Comms:** `#889` (`8107515039`), `#979` (`8107515296`), `#962` (`8107515548`), `#953` (`8107515774`)

## Serial Spine (`S0` — Complete)
- `crates/foreplay-nature` (`MPL-2.0`, `#![forbid(unsafe_code)]`, 13/13 tests, clippy clean)
- `origin/master` merged cleanly (zero conflicts with `#960` `Wound`)
- Pushed `origin/gemini/real-nature-shared`

## Wave 3 Parallel Slices (Strictly Disjoint)
| Slice | Worker | Owned Files | Upstream | Status |
| --- | --- | --- | --- | --- |
| `S1` | `Wound` mass conservation | `crates/foreplay-fauna/src/wound.rs`, `crates/foreplay-fauna/tests/wound.rs` | `#960` + `RN-01` | In progress |
| `S2` | `foreplay-rushes` 150% CLI/GUI polish | `crates/foreplay-rushes/src/{main,window}.rs` | `RN-02` + `W2-B` | In progress |
| `S3` | `foreplay-nature` 150% hardening + provenance dump | `crates/foreplay-nature/src/{bite,patch_water,measure,gut,lib}.rs`, `tests/shared_contracts.rs` | `W2-A` | In progress |
| `S4` | `marine_innards` exact hull proof + real SVG telemetry | `crates/foreplay-fauna/tests/marine_innards.rs` | `RN-05` | In progress |

## Premortem Guards
1. Zero edits to `Cargo.toml` / `Cargo.lock` in Wave 3.
2. Zero overlap between `S1` (`wound.rs`, `tests/wound.rs`) and `S4` (`tests/marine_innards.rs`).
3. Every worker uses isolated `CARGO_TARGET_DIR=/tmp/amok-rn-<slice>`.
4. No hand-drawn fake diagrams: visual assets generated strictly from real code/test output.
