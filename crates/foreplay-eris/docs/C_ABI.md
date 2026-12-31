# Foreplay Eris Society C-ABI Guide

`crates/foreplay-eris/include/foreplay_eris_society.h` exposes `foreplay-eris::society::cartridge` as a C11/C++17 ABI over an opaque `ErisCityCartridge` handle so Unity, Godot, Unreal, C/C++, Python (`ctypes`/`cffi`), or WASM hosts can embed a deterministic living city simulation without Rust internals or a renderer.

## API Surface

- **v1 (6 symbols, preserved unchanged):** `eris_cartridge_new`, `eris_cartridge_free`, `eris_cartridge_step_hour`, `eris_cartridge_report_crash`, `eris_cartridge_checksum`, `eris_culture_eval_8`.
- **v2 (15 symbols, explicit `int32_t` status codes):** `eris_cartridge_create_v2`, `eris_cartridge_step_hour_v2`, `eris_cartridge_report_crash_v2`, `eris_cartridge_report_road_block`, `eris_cartridge_report_supply_shortage`, `eris_cartridge_apply_reality_check`, `eris_cartridge_checksum_v2`, `eris_cartridge_edge_count`, `eris_cartridge_edge_congestion`, `eris_cartridge_delayed_units`, `eris_cartridge_ledger_delta_cents`, `eris_cartridge_active_meme_count`, `eris_cartridge_active_meme_id`, `eris_cartridge_active_meme_headline`, `eris_cartridge_culture_field_for_town`.
- **v3 (5 symbols, exact dual-culture & closed-loop crowd acoustics):** `eris_cartridge_dual_culture_for_town`, `eris_dual_culture_eval_5`, `eris_dual_culture_eval_traits`, `eris_cartridge_town_ambient_db`, `eris_cartridge_barge_in_count`.
- **v3.1 (2 symbols, sub-hour stepping & bounded Time-Crystal forecast — 28 exports total):** `eris_cartridge_step_seconds`, `eris_time_crystal_forecast`.

### Constants & Status Codes

| Constant | Value | Meaning |
|---|---|---|
| `ERIS_MAX_CARTRIDGE_EDGES` | `1000000u` | Allocation cap preventing `isize::MAX` overflow (`wasm32`) / OOM |
| `ERIS_MAX_FORECAST_QUARTERS` | `100000u` | Quarter cap for `eris_time_crystal_forecast` preventing OOM |
| `ERIS_CULTURE_AXES` | `8u` | Lanes in a town's 32-byte `CultureField` vector |
| `ERIS_DUAL_CULTURE_LANES` | `8u` | Channels in a town's 32-byte `DualCultureField` vector |
| `ERIS_DUAL_PROFILE_LANES` | `5u` | Trait-profile lanes read by `eris_dual_culture_eval_5` / `eris_dual_culture_eval_traits` |
| `ERIS_OK` | `0` | Success |
| `ERIS_ERR_NULL` | `-1` | Required pointer argument was `NULL` |
| `ERIS_ERR_INVALID_EDGES` | `-2` | `edges == 0` or `edges > ERIS_MAX_CARTRIDGE_EDGES` |
| `ERIS_ERR_OOB_EDGE` | `-3` | Road edge index out of bounds |
| `ERIS_ERR_INVALID_TOWN` | `-4` | Town ID out of bounds |
| `ERIS_ERR_BUFFER_TOO_SMALL` | `-5` | Headline buffer smaller than `*out_len` |
| `ERIS_ERR_NOT_FOUND` | `-6` | Requested meme ID or index does not exist |
| `ERIS_ERR_INVALID_VALUE` | `-7` | Invalid numeric input (e.g. non-finite `contradiction`/`distance_m`, invalid `dt_seconds`, or `quarters` outside `1..=ERIS_MAX_FORECAST_QUARTERS`) |
| `ERIS_ERR_PANIC` | `-8` | Internal Rust panic caught at the FFI firewall |

### `ErisForecastResult` Layout (`72` bytes, `#[repr(C)]`)

| Offset | Field | Type | Meaning |
|---|---|---|---|
| `0` | `final_population` | `uint64_t` | Total baseline population at forecast end |
| `8` | `baseline_cash_drift_cents` | `int64_t` | Baseline zero-sum drift (saturated from `i128`) |
| `16` | `fork_cash_drift_cents` | `int64_t` | Forked zero-sum drift (saturated from `i128`) |
| `24` | `delta_households_cents` | `int64_t` | `fork - baseline` household cash (saturated) |
| `32` | `delta_merchants_cents` | `int64_t` | `fork - baseline` merchant cash (saturated) |
| `40` | `delta_food_stock` | `int64_t` | `fork - baseline` food stock (saturated) |
| `48` | `delta_shortages` | `int64_t` | `fork - baseline` cumulative shortages |
| `56` | `timeline_checksum` | `uint64_t` | FNV-1a 64-bit checksum of baseline end timeline |
| `64` | `final_day` | `uint32_t` | Simulated day reached by the forecast |
| `68` | `quarters` | `uint32_t` | Number of simulated quarters |

## Safety & Contract Rules

1. **Thread safety:** Externally synchronized. No internal mutexes exist. Calls taking `ErisCityCartridge *` require exclusive access; calls taking `const ErisCityCartridge *` may run concurrently only when no writer is active.
2. **Allocator match:** Release every non-`NULL` handle from `eris_cartridge_new` or `eris_cartridge_create_v2` via `eris_cartridge_free` at most once. Do not call `free()` or `delete` on it.
3. **Panic firewall:** All v2, v3, and v3.1 status-returning functions wrap execution in `catch_unwind(AssertUnwindSafe(...))` and return `ERIS_ERR_PANIC` rather than unwinding across `extern "C"`.
4. **UTF-8 headline buffers:** `eris_cartridge_active_meme_headline` writes raw UTF-8 bytes without guaranteeing a trailing NUL byte. Always trust `*out_len`. On `ERIS_ERR_BUFFER_TOO_SMALL`, `*out_len` holds the required byte length for retry.
5. **Unaligned / overlapping pointers & compact dual-culture buffers:** `eris_culture_eval_8` reads 8 `float` lanes and `eris_dual_culture_eval_5` / `eris_dual_culture_eval_traits` read only the first `ERIS_DUAL_PROFILE_LANES` (5) `float` lanes via `read_unaligned`. Callers may pass unaligned or overlapping pointers (including pointing to the same array), and may pass either a full 8-float `DualCultureField` buffer from `eris_cartridge_dual_culture_for_town` or a compact 5-float buffer. All v2/v3/v3.1 scalar and vector readbacks write via `write_unaligned`.
6. **Ledger delta precision:** `eris_cartridge_ledger_delta_cents` computes the sum in `i128` and saturates to `INT64_MIN..=INT64_MAX` (exact for all realistic ledgers).
7. **Closed-loop acoustics & barge-in:** `eris_cartridge_town_ambient_db` rejects non-finite `distance_m` (`NaN`/`±inf`) with `ERIS_ERR_INVALID_VALUE` and returns the town's closed-loop crowd noise floor (`ambient_db_spl`). `eris_cartridge_barge_in_count` counts live, non-debunked breaking alerts (`kind.is_interrupt() && sentiment.is_finite() && sentiment >= 0.0`).
8. **Sub-hour stepping & bounded forecasts (v3.1):** `eris_cartridge_step_seconds` rejects non-finite, negative, or oversized (`> 2678400.0f` seconds = 31 days) `dt_seconds` with `ERIS_ERR_INVALID_VALUE`, treats `±0.0f` as a no-op, and accumulates sub-hour remainders so `2 * 1800.0f` matches `eris_cartridge_step_hour_v2()` exactly. `eris_time_crystal_forecast` rejects `NULL` `out_result` (`ERIS_ERR_NULL`) and `quarters == 0 || quarters > ERIS_MAX_FORECAST_QUARTERS` (`ERIS_ERR_INVALID_VALUE`), writing a deterministic `ErisForecastResult` matching `TimeCrystalTimeline::simulate_counterfactual`.

## Minimal C11 Host Example

```c
#include <stdio.h>
#include "foreplay_eris_society.h"

int main(void) {
    ErisCityCartridge *city = NULL;
    if (eris_cartridge_create_v2(64u, 4u, 100000, 50000, 50000, 200u, &city) != ERIS_OK) {
        return 1;
    }

    uint32_t incident_id = 0u;
    if (eris_cartridge_report_crash_v2(city, 3u, 42u, 4u, &incident_id) == ERIS_OK) {
        eris_cartridge_step_seconds(city, 1800.0f);
        eris_cartridge_step_seconds(city, 1800.0f);
    }

    ErisForecastResult forecast = {0, 0, 0, 0, 0, 0, 0, 0, 0u, 0u};
    if (eris_time_crystal_forecast(16u, 500u, 30u, 25000, 100u, &forecast) == ERIS_OK) {
        printf("forecast day=%u pop=%llu drift=%lld\n",
               forecast.final_day,
               (unsigned long long)forecast.final_population,
               (long long)forecast.fork_cash_drift_cents);
    }

    uint64_t checksum = 0u;
    float axes[ERIS_CULTURE_AXES] = {0.0f};
    float dual[ERIS_DUAL_CULTURE_LANES] = {0.0f};
    float ambient_db = 0.0f;
    uint32_t barge_ins = 0u;
    eris_cartridge_checksum_v2(city, &checksum);
    eris_cartridge_culture_field_for_town(city, 0u, axes);
    eris_cartridge_dual_culture_for_town(city, 0u, dual);
    eris_cartridge_town_ambient_db(city, 0u, 500u, 10.0f, &ambient_db);
    eris_cartridge_barge_in_count(city, 0u, &barge_ins);
    float affinity = eris_dual_culture_eval_traits(dual, 64u, 180u, 120u, 200u);
    (void)affinity;

    uint8_t headline[256];
    size_t len = 0u;
    if (eris_cartridge_active_meme_headline(city, 0u, 0u, headline, sizeof(headline), &len) == ERIS_OK) {
        printf("headline (%zu bytes): %.*s\n", len, (int)len, (const char *)headline);
    }

    eris_cartridge_free(city);
    return 0;
}
```

## Packaging as `cdylib` / `staticlib` (Opt-In Wrapper)

`crates/foreplay-eris/Cargo.toml` intentionally remains a plain `lib` crate in this workspace. This matches the repository convention established by `crates/foreplay-colossus/Cargo.toml`, where only the opt-in `[[example]] colossus_page` target sets `crate-type = ["cdylib"]`. Adding `cdylib`/`staticlib` directly to `foreplay-eris` would slow down and expand every downstream Rust build (`foreplay-player`, editor, tests) and risk symbol/link conflicts in workspace builds.

To ship a shared or static library to a non-Rust host, create a tiny standalone wrapper crate outside the main dependency graph:

```toml
# eris-society-cabi/Cargo.toml
[package]
name = "eris-society-cabi"
version = "0.1.0"
edition = "2024"
license = "MPL-2.0"

[lib]
name = "foreplay_eris_society"
crate-type = ["cdylib", "staticlib"]

[dependencies]
foreplay-eris = { path = "../crates/foreplay-eris" }
```

```rust
// eris-society-cabi/src/lib.rs
pub use foreplay_eris::society::cartridge::*;
```

Build with:

```sh
cargo build --release --manifest-path eris-society-cabi/Cargo.toml
```

Artifacts produced under `target/release/`:
- **macOS:** `libforeplay_eris_society.dylib`, `libforeplay_eris_society.a`
- **Linux:** `libforeplay_eris_society.so`, `libforeplay_eris_society.a`
- **Windows:** `foreplay_eris_society.dll`, `foreplay_eris_society.dll.lib`, `foreplay_eris_society.lib`

Pair the artifact with `crates/foreplay-eris/include/foreplay_eris_society.h`. On Linux/macOS, link the host against `-lforeplay_eris_society` (plus platform system libs such as `-lpthread -ldl -lm` when linking the `staticlib`).

## Verification

- Header drift check + strict C11/C++17 syntax test:
  ```sh
  cargo test -p foreplay-eris --test c_abi_header_smoke
  ```
- Full v2 + v3 C-ABI contract tests:
  ```sh
  cargo test -p foreplay-eris --test cartridge_v2_abi --test cartridge_v3_abi
  ```
- Direct compiler check without Cargo:
  ```sh
  cc -std=c11 -fsyntax-only -Wall -Wextra -Werror -pedantic \
    -Icrates/foreplay-eris/include host_check.c
  c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -pedantic -x c++ \
    -Icrates/foreplay-eris/include host_check.c
  ```
