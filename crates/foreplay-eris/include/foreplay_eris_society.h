/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

/**
 * @file foreplay_eris_society.h
 * @brief C11/C++17 ABI header for the Foreplay Eris living-society cartridge.
 *
 * Exposes `foreplay-eris::society::cartridge` behind an opaque handle so C,
 * C++, Unity, Godot, Unreal, Python, or WASM hosts can embed a deterministic
 * city simulation without coupling to Rust internals or a renderer.
 *
 * Contract summary:
 * - **Thread safety:** Externally synchronized. The cartridge has no internal
 *   locks. Mutable functions (`ErisCityCartridge *`) require exclusive access;
 *   read-only functions (`const ErisCityCartridge *`) may run concurrently
 *   only when no thread mutates the cartridge.
 * - **Allocator match:** Every non-NULL handle returned by
 *   `eris_cartridge_new()` or `eris_cartridge_create_v2()` must be released
 *   via `eris_cartridge_free()` at most once. Never pass a handle to `free()`
 *   or `delete`.
 * - **Panic firewall:** All v2 functions execute inside
 *   `catch_unwind(AssertUnwindSafe(...))` and return `ERIS_ERR_PANIC` rather
 *   than unwinding across `extern "C"`.
 * - **UTF-8 headline buffers:** `eris_cartridge_active_meme_headline()` writes
 *   raw UTF-8 bytes without guaranteeing a trailing NUL terminator. Always
 *   use `*out_len` as the authoritative byte length.
 * - **Alignment and aliasing:** `eris_culture_eval_8()` reads 8 `float` lanes
 *   using unaligned loads; `axes` and `weights` may be unaligned and may
 *   overlap (including pointing to the same array).
 */

#ifndef FOREPLAY_ERIS_SOCIETY_H
#define FOREPLAY_ERIS_SOCIETY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Hard allocation cap preventing `isize::MAX` overflow (e.g. `wasm32`) or OOM DoS. */
#define ERIS_MAX_CARTRIDGE_EDGES 1000000u

/** Number of semantic lanes in a town's 32-byte `CultureField` vector:
 *  `[danger, scarcity, status, humor, outrage, novelty, trust, local]`. */
#define ERIS_CULTURE_AXES 8u

/** @name Status codes (`int32_t`) returned by all v2 functions.
 *  @{ */
#define ERIS_OK                   0
#define ERIS_ERR_NULL             (-1)
#define ERIS_ERR_INVALID_EDGES    (-2)
#define ERIS_ERR_OOB_EDGE         (-3)
#define ERIS_ERR_INVALID_TOWN     (-4)
#define ERIS_ERR_BUFFER_TOO_SMALL (-5)
#define ERIS_ERR_NOT_FOUND        (-6)
#define ERIS_ERR_INVALID_VALUE    (-7)
#define ERIS_ERR_PANIC            (-8)
/** @} */

/** Opaque handle owned by an external host. Must be freed via `eris_cartridge_free()`. */
typedef struct ErisCityCartridge ErisCityCartridge;

/* ==========================================================================
 * v1 API (preserved unchanged for backwards compatibility)
 * ========================================================================== */

/**
 * Allocates a new ring-city cartridge.
 * Returns NULL if `edges == 0 || edges > ERIS_MAX_CARTRIDGE_EDGES` or on error.
 * Free with `eris_cartridge_free()`.
 */
ErisCityCartridge *eris_cartridge_new(
    uint32_t edges,
    uint16_t towns,
    int64_t treasury_cents,
    int64_t merchants_cents,
    int64_t households_cents,
    uint32_t depot_stock);

/**
 * Frees a cartridge previously returned by `eris_cartridge_new()` or
 * `eris_cartridge_create_v2()`. Safe to call with NULL.
 * Must be called at most once per live handle (externally synchronized).
 */
void eris_cartridge_free(ErisCityCartridge *ptr);

/**
 * Steps the cartridge forward by one simulated hour.
 * Returns `1` on success, `0` on NULL or error.
 */
uint32_t eris_cartridge_step_hour(ErisCityCartridge *ptr);

/**
 * Reports a physical crash on `edge` (`severity` `1..=5`).
 * Returns the assigned incident ID on success, or `0` on failure.
 */
uint32_t eris_cartridge_report_crash(
    ErisCityCartridge *ptr,
    uint32_t edge,
    uint32_t driver,
    uint8_t severity);

/**
 * Returns the deterministic FNV-1a 64-bit state checksum, or `0` on NULL/error.
 */
uint64_t eris_cartridge_checksum(const ErisCityCartridge *ptr);

/**
 * Zero-alloc, NaN-safe 8-axis culture dot product.
 * Returns `0.0f` if either pointer is NULL.
 * Both `axes` and `weights` must point to at least `ERIS_CULTURE_AXES` (8)
 * readable `float` values; unaligned and overlapping pointers are allowed
 * (implemented with `read_unaligned`).
 */
float eris_culture_eval_8(const float *axes, const float *weights);

/* ==========================================================================
 * v2 API (explicit `int32_t` status codes, full incidents, readbacks)
 * ========================================================================== */

/**
 * Allocates a new ring-city cartridge and writes the handle to `*out_ptr`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_EDGES`, or `ERIS_ERR_PANIC`.
 * On error, `*out_ptr` is not left owning a live handle. Free with `eris_cartridge_free()`.
 */
int32_t eris_cartridge_create_v2(
    uint32_t edges,
    uint16_t towns,
    int64_t treasury_cents,
    int64_t merchants_cents,
    int64_t households_cents,
    uint32_t depot_stock,
    ErisCityCartridge **out_ptr);

/**
 * Steps the cartridge forward by one simulated hour.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_step_hour_v2(ErisCityCartridge *ptr);

/**
 * Reports a physical crash on `edge` (`severity` `1..=5`) and writes the
 * incident ID to `*out_incident_id`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_OOB_EDGE`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_report_crash_v2(
    ErisCityCartridge *ptr,
    uint32_t edge,
    uint32_t driver,
    uint8_t severity,
    uint32_t *out_incident_id);

/**
 * Reports a road block on `edge` (`severity` `1..=5`) and writes the
 * incident ID to `*out_incident_id`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_OOB_EDGE`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_report_road_block(
    ErisCityCartridge *ptr,
    uint32_t edge,
    uint8_t severity,
    uint32_t *out_incident_id);

/**
 * Reports a supply shortage at `town`/`depot_edge` for `deficit_units` crates
 * and writes the incident ID to `*out_incident_id`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_TOWN`,
 * `ERIS_ERR_OOB_EDGE`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_report_supply_shortage(
    ErisCityCartridge *ptr,
    uint16_t town,
    uint32_t depot_edge,
    uint32_t deficit_units,
    uint32_t *out_incident_id);

/**
 * Applies a reality-check contradiction signal to an active meme.
 * `contradiction` must be finite (non-finite values return `ERIS_ERR_INVALID_VALUE`).
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_VALUE`,
 * `ERIS_ERR_NOT_FOUND`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_apply_reality_check(
    ErisCityCartridge *ptr,
    uint32_t meme_id,
    float contradiction);

/**
 * Writes the deterministic FNV-1a 64-bit state checksum to `*out_checksum`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_checksum_v2(
    const ErisCityCartridge *ptr,
    uint64_t *out_checksum);

/**
 * Writes the number of road edges in the cartridge to `*out_edges`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_edge_count(
    const ErisCityCartridge *ptr,
    uint32_t *out_edges);

/**
 * Writes the current congestion ratio for `edge` to `*out_congestion`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_OOB_EDGE`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_edge_congestion(
    const ErisCityCartridge *ptr,
    uint32_t edge,
    float *out_congestion);

/**
 * Writes the total currently delayed supply units to `*out_units`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_delayed_units(
    const ErisCityCartridge *ptr,
    uint32_t *out_units);

/**
 * Writes the supply ledger delta in cents to `*out_delta`.
 * Computed internally using `i128` and saturated to `INT64_MIN..=INT64_MAX`
 * (exact for all realistic ledgers).
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_ledger_delta_cents(
    const ErisCityCartridge *ptr,
    int64_t *out_delta);

/**
 * Writes the number of active memes for `town` to `*out_count`.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_TOWN`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_active_meme_count(
    const ErisCityCartridge *ptr,
    uint16_t town,
    uint32_t *out_count);

/**
 * Writes the stable meme ID of active meme `index` in `town` to `*out_meme_id`.
 * Use this ID with `eris_cartridge_apply_reality_check()` (incident IDs may
 * diverge when repeated reports coalesce into an existing meme).
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_TOWN`,
 * `ERIS_ERR_NOT_FOUND`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_active_meme_id(
    const ErisCityCartridge *ptr,
    uint16_t town,
    uint32_t index,
    uint32_t *out_meme_id);

/**
 * Copies the UTF-8 headline bytes of active meme `index` in `town` into
 * `out_buf` (capacity `buf_cap` bytes) and writes the headline byte length to
 * `*out_len`.
 *
 * No trailing NUL byte is guaranteed; treat `[out_buf, out_buf + *out_len)`
 * as raw UTF-8 bytes. When `buf_cap` is smaller than the required byte length,
 * `*out_len` receives the required length and `ERIS_ERR_BUFFER_TOO_SMALL` is
 * returned so the caller can resize and retry.
 *
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_TOWN`,
 * `ERIS_ERR_NOT_FOUND`, `ERIS_ERR_BUFFER_TOO_SMALL`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_active_meme_headline(
    const ErisCityCartridge *ptr,
    uint16_t town,
    uint32_t index,
    uint8_t *out_buf,
    size_t buf_cap,
    size_t *out_len);

/**
 * Writes the 8-lane `CultureField` vector for `town` to `out_axes`.
 * `out_axes` must point to writable storage for at least `ERIS_CULTURE_AXES` (8)
 * `float` values.
 * Returns `ERIS_OK`, `ERIS_ERR_NULL`, `ERIS_ERR_INVALID_TOWN`, or `ERIS_ERR_PANIC`.
 */
int32_t eris_cartridge_culture_field_for_town(
    const ErisCityCartridge *ptr,
    uint16_t town,
    float *out_axes);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FOREPLAY_ERIS_SOCIETY_H */
