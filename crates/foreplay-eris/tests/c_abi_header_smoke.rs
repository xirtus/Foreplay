// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Drift and C11/C++17 syntax/type smoke tests for `include/foreplay_eris_society.h`.
//!
//! 1. Confirms every `ERIS_*` constant and every `#[unsafe(no_mangle)]` v1+v2+v3+v3.1
//!    export in `src/society/cartridge.rs` matches `include/foreplay_eris_society.h`
//!    bidirectionally (zero drift).
//! 2. Compiles a temporary smoke file with `cc -std=c11 -fsyntax-only -Wall
//!    -Wextra -Werror -pedantic` (and `c++ -std=c++17` when installed),
//!    gracefully skipping only if the compiler binary is absent on the host.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const EXPECTED_STATUS_CODES: &[(&str, i32)] = &[
    ("ERIS_OK", 0),
    ("ERIS_ERR_NULL", -1),
    ("ERIS_ERR_INVALID_EDGES", -2),
    ("ERIS_ERR_OOB_EDGE", -3),
    ("ERIS_ERR_INVALID_TOWN", -4),
    ("ERIS_ERR_BUFFER_TOO_SMALL", -5),
    ("ERIS_ERR_NOT_FOUND", -6),
    ("ERIS_ERR_INVALID_VALUE", -7),
    ("ERIS_ERR_PANIC", -8),
];

const EXPECTED_SYMBOLS: &[&str] = &[
    // v1 (6 symbols)
    "eris_cartridge_new",
    "eris_cartridge_free",
    "eris_cartridge_step_hour",
    "eris_cartridge_report_crash",
    "eris_cartridge_checksum",
    "eris_culture_eval_8",
    // v2 (15 symbols)
    "eris_cartridge_create_v2",
    "eris_cartridge_step_hour_v2",
    "eris_cartridge_report_crash_v2",
    "eris_cartridge_report_road_block",
    "eris_cartridge_report_supply_shortage",
    "eris_cartridge_apply_reality_check",
    "eris_cartridge_checksum_v2",
    "eris_cartridge_edge_count",
    "eris_cartridge_edge_congestion",
    "eris_cartridge_delayed_units",
    "eris_cartridge_ledger_delta_cents",
    "eris_cartridge_active_meme_count",
    "eris_cartridge_active_meme_id",
    "eris_cartridge_active_meme_headline",
    "eris_cartridge_culture_field_for_town",
    // v3 (5 symbols)
    "eris_cartridge_dual_culture_for_town",
    "eris_dual_culture_eval_5",
    "eris_dual_culture_eval_traits",
    "eris_cartridge_town_ambient_db",
    "eris_cartridge_barge_in_count",
    // v3.1 (2 symbols — 28 exports total)
    "eris_cartridge_step_seconds",
    "eris_time_crystal_forecast",
];

fn manifest_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn parse_i32_token(raw: &str) -> Option<i32> {
    let no_comment = raw.split("//").next().unwrap_or(raw);
    let trimmed = no_comment
        .trim()
        .trim_end_matches(';')
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim();
    let no_suffix = trimmed.strip_suffix("i32").unwrap_or(trimmed).trim();
    let cleaned = no_suffix.replace('_', "");
    cleaned.parse::<i32>().ok()
}

fn parse_header_defines(header: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in header.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("#define") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        let Some(value) = parts.next() else {
            continue;
        };
        map.insert(name.to_owned(), value.to_owned());
    }
    map
}

fn parse_rust_i32_consts(src: &str) -> BTreeMap<String, i32> {
    let mut map = BTreeMap::new();
    for line in src.lines() {
        let trimmed = line.trim();
        let Some(after_const) = trimmed.strip_prefix("pub const ") else {
            continue;
        };
        let Some((lhs, rhs)) = after_const.split_once('=') else {
            continue;
        };
        let name = lhs.split(':').next().unwrap_or("").trim();
        if let Some(val) = parse_i32_token(rhs) {
            map.insert(name.to_owned(), val);
        }
    }
    map
}

fn parse_rust_no_mangle_fns(src: &str) -> BTreeSet<String> {
    let mut exports = BTreeSet::new();
    let lines: Vec<&str> = src.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        if !line.trim().starts_with("#[unsafe(no_mangle)]") {
            continue;
        }
        // Scan forward to the `fn <name>(` line, skipping doc comments/attrs.
        for candidate in lines.iter().skip(idx + 1).take(24) {
            let trimmed = candidate.trim();
            if let Some(pos) = trimmed.find("extern \"C\" fn ") {
                let after = &trimmed[pos + "extern \"C\" fn ".len()..];
                let name: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    exports.insert(name);
                }
                break;
            }
        }
    }
    exports
}

fn parse_header_declared_symbols(header: &str) -> BTreeSet<String> {
    let mut declared = BTreeSet::new();
    for line in header.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('*') || trimmed.starts_with("/*") || trimmed.starts_with("//") {
            continue;
        }
        let mut rest = trimmed;
        while let Some(idx) = rest.find("eris_") {
            let candidate: String = rest[idx..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            let after = &rest[idx + candidate.len()..];
            if after.starts_with('(') {
                declared.insert(candidate);
            }
            rest = after;
        }
    }
    declared
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn header_constants_and_symbols_match_rust_exports() {
    let header_path = manifest_path("include/foreplay_eris_society.h");
    let cartridge_path = manifest_path("src/society/cartridge.rs");
    let culture_field_path = manifest_path("src/society/culture_field.rs");

    let header = fs::read_to_string(&header_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", header_path.display()));
    let cartridge = fs::read_to_string(&cartridge_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", cartridge_path.display()));
    let culture_field = fs::read_to_string(&culture_field_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", culture_field_path.display()));

    let header_defs = parse_header_defines(&header);
    let rust_consts = parse_rust_i32_consts(&cartridge);

    assert_eq!(
        header_defs.get("ERIS_MAX_CARTRIDGE_EDGES").map(String::as_str),
        Some("1000000u"),
        "ERIS_MAX_CARTRIDGE_EDGES mismatch in header"
    );
    assert_eq!(
        header_defs.get("ERIS_MAX_FORECAST_QUARTERS").map(String::as_str),
        Some("100000u"),
        "ERIS_MAX_FORECAST_QUARTERS mismatch in header"
    );
    assert_eq!(
        header_defs.get("ERIS_CULTURE_AXES").map(String::as_str),
        Some("8u"),
        "ERIS_CULTURE_AXES mismatch in header"
    );
    assert_eq!(
        header_defs.get("ERIS_DUAL_CULTURE_LANES").map(String::as_str),
        Some("8u"),
        "ERIS_DUAL_CULTURE_LANES mismatch in header"
    );
    assert_eq!(
        header_defs.get("ERIS_DUAL_PROFILE_LANES").map(String::as_str),
        Some("5u"),
        "ERIS_DUAL_PROFILE_LANES mismatch in header"
    );
    assert!(
        cartridge.contains("pub const MAX_CARTRIDGE_EDGES: u32 = 1_000_000;"),
        "MAX_CARTRIDGE_EDGES constant missing or changed in cartridge.rs"
    );
    assert!(
        cartridge.contains("pub const MAX_FORECAST_QUARTERS: u32 = 100_000;"),
        "MAX_FORECAST_QUARTERS constant missing or changed in cartridge.rs"
    );
    assert!(
        cartridge.contains("pub const DUAL_PROFILE_LANES: usize = 5;"),
        "DUAL_PROFILE_LANES constant missing or changed in cartridge.rs"
    );
    assert!(
        culture_field.contains("pub const DUAL_CULTURE_LANES: usize = 8;"),
        "DUAL_CULTURE_LANES constant missing or changed in culture_field.rs"
    );

    for &(name, expected) in EXPECTED_STATUS_CODES {
        let h_raw = header_defs
            .get(name)
            .unwrap_or_else(|| panic!("header missing #define {name}"));
        assert_eq!(
            parse_i32_token(h_raw),
            Some(expected),
            "header constant {name} has unexpected value {h_raw}"
        );
        let r_val = rust_consts
            .get(name)
            .unwrap_or_else(|| panic!("cartridge.rs missing `pub const {name}: i32 = {expected};`"));
        assert_eq!(
            *r_val, expected,
            "cartridge.rs constant {name} has value {r_val}, expected {expected}"
        );
    }

    let expected_set: BTreeSet<String> = EXPECTED_SYMBOLS.iter().map(|s| (*s).to_owned()).collect();
    let rust_exports = parse_rust_no_mangle_fns(&cartridge);
    let header_declared = parse_header_declared_symbols(&header);

    assert_eq!(
        header_declared, expected_set,
        "header declarations drifted from frozen 28-symbol C-ABI contract"
    );
    assert_eq!(
        rust_exports, expected_set,
        "cartridge.rs #[unsafe(no_mangle)] exports drifted from frozen 28-symbol C-ABI contract"
    );
}

fn run_syntax_check(compiler: &str, args: &[&str], source_path: &PathBuf) {
    let mut cmd = Command::new(compiler);
    cmd.args(args).arg(source_path);
    match cmd.output() {
        Ok(out) => {
            assert!(
                out.status.success(),
                "{compiler} syntax check failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            eprintln!("skipping {compiler} syntax check: compiler not installed on host");
        }
        Err(err) => {
            panic!("failed to invoke {compiler}: {err}");
        }
    }
}

#[test]
fn header_compiles_under_strict_c11_and_cpp17() {
    let include_dir = manifest_path("include");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = std::env::temp_dir().join(format!(
        "eris_c_abi_header_smoke_{}_{}.c",
        std::process::id(),
        nanos
    ));
    let _guard = TempFileGuard(tmp_path.clone());

    let smoke_c = r#"
/* Include twice to verify include-guard idempotency. */
#include "foreplay_eris_society.h"
#include "foreplay_eris_society.h"

#ifdef __cplusplus
#define ERIS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define ERIS_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

ERIS_STATIC_ASSERT(ERIS_MAX_CARTRIDGE_EDGES == 1000000u, "max edges");
ERIS_STATIC_ASSERT(ERIS_MAX_FORECAST_QUARTERS == 100000u, "max forecast quarters");
ERIS_STATIC_ASSERT(ERIS_CULTURE_AXES == 8u, "culture axes");
ERIS_STATIC_ASSERT(ERIS_DUAL_CULTURE_LANES == 8u, "dual culture lanes");
ERIS_STATIC_ASSERT(ERIS_DUAL_PROFILE_LANES == 5u, "dual profile lanes");
ERIS_STATIC_ASSERT(sizeof(ErisForecastResult) == 72u, "forecast result size");
ERIS_STATIC_ASSERT(ERIS_OK == 0, "ERIS_OK");
ERIS_STATIC_ASSERT(ERIS_ERR_NULL == -1, "ERIS_ERR_NULL");
ERIS_STATIC_ASSERT(ERIS_ERR_INVALID_EDGES == -2, "ERIS_ERR_INVALID_EDGES");
ERIS_STATIC_ASSERT(ERIS_ERR_OOB_EDGE == -3, "ERIS_ERR_OOB_EDGE");
ERIS_STATIC_ASSERT(ERIS_ERR_INVALID_TOWN == -4, "ERIS_ERR_INVALID_TOWN");
ERIS_STATIC_ASSERT(ERIS_ERR_BUFFER_TOO_SMALL == -5, "ERIS_ERR_BUFFER_TOO_SMALL");
ERIS_STATIC_ASSERT(ERIS_ERR_NOT_FOUND == -6, "ERIS_ERR_NOT_FOUND");
ERIS_STATIC_ASSERT(ERIS_ERR_INVALID_VALUE == -7, "ERIS_ERR_INVALID_VALUE");
ERIS_STATIC_ASSERT(ERIS_ERR_PANIC == -8, "ERIS_ERR_PANIC");

void eris_c_abi_smoke_all_28_symbols(void) {
    /* Verify exact function-pointer signatures for all 6 v1 + 15 v2 + 5 v3 + 2 v3.1 exports. */
    ErisCityCartridge *(*p_new)(uint32_t, uint16_t, int64_t, int64_t, int64_t, uint32_t) =
        eris_cartridge_new;
    void (*p_free)(ErisCityCartridge *) = eris_cartridge_free;
    uint32_t (*p_step)(ErisCityCartridge *) = eris_cartridge_step_hour;
    uint32_t (*p_crash)(ErisCityCartridge *, uint32_t, uint32_t, uint8_t) =
        eris_cartridge_report_crash;
    uint64_t (*p_sum)(const ErisCityCartridge *) = eris_cartridge_checksum;
    float (*p_eval)(const float *, const float *) = eris_culture_eval_8;

    int32_t (*p_create_v2)(
        uint32_t, uint16_t, int64_t, int64_t, int64_t, uint32_t, ErisCityCartridge **) =
        eris_cartridge_create_v2;
    int32_t (*p_step_v2)(ErisCityCartridge *) = eris_cartridge_step_hour_v2;
    int32_t (*p_crash_v2)(ErisCityCartridge *, uint32_t, uint32_t, uint8_t, uint32_t *) =
        eris_cartridge_report_crash_v2;
    int32_t (*p_block)(ErisCityCartridge *, uint32_t, uint8_t, uint32_t *) =
        eris_cartridge_report_road_block;
    int32_t (*p_shortage)(ErisCityCartridge *, uint16_t, uint32_t, uint32_t, uint32_t *) =
        eris_cartridge_report_supply_shortage;
    int32_t (*p_reality)(ErisCityCartridge *, uint32_t, float) =
        eris_cartridge_apply_reality_check;
    int32_t (*p_sum_v2)(const ErisCityCartridge *, uint64_t *) = eris_cartridge_checksum_v2;
    int32_t (*p_edges)(const ErisCityCartridge *, uint32_t *) = eris_cartridge_edge_count;
    int32_t (*p_cong)(const ErisCityCartridge *, uint32_t, float *) =
        eris_cartridge_edge_congestion;
    int32_t (*p_delayed)(const ErisCityCartridge *, uint32_t *) = eris_cartridge_delayed_units;
    int32_t (*p_delta)(const ErisCityCartridge *, int64_t *) = eris_cartridge_ledger_delta_cents;
    int32_t (*p_mcount)(const ErisCityCartridge *, uint16_t, uint32_t *) =
        eris_cartridge_active_meme_count;
    int32_t (*p_mid)(const ErisCityCartridge *, uint16_t, uint32_t, uint32_t *) =
        eris_cartridge_active_meme_id;
    int32_t (*p_mhead)(const ErisCityCartridge *, uint16_t, uint32_t, uint8_t *, size_t, size_t *) =
        eris_cartridge_active_meme_headline;
    int32_t (*p_cfield)(const ErisCityCartridge *, uint16_t, float *) =
        eris_cartridge_culture_field_for_town;

    int32_t (*p_dual_field)(const ErisCityCartridge *, uint16_t, float *) =
        eris_cartridge_dual_culture_for_town;
    float (*p_dual_eval_5)(const float *, const float *) = eris_dual_culture_eval_5;
    float (*p_dual_eval_traits)(const float *, uint8_t, uint8_t, uint8_t, uint8_t) =
        eris_dual_culture_eval_traits;
    int32_t (*p_ambient_db)(const ErisCityCartridge *, uint16_t, uint32_t, float, float *) =
        eris_cartridge_town_ambient_db;
    int32_t (*p_barge_in)(const ErisCityCartridge *, uint16_t, uint32_t *) =
        eris_cartridge_barge_in_count;

    int32_t (*p_step_s)(ErisCityCartridge *, float) = eris_cartridge_step_seconds;
    int32_t (*p_forecast)(uint32_t, uint32_t, uint32_t, int64_t, uint32_t, ErisForecastResult *) =
        eris_time_crystal_forecast;

    ErisCityCartridge *c = p_new(16u, 2u, 1000, 500, 500, 40u);
    ErisForecastResult forecast = {0, 0, 0, 0, 0, 0, 0, 0, 0u, 0u};
    uint32_t inc_id = 0u;
    uint64_t sum = p_sum(c);
    uint32_t count = 0u;
    uint32_t delayed = 0u;
    int64_t delta = 0;
    float cong = 0.0f;
    float axes[ERIS_CULTURE_AXES] = {0.0f};
    float dual_channels[ERIS_DUAL_CULTURE_LANES] = {0.0f};
    float dual_profile[ERIS_DUAL_PROFILE_LANES] = {1.0f, 0.5f, 0.5f, 0.5f, 0.5f};
    float ambient_db = 0.0f;
    uint32_t barge_ins = 0u;
    uint8_t buf[128] = {0u};
    size_t len = 0u;
    int32_t rc = ERIS_OK;

    rc |= p_create_v2(16u, 2u, 1000, 500, 500, 40u, &c);
    rc |= p_step_v2(c);
    rc |= p_crash_v2(c, 0u, 1u, 3u, &inc_id);
    rc |= p_block(c, 1u, 2u, &inc_id);
    rc |= p_shortage(c, 0u, 0u, 5u, &inc_id);
    rc |= p_reality(c, inc_id, 0.5f);
    rc |= p_sum_v2(c, &sum);
    rc |= p_edges(c, &count);
    rc |= p_cong(c, 0u, &cong);
    rc |= p_delayed(c, &delayed);
    rc |= p_delta(c, &delta);
    uint32_t meme_id = 0u;
    rc |= p_mcount(c, 0u, &count);
    rc |= p_mid(c, 0u, 0u, &meme_id);
    rc |= p_mhead(c, 0u, 0u, buf, sizeof(buf), &len);
    rc |= p_cfield(c, 0u, axes);
    rc |= p_dual_field(c, 0u, dual_channels);
    rc |= p_ambient_db(c, 0u, 500u, 10.0f, &ambient_db);
    rc |= p_barge_in(c, 0u, &barge_ins);
    rc |= p_step_s(c, 1800.0f);
    rc |= p_forecast(8u, 250u, 30u, 5000, 10u, &forecast);

    (void)p_step(c);
    (void)p_crash(c, 0u, 1u, 2u);
    (void)p_eval(axes, axes);
    (void)p_dual_eval_5(dual_channels, dual_profile);
    (void)p_dual_eval_traits(dual_channels, 64u, 128u, 128u, 192u);
    p_free(c);
    (void)rc;
}
"#;

    fs::write(&tmp_path, smoke_c)
        .unwrap_or_else(|e| panic!("failed to write temp C smoke file: {e}"));

    let inc_flag = format!("-I{}", include_dir.display());
    run_syntax_check(
        "cc",
        &[
            "-std=c11",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            &inc_flag,
        ],
        &tmp_path,
    );
    run_syntax_check(
        "c++",
        &[
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-x",
            "c++",
            &inc_flag,
        ],
        &tmp_path,
    );
}
