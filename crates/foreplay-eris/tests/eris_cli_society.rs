// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Integration tests for the `eris` CLI `--society` macro forecast mode.

use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_eris");

fn run_eris(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("failed to execute eris binary")
}

#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> &Json {
        match self {
            Json::Obj(entries) => entries
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("missing JSON key `{key}` in {self:?}")),
            other => panic!("expected JSON object for key `{key}`, got {other:?}"),
        }
    }

    fn as_i128(&self) -> i128 {
        match self {
            Json::Int(v) => *v,
            other => panic!("expected JSON int, got {other:?}"),
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Json::Float(v) => *v,
            Json::Int(v) => *v as f64,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Json::Bool(v) => *v,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Json::Str(s) => s.as_str(),
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(items) => items.as_slice(),
            other => panic!("expected JSON array, got {other:?}"),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) {
        let got = self.bytes.get(self.pos).copied();
        assert_eq!(
            got,
            Some(expected),
            "expected `{}` at byte {}",
            expected as char,
            self.pos
        );
        self.pos += 1;
    }

    fn parse_value(&mut self) -> Json {
        self.skip_ws();
        match self.peek().expect("unexpected end of JSON input") {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => Json::Str(self.parse_string()),
            b't' => {
                self.expect_literal(b"true");
                Json::Bool(true)
            }
            b'f' => {
                self.expect_literal(b"false");
                Json::Bool(false)
            }
            b'n' => {
                self.expect_literal(b"null");
                Json::Null
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => panic!("unexpected JSON byte `{}` at {}", other as char, self.pos),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) {
        assert!(
            self.bytes[self.pos..].starts_with(lit),
            "expected literal `{}` at byte {}",
            String::from_utf8_lossy(lit),
            self.pos
        );
        self.pos += lit.len();
    }

    fn parse_string(&mut self) -> String {
        self.expect_byte(b'"');
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .expect("invalid UTF-8 in JSON string");
                self.pos += 1;
                return s.to_string();
            }
            assert_ne!(b, b'\\', "unexpected escape in flat CLI JSON string");
            assert!(b >= 0x20, "control character in JSON string");
            self.pos += 1;
        }
        panic!("unterminated JSON string starting at byte {start}");
    }

    fn parse_number(&mut self) -> Json {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        assert!(self.pos > digits_start, "missing digits in JSON number");
        let int_part = &self.bytes[digits_start..self.pos];
        if int_part.len() > 1 {
            assert_ne!(int_part[0], b'0', "leading zero forbidden in RFC-8259");
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            assert!(self.pos > frac_start, "missing fraction digits");
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).expect("ASCII JSON number");
        if let Some(rest) = raw.strip_prefix('-') {
            assert!(
                !rest.bytes().all(|b| b == b'0' || b == b'.'),
                "negative zero forbidden in JSON output: {raw}"
            );
        }
        if is_float {
            let v: f64 = raw.parse().expect("valid JSON float");
            assert!(v.is_finite(), "non-finite JSON float: {raw}");
            Json::Float(v)
        } else {
            let v: i128 = raw.parse().expect("valid JSON integer");
            Json::Int(v)
        }
    }

    fn parse_array(&mut self) -> Json {
        self.expect_byte(b'[');
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Json::Arr(items);
        }
        loop {
            items.push(self.parse_value());
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                other => panic!("expected `,` or `]` in array, got {other:?}"),
            }
        }
        Json::Arr(items)
    }

    fn parse_object(&mut self) -> Json {
        self.expect_byte(b'{');
        let mut entries: Vec<(String, Json)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Json::Obj(entries);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string();
            assert!(
                !entries.iter().any(|(k, _)| k == &key),
                "duplicate JSON key `{key}`"
            );
            self.skip_ws();
            self.expect_byte(b':');
            let val = self.parse_value();
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                other => panic!("expected `,` or `}}` in object, got {other:?}"),
            }
        }
        Json::Obj(entries)
    }
}

fn parse_json(text: &str) -> Json {
    let trimmed = text.trim();
    assert!(
        !trimmed.contains("NaN")
            && !trimmed.contains("inf")
            && !trimmed.contains("Inf"),
        "forbidden float token in JSON output: {trimmed}"
    );
    let mut parser = JsonParser::new(trimmed);
    let value = parser.parse_value();
    parser.skip_ws();
    assert_eq!(
        parser.pos,
        parser.bytes.len(),
        "trailing characters in JSON output: {}",
        &trimmed[parser.pos..]
    );
    value
}

#[test]
fn help_documents_default_and_society_modes() {
    for flag in ["--help", "-h"] {
        let out = run_eris(&[flag]);
        assert!(
            out.status.success(),
            "{flag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        for needle in [
            "--days",
            "--society",
            "--seed",
            "--city-quarters",
            "--homes",
            "--forecast",
            "--wage-delta",
            "--rent-delta",
            "--food-delta",
            "--stimulus",
            "--events",
            "--json",
        ] {
            assert!(
                stdout.contains(needle),
                "{flag} output missing `{needle}`:\n{stdout}"
            );
        }
    }
}

#[test]
fn society_json_valid_and_conserved() {
    let out = run_eris(&[
        "--society",
        "--seed",
        "7",
        "--city-quarters",
        "2",
        "--homes",
        "16",
        "--forecast",
        "4",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("UTF-8 stdout");
    let root = parse_json(&stdout);

    assert_eq!(root.get("seed").as_i128(), 7);
    assert_eq!(root.get("city_quarters").as_i128(), 2);
    assert_eq!(root.get("homes").as_i128(), 16);
    assert_eq!(root.get("forecast_quarters").as_i128(), 4);
    assert_eq!(root.get("forecast_days").as_i128(), 360);
    assert!(root.get("total_population").as_i128() > 0);
    assert!(root.get("cash_conserved").as_bool());
    assert_eq!(root.get("baseline_cash_drift").as_i128(), 0);
    assert_eq!(root.get("fork_cash_drift").as_i128(), 0);

    let checksum = root.get("bridge_checksum").as_str();
    assert!(
        checksum.starts_with("0x") && checksum.len() == 18,
        "unexpected checksum format: {checksum}"
    );

    let diff = root.get("diff");
    assert_eq!(diff.get("delta_households_cents").as_i128(), 0);
    assert_eq!(diff.get("delta_merchants_cents").as_i128(), 0);
    assert_eq!(diff.get("delta_food_stock").as_i128(), 0);

    let dual = root.get("dual_culture");
    assert_eq!(dual.get("channels").as_arr().len(), 8);
    let media = root.get("media");
    assert!(media.get("active_memes").as_i128() <= 32);
    let db = media.get("ambient_db_spl").as_f64();
    assert!((30.0..=90.0).contains(&db), "ambient_db_spl out of range: {db}");
}

#[test]
fn society_json_is_byte_deterministic() {
    let args = [
        "--society",
        "--seed",
        "13",
        "--city-quarters",
        "2",
        "--homes",
        "16",
        "--forecast",
        "4",
        "--wage-delta",
        "150.5",
        "--events",
        "6",
        "--json",
    ];
    let first = run_eris(&args);
    let second = run_eris(&args);
    assert!(first.status.success());
    assert!(second.status.success());
    assert_eq!(
        first.stdout, second.stdout,
        "identical --society --json runs must be byte-identical"
    );
}

#[test]
fn society_shock_flags_alter_output() {
    let base_args = [
        "--society",
        "--seed",
        "7",
        "--city-quarters",
        "2",
        "--homes",
        "16",
        "--forecast",
        "4",
        "--json",
    ];
    let base_out = run_eris(&base_args);
    assert!(base_out.status.success());
    let base_str = String::from_utf8(base_out.stdout).expect("UTF-8 stdout");

    let wage_out = run_eris(&[
        "--society", "--seed", "7", "--city-quarters", "2", "--homes", "16", "--forecast", "4",
        "--wage-delta", "200", "--json",
    ]);
    assert!(wage_out.status.success());
    let wage_str = String::from_utf8(wage_out.stdout).expect("UTF-8 stdout");
    assert_ne!(wage_str, base_str);
    let wage_json = parse_json(&wage_str);
    assert!(wage_json.get("cash_conserved").as_bool());
    let wage_hh = wage_json.get("diff").get("delta_households_cents").as_i128();
    assert!(wage_hh > 0, "expected positive household delta from wage boost, got {wage_hh}");
    assert_eq!(
        wage_json.get("diff").get("delta_merchants_cents").as_i128(),
        -wage_hh
    );

    let rent_out = run_eris(&[
        "--society", "--seed", "7", "--city-quarters", "2", "--homes", "16", "--forecast", "4",
        "--rent-delta", "-150", "--json",
    ]);
    assert!(rent_out.status.success());
    let rent_str = String::from_utf8(rent_out.stdout).expect("UTF-8 stdout");
    assert_ne!(rent_str, base_str);
    let rent_json = parse_json(&rent_str);
    assert!(rent_json.get("cash_conserved").as_bool());
    let rent_hh = rent_json.get("diff").get("delta_households_cents").as_i128();
    assert!(rent_hh > 0, "expected positive household delta from rent cut, got {rent_hh}");
    assert_eq!(
        rent_json.get("diff").get("delta_merchants_cents").as_i128(),
        -rent_hh
    );

    let food_out = run_eris(&[
        "--society", "--seed", "7", "--city-quarters", "2", "--homes", "16", "--forecast", "4",
        "--food-delta", "-40", "--json",
    ]);
    assert!(food_out.status.success());
    let food_str = String::from_utf8(food_out.stdout).expect("UTF-8 stdout");
    assert_ne!(food_str, base_str);
    let food_json = parse_json(&food_str);
    assert!(food_json.get("cash_conserved").as_bool());
    let food_diff = food_json.get("diff");
    assert!(
        food_diff.get("delta_food_stock").as_i128() < 0
            || food_diff.get("delta_shortages").as_i128() > 0,
        "expected negative food stock or higher shortages from food cut: {food_diff:?}"
    );

    // Direct stimulus with zero forecast proves immediate zero-sum cash transfer.
    let stim_out = run_eris(&[
        "--society", "--seed", "7", "--city-quarters", "2", "--homes", "16", "--forecast", "0",
        "--stimulus", "100", "--json",
    ]);
    assert!(stim_out.status.success());
    let stim_str = String::from_utf8(stim_out.stdout).expect("UTF-8 stdout");
    assert_ne!(stim_str, base_str);
    let stim_json = parse_json(&stim_str);
    assert!(stim_json.get("cash_conserved").as_bool());
    assert_eq!(stim_json.get("shocks").get("stimulus_cents").as_i128(), 10_000);
    let stim_hh = stim_json.get("diff").get("delta_households_cents").as_i128();
    assert_eq!(stim_hh, 20_000);
    assert_eq!(
        stim_json.get("diff").get("delta_merchants_cents").as_i128(),
        -20_000
    );

    let events_out = run_eris(&[
        "--society", "--seed", "7", "--city-quarters", "2", "--homes", "16", "--forecast", "4",
        "--events", "8", "--json",
    ]);
    assert!(events_out.status.success());
    let events_str = String::from_utf8(events_out.stdout).expect("UTF-8 stdout");
    assert_ne!(events_str, base_str);
    let events_json = parse_json(&events_str);
    assert_eq!(events_json.get("shocks").get("scheduled_events").as_i128(), 8);
    assert!(events_json.get("baseline").get("incidents").as_i128() > 0);
    assert!(events_json.get("media").get("active_memes").as_i128() > 0);
    assert!(events_json.get("media").get("barge_in_count").as_i128() > 0);
}

#[test]
fn society_invalid_arguments_exit_nonzero() {
    let bad_cases: &[&[&str]] = &[
        &["--society", "--bogus"],
        &["--society", "unexpected"],
        &["--society", "--seed"],
        &["--society", "--homes"],
        &["--society", "--homes", "0"],
        &["--society", "--homes", "-1"],
        &["--society", "--seed", "abc"],
        &["--society", "--events", "xyz"],
        &["--society", "--wage-delta"],
        &["--society", "--wage-delta", "not-a-float"],
        &["--society", "--wage-delta", "NaN"],
        &["--society", "--rent-delta", "inf"],
        &["--society", "--food-delta", "-inf"],
        &["--society", "--stimulus", "Infinity"],
        &["--society", "--json=true"],
        &["--society", "--city-quarters", "100001"],
        &["--society", "--forecast", "100001"],
    ];

    for case in bad_cases {
        let out = run_eris(case);
        assert!(
            !out.status.success(),
            "expected failure for args {case:?}, stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected clear error message on stderr for {case:?}, got: {stderr:?}"
        );
    }
}

#[test]
fn society_human_readable_summary() {
    let out = run_eris(&[
        "--society",
        "--seed",
        "7",
        "--city-quarters",
        "2",
        "--homes",
        "16",
        "--forecast",
        "4",
    ]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    for needle in [
        "Society Forecast:",
        "quarters=2",
        "homes=16",
        "forecast=4q",
        "population=",
        "cash_conserved=true",
        "ambient_db=",
    ] {
        assert!(
            stdout.contains(needle),
            "human-readable output missing `{needle}`:\n{stdout}"
        );
    }
}

#[test]
fn society_equals_syntax_and_zero_quarters() {
    let spaced = run_eris(&[
        "--society", "--seed", "7", "--city-quarters", "2", "--homes", "16", "--forecast", "0",
        "--json",
    ]);
    let eq = run_eris(&[
        "--society", "--seed=7", "--city-quarters=2", "--homes=16", "--forecast=0", "--json",
    ]);
    assert!(spaced.status.success());
    assert!(eq.status.success());
    assert_eq!(spaced.stdout, eq.stdout);

    let empty = run_eris(&[
        "--society", "--city-quarters", "0", "--homes", "16", "--forecast", "4", "--json",
    ]);
    assert!(empty.status.success());
    let empty_json = parse_json(&String::from_utf8(empty.stdout).expect("UTF-8 stdout"));
    assert_eq!(empty_json.get("city_quarters").as_i128(), 0);
    assert_eq!(empty_json.get("total_population").as_i128(), 0);
    assert!(empty_json.get("cash_conserved").as_bool());

    let zero_horizon_events = run_eris(&[
        "--society", "--seed", "7", "--city-quarters", "2", "--homes", "16", "--forecast", "0",
        "--events", "4", "--json",
    ]);
    assert!(zero_horizon_events.status.success());
    let zh_json = parse_json(&String::from_utf8(zero_horizon_events.stdout).expect("UTF-8 stdout"));
    assert_eq!(zh_json.get("shocks").get("scheduled_events").as_i128(), 0);
    assert_eq!(zh_json.get("media").get("active_memes").as_i128(), 0);
}
