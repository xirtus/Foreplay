#!/usr/bin/env python3
"""Deterministic counterfactual verification oracle for `eris --society --json`.

Pure stdlib Python 3. Supports two modes:
  1. Offline fixture verification: `--fixture <json_or_dir>`
  2. Live matrix verification:     `--eris-bin <path> [--seeds 7,42]`

Checks strict RFC-8259 JSON compliance (rejecting NaN, Infinity, -0, -0.0,
and duplicate object keys), exact schema parity with `crates/foreplay-eris/src/bin/eris.rs`,
zero-sum cash conservation (`baseline_cash_drift == 0`, `fork_cash_drift == 0`,
`cash_conserved == true`), finite `dual_culture` lanes, diff arithmetic consistency,
shock response assertions, and byte-exact determinism across repeated runs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DAYS_PER_QUARTER = 90
DUAL_CULTURE_CHANNELS_LEN = 8
CHECKSUM_RE = re.compile(r"^0x[0-9a-f]{16}$")

REQUIRED_TOP_KEYS = (
    "seed",
    "city_quarters",
    "homes",
    "forecast_quarters",
    "forecast_days",
    "total_population",
    "folded_bytes",
    "resident",
    "bridge_checksum",
    "cash_conserved",
    "baseline_cash_drift",
    "fork_cash_drift",
    "shocks",
    "baseline",
    "fork",
    "diff",
    "dual_culture",
    "media",
)

SHOCK_INT_KEYS = (
    "wage_delta_cents",
    "rent_delta_cents",
    "food_delta_units",
    "stimulus_cents",
    "scheduled_events",
)

ECONOMIC_SHOCK_KEYS = (
    "wage_delta_cents",
    "rent_delta_cents",
    "food_delta_units",
    "stimulus_cents",
)

TOTALS_INT_KEYS = (
    "day",
    "population",
    "households_cents",
    "merchants_cents",
    "food_stock",
    "shortages",
    "incidents",
)

DIFF_PAIR_KEYS = (
    ("delta_population", "population"),
    ("delta_households_cents", "households_cents"),
    ("delta_merchants_cents", "merchants_cents"),
    ("delta_food_stock", "food_stock"),
    ("delta_shortages", "shortages"),
    ("delta_incidents", "incidents"),
)

DUAL_CULTURE_FLOAT_KEYS = (
    "active_load",
    "mean_freshness",
    "interrupt_ratio",
)


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    args: tuple[str, ...]
    expect_diff_nonzero: bool
    expect_diff_zero: bool
    expect_events: int = 0


DEFAULT_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec("baseline", (), expect_diff_nonzero=False, expect_diff_zero=True),
    ScenarioSpec("wage_boom", ("--wage-delta", "15"), expect_diff_nonzero=True, expect_diff_zero=False),
    ScenarioSpec("rent_squeeze", ("--rent-delta", "12"), expect_diff_nonzero=True, expect_diff_zero=False),
    ScenarioSpec("food_cut", ("--food-delta", "-8"), expect_diff_nonzero=True, expect_diff_zero=False),
    ScenarioSpec("stimulus", ("--stimulus", "250"), expect_diff_nonzero=True, expect_diff_zero=False),
    ScenarioSpec(
        "event_storm",
        ("--events", "12"),
        expect_diff_nonzero=False,
        expect_diff_zero=True,
        expect_events=12,
    ),
)


class StrictJsonError(ValueError):
    """Raised when input violates strict RFC-8259 or rejects negative zero."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def parse_strict_json(raw: str | bytes) -> Any:
    """Parse JSON rejecting NaN, Infinity, -Infinity, -0, -0.0, and duplicate keys."""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8")
    else:
        text = raw

    def _reject_constant(token: str) -> Any:
        raise StrictJsonError(f"non-RFC-8259 constant rejected: {token}")

    def _parse_int(token: str) -> int:
        val = int(token)
        if token.startswith("-") and val == 0:
            raise StrictJsonError(f"negative zero integer rejected: {token}")
        return val

    def _parse_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise StrictJsonError(f"non-finite float rejected: {token}")
        if token.startswith("-") and val == 0.0:
            raise StrictJsonError(f"negative zero float rejected: {token}")
        return val

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise StrictJsonError(f"duplicate JSON object key: {k!r}")
            obj[k] = v
        return obj

    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
            parse_float=_parse_float,
            object_pairs_hook=_no_duplicate_keys,
        )
    except StrictJsonError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise StrictJsonError(f"invalid JSON: {exc}") from exc


def validate_society_payload(
    data: Any,
    *,
    expect_diff_nonzero: bool | None = None,
    expect_diff_zero: bool | None = None,
    expect_events: int | None = None,
) -> list[str]:
    """Validate a decoded `eris --society --json` payload. Returns list of errors."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return [f"expected top-level JSON object, got {type(data).__name__}"]

    missing_top = [k for k in REQUIRED_TOP_KEYS if k not in data]
    if missing_top:
        errors.append(f"missing top-level keys: {missing_top}")
    extra_top = sorted(k for k in data if k not in REQUIRED_TOP_KEYS)
    if extra_top:
        errors.append(f"unexpected top-level keys: {extra_top}")
    if missing_top:
        return errors

    for key in ("seed", "city_quarters", "homes", "forecast_quarters", "forecast_days", "total_population", "folded_bytes"):
        val = data[key]
        if not _is_strict_int(val):
            errors.append(f"{key} must be int, got {type(val).__name__}")
        elif val < 0:
            errors.append(f"{key} must be >= 0, got {val}")

    if _is_strict_int(data["homes"]) and data["homes"] <= 0:
        errors.append(f"homes must be > 0, got {data['homes']}")

    if _is_strict_int(data["forecast_quarters"]) and _is_strict_int(data["forecast_days"]):
        expected_days = data["forecast_quarters"] * DAYS_PER_QUARTER
        if data["forecast_days"] != expected_days:
            errors.append(
                f"forecast_days ({data['forecast_days']}) != forecast_quarters * {DAYS_PER_QUARTER} ({expected_days})"
            )

    if not isinstance(data["resident"], bool):
        errors.append(f"resident must be bool, got {type(data['resident']).__name__}")

    checksum = data["bridge_checksum"]
    if not isinstance(checksum, str) or not CHECKSUM_RE.match(checksum):
        errors.append(f"bridge_checksum must match 0x<16 lowercase hex>, got {checksum!r}")

    if data["cash_conserved"] is not True:
        errors.append(f"cash_conserved must be true, got {data['cash_conserved']!r}")
    if not _is_strict_int(data["baseline_cash_drift"]) or data["baseline_cash_drift"] != 0:
        errors.append(f"baseline_cash_drift must be 0, got {data['baseline_cash_drift']!r}")
    if not _is_strict_int(data["fork_cash_drift"]) or data["fork_cash_drift"] != 0:
        errors.append(f"fork_cash_drift must be 0, got {data['fork_cash_drift']!r}")

    # Validate shocks
    shocks = data["shocks"]
    if not isinstance(shocks, dict):
        errors.append(f"shocks must be object, got {type(shocks).__name__}")
    else:
        for k in SHOCK_INT_KEYS:
            if k not in shocks:
                errors.append(f"shocks missing key: {k}")
            elif not _is_strict_int(shocks[k]):
                errors.append(f"shocks.{k} must be int, got {type(shocks[k]).__name__}")
        extra = sorted(k for k in shocks if k not in SHOCK_INT_KEYS)
        if extra:
            errors.append(f"shocks unexpected keys: {extra}")
        if expect_events is not None and _is_strict_int(shocks.get("scheduled_events")):
            if shocks["scheduled_events"] != expect_events:
                errors.append(
                    f"shocks.scheduled_events ({shocks['scheduled_events']}) != expected ({expect_events})"
                )

    # Validate baseline and fork totals
    for section in ("baseline", "fork"):
        sec = data[section]
        if not isinstance(sec, dict):
            errors.append(f"{section} must be object, got {type(sec).__name__}")
            continue
        for k in TOTALS_INT_KEYS:
            if k not in sec:
                errors.append(f"{section} missing key: {k}")
            elif not _is_strict_int(sec[k]):
                errors.append(f"{section}.{k} must be int, got {type(sec[k]).__name__}")
        extra = sorted(k for k in sec if k not in TOTALS_INT_KEYS)
        if extra:
            errors.append(f"{section} unexpected keys: {extra}")

    # Validate diff
    diff = data["diff"]
    diff_keys = tuple(dk for dk, _ in DIFF_PAIR_KEYS)
    if not isinstance(diff, dict):
        errors.append(f"diff must be object, got {type(diff).__name__}")
    else:
        for dk in diff_keys:
            if dk not in diff:
                errors.append(f"diff missing key: {dk}")
            elif not _is_strict_int(diff[dk]):
                errors.append(f"diff.{dk} must be int, got {type(diff[dk]).__name__}")
        extra = sorted(k for k in diff if k not in diff_keys)
        if extra:
            errors.append(f"diff unexpected keys: {extra}")

        # Arithmetic consistency against baseline & fork
        base = data["baseline"]
        fork = data["fork"]
        if isinstance(base, dict) and isinstance(fork, dict):
            for dk, tk in DIFF_PAIR_KEYS:
                if (
                    _is_strict_int(diff.get(dk))
                    and _is_strict_int(fork.get(tk))
                    and _is_strict_int(base.get(tk))
                ):
                    expected = fork[tk] - base[tk]
                    if diff[dk] != expected:
                        errors.append(f"diff.{dk} ({diff[dk]}) != fork.{tk} - baseline.{tk} ({expected})")

        # Shock response assertions
        if all(_is_strict_int(diff.get(dk)) for dk in diff_keys):
            has_nonzero_diff = any(diff[dk] != 0 for dk in diff_keys)
            if expect_diff_zero is True and has_nonzero_diff:
                errors.append(f"expected zero diff for unshocked scenario, got {diff}")
            elif expect_diff_nonzero is True and not has_nonzero_diff:
                errors.append("expected non-zero shock divergence in diff, got all zeros")
            elif expect_diff_nonzero is None and expect_diff_zero is None and isinstance(shocks, dict):
                # Default offline inference: if all economic shocks are zero, diff must be zero.
                if all(_is_strict_int(shocks.get(sk)) for sk in ECONOMIC_SHOCK_KEYS):
                    has_econ_shock = any(shocks[sk] != 0 for sk in ECONOMIC_SHOCK_KEYS)
                    if not has_econ_shock and has_nonzero_diff:
                        errors.append(f"unshocked fixture has non-zero diff: {diff}")

    # Validate dual_culture lanes
    dc = data["dual_culture"]
    expected_dc_keys = (*DUAL_CULTURE_FLOAT_KEYS, "channels")
    if not isinstance(dc, dict):
        errors.append(f"dual_culture must be object, got {type(dc).__name__}")
    else:
        for k in DUAL_CULTURE_FLOAT_KEYS:
            if k not in dc:
                errors.append(f"dual_culture missing key: {k}")
            elif not _is_finite_number(dc[k]):
                errors.append(f"dual_culture.{k} must be finite number, got {dc[k]!r}")
        channels = dc.get("channels")
        if "channels" not in dc:
            errors.append("dual_culture missing key: channels")
        elif not isinstance(channels, list) or len(channels) != DUAL_CULTURE_CHANNELS_LEN:
            errors.append(f"dual_culture.channels must be list of {DUAL_CULTURE_CHANNELS_LEN} finite numbers")
        else:
            for idx, val in enumerate(channels):
                if not _is_finite_number(val):
                    errors.append(f"dual_culture.channels[{idx}] must be finite number, got {val!r}")
        extra = sorted(k for k in dc if k not in expected_dc_keys)
        if extra:
            errors.append(f"dual_culture unexpected keys: {extra}")

    # Validate media
    media = data["media"]
    expected_media_keys = ("active_memes", "barge_in_count", "ambient_db_spl", "media_dropped")
    if not isinstance(media, dict):
        errors.append(f"media must be object, got {type(media).__name__}")
    else:
        for k in ("active_memes", "barge_in_count"):
            if k not in media:
                errors.append(f"media missing key: {k}")
            elif not _is_strict_int(media[k]) or media[k] < 0:
                errors.append(f"media.{k} must be non-negative int, got {media[k]!r}")
        if "media_dropped" in media and (not _is_strict_int(media["media_dropped"]) or media["media_dropped"] < 0):
            errors.append(f"media.media_dropped must be non-negative int, got {media['media_dropped']!r}")
        if "ambient_db_spl" not in media:
            errors.append("media missing key: ambient_db_spl")
        elif not _is_finite_number(media["ambient_db_spl"]):
            errors.append(f"media.ambient_db_spl must be finite number, got {media['ambient_db_spl']!r}")
        extra = sorted(k for k in media if k not in expected_media_keys)
        if extra:
            errors.append(f"media unexpected keys: {extra}")

    return errors


def verify_determinism(run_a: bytes, run_b: bytes) -> list[str]:
    """Verify two serialized CLI outputs are byte-for-byte identical."""
    if run_a == run_b:
        return []
    len_a, len_b = len(run_a), len(run_b)
    first_diff = 0
    limit = min(len_a, len_b)
    while first_diff < limit and run_a[first_diff] == run_b[first_diff]:
        first_diff += 1
    ctx_a = run_a[max(0, first_diff - 16) : first_diff + 24]
    ctx_b = run_b[max(0, first_diff - 16) : first_diff + 24]
    return [
        f"determinism mismatch at byte {first_diff} (len {len_a} vs {len_b}): "
        f"{ctx_a!r} != {ctx_b!r}"
    ]


def verify_fixture_path(path: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Verify one JSON fixture file or all `*.json` files inside a directory."""
    if not path.exists():
        return False, [{"file": str(path), "ok": False, "errors": [f"fixture path not found: {path}"]}]

    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not files:
        return False, [{"file": str(path), "ok": False, "errors": ["no .json fixtures found"]}]

    results: list[dict[str, Any]] = []
    all_ok = True
    for fp in files:
        raw = fp.read_bytes()
        try:
            payload = parse_strict_json(raw)
        except StrictJsonError as exc:
            all_ok = False
            results.append({"file": str(fp), "ok": False, "errors": [str(exc)]})
            continue
        errs = validate_society_payload(payload)
        ok = len(errs) == 0
        if not ok:
            all_ok = False
        results.append(
            {
                "file": str(fp),
                "ok": ok,
                "seed": payload.get("seed") if isinstance(payload, dict) else None,
                "cash_conserved": payload.get("cash_conserved") if isinstance(payload, dict) else None,
                "errors": errs,
            }
        )
    return all_ok, results


def _run_eris_once(cmd: list[str], timeout: float) -> tuple[bytes, str | None]:
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return b"", f"failed to invoke {cmd}: {exc}"
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        return proc.stdout, f"eris exited {proc.returncode}: {err}"
    return proc.stdout, None


def run_live_matrix(
    eris_bin: Path,
    seeds: list[int],
    *,
    city_quarters: int = 4,
    homes: int = 16,
    forecast: int = 4,
    timeout: float = 60.0,
    scenarios: tuple[ScenarioSpec, ...] = DEFAULT_SCENARIOS,
) -> dict[str, Any]:
    """Run N-seed counterfactual matrix with repeated byte-exact determinism checks."""
    rows: list[dict[str, Any]] = []
    all_ok = True

    for seed in seeds:
        baseline_payload: dict[str, Any] | None = None
        for spec in scenarios:
            cmd = [
                str(eris_bin),
                "--society",
                "--seed",
                str(seed),
                "--city-quarters",
                str(city_quarters),
                "--homes",
                str(homes),
                "--forecast",
                str(forecast),
                *spec.args,
                "--json",
            ]
            out_a, err_a = _run_eris_once(cmd, timeout=timeout)
            out_b, err_b = _run_eris_once(cmd, timeout=timeout)
            errors: list[str] = []
            if err_a:
                errors.append(f"run 1: {err_a}")
            if err_b:
                errors.append(f"run 2: {err_b}")
            payload: dict[str, Any] | None = None
            if not errors:
                errors.extend(verify_determinism(out_a, out_b))
                try:
                    decoded = parse_strict_json(out_a)
                    if isinstance(decoded, dict):
                        payload = decoded
                    errors.extend(
                        validate_society_payload(
                            decoded,
                            expect_diff_nonzero=spec.expect_diff_nonzero,
                            expect_diff_zero=spec.expect_diff_zero,
                            expect_events=spec.expect_events,
                        )
                    )
                except StrictJsonError as exc:
                    errors.append(str(exc))

            if payload is not None:
                if spec.name == "baseline":
                    baseline_payload = payload
                elif spec.name == "event_storm" and baseline_payload is not None:
                    media = payload.get("media", {})
                    if media.get("active_memes", 0) <= 0:
                        errors.append("event_storm produced zero active_memes")
                    if (
                        payload.get("baseline") == baseline_payload.get("baseline")
                        and payload.get("media") == baseline_payload.get("media")
                    ):
                        errors.append("event_storm did not diverge from baseline in totals or media")

            ok = len(errors) == 0
            if not ok:
                all_ok = False
            rows.append(
                {
                    "seed": seed,
                    "scenario": spec.name,
                    "ok": ok,
                    "determinism_ok": not any("determinism mismatch" in e for e in errors),
                    "cash_conserved": payload.get("cash_conserved") if payload else None,
                    "bridge_checksum": payload.get("bridge_checksum") if payload else None,
                    "diff": payload.get("diff") if payload else None,
                    "active_memes": payload.get("media", {}).get("active_memes") if payload else None,
                    "barge_in_count": payload.get("media", {}).get("barge_in_count") if payload else None,
                    "errors": errors,
                }
            )

    passed = sum(1 for r in rows if r["ok"])
    return {
        "mode": "live",
        "eris_bin": str(eris_bin),
        "seeds": seeds,
        "city_quarters": city_quarters,
        "homes": homes,
        "forecast_quarters": forecast,
        "total_cases": len(rows),
        "passed_cases": passed,
        "failed_cases": len(rows) - passed,
        "ok": all_ok,
        "cases": rows,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Eris Society Counterfactual Factory Report",
        "",
        f"- **Status:** {'PASS' if report['ok'] else 'FAIL'}",
        f"- **Cases:** {report['passed_cases']}/{report['total_cases']} passed",
    ]
    if report.get("mode") == "live":
        lines.append(f"- **Binary:** `{report['eris_bin']}`")
        lines.append(f"- **Seeds:** `{','.join(str(s) for s in report['seeds'])}`")
        lines.extend(
            [
                "",
                "| Seed | Scenario | Status | Det | Conserved | Checksum | ΔPop | ΔHouseholds | ΔFood | Memes |",
                "|---:|---|---|:---:|:---:|---|---:|---:|---:|---:|",
            ]
        )
        for c in report["cases"]:
            diff = c.get("diff") or {}
            lines.append(
                f"| {c['seed']} | `{c['scenario']}` | {'PASS' if c['ok'] else 'FAIL'} | "
                f"{'ok' if c['determinism_ok'] else 'ERR'} | "
                f"{'yes' if c['cash_conserved'] else 'NO'} | "
                f"`{c.get('bridge_checksum') or '-'}` | "
                f"{diff.get('delta_population', '-')} | "
                f"{diff.get('delta_households_cents', '-')} | "
                f"{diff.get('delta_food_stock', '-')} | "
                f"{c.get('active_memes', '-')} |"
            )
    else:
        lines.extend(["", "| Fixture | Status | Conserved | Errors |", "|---|---|---:|---|"])
        for c in report["cases"]:
            err_txt = "; ".join(c["errors"]) if c["errors"] else "-"
            lines.append(
                f"| `{c['file']}` | {'PASS' if c['ok'] else 'FAIL'} | "
                f"{'yes' if c.get('cash_conserved') else 'NO'} | {err_txt} |"
            )

    failures = [c for c in report["cases"] if not c["ok"]]
    if failures:
        lines.extend(["", "## Failures", ""])
        for c in failures:
            label = c.get("file") or f"seed={c.get('seed')} scenario={c.get('scenario')}"
            for err in c["errors"]:
                lines.append(f"- `{label}`: {err}")
    return "\n".join(lines) + "\n"


def _parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok, 10)
        if val < 0:
            raise ValueError(f"seed must be non-negative: {val}")
        seeds.append(val)
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def _write_optional_outputs(report: dict[str, Any], out_json: str | None, out_md: str | None) -> None:
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md:
        p = Path(out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_markdown_report(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify `eris --society --json` counterfactual invariants.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", help="Offline JSON fixture file or directory of *.json fixtures")
    mode.add_argument("--eris-bin", help="Path to compiled `eris` binary for live matrix verification")
    ap.add_argument("--seeds", default="7,42", help="Comma-separated uint64 seeds for live mode (default: 7,42)")
    ap.add_argument("--city-quarters", type=int, default=4, help="City quarters for live mode (default: 4)")
    ap.add_argument("--homes", type=int, default=16, help="Homes per quarter for live mode (default: 16)")
    ap.add_argument("--forecast", type=int, default=4, help="Forecast quarters for live mode (default: 4)")
    ap.add_argument("--timeout", type=float, default=60.0, help="Per-invocation timeout in seconds")
    ap.add_argument("--out-json", help="Write structured JSON report to this path")
    ap.add_argument("--out-md", help="Write Markdown summary report to this path")
    args = ap.parse_args(argv)

    if args.fixture:
        ok, results = verify_fixture_path(Path(args.fixture))
        passed = sum(1 for r in results if r["ok"])
        report = {
            "mode": "fixture",
            "fixture": args.fixture,
            "total_cases": len(results),
            "passed_cases": passed,
            "failed_cases": len(results) - passed,
            "ok": ok,
            "cases": results,
        }
    else:
        try:
            seeds = _parse_seeds(args.seeds)
        except ValueError as exc:
            print(f"error: invalid --seeds: {exc}", file=sys.stderr)
            return 2
        report = run_live_matrix(
            Path(args.eris_bin),
            seeds,
            city_quarters=args.city_quarters,
            homes=args.homes,
            forecast=args.forecast,
            timeout=args.timeout,
        )

    _write_optional_outputs(report, args.out_json, args.out_md)
    status = "PASS" if report["ok"] else "FAIL"
    print(f"{status}: {report['passed_cases']}/{report['total_cases']} eris society checks passed")
    for c in report["cases"]:
        if not c["ok"]:
            label = c.get("file") or f"seed={c.get('seed')} scenario={c.get('scenario')}"
            for err in c["errors"]:
                print(f"  FAIL [{label}]: {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
