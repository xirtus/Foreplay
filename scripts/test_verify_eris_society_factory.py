#!/usr/bin/env python3
"""Unit tests for scripts/verify_eris_society_factory.py (pure stdlib)."""

from __future__ import annotations

import copy
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_eris_society_factory as factory  # noqa: E402


def _make_payload(
    *,
    seed: int = 42,
    wage_delta_cents: int = 0,
    rent_delta_cents: int = 0,
    food_delta_units: int = 0,
    stimulus_cents: int = 0,
    scheduled_events: int = 0,
    baseline_cash_drift: int = 0,
    fork_cash_drift: int = 0,
    cash_conserved: bool = True,
    delta_households_cents: int = 0,
    delta_merchants_cents: int = 0,
    delta_food_stock: int = 0,
    delta_incidents: int = 0,
    active_memes: int = 0,
    barge_in_count: int = 0,
) -> dict:
    base_hh = 100_000
    base_m = 50_000
    base_food = 500
    base_inc = scheduled_events
    return {
        "seed": seed,
        "city_quarters": 4,
        "homes": 16,
        "forecast_quarters": 4,
        "forecast_days": 360,
        "total_population": 256,
        "folded_bytes": 1024,
        "resident": True,
        "bridge_checksum": f"0x{seed:016x}",
        "cash_conserved": cash_conserved,
        "baseline_cash_drift": baseline_cash_drift,
        "fork_cash_drift": fork_cash_drift,
        "shocks": {
            "wage_delta_cents": wage_delta_cents,
            "rent_delta_cents": rent_delta_cents,
            "food_delta_units": food_delta_units,
            "stimulus_cents": stimulus_cents,
            "scheduled_events": scheduled_events,
        },
        "baseline": {
            "day": 360,
            "population": 256,
            "households_cents": base_hh,
            "merchants_cents": base_m,
            "food_stock": base_food,
            "shortages": 0,
            "incidents": base_inc,
        },
        "fork": {
            "day": 360,
            "population": 256,
            "households_cents": base_hh + delta_households_cents,
            "merchants_cents": base_m + delta_merchants_cents,
            "food_stock": base_food + delta_food_stock,
            "shortages": 0,
            "incidents": base_inc + delta_incidents,
        },
        "diff": {
            "delta_population": 0,
            "delta_households_cents": delta_households_cents,
            "delta_merchants_cents": delta_merchants_cents,
            "delta_food_stock": delta_food_stock,
            "delta_shortages": 0,
            "delta_incidents": delta_incidents,
        },
        "dual_culture": {
            "active_load": 0.25 if active_memes else 0.0,
            "mean_freshness": 0.8 if active_memes else 0.0,
            "interrupt_ratio": 0.5 if barge_in_count else 0.0,
            "channels": [0.1, 0.0, 0.05, 0.0, 0.0, 0.25, 0.8, 0.5],
        },
        "media": {
            "active_memes": active_memes,
            "barge_in_count": barge_in_count,
            "ambient_db_spl": 52.4 if active_memes else 44.0,
        },
    }


def _write_fake_eris(path: Path, mode: str = "ok") -> None:
    script = f"""#!/usr/bin/env python3
import json, sys, tempfile
from pathlib import Path

args = sys.argv[1:]
def get_val(flag, default):
    if flag in args:
        return args[args.index(flag) + 1]
    return default

seed = int(get_val("--seed", "42"))
quarters = int(get_val("--city-quarters", "4"))
homes = int(get_val("--homes", "16"))
forecast = int(get_val("--forecast", "4"))
wage = int(round(float(get_val("--wage-delta", "0")) * 100))
rent = int(round(float(get_val("--rent-delta", "0")) * 100))
food = int(round(float(get_val("--food-delta", "0"))))
stim = int(round(float(get_val("--stimulus", "0")) * 100))
events = int(get_val("--events", "0"))

mode = {mode!r}
state_file = Path({str(path.with_suffix(".count"))!r})
count = int(state_file.read_text()) if state_file.exists() else 0
state_file.write_text(str(count + 1))

d_hh = 0
d_m = 0
d_food = 0
if wage:
    d_hh += wage * 10
    d_m -= wage * 10
if rent:
    d_hh -= rent * 10
    d_m += rent * 10
if stim:
    d_hh += stim * quarters
    d_m -= stim * quarters
if food:
    d_food += food * forecast * 10

drift = 7 if (mode == "drift" and wage) else 0
conserved = drift == 0
checksum = f"0x{{(seed + (count if mode == 'nondet' else 0)):016x}}"

payload = {{
    "seed": seed,
    "city_quarters": quarters,
    "homes": homes,
    "forecast_quarters": forecast,
    "forecast_days": forecast * 90,
    "total_population": quarters * homes * 4,
    "folded_bytes": 1024,
    "resident": True,
    "bridge_checksum": checksum,
    "cash_conserved": conserved,
    "baseline_cash_drift": drift,
    "fork_cash_drift": 0,
    "shocks": {{
        "wage_delta_cents": wage,
        "rent_delta_cents": rent,
        "food_delta_units": food,
        "stimulus_cents": stim,
        "scheduled_events": events,
    }},
    "baseline": {{
        "day": forecast * 90,
        "population": quarters * homes * 4,
        "households_cents": 100000,
        "merchants_cents": 50000,
        "food_stock": 500,
        "shortages": 0,
        "incidents": events,
    }},
    "fork": {{
        "day": forecast * 90,
        "population": quarters * homes * 4,
        "households_cents": 100000 + d_hh,
        "merchants_cents": 50000 + d_m,
        "food_stock": 500 + d_food,
        "shortages": 0,
        "incidents": events,
    }},
    "diff": {{
        "delta_population": 0,
        "delta_households_cents": d_hh,
        "delta_merchants_cents": d_m,
        "delta_food_stock": d_food,
        "delta_shortages": 0,
        "delta_incidents": 0,
    }},
    "dual_culture": {{
        "active_load": 0.4 if events else 0.0,
        "mean_freshness": 0.9 if events else 0.0,
        "interrupt_ratio": 0.25 if events else 0.0,
        "channels": [0.1, 0.0, 0.05, 0.0, 0.0, 0.4 if events else 0.0, 0.9 if events else 0.0, 0.25 if events else 0.0],
    }},
    "media": {{
        "active_memes": events,
        "barge_in_count": events // 3,
        "ambient_db_spl": 55.0 if events else 42.0,
    }},
}}
print(json.dumps(payload, separators=(",", ":")))
"""
    path.write_text(script, encoding="utf-8")
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


class TestVerifyErisSocietyFactory(unittest.TestCase):
    def test_valid_baseline_and_shocked_fixtures(self):
        base = _make_payload()
        self.assertEqual(factory.validate_society_payload(base), [])

        shocked = _make_payload(
            wage_delta_cents=1500,
            delta_households_cents=15000,
            delta_merchants_cents=-15000,
        )
        self.assertEqual(factory.validate_society_payload(shocked), [])

    def test_rejects_drift_and_unconserved_cash(self):
        bad = _make_payload(baseline_cash_drift=5, fork_cash_drift=-3, cash_conserved=False)
        errs = factory.validate_society_payload(bad)
        self.assertTrue(any("cash_conserved" in e for e in errs))
        self.assertTrue(any("baseline_cash_drift" in e for e in errs))
        self.assertTrue(any("fork_cash_drift" in e for e in errs))

    def test_strict_json_rejects_nan_inf_and_negative_zero(self):
        for token in ("NaN", "Infinity", "-Infinity", "-0", "-0.0", "-0.0000", "-0e0"):
            with self.assertRaises(factory.StrictJsonError, msg=f"should reject {token}"):
                factory.parse_strict_json(f'{{"x": {token}}}')

        with self.assertRaises(factory.StrictJsonError):
            factory.parse_strict_json('{"a": 1, "a": 2}')

        # Positive zero is valid
        self.assertEqual(factory.parse_strict_json('{"x": 0.0, "y": 0}'), {"x": 0.0, "y": 0})

    def test_schema_drift_and_arithmetic_mismatch(self):
        missing = _make_payload()
        del missing["dual_culture"]
        errs = factory.validate_society_payload(missing)
        self.assertTrue(any("missing top-level keys" in e for e in errs))

        extra = _make_payload()
        extra["unexpected_field"] = 123
        errs = factory.validate_society_payload(extra)
        self.assertTrue(any("unexpected top-level keys" in e for e in errs))

        bad_diff = _make_payload(wage_delta_cents=500, delta_households_cents=100, delta_merchants_cents=-100)
        bad_diff["diff"]["delta_households_cents"] = 999
        errs = factory.validate_society_payload(bad_diff)
        self.assertTrue(any("diff.delta_households_cents" in e for e in errs))

        bad_channels = _make_payload()
        bad_channels["dual_culture"]["channels"] = [0.0] * 7
        errs = factory.validate_society_payload(bad_channels)
        self.assertTrue(any("dual_culture.channels" in e for e in errs))

        bool_as_int = _make_payload()
        bool_as_int["seed"] = True
        errs = factory.validate_society_payload(bool_as_int)
        self.assertTrue(any("seed must be int" in e for e in errs))

        bad_checksum = _make_payload()
        bad_checksum["bridge_checksum"] = "0xZZZZ"
        errs = factory.validate_society_payload(bad_checksum)
        self.assertTrue(any("bridge_checksum" in e for e in errs))

        # Optional media_dropped accepts non-negative int and rejects invalid values
        with_dropped = _make_payload()
        with_dropped["media"]["media_dropped"] = 0
        self.assertEqual(factory.validate_society_payload(with_dropped), [])
        with_dropped["media"]["media_dropped"] = -1
        errs = factory.validate_society_payload(with_dropped)
        self.assertTrue(any("media.media_dropped" in e for e in errs))

    def test_shock_response_assertions(self):
        # Unshocked fixture with non-zero diff fails
        bad_base = copy.deepcopy(_make_payload(delta_food_stock=10))
        errs = factory.validate_society_payload(bad_base)
        self.assertTrue(any("unshocked fixture" in e for e in errs))

        # Shocked scenario expecting divergence fails when diff is all zero
        no_div = _make_payload(wage_delta_cents=500)
        errs = factory.validate_society_payload(no_div, expect_diff_nonzero=True)
        self.assertTrue(any("expected non-zero shock divergence" in e for e in errs))

    def test_determinism_check(self):
        a = b'{"seed":42,"bridge_checksum":"0x000000000000002a"}\n'
        b = b'{"seed":42,"bridge_checksum":"0x000000000000002b"}\n'
        self.assertEqual(factory.verify_determinism(a, a), [])
        errs = factory.verify_determinism(a, b)
        self.assertEqual(len(errs), 1)
        self.assertIn("determinism mismatch", errs[0])

    def test_fixture_dir_cli_and_live_matrix_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fdir = tdir / "fixtures"
            fdir.mkdir()
            (fdir / "01_base.json").write_text(json.dumps(_make_payload()), encoding="utf-8")
            (fdir / "02_shock.json").write_text(
                json.dumps(_make_payload(wage_delta_cents=500, delta_households_cents=5000, delta_merchants_cents=-5000)),
                encoding="utf-8",
            )
            self.assertEqual(factory.main(["--fixture", str(fdir)]), 0)

            (fdir / "03_negzero.json").write_text('{"seed": -0.0}', encoding="utf-8")
            self.assertEqual(factory.main(["--fixture", str(fdir)]), 1)

            # Live mode PASS with JSON & MD outputs
            fake_ok = tdir / "fake_eris_ok.py"
            _write_fake_eris(fake_ok, mode="ok")
            out_json = tdir / "report.json"
            out_md = tdir / "report.md"
            rc = factory.main(
                [
                    "--eris-bin",
                    str(fake_ok),
                    "--seeds",
                    "7,42",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["total_cases"], 12)
            self.assertEqual(rep["passed_cases"], 12)
            self.assertIn("PASS", out_md.read_text(encoding="utf-8"))

            # Live mode FAIL on determinism mismatch
            fake_nondet = tdir / "fake_eris_nondet.py"
            _write_fake_eris(fake_nondet, mode="nondet")
            rc_nd = factory.main(["--eris-bin", str(fake_nondet), "--seeds", "7"])
            self.assertEqual(rc_nd, 1)

            # Live mode FAIL on conservation drift
            fake_drift = tdir / "fake_eris_drift.py"
            _write_fake_eris(fake_drift, mode="drift")
            rc_dr = factory.main(["--eris-bin", str(fake_drift), "--seeds", "7"])
            self.assertEqual(rc_dr, 1)


if __name__ == "__main__":
    unittest.main()
