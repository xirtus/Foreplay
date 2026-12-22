#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Honest Gap Ledger inspector & anti-premature-completion gate."""

import json
import pathlib
import sys

LEDGER = pathlib.Path(__file__).resolve().parent.parent / "docs" / "gaps.json"


def main() -> int:
    data = json.loads(LEDGER.read_text(encoding="utf-8"))
    gaps = data["gaps"]
    by_prio: dict[str, list[dict]] = {}
    for g in gaps:
        by_prio.setdefault(g["priority"], []).append(g)

    open_count = sum(1 for g in gaps if g["status"] != "closed")
    l3_plus = sum(1 for g in gaps if g["level"] in ("L3", "L4"))
    print(f"Foreplay Honest Gap Ledger ({data['updated']}): {len(gaps)} total, {open_count} OPEN, {l3_plus}/{len(gaps)} at L3+ parity")
    for prio in sorted(by_prio):
        print(f"\n=== {prio} ===")
        for g in by_prio[prio]:
            print(f"  [{g['status']:11s}] {g['id']:11s} ({g['level']}->{g['target_level']}) {g['title']}")

    if "--strict" in sys.argv and open_count > 0:
        print(f"\nFAIL (--strict): {open_count} gaps remain open.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
