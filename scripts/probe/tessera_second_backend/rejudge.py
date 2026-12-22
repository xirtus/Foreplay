#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Re-judge Tessera second-backend receipts under the Vulkan float->UNORM rounding rule
(either nearest unorm8 value per channel), without editing them. Prints one line per phase.
Usage: rejudge.py RECEIPT.json [...]"""
import json, sys
ALLOWED = [(63, 64), (127, 128), (191, 192), (255, 255)]
for path in sys.argv[1:]:
    r = json.load(open(path))
    for p in r["phases"]:
        m = p.get("minimal_readback") or {}
        render, compute = m.get("render") or {}, m.get("compute") or {}
        cols = render.get("distinct_rgba8") or []
        render_ok = bool(cols) and all(all(c[k] in ALLOWED[k] for k in range(4)) for c in cols)
        minimal_ok = render_ok and compute.get("ok") is True and m.get("validation_error") is None
        dag_ok = p.get("dag_ok") is True
        if "dag_ok" not in p:
            outcome = "minimal_only" if minimal_ok else "minimal_readback_failed"
        else:
            outcome = "passed" if minimal_ok and dag_ok else ("minimal_readback_failed" if not minimal_ok else "dag_gpu_driven_failed")
        name = (p.get("adapter") or {}).get("name") if isinstance(p.get("adapter"), dict) else p.get("adapter")
        print(f"{path}: {name}: recorded={p.get('outcome')} rejudged={outcome} colours={cols}")
