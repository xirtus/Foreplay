#!/usr/bin/env python3
"""Read-only verifier for the Continuum/Tessera final closure verdict (Wave P G3ab).

The verdict is NOT CLOSED.  This script fails closed if:

  * the verdict file no longer says so (or its gate tallies disagree with its own rows);
  * the upstream C-02 / T-01 / REA files disagree with the verdict's quoted counts;
  * the evidence manifest no longer matches the bytes on disk;
  * a receipt that supports a PASS is missing its expected measured value.

It runs no GPU code, changes no files, and checks hashes/metadata only.  It does not
reproduce any receipt; rerunning the receipts is the evidence-owning proofs' job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

VERDICT_DIR = "docs/design/continuum-tessera-final-closure-verdict-v1"
ROOT_DEFAULT = Path(__file__).resolve().parents[1]


class VerificationError(RuntimeError):
    pass


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise VerificationError(f"cannot read JSON {path}: {exc}") from exc


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_counts(rows, key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row[key]] = counts.get(row[key], 0) + 1
    return counts


def verdict_counts(rows) -> dict[str, int]:
    counts = {name: 0 for name in ("PASS", "FAIL", "PARTIAL", "NOT_MEASURED")}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    return counts


def verify(root: Path) -> dict:
    vdir = root / VERDICT_DIR
    gates = load_json(vdir / "gates.json")
    readme = (vdir / "README.md").read_text(encoding="utf-8")
    manifest = load_json(vdir / "manifest.json")

    # ---- overall verdict and internally consistent gate tallies --------------------
    expect(gates.get("schema") == "foreplay.continuum_tessera_final_closure_verdict.gates.v1",
           "gates.json schema mismatch")
    overall = gates["overall"]
    expect(overall["verdict"] == "NOT_CLOSED", "overall verdict is not NOT_CLOSED")
    expect(overall["goal_achieved"] is False, "overall says goal_achieved")
    expect(overall["closure_claim"] is False, "overall makes a closure claim")
    expect("NOT CLOSED — the goal is not achieved" in readme,
           "README does not state the verdict")
    expect(gates["tracks"]["c02"] == "NOT_CLOSED", "C-02 track is not NOT_CLOSED")
    expect(gates["tracks"]["t01"] == "NOT_CLOSED", "T-01 track is not NOT_CLOSED")
    expect(gates["tracks"]["rea_ledger"] == "VALIDATES_NOT_CLOSED",
           "REA ledger track is not VALIDATES_NOT_CLOSED")
    expect(gates["tracks"]["original_closure_board_gaps_all_measured_or_blocked"] is False,
           "original board must not be marked all measured/blocked")

    c02 = gates["c02"]
    expect(c02["verdict"] == "NOT_CLOSED", "c02.verdict is not NOT_CLOSED")
    expect(c02["verdict_counts"] == {"PASS": 5, "PARTIAL": 1, "FAIL": 1, "NOT_MEASURED": 0},
           "c02 verdict counts changed")
    expect(verdict_counts(c02["gate_results"]) == c02["verdict_counts"],
           "c02 gate rows disagree with its verdict_counts")
    by_id = {row["id"]: row for row in c02["gate_results"]}
    expect(sorted(by_id) == [f"G{i}" for i in range(1, 8)], "c02 gates are not G1..G7")
    expect(by_id["G1"]["verdict"] == "PARTIAL", "c02 G1 is not PARTIAL")
    expect(by_id["G2"]["verdict"] == "FAIL", "c02 G2 is not FAIL")
    expect(c02["extra_brief_criterion"]["verdict"] == "NOT_MEASURED",
           "the WorldField/game-event criterion should remain NOT_MEASURED")

    # ---- the current C-02 v2 gate table (authoritative over the v1 snapshot) --------
    v2 = load_json(root / "docs/design/continuum-c02-closure-v2/gates.json")
    expect(v2["overall"]["closed"] is False, "C-02 v2 gate table says closed")
    expect(v2["overall"]["verdict"] == "NOT_CLOSED", "C-02 v2 verdict is not NOT_CLOSED")
    expect(v2["overall"]["verdict_counts"] == c02["verdict_counts"],
           "C-02 v2 counts disagree with the verdict")
    v2_rows = {row["id"]: row["verdict"] for row in v2["gates"]}
    expect(v2_rows == {k: v["verdict"] for k, v in by_id.items()},
           "C-02 v2 gate verdicts disagree with the verdict")
    v1 = load_json(root / "docs/design/continuum-c02-closure-v1/gates.json")
    expect(v1["overall"]["verdict_counts"] == {"PASS": 3, "PARTIAL": 4,
                                              "FAIL": 0, "NOT_MEASURED": 0},
           "the historical C-02 v1 snapshot changed unexpectedly")

    t01 = gates["t01"]
    expect(t01["verdict"] == "NOT_CLOSED", "t01.verdict is not NOT_CLOSED")
    expect(t01["verdict_counts"] == {"PASS": 11, "PARTIAL": 0, "FAIL": 0, "NOT_MEASURED": 2},
           "t01 verdict counts changed")
    expect(verdict_counts(t01["clauses"]) == t01["verdict_counts"],
           "t01 clause rows disagree with its verdict_counts")
    t01_rows = {row["id"]: row["verdict"] for row in t01["clauses"]}
    expect(len(t01_rows) == 13, "t01 must have 13 clauses")
    expect(t01_rows["T01-12"] == "NOT_MEASURED" and t01_rows["T01-13"] == "NOT_MEASURED",
           "the two open T-01 clauses are not NOT_MEASURED")

    # ---- upstream T-01 files --------------------------------------------------------
    tg = load_json(root / "docs/design/tessera-t01-gap-fixes-v1/gates.json")
    expect(tg["overall"]["closed"] is False, "upstream T-01 gates say closed")
    expect(tg["overall"]["verdict"] == "NOT_CLOSED", "upstream T-01 verdict is not NOT_CLOSED")
    expect(tg["overall"]["verdict_counts"] == t01["verdict_counts"],
           "upstream T-01 counts disagree with the verdict")
    upstream_t01 = {r["id"]: r["verdict"] for r in tg["gates"]}
    expect(upstream_t01 == t01_rows, "upstream T-01 clause verdicts disagree")

    t0r = load_json(root / "docs/design/tessera-t01-gap-fixes-v1/receipt.json")
    expect(t0r.get("t01_closed") is False, "T-01 receipt says t01_closed")
    expect(t0r["dispatch"]["total_compute_dispatches_per_frame"] == 13,
           "T-01 dispatch total is not 13")
    expect(t0r["dispatch"]["hierarchy_cull_dispatches"] == 4, "T-01 cull dispatches are not 4")
    expect(t0r["dispatch"]["prepare_dispatches"] == 3,
           "T-01 prepare dispatches are not 3 (this was the 10->13 correction)")
    sv = t0r["same_view_before_after"]["coverage"]
    expect(abs(sv["coverage_iou"] - 0.9999677710455073) < 1e-15,
           "same-view before/after IoU changed")
    timing = t0r["timing"]["comparison"]
    expect(abs(timing["gpu_driven_presenting_p95_ms"] - 11.809709) < 1e-6,
           "T-01 presenting p95 changed")
    expect(timing["gpu_driven_presenting_p95_le_legacy_unified_p95"] is True,
           "T-01 presenting p95 not reported <= legacy")
    expect(timing["legacy_unified_p95_ms"] > 0, "legacy p95 missing")

    sb = load_json(root / "docs/design/tessera-second-backend-probe-v1/receipt.json")
    expect(sb.get("second_backend_gpu_driven_frame") is False,
           "second-backend probe now reports a GPU-driven frame")
    expect(sb.get("t01_closed") is False, "second-backend receipt says t01_closed")
    expect("NOT_MEASURED" in sb.get("t01_13_second_backend", ""),
           "second-backend clause is no longer NOT_MEASURED")

    # ---- upstream C-02 files (later evidence supersedes the v1 dossier) ---------------
    sim = load_json(root / "docs/design/continuum-c02-sim-optimization-v1/receipt.json")
    expect(sim.get("status") == "pass", "C-02 optimization receipt status is not pass")
    g3 = sim["gate_evaluation"]["G3_p95_gpu_sim_lt_2ms"]
    expect(g3["pass"] is True, "C-02 G3 optimization gate is not pass")
    expect(abs(g3["p95_ms"] - 1.596292) < 1e-6, "C-02 exact-recipe particle_step p95 changed")
    expect(sim["gate_evaluation"]["G2_100k_60hz"]["pass"] is False,
           "C-02 optimization receipt unexpectedly says G2 passed")

    rel = load_json(root / "docs/design/continuum-c02-release-60hz-v1/receipt.json")
    expect(rel.get("status") == "pass", "C-02 release receipt status is not pass")
    r2 = rel["gates"]["G2_frame_wall_60hz"]
    expect(r2["pass"] is False, "C-02 release G2 gate is not FAIL")
    expect(abs(r2["measured_p95_ms"] - 67.296791) < 1e-6,
           "C-02 release G2 p95 changed (67.296791 expected)")
    expect(r2["budget_ms"] == 16.666668, "C-02 release budget changed")
    expect(rel["gates"]["G3_particle_step_p95_lt_2ms"]["pass"] is True,
           "C-02 release G3 is not pass")

    pipelin = Path("docs/design/continuum-c02-pipelined-throughput-v1")
    pip_files = ["receipt.json", "receipt-repeat-a.json",
                 "receipt-repeat-b.json", "receipt-repeat-c.json"]
    pass_flags = []
    for name in pip_files:
        pr = load_json(root / pipelin / name)
        expect(pr.get("status") == "pass", f"pipelined receipt {name} status is not pass")
        flag = pr["gates"]["G2_pipelined_steady_throughput"]["pass"]
        pass_flags.append(flag)
    expect(pass_flags == [False, True, False, False] or sum(pass_flags) == 1,
           f"pipelined G2 must be 1 PASS / 3 FAIL, got {pass_flags}")
    expect(len(pass_flags) == 4, "pipelined repeats are not four")

    rf = load_json(root / "docs/design/continuum-c02-readback-free-v1/receipt.json")
    expect(rf.get("status") == "pass", "readback-free receipt status is not pass")
    checks = rf["checks"]
    expect(all(c.get("pass") is True for c in checks), "readback-free receipt has a failed check")
    expect(any(c.get("name") == "readback_free_timed_frames_zero_blocking_map_calls"
               for c in checks), "readback-free zero-map check is missing")

    par = load_json(root / "docs/design/continuum-c02-zero-copy-parity-v1/receipt.json")
    expect(par.get("status") == "pass", "zero-copy parity receipt status is not pass")
    expect(par.get("passed") == 17 and par.get("checks_total") == 17 and par.get("failed") == 0,
           "zero-copy parity is not 17/17")

    scene = load_json(root / "docs/design/continuum-scene-node-v1/receipt.json")
    expect(scene.get("status") == "pass", "scene-node receipt status is not pass")
    expect(scene.get("checks_passed") == scene.get("checks_total") == 11,
           "scene-node proof is not 11/11")

    rt = load_json(root / "docs/design/continuum-100k-runtime-v1/receipt.json")
    expect(rt.get("status") == "pass", "100k runtime receipt status is not pass")

    # ---- REA ledger counts -----------------------------------------------------------
    rea_dir = root / "docs/ports/convergence/rea"
    claims = load_json(rea_dir / "claims.json")["records"]
    unknowns = load_json(rea_dir / "unknowns.json")["records"]
    rea_gates = load_json(rea_dir / "gates.json")["records"]
    sources = load_json(rea_dir / "sources.json")["records"]
    owners = load_json(rea_dir / "owners.json")["records"]
    rea_manifest = load_json(rea_dir / "manifest.json")

    rl = gates["rea_ledger"]
    expect(rl["counts"] == {"claims": len(claims), "sources": len(sources),
                            "unknowns": len(unknowns), "owners": len(owners),
                            "gates": len(rea_gates)},
           "REA ledger record counts disagree")
    expect(rl["counts"] == {"claims": 121, "sources": 353, "unknowns": 16,
                            "owners": 6, "gates": 69},
           "REA ledger counts changed from the snapshot")
    claim_counts = gate_counts(claims, "status")
    claim_counts.setdefault("closed", 0)
    expect(claim_counts == rl["claims_by_status"], "REA claim status counts disagree")
    expect(rl["claims_by_status"]["closed"] == 0, "REA ledger now has a closed claim")
    expect(rl["claims_by_status"]["verified"] == 34, "REA verified claim count changed")
    expect(gate_counts(unknowns, "status") == rl["unknowns_by_status"],
           "REA unknown status counts disagree")
    expect(gate_counts(rea_gates, "status") == rl["gates_by_status"],
           "REA gate status counts disagree")
    expect(rea_manifest["pin"]["repository_base_commit_short"] == "8b6231f8",
           "REA ledger pin changed")
    expect("8b6231f8" in rl["snapshot_pin"], "verdict REA pin disagrees with manifest")
    expect(rl["snapshot_pin"] != rl["current_head"], "REA pin is no longer stale vs head")

    # ---- screen lock re-probe file ---------------------------------------------------
    probe = (vdir / "screen_lock_reprobe.txt").read_text(encoding="utf-8")
    expect("CGSSessionScreenIsLocked = nil" in probe, "lock re-probe does not report nil")
    expect('"IOConsoleLocked" = No' in probe, "lock re-probe does not report IOConsoleLocked=No")
    expect("no\nwindow capture was attempted" in probe,
           "lock re-probe should state that no window capture was attempted")
    expect(gates["current_screen_lock_reprobe"]["cg_session_screen_is_locked"] is None,
           "verdict lock field is not nil")
    expect(gates["current_screen_lock_reprobe"]["io_console_locked"] is False,
           "verdict console lock field is not false")

    # ---- evidence manifest hashes ----------------------------------------------------
    files = manifest.get("files")
    expect(isinstance(files, list) and files, "manifest has no files list")
    verified_files = 0
    for row in files:
        path = root / row["path"]
        expect(path.is_file(), f"manifest path missing: {row['path']}")
        expect(path.stat().st_size == row["bytes"],
               f"manifest size mismatch: {row['path']}")
        expect(sha256_file(path) == row["sha256"],
               f"manifest hash mismatch: {row['path']}")
        verified_files += 1
    expect(verified_files >= 20, "manifest is too small to be the evidence set")

    return {
        "verdict": overall["verdict"],
        "goal_achieved": False,
        "c02": c02["verdict_counts"],
        "t01": t01["verdict_counts"],
        "rea_claims": rl["counts"]["claims"],
        "rea_claims_closed": rl["claims_by_status"]["closed"],
        "rea_claims_verified": rl["claims_by_status"]["verified"],
        "manifest_files_verified": verified_files,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    args = parser.parse_args(argv)
    try:
        result = verify(args.root.resolve())
    except VerificationError as exc:
        print(f"final closure verdict verification FAILED: {exc}", file=sys.stderr)
        return 1
    print("final closure verdict verification OK (read-only, no GPU run)")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
