#!/usr/bin/env python3
"""Fail-closed validator for the continuum/tessera REA evidence ledger seed.

Stdlib only. Checks the ledger-local schema, citation line ranges and file
hashes, owner/evidence/gate/unknown cross-links, skip rules, and the declared
coverage floor. Source blobs pinned to a commit are read with ``git show``;
sources explicitly marked ``worktree`` and new target files are read from disk.

Exit 0 only when there are zero problems. This validates citations and
cross-references; it does not execute tests, fetch URLs, or prove a semantic
claim. In particular it cannot turn a skipped GPU gate into a pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"
RECORD_ROLES = ("sources", "claims", "unknowns", "owners", "gates")
ENVELOPE_SCHEMA = {
    "sources": "foreplay.rea-evidence-ledger.sources",
    "claims": "foreplay.rea-evidence-ledger.claims",
    "unknowns": "foreplay.rea-evidence-ledger.unknowns",
    "owners": "foreplay.rea-evidence-ledger.owners",
    "gates": "foreplay.rea-evidence-ledger.gates",
}
ID_FIELDS = {
    "sources": "source_id",
    "claims": "evidence_id",
    "unknowns": "unknown_id",
    "owners": "owner_id",
    "gates": "gate_id",
}
GPU_GATE_KINDS = {"runtime", "perf", "visual"}
CLOSED_GATE_KINDS = {"test", "runtime", "perf", "visual"}
OPEN_UNKNOWN_STATUSES = {"open", "investigating", "blocked"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_type_ok(value: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(json_type_ok(value, item) for item in expected)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    raise ValueError(f"unsupported schema type: {expected!r}")


class SchemaChecker:
    """Tiny draft-2020-12 subset sufficient for schema.json (no dependencies)."""

    def __init__(self, root_schema: dict[str, Any]):
        self.defs: dict[str, Any] = root_schema.get("$defs", {})

    def check(self, value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
        errors: list[str] = []
        if "$ref" in schema:
            ref = schema["$ref"]
            name = ref.rsplit("/", 1)[-1]
            if name not in self.defs:
                return [f"{path}: unresolved schema ref {ref!r}"]
            return self.check(value, self.defs[name], path)
        if "oneOf" in schema:
            passing = 0
            for branch in schema["oneOf"]:
                if not self.check(value, branch, path):
                    passing += 1
            if passing != 1:
                errors.append(f"{path}: expected exactly one allowed shape (matched {passing})")
            return errors
        if "const" in schema and value != schema["const"]:
            errors.append(f"{path}: expected constant {schema['const']!r}, got {value!r}")
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in {schema['enum']!r}")
        if "type" in schema and not json_type_ok(value, schema["type"]):
            errors.append(f"{path}: expected type {schema['type']!r}, got {type(value).__name__}")
            return errors
        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                errors.append(f"{path}: string shorter than {schema['minLength']} characters")
            if "pattern" in schema and re.search(schema["pattern"], value) is None:
                errors.append(f"{path}: string {value!r} does not match {schema['pattern']!r}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(f"{path}: value {value} below minimum {schema['minimum']}")
        if isinstance(value, list):
            if "minItems" in schema and len(value) < schema["minItems"]:
                errors.append(f"{path}: array has {len(value)} items; minimum is {schema['minItems']}")
            if "items" in schema:
                for i, item in enumerate(value):
                    errors.extend(self.check(item, schema["items"], f"{path}[{i}]"))
        if isinstance(value, dict):
            for key in schema.get("required", []):
                if key not in value:
                    errors.append(f"{path}: missing required field {key!r}")
            props = schema.get("properties", {})
            if schema.get("additionalProperties") is False:
                for key in value:
                    if key not in props:
                        errors.append(f"{path}: unknown field {key!r}")
            for key, sub in props.items():
                if key in value:
                    errors.extend(self.check(value[key], sub, f"{path}.{key}"))
        return errors


class EvidenceReader:
    """Read pinned source blobs, falling back to disk only for new artifacts."""

    def __init__(self, root: Path, pin_commit: str):
        self.root = root
        self.pin_commit = pin_commit
        self._cache: dict[tuple[str, str], bytes | None] = {}

    @staticmethod
    def _safe_relative(rel: str) -> bool:
        if not isinstance(rel, str) or not rel or "\\" in rel:
            return False
        pure = Path(rel)
        return not pure.is_absolute() and ".." not in pure.parts

    def _git_blob(self, rel: str, commit: str) -> bytes | None:
        key = (commit, rel)
        if key in self._cache:
            return self._cache[key]
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.root), "show", f"{commit}:{rel}"],
                capture_output=True,
                check=False,
            )
        except OSError:
            self._cache[key] = None
            return None
        data = proc.stdout if proc.returncode == 0 else None
        self._cache[key] = data
        return data

    def source_bytes(self, rel: str, pin: str) -> tuple[bytes | None, str | None]:
        if not self._safe_relative(rel):
            return None, f"unsafe source path {rel!r}"
        if pin == "commit":
            data = self._git_blob(rel, self.pin_commit)
            if data is None:
                return None, f"missing source path in pinned commit {self.pin_commit[:12]}: {rel}"
            return data, None
        path = self.root / rel
        if not path.is_file():
            return None, f"missing source path: {rel}"
        return path.read_bytes(), None

    def target_bytes(self, rel: str) -> tuple[bytes | None, str | None]:
        if not self._safe_relative(rel):
            return None, f"unsafe target path {rel!r}"
        data = self._git_blob(rel, self.pin_commit)
        if data is not None:
            return data, None
        path = self.root / rel
        if path.is_file():
            return path.read_bytes(), None
        return None, f"missing target path: {rel}"


def load_json(path: Path, errors: list[str], label: str) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        errors.append(f"missing file: {label}")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"cannot parse {label}: {exc}")
    return None


def lines_of(data: bytes, label: str, errors: list[str]) -> list[str] | None:
    try:
        return data.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        errors.append(f"{label}: not UTF-8: {exc}")
        return None


def validate(root: Path, ledger_dir: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    summary: dict[str, Any] = {}

    schema = load_json(ledger_dir / "schema.json", errors, "schema.json")
    manifest = load_json(ledger_dir / "manifest.json", errors, "manifest.json")
    if not isinstance(schema, dict) or not isinstance(manifest, dict):
        return errors, summary

    checker = SchemaChecker(schema)
    for err in checker.check(manifest, schema["$defs"]["manifest"], "manifest"):
        errors.append(err)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"manifest: schema_version must be {SCHEMA_VERSION!r}")

    pin = manifest.get("pin", {})
    commit = pin.get("repository_base_commit", "")
    if isinstance(commit, str) and isinstance(pin.get("repository_base_commit_short"), str):
        if not commit.startswith(pin["repository_base_commit_short"]):
            errors.append("manifest.pin: repository_base_commit_short is not a prefix of repository_base_commit")
    if pin.get("worktree_clean_at_snapshot") is True and pin.get("dirty_source_paths"):
        errors.append("manifest.pin: worktree_clean_at_snapshot is true but dirty_source_paths is not empty")
    if pin.get("ue_reference", {}).get("present_in_repository") is not False:
        errors.append("manifest.pin.ue_reference: present_in_repository must be false for this seed")

    files = manifest.get("files", {})
    if isinstance(files, dict) and set(files) != set(RECORD_ROLES) | {"schema"}:
        errors.append("manifest.files: must contain exactly sources, claims, unknowns, owners, gates and schema")

    records: dict[str, list[dict[str, Any]]] = {}
    for role in RECORD_ROLES:
        info = files.get(role) if isinstance(files, dict) else None
        if not isinstance(info, dict):
            continue
        expected_name = f"{role}.json"
        if info.get("path") != expected_name:
            errors.append(f"manifest.files.{role}: path must be {expected_name}")
        payload_path = ledger_dir / expected_name
        if not payload_path.is_file():
            errors.append(f"missing file: {expected_name}")
            continue
        raw = payload_path.read_bytes()
        if sha256(raw) != info.get("sha256"):
            errors.append(f"manifest.files.{role}: sha256 does not match {expected_name} (source drift; revalidate)")
        envelope = load_json(payload_path, errors, expected_name)
        if not isinstance(envelope, dict):
            continue
        if set(envelope) != {"schema", "schema_version", "records"}:
            errors.append(f"{expected_name}: envelope must contain exactly schema, schema_version, records")
            continue
        if envelope.get("schema") != ENVELOPE_SCHEMA[role]:
            errors.append(f"{expected_name}: wrong envelope schema {envelope.get('schema')!r}")
        if envelope.get("schema_version") != manifest.get("schema_version"):
            errors.append(f"{expected_name}: schema_version does not match manifest")
        recs = envelope.get("records")
        if not isinstance(recs, list):
            errors.append(f"{expected_name}: records must be an array")
            continue
        if info.get("record_count") != len(recs):
            errors.append(f"manifest.files.{role}: record_count {info.get('record_count')} != {len(recs)}")

        def_name = role[:-1] if role.endswith("s") else role
        # "unknowns" -> "unknown"; "sources" -> "source"; "claims" -> "claim"; "owners" -> "owner"; "gates" -> "gate"
        if def_name not in schema["$defs"]:
            errors.append(f"schema: missing $defs.{def_name}")
            continue
        for i, rec in enumerate(recs):
            rec_errors = checker.check(rec, schema["$defs"][def_name], f"{def_name}[{i}]")
            if rec_errors:
                ident = rec.get(ID_FIELDS[role]) if isinstance(rec, dict) else None
                prefix = f"{role}[{i}]" + (f" ({ident})" if ident else "")
                errors.extend(f"{prefix}: {e}" for e in rec_errors)
        records[role] = [r for r in recs if isinstance(r, dict)]

    if len(records) != len(RECORD_ROLES):
        return errors, summary

    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for role in RECORD_ROLES:
        table: dict[str, dict[str, Any]] = {}
        for rec in records[role]:
            ident = rec.get(ID_FIELDS[role])
            if not isinstance(ident, str):
                continue
            if ident in table:
                errors.append(f"duplicate {ID_FIELDS[role]}: {ident}")
            table[ident] = rec
        by_id[role] = table

    sources = by_id["sources"]
    claims = by_id["claims"]
    unknowns = by_id["unknowns"]
    owners = by_id["owners"]
    gates = by_id["gates"]
    reader = EvidenceReader(root, commit if isinstance(commit, str) else "")

    # --- source citations -------------------------------------------------
    referenced_sources: set[str] = set()
    for cid, claim in claims.items():
        referenced_sources.update(claim.get("source_ids", []))
        referenced_sources.update(claim.get("contradicting_source_ids", []))

    for sid, src in sources.items():
        if src.get("kind") == "repo_file":
            data, err = reader.source_bytes(src.get("path", ""), src.get("pin", "commit"))
            if err:
                errors.append(f"source {sid}: {err}")
                continue
            assert data is not None
            if sha256(data) != src.get("sha256"):
                errors.append(f"source {sid}: file sha256 mismatch for {src.get('path')} (source drift; revalidate)")
            lines = lines_of(data, f"source {sid}", errors)
            if lines is None:
                continue
            start, end = src.get("line_start"), src.get("line_end")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            if start < 1 or end < start:
                errors.append(f"source {sid}: invalid line range {start}..{end}")
                continue
            if end > len(lines):
                errors.append(
                    f"source {sid}: missing source line(s): {src.get('path')} has {len(lines)} lines, cite {start}..{end}"
                )
                continue
            selected = lines[start - 1:end]
            if not any(line.strip() for line in selected):
                errors.append(f"source {sid}: cited line range {start}..{end} is empty")
            excerpt = "\n".join(selected).encode("utf-8")
            if sha256(excerpt) != src.get("excerpt_sha256"):
                errors.append(f"source {sid}: excerpt_sha256 mismatch for lines {start}..{end}")
        elif sid not in referenced_sources:
            errors.append(f"dangling source: {sid} is not referenced by any claim")
        if sid not in referenced_sources:
            errors.append(f"dangling source: {sid} is not referenced by any claim")

    # --- owners -----------------------------------------------------------
    for oid, owner in owners.items():
        if not owner.get("name") or not owner.get("scope"):
            errors.append(f"owner {oid}: missing name or scope")

    # --- unknowns ---------------------------------------------------------
    for uid, unk in unknowns.items():
        owner_id = unk.get("owner_id")
        if owner_id not in owners:
            errors.append(f"unknown {uid}: dangling owner {owner_id!r}")
        status = unk.get("status")
        resolution = unk.get("resolution")
        if status in {"resolved", "withdrawn"}:
            if not isinstance(resolution, str) or len(resolution) < 3:
                errors.append(f"unknown {uid}: {status} unknown needs a non-empty resolution")
        elif status in OPEN_UNKNOWN_STATUSES and resolution is not None:
            errors.append(f"unknown {uid}: an {status} unknown must have a null resolution")
        for cid in unk.get("claim_ids", []):
            if cid not in claims:
                errors.append(f"unknown {uid}: dangling claim {cid!r}")
            elif uid not in claims[cid].get("unknown_ids", []):
                errors.append(f"unknown {uid}: claim {cid} does not list this unknown back")

    # --- gates ------------------------------------------------------------
    for gid, gate in gates.items():
        status = gate.get("status")
        kind = gate.get("kind")
        hardware_required = gate.get("hardware_required") is True
        hardware = gate.get("hardware")
        skip_reason = gate.get("skip_reason")
        command = gate.get("command")
        if status == "pass":
            if not isinstance(command, str) or not command.strip():
                errors.append(f"gate {gid}: pass gate must record a non-empty command")
            if skip_reason is not None:
                errors.append(f"gate {gid}: pass gate must have null skip_reason")
            if hardware_required:
                if not isinstance(hardware, dict):
                    errors.append(f"gate {gid}: hardware_required pass gate needs hardware identity")
                else:
                    if str(hardware.get("device_type", "")).lower() in {"cpu", "noop"}:
                        errors.append(f"gate {gid}: CPU/Noop hardware cannot satisfy a hardware-required pass")
                    if "fallback" in str(hardware.get("adapter", "")).lower():
                        errors.append(f"gate {gid}: fallback adapter cannot satisfy a hardware-required pass")
            if kind in GPU_GATE_KINDS and not hardware_required:
                errors.append(f"gate {gid}: {kind} pass gate must require hardware identity")
        else:
            if not isinstance(skip_reason, str) or len(skip_reason.strip()) < 3:
                errors.append(f"gate {gid}: {status} gate needs a non-empty skip_reason")
        if kind in GPU_GATE_KINDS and status == "pass":
            if not hardware_required:
                errors.append(f"gate {gid}: {kind} gate cannot pass without hardware_required")
        for cid in gate.get("claim_ids", []):
            if cid not in claims:
                errors.append(f"gate {gid}: dangling claim {cid!r}")
            elif gid not in claims[cid].get("gate_ids", []):
                errors.append(f"gate {gid}: claim {cid} does not reference this gate back")

    required_gate_ids = manifest.get("required_gate_ids", [])
    for gid in required_gate_ids:
        if gid not in gates:
            errors.append(f"manifest.required_gate_ids: dangling gate {gid!r}")
        elif gates[gid].get("status") != "pass":
            errors.append(f"manifest.required_gate_ids: required gate {gid} is not pass")

    # --- claims -----------------------------------------------------------
    for cid, claim in claims.items():
        owner_id = claim.get("owner_id")
        if owner_id not in owners:
            errors.append(f"claim {cid}: dangling owner {owner_id!r}")
        for sid in claim.get("source_ids", []) + claim.get("contradicting_source_ids", []):
            if sid not in sources:
                errors.append(f"claim {cid}: dangling source {sid!r}")
        overlap = set(claim.get("source_ids", [])) & set(claim.get("contradicting_source_ids", []))
        if overlap:
            errors.append(f"claim {cid}: source is both supporting and contradicting: {sorted(overlap)}")
        for uid in claim.get("unknown_ids", []):
            if uid not in unknowns:
                errors.append(f"claim {cid}: dangling unknown {uid!r}")
            elif cid not in unknowns[uid].get("claim_ids", []):
                errors.append(f"claim {cid}: unknown {uid} does not list this claim back")
        for gid in claim.get("gate_ids", []):
            if gid not in gates:
                errors.append(f"claim {cid}: dangling gate {gid!r}")
            elif cid not in gates[gid].get("claim_ids", []):
                errors.append(f"claim {cid}: gate {gid} does not list this claim back")

        target = claim.get("target", {})
        tpath = target.get("repo_path", "")
        data, err = reader.target_bytes(tpath)
        if err:
            errors.append(f"claim {cid}: {err}")
        else:
            assert data is not None
            if sha256(data) != target.get("file_sha256"):
                errors.append(f"claim {cid}: target file sha256 mismatch for {tpath} (source drift; revalidate)")
            tlines = lines_of(data, f"claim {cid} target", errors)
            if tlines is not None:
                start, end = target.get("line_start"), target.get("line_end")
                if not isinstance(start, int) or not isinstance(end, int) or start < 1 or end < start or end > len(tlines):
                    errors.append(f"claim {cid}: invalid target line range {start}..{end} in {tpath}")
                async_text = data.decode("utf-8", errors="ignore")
                for test_name in target.get("test_names", []):
                    if test_name not in async_text:
                        errors.append(f"claim {cid}: target test name {test_name!r} not found in {tpath}")

        status = claim.get("status")
        if status == "superseded":
            replacement = claim.get("superseded_by")
            if not isinstance(replacement, str) or replacement not in claims:
                errors.append(f"claim {cid}: superseded claim has dangling superseded_by {replacement!r}")
            elif replacement == cid:
                errors.append(f"claim {cid}: superseded_by may not point at itself")
        elif claim.get("superseded_by") is not None:
            errors.append(f"claim {cid}: superseded_by is only allowed when status is superseded")

        if status in {"closed", "verified"}:
            claim_gates = [gates[g] for g in claim.get("gate_ids", []) if g in gates]
            nonpass = [g.get("gate_id") for g in claim_gates if g.get("status") != "pass"]
            if nonpass:
                errors.append(f"claim {cid}: {status} claim references non-pass gates {nonpass}")
            kinds = {g.get("kind") for g in claim_gates if g.get("status") == "pass"}
            if not kinds & CLOSED_GATE_KINDS:
                errors.append(f"claim {cid}: {status} claim needs a passing test/runtime/perf/visual gate")
            if status == "verified":
                if claim.get("authority") != "observed":
                    errors.append(f"claim {cid}: verified claim must have authority observed")
                if not kinds & GPU_GATE_KINDS:
                    errors.append(f"claim {cid}: verified claim needs a passing runtime/perf/visual gate")
                if claim.get("uncertainty") != "low":
                    errors.append(f"claim {cid}: verified claim must have uncertainty low")
            for uid in claim.get("unknown_ids", []):
                unk = unknowns.get(uid)
                if unk and unk.get("status") in OPEN_UNKNOWN_STATUSES and unk.get("severity") in {"high", "critical"}:
                    errors.append(f"claim {cid}: {status} claim has open high-severity unknown {uid}")
            if claim.get("authority") != "observed":
                errors.append(f"claim {cid}: {status} claim must have authority observed")

    # --- declared coverage floor -----------------------------------------
    coverage = manifest.get("coverage", {})
    family_min = coverage.get("family_min_claims", {})
    observed_counts: dict[str, int] = {}
    for claim in claims.values():
        fam = claim.get("family")
        if isinstance(fam, str):
            observed_counts[fam] = observed_counts.get(fam, 0) + 1
    if set(observed_counts) != set(family_min):
        errors.append(
            f"coverage: claim families {sorted(observed_counts)} != manifest families {sorted(family_min)}"
        )
    for fam, minimum in family_min.items():
        if observed_counts.get(fam, 0) < minimum:
            errors.append(f"coverage: family {fam} has {observed_counts.get(fam, 0)} claims, floor is {minimum}")
    covered_rows = {row for claim in claims.values() for row in claim.get("row_refs", [])}
    for row in coverage.get("required_row_refs", []):
        if row not in covered_rows:
            errors.append(f"coverage: required row {row!r} has no claim")
    if coverage.get("full_row_ledger_complete") is not False:
        errors.append("coverage: seed declares full_row_ledger_complete true; this seed is not the full row ledger")

    # --- CI wiring --------------------------------------------------------
    ci = manifest.get("ci", {})
    ci_paths = {
        "workflow": ci.get("workflow", ""),
        "validator": ci.get("validator", ""),
        "wrapper": ci.get("wrapper", ""),
    }
    for label, rel in ci_paths.items():
        if not rel or not (root / rel).is_file():
            errors.append(f"manifest.ci.{label}: missing {rel!r}")
    workflow_path = root / ci.get("workflow", "")
    if workflow_path.is_file():
        workflow_text = workflow_path.read_text(encoding="utf-8", errors="replace")
        for needle, label in [
            (ci.get("validator_command", "\0"), "validator command"),
            ("gate_wrapper.py", "gate wrapper command"),
            ("test_ledger_validator.py", "validator self-tests"),
            (ci.get("required_job_name", "\0"), "required job name"),
            (ci.get("workflow_name", "\0"), "workflow name"),
        ]:
            if needle not in workflow_text:
                errors.append(f"manifest.ci: workflow does not mention {label} ({needle!r})")
        for token in ("pull_request", "workflow_dispatch"):
            if token not in workflow_text:
                errors.append(f"manifest.ci: workflow missing trigger token {token!r}")

    summary = {
        "claims": len(claims),
        "sources": len(sources),
        "unknowns": len(unknowns),
        "owners": len(owners),
        "gates": len(gates),
        "families": dict(sorted(observed_counts.items())),
        "status_counts": {
            s: sum(1 for c in claims.values() if c.get("status") == s)
            for s in ("open", "partial", "closed", "verified", "unknown", "superseded")
        },
        "unknowns_open": sum(1 for u in unknowns.values() if u.get("status") in OPEN_UNKNOWN_STATUSES),
        "gates_skipped": sum(1 for g in gates.values() if g.get("status") == "skipped-unavailable"),
        "pin_commit": commit,
    }
    return errors, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--ledger-dir",
        type=Path,
        default=None,
        help="ledger directory (default: <root>/docs/ports/convergence/rea)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    ledger_dir = (args.ledger_dir or root / "docs" / "ports" / "convergence" / "rea").resolve()
    errors, summary = validate(root, ledger_dir)
    if errors:
        print("REA evidence ledger: FAILED", file=sys.stderr)
        for error in errors:
            print(f" - {error}", file=sys.stderr)
        print(f"REA evidence ledger: {len(errors)} problem(s)", file=sys.stderr)
        return 1
    print(
        "REA evidence ledger: OK "
        f"({summary['claims']} claims, {summary['sources']} sources, {summary['unknowns']} unknowns, "
        f"{summary['owners']} owners, {summary['gates']} gates; "
        f"verified={summary['status_counts'].get('verified', 0)}; "
        f"open unknowns={summary['unknowns_open']}; skipped gates={summary['gates_skipped']}; "
        f"pin={str(summary['pin_commit'])[:7]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
