#!/usr/bin/env python3
"""Local, source-independent navigation of UE processor and component contracts.

Produces a compressed private relation index and an aggregate public receipt.
It never invokes Unreal. Calls and scopes are lexical candidates (no expansion
of templates/macros or virtual dispatch). File identity comes from the metadata
archive. No comments, implementation bodies, general config strings or assets
are saved. Use --verify after the project has been removed.
"""
from __future__ import annotations
from collections import Counter
import argparse
from bisect import bisect_right
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

from ue_city_code_index import LEX, source_marks
from ue_port_archive import require

SCHEMA = "foreplay.ue_behavior_graph/1"
REQUIREMENT = re.compile(
    r"\b(\w+)\s*(?:\.|->)\s*Add((?:Const)?(?:Chunk|Shared|Tag|Subsystem)?Requirement)"
    r"\s*<\s*([\w:]+)\s*>\s*\(([^;{}]{0,300})\)")
SCHEDULE = re.compile(
    r"\b(?:ExecutionOrder\s*\.\s*)?(ExecuteBefore|ExecuteAfter|ExecuteInGroup|"
    r"ProcessingPhase|bAutoRegisterWithProcessingPhases|bRequiresGameThreadExecution)"
    r"\s*(?:=\s*|\.\s*(Add|Reset)\s*\(\s*)([^;{}]{0,220});")
FLAGS = re.compile(r"\bEMassFragment(Access|Presence)\s*::\s*(\w+)")
TYPED = re.compile(r"\b(Get(?:Mutable)?(?:Shared|ConstShared|Chunk)?Fragment\w*|"
                   r"FindComponentByClass|CreateDefaultSubobject|Get(?:Mutable)?Subsystem|"
                   r"GetSubsystemChecked|GetWorldSubsystem|GetGameInstanceSubsystem|LoadClass|"
                   r"SpawnActor|AddComponentByClass|CastChecked|Cast)\s*<\s*([\w:]+)\s*>")
RUN = re.compile(r"\b(\w+)\s*(?:\.|->)\s*((?:Parallel)?ForEachEntityChunk|ForEachEntity|"
                 r"RegisterWithProcessor|AddDynamic|AddUObject|BindUObject|Broadcast|ExecuteIfBound)\s*\(")
SAFE_NUMBER = re.compile(r"(?i)^(?:true|false|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?f?)$")
PARAM = re.compile(r"^(?:bAutoRegisterWithProcessingPhases|bRequiresGameThreadExecution|"
                   r"\w*(?:Distance|Interval|Buffer|Duration|Tolerance|Limit|Hysteresis|"
                   r"TimeSlice|Speed|Acceleration|Radius|LOD|Separation|Threshold|Count|"
                   r"MaxAgents|TickRate|Density|Falloff|Smoothing|Cooldown|Generation|"
                   r"Friction|Angle|Damping|Spacing|Pressure|Stiffness)\w*)(?:\[\d+\])?$", re.I)
NONSYSTEM = re.compile(r"password|access|token|secret|account|auth|key|identity|user|private|credential", re.I)


def configuration(text):
    values = []
    section = ""
    for i, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("["):
            section = s[1:-1] if re.fullmatch(r"\[[\w./]+\]", s) else ""
            continue
        if not section or "=" not in s or NONSYSTEM.search(section):
            continue
        key, value = [p.strip() for p in s.split("=", 1)]
        if (PARAM.fullmatch(key) and not NONSYSTEM.search(key)
                and len(value) <= 32 and SAFE_NUMBER.fullmatch(value)):
            values.append([i, section, key, value])
    return {"parameters": values}


def masked(text):
    return LEX.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def source(text):
    code = masked(text)
    starts = [0] + [m.end() for m in re.finditer("\n", code)]
    def line(pos):
        return bisect_right(starts, pos)
    pairs = {}
    for begin, end in (("(", ")"), ("{", "}")):
        stack = []
        for match in re.finditer("[" + re.escape(begin+end) + "]", code):
            if match[0] == begin:
                stack.append(match.start())
            elif stack:
                pairs[stack.pop()] = match.start()
    marks = []
    def mark(at, kind, name, owner=""):
        if kind in ("definition", "call_reference"):
            marks.append((at, kind, owner, name))
    source_marks(text, mark)
    scopes = []
    for at, kind, owner, name in marks:
        if kind != "definition":
            continue
        paren = code.find("(", at)
        close = pairs.get(paren)
        if close is None:
            continue
        body = code.find("{", close + 1)
        if body == -1 or body not in pairs or ";" in code[close+1:body]:
            continue
        scopes.append((body, pairs[body], line(at), owner, name))
    scopes.sort()
    def enclosing(at):
        for i in range(len(scopes)-1, -1, -1):
            if scopes[i][0] < at < scopes[i][1]:
                return i
        return -1
    calls = Counter()
    for at, kind, owner, name in marks:
        if kind == "call_reference" and (scope := enclosing(at)) >= 0:
            calls[scope, owner, name] += 1
    requirements = []
    for m in REQUIREMENT.finditer(code):
        flags = dict(FLAGS.findall(m[4]))
        requirements.append([line(m.start()), enclosing(m.start()), m[1], m[2], m[3],
                             flags.get("Access", ""), flags.get("Presence", "")])
    schedule = []
    for m in SCHEDULE.finditer(code):
        target = re.match(r"\s*((?:\w+::)*\w+)", m[3])
        label = target[1].removesuffix("::StaticClass") if target else ""
        schedule.append([line(m.start()), enclosing(m.start()), m[1], m[2] or "assign", label])
    return {"scopes": [[i, line(end), owner, name] for _, end, i, owner, name in scopes],
            "calls": [[*k, v] for k, v in sorted(calls.items())],
            "requirements": requirements, "schedule": schedule,
            "typed_access": [[line(m.start()), enclosing(m.start()), m[1], m[2]]
                             for m in TYPED.finditer(code)],
            "events": [[line(m.start()), enclosing(m.start()), m[1], m[2]]
                       for m in RUN.finditer(code)]}


def load_archive(directory, receipt):
    index = directory / "reference/index.sqlite"
    with index.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == receipt["database"]["sha256"],
                "Metadata index digest mismatch")
    db = sqlite3.connect(index.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
    try:
        return {path: (kind, n, sha.hex()) for path, kind, n, sha in db.execute(
            "SELECT path,kind,size,sha256 FROM files WHERE kind IN ('code','config') ORDER BY path")}
    finally:
        db.close()


def extract(root, files):
    result = {}
    root = root.resolve(strict=True)
    for name, (kind, length, sha) in files.items():
        path = root / name
        require(not path.is_symlink() and path.resolve().is_relative_to(root), "Unsafe input")
        require(length < 32 << 20, "Source exceeds bound")
        data = path.read_bytes()
        require(len(data) == length and hashlib.sha256(data).hexdigest() == sha,
                "Source changed since metadata scan")
        text = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig",
                           errors="replace")
        result[name] = {"sha256": sha, **(source(text) if kind == "code" else configuration(text))}
    return result


def receipt(blob, files, tree_sha):
    data = json.loads(gzip.decompress(blob))
    require(data.keys() == files.keys(), "Incomplete source set")
    counts = Counter()
    schedule = Counter()
    access = Counter()
    event = Counter()
    processors = set()
    types = set()
    for path, row in data.items():
        require(row["sha256"] == files[path][2], "Mismatched source identity")
        counts[files[path][0]+"_files"] += 1
        scopes = row.get("scopes", [])
        for kind in ("scopes", "calls", "requirements", "schedule", "events", "typed_access", "parameters"):
            counts[kind] += len(row.get(kind, []))
        for _, section, key, value in row.get("parameters", []):
            require(PARAM.fullmatch(key) and SAFE_NUMBER.fullmatch(value) and len(value) <= 32
                    and not NONSYSTEM.search(key) and not NONSYSTEM.search(section), "Invalid parameter")
        for idx, _, _, uses in row.get("calls", []):
            require(0 <= idx < len(scopes) and uses > 0, "Orphan call")
            counts["call_sites"] += uses
        for k in ("requirements", "schedule", "events", "typed_access"):
            for line, idx, *_ in row.get(k, []):
                require(idx == -1 or (0 <= idx < len(scopes) and scopes[idx][0] <= line <= scopes[idx][1]),
                        "Invalid enclosing method")
        for _, idx, _, _, typ, mode, _ in row.get("requirements", []):
            types.add(typ)
            access[mode or "unspecified_or_tag"] += 1
            if idx != -1 and scopes[idx][2]:
                processors.add(scopes[idx][2])
        for _, _, key, _, _ in row.get("schedule", []):
            schedule[key] += 1
        for _, _, _, key in row.get("events", []):
            event[key] += 1
    return {"schema": SCHEMA, "tree_sha256": tree_sha,
            "private_gzip": {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)},
            "counts": dict(counts), "query_owners": len(processors), "required_types": len(types),
            "access": dict(access), "schedule": dict(schedule), "events": dict(event)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--root", type=Path)
    mode.add_argument("--verify", action="store_true")
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    a = ap.parse_args()
    meta = json.loads(a.metadata.read_text())
    files = load_archive(a.archive, meta)
    out = a.archive / "behavior.json.gz"
    if a.verify:
        report = receipt(out.read_bytes(), files, meta["tree"]["sha256"])
        require(report == json.loads(a.receipt.read_text()), "Behavior receipt mismatch")
    else:
        require(not a.receipt.exists() and not out.exists(), "Choose new outputs")
        require(not any(p.resolve().is_relative_to(a.root.resolve()) for p in (out, a.receipt)),
                "Output inside project")
        data = extract(a.root, files)
        blob = gzip.compress(json.dumps(data, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
        report = receipt(blob, files, meta["tree"]["sha256"])
        with os.fdopen(os.open(out, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600), "wb") as f:
            f.write(blob)
        require(receipt(out.read_bytes(), files, meta["tree"]["sha256"]) == report, "Readback differs")
        with a.receipt.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
