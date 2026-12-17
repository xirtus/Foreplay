#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify three non-gameplay plugin source sets. Publish aggregates only."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from audit_port_sources import PORTS
from ue_city_deep import NON_CODE
from ue_city_semantics import reflected_header
from ue_port_archive import require
from ue_rewrite_inventory import ARCHIVES, checked_file

KEY = "hyper-gamedev-suite"
DEST = PORTS / KEY / "residency"
EVIDENCE = DEST / "evidence.json"
MODULES = {
    "instances": "HyperInstanceOptimizer",
    "loading": "HyperLoadingScreen",
    "pipelines": "HyperPSOPrecaching",
}
# Identify implementation-level combinations separately from reflection and
# declarations. A pair does not imply causal order or reachability.
SIGNALS = {
    "instances": {
        "eligibility": r"ProtectReferenced|PreserveTagged|ExcludedMeshes|ExcludedMaterials|ExcludedActorClasses",
        "limits": r"MaxInstancesPer|MinInstancesPer|MaxComponentsPer",
        "bounds": r"SpatialCellSize|GetActorBounds|GetComponentsBoundingBox|GetBounds|CalcBounds",
        "transform": r"GetComponentTransform|GetInstanceTransform|GetActorTransform|RelativeTransform",
        "batch": r"\bAddInstances?\s*\(|InstancedStaticMeshComponent",
        "dry_run": r"DryRun",
    },
    "loading": {
        "preparation": r"PreparationProvider|RemainingPreparationWork|PreparationStatus",
        "progress": r"Progress|Indeterminate|ElapsedSeconds",
        "deadline": r"Timeout|TimeLimit|MaxWait|Deadline",
        "pause": r"Pause|Unpause",
        "transition": r"LoadMap|LevelTransition|WorldTransition|Travel",
    },
    "pipelines": {
        "assets": r"LoadAsset|LoadAsync|RequestAsyncLoad|Streamable|AssetRegistry",
        "render": r"PrecachePSO|ShaderPipelineCache",
        "compute": r"ComputePipeline|ComputePSO|ComputeWarmup|ComputePrecompile",
        "streaming": r"WorldPartition|HLOD|StreamingCell",
        "progress": r"RemainingPrecompile|IsPrecompiling|RemainingAssetCompiles|NumPrecompilesRemaining",
        "pause": r"PauseBatching|ResumeBatching|IsBatchingPaused",
    },
}
PAIRS = {
    "instances": [("eligibility","limits"),("bounds","limits"),("transform","batch")],
    "loading": [("preparation","progress"),("pause","transition"),("deadline","progress")],
    "pipelines": [("render","progress"),("compute","progress"),("render","pause"),("assets","streaming")],
}

# Limit to qualified out-of-line definitions, keeping nested blocks in scope.
# A lexical probe cannot resolve macros, overloaded calls or conditional builds.
DEFINITION = re.compile(r"(?m)^[ \t]*(?:[\w:<>*&]+[ \t]+)*\w+::\w+\s*\((?:[^;{}()]|\([^;{}()]*\))*\)\s*(?:const\s*)?\{")
BRACE = re.compile("[{}]")


def methods(code):
    end = 0
    for match in DEFINITION.finditer(code):
        if match.start() < end:
            continue
        depth = 1
        for token in BRACE.finditer(code,match.end()):
            depth += 1 if token[0] == "{" else -1
            if not depth:
                end = token.start()
                yield code[match.end():end]
                break


def summarize(role, sources):
    files, annotations, methods_seen, pairs = Counter(), Counter(), Counter(), Counter()
    for path,text in sources:
        files["total"] += 1
        files["lines"] += len(text.splitlines())
        if path.suffix.lower() in {".h", ".hpp"}:
            files["headers"] += 1
            row,_ = reflected_header(text)
            annotations.update(row["annotations"])
        elif path.suffix.lower() in {".cc",".cpp",".mm"}:
            files["implementations"] += 1
            # Classify source trees lexically to separate test and editor probes.
            parts = path.parts[path.parts.index("Source")+1:] if "Source" in path.parts else path.parts
            if any("Tests" in p or "Editor" in p or "Documentation" in p for p in parts):
                files["excluded_implementations"] += 1
                continue
            for body in methods(NON_CODE.sub(" ",text)):
                files["qualified_definitions"] += 1
                labels = {label for label,rx in SIGNALS[role].items() if re.search(rx,body)}
                methods_seen.update(labels)
                for a,b in PAIRS[role]:
                    if a in labels and b in labels:
                        pairs[a+"+"+b] += 1
        else:
            files["other"] += 1
    return dict(files=files, annotations=annotations,
                method_markers={k:methods_seen[k] for k in SIGNALS[role]},
                within_method={a+"+"+b:pairs[a+"+"+b] for a,b in PAIRS[role]})


def sources(db,root,plugin):
    prefix = "Plugins/"+plugin+"/Source/"
    for path,digest,size in db.execute(
            "SELECT path,sha256,size FROM files WHERE kind='code' AND path GLOB ? ORDER BY path",
            (prefix+"*",)):
        require(path.startswith(prefix) and ".fab-staging" not in Path(path).parts,"unexpected input")
        file = checked_file(root,path,digest)
        raw = file.read_bytes()
        require(len(raw)==size and hashlib.sha256(raw).digest()==digest,"changed while reading")
        yield file,raw.decode("utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig")


def collect(root,database,digest):
    require(".fab-staging" not in root.parts and root.is_dir(),"need the assembled project root")
    with database.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==digest,"index checksum mismatch")
    with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        return dict(database_sha256=digest,roles={
            role:summarize(role,sources(db,root,plugin)) for role,plugin in MODULES.items()})


def check(data,digest,gpu):
    require(data["database_sha256"]==digest and len(digest)==64,"unexpected archive")
    require(set(data["roles"])==set(MODULES),"missing roles")
    for role,row in data["roles"].items():
        counts = row["files"]
        require(counts.get("total",0)==sum(counts.get(k,0) for k in ("headers","implementations","other"))
                and all(counts.get(k,0)>0 for k in ("headers","implementations","qualified_definitions")),
                "incomplete plugin")
        hits = row["method_markers"]
        require(set(hits)==set(SIGNALS[role]) and all(0<=n<=counts["qualified_definitions"]
                for n in hits.values()),"invalid markers")
        require(set(row["within_method"])=={a+"+"+b for a,b in PAIRS[role]},"missing pairs")
        for a,b in PAIRS[role]:
            require(0<=row["within_method"][a+"+"+b]<=min(hits[a],hits[b]),"invalid pairs")
        require(sum(row["within_method"].values())>0,"no paired markers")
    require(gpu["backend"] and gpu["device"]!="Cpu" and gpu["warm_delta"]==0 and
            0<gpu["instanced"]<gpu["individual"]/8 and gpu["individual"]==768 and
            gpu["min_plot"]>32 and 30000<gpu["covered"]<=gpu["width"]*gpu["height"] and
            all(10000<gpu[k]<=gpu["covered"] for k in ("fallback_delta","wrong_winding_delta")) and
            gpu["validation_failures"]==gpu["retries"]==1 and
            gpu["required_ready"]==gpu["optional_ready"]==2,"failed GPU gate")


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root",type=Path,help="assembled project to verify (offline receipt check if omitted)")
    args.add_argument("--database",type=Path,default=ARCHIVES/KEY/"reference/index.sqlite")
    args.add_argument("--write",action="store_true",help="create evidence once with --root")
    opts=args.parse_args()
    require(opts.root or not opts.write,"--write requires --root")
    digest=json.loads((DEST.parent/"port-archive.json").read_text())["database"]["sha256"]
    data=collect(opts.root,opts.database,digest) if opts.root else json.loads(EVIDENCE.read_text())
    check(data,digest,json.loads((DEST/"gpu.json").read_text()))
    if opts.write:
        with EVIDENCE.open("x") as f:
            json.dump(data,f,indent=2,sort_keys=True)
            f.write("\n")
    require(data==json.loads(EVIDENCE.read_text()),"evidence differs from archive")
    print("Verified GPU receipt and three plugin summaries",
          "(live)" if opts.root else "(offline)")


if __name__=="__main__":
    main()
