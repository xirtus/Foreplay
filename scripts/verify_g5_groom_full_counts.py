#!/usr/bin/env python3
"""G5-1 authentication: per-strand vertex counts, guide flags and groups.

Reads the Round-8 C++ probe dump (strand meta, vertex positions, manifest) and
checks every per-strand record against the manifest, including group totals.
Exit 0 only when all checks pass; prints and writes a JSON receipt.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PM = ROOT / "port_mounts"
MANIFEST = PM / "persona-mc-tina-groom-cpp-strand-manifest.json"
META = PM / "persona-mc-tina-groom-cpp-strand-meta.bin"
VERTS = PM / "persona-mc-tina-groom-cpp-strand-vertices.bin"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text())
    meta = META.read_bytes()
    verts = VERTS.read_bytes()
    ok = True
    problems = []
    if len(meta) != manifest["strand_metadata"]["bytes"]:
        problems.append("meta byte size mismatch")
    if len(meta) // 12 != manifest["strand_metadata"]["record_count"]:
        problems.append("meta record count mismatch")
    if len(verts) // 12 != manifest["vertex_positions"]["float32_triples"]:
        problems.append("vertex triple count mismatch")
    meta_sha = sha(META)
    vert_sha = sha(VERTS)
    if meta_sha != manifest["strand_metadata"]["sha256"]:
        problems.append("meta sha256 mismatch")
    if vert_sha != manifest["vertex_positions"]["sha256"]:
        problems.append("vertex sha256 mismatch")
    record_count = len(meta) // 12
    recs = struct.unpack("<%di" % (record_count * 3), meta)
    totals = {"strands": 0, "guides": 0, "vertices": 0, "guide_vertices": 0}
    grooms = []
    for g in manifest["grooms"]:
        start = g["strand_start_index"]
        count = g["strand_count"]
        vc = recs[start * 3:(start + count) * 3]
        vcounts = vc[0::3]
        gflags = vc[1::3]
        gidx = vc[2::3]
        if any(v <= 0 for v in vcounts):
            problems.append(f"{g['groom']}: non-positive vertex count")
        nstrands = count
        nguides = sum(1 for v in gflags if v == 1)
        nverts = sum(vcounts)
        ngverts = sum(v for v, gf in zip(vcounts, gflags) if gf == 1)
        row = {"groom": g["groom"], "strands": nstrands, "guides": nguides,
               "vertices": nverts, "guide_vertices": ngverts,
               "manifest_strands": g["strand_count"], "manifest_guides": g["guide_strands"],
               "manifest_vertices": g["vertex_count"],
               "manifest_guide_vertices": g["guide_vertices"], "groups": []}
        for key, val in (("strands", g["strand_count"]), ("guides", g["guide_strands"]),
                         ("vertices", g["vertex_count"]), ("guide_vertices", g["guide_vertices"])):
            if row[key] != val:
                problems.append(f"{g['groom']}: {key} {row[key]} != manifest {val}")
        known = {int(x["group_index"]): x for x in g["groups"]}
        seen = sorted(set(gidx))
        if set(seen) - set(known):
            problems.append(f"{g['groom']}: group_index {sorted(set(seen)-set(known))} not in manifest")
        for gi in seen:
            vv = [i for i in range(count) if gidx[i] == gi]
            vhi = [i for i in vv if gflags[i] == 1]
            gr = {"group_index": gi, "group_name": known.get(gi, {}).get("group_name"),
                  "strands": len(vv), "guides": len(vhi),
                  "vertices": sum(vcounts[i] for i in vv),
                  "guide_vertices": sum(vcounts[i] for i in vhi)}
            mm = known.get(gi, {})
            for key, val in (("strands", mm.get("strand_count")), ("guides", mm.get("guide_strands")),
                             ("vertices", mm.get("vertex_count")), ("guide_vertices", mm.get("guide_vertices"))):
                if val is not None and gr[key] != val:
                    problems.append(f"{g['groom']} group {gi}: {key} {gr[key]} != manifest {val}")
            row["groups"].append(gr)
        for k in totals:
            totals[k] += row[k]
        grooms.append(row)
    expected = {"strands": 281867, "guides": 3380, "vertices": 11475378, "guide_vertices": 99181}
    for k, v in expected.items():
        if totals[k] != v:
            problems.append(f"total {k} {totals[k]} != {v}")
    receipt = {"schema": "foreplay.g5-1-groom-count-auth/1",
               "source": "Round-8 UE C++ probe dump (FHairDescription)",
               "manifest": str(MANIFEST.relative_to(ROOT)), "meta_sha256": meta_sha,
               "vertices_sha256": vert_sha, "record_count": record_count,
               "totals": totals, "expected_totals": expected, "grooms": grooms,
               "checks": {"all_ok": not problems, "problems": problems}}
    out = ROOT / "port_mounts/persona-tina-g5-1-g5-2/g5_groom_count_authentication.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"totals": totals, "problems": problems[:10], "all_ok": not problems}))
    print("wrote", out)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
