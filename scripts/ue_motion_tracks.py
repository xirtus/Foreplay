#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read editor curve fields at verified property offsets. Emit only project aggregates.

Mirrors TMovieSceneCurveChannelImpl::Serialize (MovieSceneCurveChannelImpl.cpp),
FMovieSceneFloatValue / FMovieSceneDoubleValue, FMovieSceneTangentData and
FRichCurveKey::Serialize (RichCurve.cpp). No keys, identities, sampled values,
binary buffers, source paths or per-performance statistics are written.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import tempfile

from ue_city_properties import Decoder, FORT, Reader, Unsupported, destinations, guard_outputs, nested, read_package, require

SEQ = "7B5AE74CD2704C10A95857980B212A5A"
RIG = "MovieSceneControlRigParameterSection"
MODEL = "AnimationSequencerDataModel"
CHANNELS = {"MovieSceneFloatChannel": struct.Struct("<5fB3xBB2x"),
            "MovieSceneDoubleChannel": struct.Struct("<d4fB3xBB2x")}
RICH = struct.Struct("<BBB6f")
INTERP = ("linear", "constant", "cubic", "none")
TANGENT = ("auto", "user", "break", "none", "smart_auto")
WEIGHT = ("none", "arrive", "leave", "both")
AXES = ("Translation", "Rotation", "Scale")


def samples(keys, rate=None):
    """Accumulate one channel transactionally. Retain no individual key."""
    interp, tangent, weight = [0]*4, [0]*5, [0]*4
    n = duplicate = changing = moving = 0
    first = previous = prior = None
    low = high = None
    for t, v, arrive, leave, wa, wl, w, i, m in keys:
        if not all(map(math.isfinite, (t, v, arrive, leave, wa, wl))):
            raise Unsupported("nonfinite")
        if i >= 4 or m >= 5 or w >= 4:
            raise Unsupported("enum")
        interp[i] += 1
        tangent[m] += 1
        weight[w] += 1
        if i == 2 and (abs(arrive) > 1e-7 or abs(leave) > 1e-7):
            moving += 1
        if n:
            if t < previous:
                raise Unsupported("decreasing_time")
            duplicate += int(t == previous)
            changing += int(abs(v-prior) > 1e-5)
            if v > high:
                high = v
            if v < low:
                low = v
        else:
            first, low, high = t, v, v
        n += 1
        previous, prior = t, v
    result = Counter(channels=1, keys=n)
    if not n:
        result["empty"] = 1
        return result
    result["keyed"] = 1
    result["single" if n == 1 else "varying" if high-low > 1e-5 else "flat"] = 1
    result["adjacent_pairs"] = n-1
    result["changing_pairs"] = changing
    result["duplicate_time_pairs"] = duplicate
    result["cubic_keys_nonzero_slope"] = moving
    if n > 1 and rate:
        result["timed_channels"] = 1
        result["summed_span_us"] = round((previous-first) * rate[1] * 1000000 / rate[0])
    for name, labels, counts in (("interp", INTERP, interp), ("tangent", TANGENT, tangent),
                                  ("weight", WEIGHT, weight)):
        for label, count in zip(labels, counts):
            if count:
                result[name+"_"+label] = count
    return result


def channel(raw, kind, versions):
    """Little-endian editor bulk layout, with independent count and stride checks."""
    show = versions.get(FORT, -1) >= 53
    require(show or versions.get(SEQ, -1) >= 12, "legacy_channel")
    c = Reader(raw)
    require(c.byte() < 6 and c.byte() < 6, "extrapolation")
    require(c.i() == 4, "time_stride")
    n = c.i()
    require(0 <= n <= 1000000, "count")
    times = c.sub(4*n)
    fmt = CHANNELS[kind]
    require(c.i() == fmt.size, "value_stride")
    require(c.i() == n, "count_mismatch")
    values = c.sub(n*fmt.size)
    c.floats("d" if fmt.size == 32 else "f")
    default = c.flag()
    numerator, denominator = c.unpack("ii")
    if show:
        c.flag()
    require(not c.remaining(), "tail")
    rate = (numerator, denominator) if numerator > 0 and denominator > 0 else None
    ts = struct.iter_unpack("<i", raw[times.pos:times.stop])
    vs = fmt.iter_unpack(raw[values.pos:values.stop])
    result = samples(((tick, *key) for (tick,), key in zip(ts, vs)), rate)
    result["default_present"] = int(default)
    result["float64" if fmt.size == 32 else "float32"] = 1
    if n and not rate:
        result["missing_rate"] = 1
    return result, rate


def rich(raw, d):
    c = Reader(raw)
    count = c.i()
    if d.version < 1012:
        inner = d.tag(c)
        require(inner and inner.get("params", [[]])[0][0] == "RichCurveKey", "inner_type")
    require(0 <= count <= 1000000 and c.remaining() == count*RICH.size, "rich_size")
    keys = RICH.iter_unpack(raw[c.pos:])
    return samples((t, v, a, l, aw, lw, w, i, m) for i,m,w,t,v,a,aw,l,lw in keys)


def describe(p):
    args = p.get("params")
    if not args:
        return None
    typ, children = args[0]
    if p["type"] == "StructProperty" and typ in CHANNELS:
        return typ
    if p["type"] == "ArrayProperty" and typ == "StructProperty" and p["name"] == "Keys":
        if not children or children[0][0] == "RichCurveKey":
            return "rich"
    return None


def process(path, row, expected, counts, groups, rates, problems):
    candidates = [(o,p,k) for o in row.get("objects", []) for p in nested(o)
                  if (k := describe(p)) is not None]
    if not candidates:
        return
    with path.open("rb") as src:
        require(hashlib.file_digest(src, "sha256").digest() == expected, "package_digest")
        pkg = read_package(path, path.stat().st_size)[1]
        require(pkg is not None and pkg["ue5"] == row["version"], "header")
        d = Decoder(pkg)
        src.seek(0)
        d.header(src.read(pkg["total_header_size"]))
        counts["source_packages_checked"] += 1
        counts["rig_sections"] += sum(o["class"] == RIG for o in row["objects"])
        counts["animation_models"] += sum(o["class"] == MODEL for o in row["objects"])
        cache = None
        for o, p, k in candidates:
            if cache != o["id"]:
                src.seek(o["property_offset"])
                data = memoryview(src.read(o["property_bytes"]))
                require(len(data) == o["property_bytes"], "field_read")
                cache = o["id"]
            start, end = p["offset"], p["offset"]+p["size"]
            require(0 <= start <= end <= len(data), "field_range")
            raw = data[start:end]
            counts["candidate_fields"] += 1
            try:
                if k == "rich":
                    stats = rich(raw, d)
                    group = "animation_rich" if o["class"] == MODEL else "other_rich"
                else:
                    stats, rate = channel(raw, k, d.versions)
                    group = ("rig_"+p["name"].lower() if o["class"] == RIG and p["name"] in AXES
                             else "rig_other" if o["class"] == RIG else "other_sequencer")
                    if stats["keyed"] and rate:
                        rates["%d/%d" % rate] += 1
                groups[group].update(stats)
            except Unsupported as error:
                problems[str(error)] += 1


def verify(report, index):
    require(report["property_sha256"] == index["uncompressed_sha256"], "source_index")
    c = report["counts"]
    require(c["packages"] == index["counts"]["total"]["packages"], "packages")
    require(c["candidate_fields"] == sum(s["channels"] for s in report["groups"].values())
            + sum(report["unsupported"].values()), "coverage")
    known = 0
    for kind, data in report["groups"].items():
        s = Counter(data)
        require(all(type(v) is int and v >= 0 for v in data.values()), "metric")
        require(s["keyed"]+s["empty"] == s["channels"], "channels")
        require(s["single"]+s["flat"]+s["varying"] == s["keyed"], "motion")
        require(s["adjacent_pairs"] == s["keys"]-s["keyed"], "pairs")
        require(s["changing_pairs"] <= s["adjacent_pairs"] and s["duplicate_time_pairs"] <= s["adjacent_pairs"], "samples")
        require(s["cubic_keys_nonzero_slope"] <= s["interp_cubic"], "slope")
        for name, labels in (("interp", INTERP), ("tangent", TANGENT), ("weight", WEIGHT)):
            require(sum(s[name+"_"+x] for x in labels) == s["keys"], "histogram")
        if not kind.endswith("_rich"):
            known += s["keyed"]-s["missing_rate"]
            require(s["float32"]+s["float64"] == s["channels"], "precision")
    require(sum(report["keyed_tick_rates"].values()) == known, "tick_rate")


def scan(root, key):
    vault, receipt = destinations(key)
    output = receipt.with_name("motion-tracks.json")
    guard_outputs(root, vault, output)
    index = json.loads(receipt.read_text())
    counts, groups, rates, problems = Counter(), defaultdict(Counter), Counter(), Counter()
    db = sqlite3.connect((vault.parent/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1", uri=True)
    hashes = dict(db.execute("SELECT path,sha256 FROM files"))
    db.close()
    digest = hashlib.sha256()
    with gzip.open(vault/"properties.jsonl.gz") as src:
        for line in src:
            digest.update(line)
            counts["packages"] += 1
            if not any(x in line for x in (b'"MovieSceneFloatChannel"', b'"MovieSceneDoubleChannel"', b'"name":"Keys"')):
                continue
            row = json.loads(line)
            path = (root / row["path"]).resolve()
            require(path.is_relative_to(root), "source_path")
            process(path,row,hashes[row["path"]],counts,groups,rates,problems)
    require(digest.hexdigest() == index["uncompressed_sha256"], "stream_digest")
    result = {"schema": "foreplay.motion-aggregates/1", "property_sha256": digest.hexdigest(),
              "counts": counts, "groups": groups, "keyed_tick_rates": rates, "unsupported": problems,
              "limits": ["Editor fields reachable in the property index. Excludes compressed pose streams and opaque parent exports.",
                         "Tick rates are channel-local ticks per second. Summed spans overlap across channels.",
                         "Rich curve abscissas are not assumed to be seconds. Keys count observations, not independent clips.",
                         "Varying means key range greater than 0.00001 in authored units. Cubic slopes use 0.0000001.",
                         "Offline checks reconcile aggregate counts and index identity. Recomputing requires the original project."]}
    verify(result, index)
    with tempfile.NamedTemporaryFile(mode="w",dir=output.parent,delete=False) as out:
        json.dump(result,out,sort_keys=True,indent=2)
        out.write("\n")
    os.replace(out.name, output)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, nargs="?")
    cli.add_argument("--key", required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify == bool(args.root):
        cli.error("supply root or --verify")
    if args.verify:
        receipt = destinations(args.key)[1]
        result = json.loads(receipt.with_name("motion-tracks.json").read_text())
        verify(result, json.loads(receipt.read_text()))
    else:
        result = scan(args.root.resolve(), args.key)
    print(result["counts"],result["unsupported"])
    print({group:(s["channels"],s["keys"]) for group,s in result["groups"].items()})
