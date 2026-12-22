"""Static HDAs. Follow rerouting dots, count typed operations, discard all node identities."""
from collections import Counter
import json
import re
from ue_city_code_index import check
from ue_city_procedural import contents, sections, identifier, LIMIT

# Fixed vocabulary only. Some matches can be in comments or inactive branches.
FAMILIES = {
    "sampling": "xyzdist primuv intersect nearpoints nearpoint pcfind pcopen minpos uvsample",
    "neighborhood": "neighbours neighbourscount neighbour neighbourcount pointprims primpoints hedge_next hedge_dstpoint polyneighbours",
    "geometry": "addpoint addprim addvertex removepoint removeprim removevertex createPoint createPolygon",
    "attributes": "point prim detail vertex setpointattrib setprimattrib setdetailattrib setvertexattrib attribValue setAttribValue findattribval",
    "groups": "inpointgroup inprimgroup setpointgroup setprimgroup expandprimgroup expandpointgroup",
    "frame": "quaternion dihedral rotate qrotate qmultiply maketransform settransform cross dot normalize lookat",
    "noise": "rand random noise snoise curlnoise fit fit01 chramp sample_direction_uniform",
    "parameters": "ch chf chi chs chv parm parmTuple evalParm evalParmTuple",
    "workflow": "createNode node inputs setInput children render saveToFile loadFromFile geometry displayNode cook",
}
VOCAB = {word.encode(): group for group, words in FAMILIES.items() for word in words.split()}


def operations(data):
    return Counter(VOCAB[v] for v in re.findall(rb"\b(\w+)\s*\(", data) if v in VOCAB)


def records(raw):
    # The earlier cpio reader exposes .init/.def only. Also inspect named
    # .networkdotinit and .parm members, never userdata, node layouts or media.
    pos = 0
    for _ in range(100000):
        h = raw[pos:pos+76]
        check(len(h) == 76 and h[:6] == b"070707", "Bad CPIO header")
        n, size = int(h[59:65], 8), int(h[65:76], 8)
        pos += 76
        check(0 < n <= 4096 and 0 <= size <= LIMIT and pos+n+size <= len(raw)
              and raw[pos+n-1] == 0, "Bad CPIO span")
        name = raw[pos:pos+n-1]
        pos += n
        if name == b"TRAILER!!!":
            check(not size and pos == len(raw), "CPIO trailing bytes")
            return
        node, _, suffix = name.rpartition(b".")
        if suffix in (b"init", b"def", b"networkdotinit", b"parm"):
            yield node, suffix, raw[pos:pos+size]
        pos += size
    raise ValueError("Missing CPIO trailer")


def network(rows):
    types, dots, inputs = {}, {}, []
    ops = Counter()
    stats = Counter()
    for node, suffix, buf in rows:
        if suffix == b"init":
            m = re.search(rb"(?m)^type\s*=\s*([\w:./-]+)", buf)
            check(m and node not in types, "Invalid operator")
            types[node] = identifier(m[1])
        elif suffix == b"networkdotinit":
            data = json.loads(buf)
            parts = data.get("input", "").encode().split()
            check(node not in dots, "Duplicate dot")
            dots[node] = parts
        elif suffix == b"def":
            for m in re.finditer(rb"(?m)^inputs\n\{\n([^}]*)\}", buf):
                for row in m[1].splitlines():
                    pin, src, out, _ = row.split()
                    inputs.append((node, int(pin), src, int(out)))
        elif suffix == b"parm":
            stats["parameter_records"] += 1
            ops.update(operations(buf))
    stats.update({"dots": len(dots), "inputs": len(inputs)})
    pairs = Counter()
    for node, pin, src, out in inputs:
        prefix = node.rpartition(b"/")[0]
        prefix += b"/" if prefix else b""
        if src == b'""':
            stats["empty"] += 1
            continue
        seen = set()
        while src.startswith(b"(") and src.endswith(b")") and not src[1:-1].isdigit():
            dot = prefix + src[1:-1]
            if dot in seen or len(seen) >= 1024 or len(dots.get(dot, ())) != 3:
                break
            seen.add(dot)
            src, port, _ = dots[dot]
            out = int(port)
        outer = re.fullmatch(rb"\((\d+)\)", src)
        parent = "$input" if outer else types.get(prefix + src)
        if not parent or node not in types:
            stats["unresolved"] += 1
            continue
        if not outer and not seen:
            stats["direct"] += 1
            continue
        role = ("dot_to_port" if seen else "subnet_port") if outer else "dot_to_operator"
        stats[role] += 1
        stats["hops"] += len(seen)
        pairs[parent, types[node], int(outer[1]) if outer else out, pin] += 1
    check(stats["inputs"] == sum(stats[k] for k in ("empty","unresolved","direct")) + sum(pairs.values()),
          "Input partition mismatch")
    return {"counts": stats, "operations": ops,
            "supplementary_edges": [[*key, n] for key, n in sorted(pairs.items())]}


def library(raw):
    result = []
    for _, data in sections(raw):
        if not data.startswith(b"INDX"):
            continue
        parts = dict(sections(data))
        row = network(records(contents(parts["Contents.gz"]))) if "Contents.gz" in parts else {}
        row["callbacks"] = {k: operations(v) for k, v in parts.items()
                            if k in ("OnCreated", "OnUpdated", "OnLoaded", "OnDeleted",
                                     "PythonModule", "OnInstall", "OnUninstall")}
        dialog = parts.get("DialogScript", b"")
        row["controls"] = Counter(m.decode() for m in re.findall(
            rb"(?m)^\s*(disablewhen|hidewhen|range|menu|callback|multiparm|folder|group|importblock)\b", dialog))
        result.append(row)
    return result
