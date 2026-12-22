"""Extract only the linear character curves used by the Hyper attribute manager."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from ue_hyper_items import STORE, DOC, atomic, check, data, digest
from ue_hyper_interactions import read
import ue_city_properties as ue

OUT = STORE/"skill-scaling.json"
RECEIPT = DOC/OUT.name
SCHEMA = "foreplay.hyper_scaling/1"
BASE = Path("Content/Hyper/Attribute_System")
MANAGER = BASE/"Blueprints/AC_CH_Attribute_Manager.uasset"
SCALING = BASE/"SkillAttributeScaling/DA_SkillAttributeScalingDefault.uasset"
TARGETS = {"Character.Health Regeneration Rate": "health_regen",
           "Character.Stamina Consumption Rate": "stamina_drain",
           "Character.Maximum Health": "max_health",
           "Combat.Generic.Base Damage": "base_damage"}


class Linear(ue.Decoder):
    """FRichCurveKey with linear interpolation, no weights or tangents."""
    def value(self, c, kind, args, depth):
        if kind == "StructProperty" and args and args[0][0] == "RichCurveKey":
            mode, tangent, weight, x, y, *extra = c.unpack("3B6f")
            check(not any([mode, tangent, weight, *extra]), "nonlinear key")
            return x, y
        return super().value(c, kind, args, depth)


def identities():
    db = STORE/"reference/index.sqlite"
    check(digest(read(db)) == json.loads(read(DOC/"port-archive.json"))["database"]["sha256"], "index")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1", uri=True)) as conn:
        return {path: conn.execute("SELECT sha256 FROM files WHERE path=?",
                                  (path.as_posix(),)).fetchone()[0].hex() for path in (MANAGER, SCALING)}


def build(root):
    sources = identities()
    for path, expected in sources.items():
        check((root/path).resolve() == root.absolute()/path and
              digest(read(root/path)) == expected, "unrecognized source")
    manager = ue.decode(root/MANAGER, MANAGER)
    nodes = {o["id"]: o for o in manager["objects"]}
    target = data(nodes[1])["Skill Attribute Scaling"]
    check(target < 0 and manager["imports"][-1-target][-1] == SCALING.stem, "binding")
    links = {(a, b) for a, _, b, _ in manager["pin_links"]}
    for chain in ((261, 372, 159, 378, 379, 160, 165, 514, 636, 368, 369, 163),
                  (159, 513, 162, 164, 516, 514), (567, 516), (104, 167, 376, 377, 160),
                  (167, 162), (369, 370, 158)):
        check(all(edge in links for edge in zip(chain, chain[1:])), "wiring")
    for i, name in {160: "MapRangeClamped", 162: "MapRangeClamped", 164: "GetRuntimeFloatCurveValue",
                    165: "GetRuntimeFloatCurveValue", 514: "Subtract_DoubleDouble",
                    513: "Subtract_DoubleDouble"}.items():
        check(data(nodes[i])["FunctionReference"]["MemberName"] == name, "unexpected operation")
    def pin(node, name):
        p, = [p for p in nodes[node]["pins"] if p["name"] == name]
        return float(p["default"])
    for i in (160, 162):
        check([pin(i, k) for k in ("InRangeA", "OutRangeA", "OutRangeB")] == [1, 0, 1], "domain")
    check(pin(513, "B") == 1 and pin(516, "Option 1") == 0, "delta")
    # Restrict the additional key decoder to this single hash-verified package.
    path = root/SCALING
    _, pkg = ue.read_package(path, path.stat().st_size)
    with path.open("rb") as f:
        header = f.read(pkg["summary"]["header_bytes"])
        dec = Linear(pkg)
        dec.header(header)
        obj = ue.decode_export(f, header, dec, 1)
    (skill, mapping), = data(obj)["Scaling Map"]
    check(skill["tag"] == "Skill.Character Level", "track")
    curves = {}
    for tag, v in mapping["GameplayTag"]:
        name = TARGETS[tag["tag"].removeprefix("Attribute.Persistent.")]
        curve = v["Curve"]["EditorCurveData"]
        check(not v["Curve"]["ExternalCurve"] and
              curve["PreInfinityExtrap"] == curve["PostInfinityExtrap"] == "RCCE_Constant", "curve")
        curves[name] = curve["Keys"]
    return dict(schema=SCHEMA, sources=list(sources.values()), curves=curves)


def report(raw):
    payload = json.loads(raw)
    check(payload["schema"] == SCHEMA and payload["sources"] == list(identities().values()), "inputs")
    curves = payload["curves"]
    check(set(curves) == set(TARGETS.values()), "curve set")
    for points in curves.values():
        (x, a), (y, b) = points
        check(x < y and all(math.isfinite(v) for v in (x, a, y, b)), "linear interval")
    return dict(schema=SCHEMA, private_sha256=digest(raw), packages=len(payload["sources"]),
                curves=len(curves), keys=sum(map(len, curves.values())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", nargs="?", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify:
        check(args.root and not OUT.exists() and not RECEIPT.exists(), "need root and fresh outputs")
        payload = json.dumps(build(args.root), sort_keys=True, separators=(",", ":")).encode()
        aggregate = report(payload)
        atomic(OUT, payload, 0o600)
        atomic(RECEIPT, (json.dumps(aggregate, sort_keys=True, indent=2)+"\n").encode(), 0o644)
    aggregate = report(read(OUT))
    check(aggregate == json.loads(read(RECEIPT)), "receipt")
    print(aggregate)
