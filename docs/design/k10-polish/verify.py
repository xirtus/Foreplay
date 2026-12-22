"""Validate the standing-art GLB before handing it to the Causeway importer."""
import json
from math import isclose
from pathlib import Path
import struct

path = Path(__file__).with_name("K10.glb")
data = path.read_bytes()
magic, ver, length, json_length, json_type = struct.unpack("<4sIII4s", data[:20])
assert (magic, ver, length, json_type) == (b"glTF", 2, len(data), b"JSON")
source = json.loads(data[20:20+json_length])
nodes = {entry["name"]: entry for entry in source["nodes"]}
assert len(nodes) == len(source["nodes"]), "duplicate node identities"
assert "KHR_draco_mesh_compression" not in source.get("extensionsUsed", [])
for key,(x, y, z) in {
    "FL.tyre": (0, .4445, .871), "FR.tyre": (0, .4445, -.871),
    "RL.tyre": (2.9845, .4445, .871), "RR.tyre": (2.9845, .4445, -.871)
}.items():
    assert all(isclose(a,b,abs_tol=.0001) for a,b in zip((x,y,z),nodes[key]["translation"])), key
    assert len([n for n in nodes if n.startswith(key[:2]+".wheel_")]) >= 10
for closure, center in {
    "Door_L": (.635, 1.43415, .937), "Door_R": (.635, 1.43415, -.937),
    "Hood": (.579, 1.52615, 0), "Tailgate": (3.99, 1.05215, 0)
}.items():
    node = nodes[closure]
    assert node.get("children") and "mesh" not in node, closure
    assert all(isclose(a,b,abs_tol=.0001) for a,b in zip(center,node["translation"])), closure
for required in ("Glass_windshield","Glass_sliding_rear","Bench_saddle_cushion","Steering_wheel_rim",
                 "L_pressed_fender","R_bed_quarter","Main_shifter_knob","Range_shifter_knob",
                 "L_pressed_fender_arch_return"):
    assert "mesh" in nodes[required], required
attrs = source["accessors"]
def limit(name, axis, bound):
    node = nodes[name]
    bases = [attrs[p["attributes"]["POSITION"]][bound][axis] for p in source["meshes"][node["mesh"]]["primitives"]]
    value = (min if bound == "min" else max)(bases)
    return value + node.get("translation", (0, 0, 0))[axis]

assert isclose(limit("Front_bumper",0,"min"), -.85852, abs_tol=.001)
assert isclose(limit("Rear_stamped_bumper",0,"max"), 4.064, abs_tol=.001)
assert isclose(limit("Roof_cap",1,"max"), 2.09451, abs_tol=.001)
triangles = sum(attrs[p["indices"]]["count"]//3 for m in source["meshes"] for p in m["primitives"])
assert 20_000 < triangles < 1_000_000
materials = source["materials"]
assert any(m.get("alphaMode") in {"BLEND","MASK"} for m in materials)
assert any("pbrMetallicRoughness" in m for m in materials)
print(f"K10 export verified: {len(nodes)} named nodes, {triangles:,} triangles, {len(materials)} materials. Four wheel rest transforms, four separate closure pivots, three body limits and glazing passed.")
