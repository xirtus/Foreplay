"""Check the body and detachable part contract directly in the staged GLB."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import isclose
from pathlib import Path
from struct import unpack_from


def read_glb(path):
    data = path.read_bytes()
    magic, version, size, length, chunk = unpack_from("<4sIII4s", data)
    assert (magic, version, size, chunk) == (b"glTF", 2, len(data), b"JSON")
    return json.loads(data[20 : 20 + length])


def local_matrix(node):
    if "matrix" in node:
        return node["matrix"]
    x, y, z, w = node.get("rotation", (0,0,0,1))
    sx, sy, sz = node.get("scale", (1,1,1))
    tx, ty, tz = node.get("translation", (0,0,0))
    return [
        (1-2*(y*y+z*z))*sx, 2*(x*y+z*w)*sx, 2*(x*z-y*w)*sx, 0,
        2*(x*y-z*w)*sy, (1-2*(x*x+z*z))*sy, 2*(y*z+x*w)*sy, 0,
        2*(x*z+y*w)*sz, 2*(y*z-x*w)*sz, (1-2*(x*x+y*y))*sz, 0,
        tx, ty, tz, 1,
    ]


def mul(a,b):
    return [sum(a[row+4*k]*b[k+4*column] for k in range(4))
            for column in range(4) for row in range(4)]


def transform(matrix, point):
    return [sum(matrix[row+4*col]*value for col,value in enumerate((*point,1)))
            for row in range(3)]


def descendants(nodes, i):
    for child in nodes[i].get("children", []):
        yield child
        yield from descendants(nodes, child)


def main():
    parser = ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path, default=Path(__file__).with_name("MarkIII.glb"))
    args = parser.parse_args()
    gltf = read_glb(args.path)
    nodes = gltf["nodes"]
    assert all("name" in node for node in nodes)
    count = Counter(node["name"] for node in nodes)
    assert all(c == 1 for c in count.values()), count
    ids = {node["name"]:i for i,node in enumerate(nodes)}
    world = {}
    def visit(i, matrix):
        world[i] = mul(matrix,local_matrix(nodes[i]))
        for child in nodes[i].get("children", []):
            visit(child,world[i])
    for i in gltf["scenes"][gltf.get("scene",0)]["nodes"]:
        visit(i,local_matrix({}))
    assert len(world) == len(nodes)

    def check_mount(name, expected, ancestor=None):
        i = ids[name]
        assert "mesh" not in nodes[i] and nodes[i].get("children"), name
        assert any("mesh" in nodes[j] for j in descendants(nodes,i)), name
        actual = world[i][12:15]
        assert all(isclose(a,b,abs_tol=0.0005) for a,b in zip(actual,expected)), (name,actual,expected)
        if ancestor is not None:
            assert i in set(descendants(nodes,ids[ancestor])), (name,ancestor)

    for corner, wheel, hub in (
        ("FL", "WheelFrontL", (-.7874,.34,0)),
        ("FR", "WheelFrontR", (.7874,.34,0)),
        ("RL", "WheelRearL", (-.7874,.34,2.97688)),
        ("RR", "WheelRearR", (.7874,.34,2.97688)),
    ):
        check_mount(wheel,hub,"MarkIII")
        check_mount("Hubcap"+corner,hub,wheel)
    for name, expected, ancestor in (
        ("Door_L",(-.850,.622,.821),"MarkIII"),
        ("Door_R",(.850,.622,.821),"MarkIII"),
        ("SideMirrorLeft",(-.926,.914,.929),"Door_L"),
        ("SideMirrorRight",(.926,.914,.929),"Door_R"),
        ("BumperFront",(0,.401,-1.189),"MarkIII"),
        ("BumperRear",(0,.434,4.212),"MarkIII"),
        ("Hood",(0,.830,.721),"MarkIII"),
        ("Trunk",(0,.899,3.060),"MarkIII"),
        ("Glovebox",(.449,.720,1.139),"MarkIII"),
    ):
        check_mount(name,expected,ancestor)

    for fixed in ("Continuous loop carpet cargo floor","Mounted spare rubber carcass",
                  "Cargo forward bulkhead","Real trunk threshold back panel",
                  "Radio dial","AM/FM and climate fascia"):
        assert "mesh" in nodes[ids[fixed]], fixed
        assert ids[fixed] not in set(descendants(nodes,ids["Trunk"])), fixed
    for moving in ("Trunk exterior deck pressing","Trunk exterior rolled waterfall",
                   "Trunk rolled inner reinforcement","Deck latch striker"):
        assert ids[moving] in set(descendants(nodes,ids["Trunk"])), moving

    for glazing in ("Laminated windshield","Heated backlight","Side window -1","Side window 1"):
        primitives = gltf["meshes"][nodes[ids[glazing]]["mesh"]]["primitives"]
        for primitive in primitives:
            material = gltf["materials"][primitive["material"]]
            alpha = material["pbrMetallicRoughness"]["baseColorFactor"][3]
            assert material["alphaMode"] == "BLEND" and 0.0 < alpha <= 0.20, material
            assert "KHR_materials_transmission" not in material.get("extensions",{}), material

    accessors = gltf["accessors"]
    triangle_count = 0
    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            assert primitive.get("mode",4) == 4
            triangles = accessors[primitive.get("indices", primitive["attributes"]["POSITION"])]["count"]
            assert triangles and triangles % 3 == 0
            triangle_count += triangles // 3

    for name in ("FL radial tire carcass","FR radial tire carcass","RL radial tire carcass","RR radial tire carcass"):
        i = ids[name]
        p = gltf["meshes"][nodes[i]["mesh"]]["primitives"][0]
        pos = accessors[p["attributes"]["POSITION"]]
        corners = [(x,y,z) for x in (pos["min"][0],pos["max"][0])
                   for y in (pos["min"][1],pos["max"][1]) for z in (pos["min"][2],pos["max"][2])]
        assert abs(min(transform(world[i],corner)[1] for corner in corners)) < 0.001, name

    print(f"Mark III staged GLB passed: {len(nodes)} nodes, {triangle_count:,} triangles, "
          f"{len(gltf['materials'])} materials.")
    print("Four grounded wheels, four independently mounted hubcaps, seven body mounts, "
          "a glovebox mount, fixed cargo tub, and four PBR BLEND windows verified.")


if __name__ == "__main__":
    main()
