"""Cook the bust topology and authored expression deltas from MHR v1.2.2 LOD0.

Run with Blender in background mode. Pass the FBX path and output after --.
The output retains the Apache-2.0 licensing of its input mesh and deltas.
"""

import struct
import sys
from pathlib import Path

import bpy


# Face ID directions, blink L/R, jaw drop, smile L/R and cheek raise L/R.
SHAPES = (20, 21, 22, 23, 24, 25, 26, 27, 57, 58, 69, 77, 78, 49, 50)
METERS_PER_DELTA_UNIT = 0.000002


def main():
    source, output = sys.argv[sys.argv.index("--") + 1:]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=source)
    mesh_object, = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    mesh = mesh_object.data
    mesh.calc_loop_triangles()
    basis = mesh.shape_keys.key_blocks
    world = mesh_object.matrix_world
    direction = world.to_3x3()

    def coordinates(point):
        return point.x, point.z, -point.y

    source_positions = [world @ v.co for v in mesh.vertices]
    faces = [
        tuple(face.vertices) for face in mesh.loop_triangles
        if all(source_positions[i].z >= 1.357 and abs(source_positions[i].x) < 0.27
               for i in face.vertices)
    ]
    vertices = sorted(set(i for face in faces for i in face))
    remap = {index: local for local, index in enumerate(vertices)}

    with Path(output).open("xb") as output_file:
        output_file.write(struct.pack("<4sIIB", b"PFB1", len(vertices), len(faces), len(SHAPES)))
        for index in vertices:
            output_file.write(struct.pack("<3f", *coordinates(source_positions[index])))
        for face in faces:
            output_file.write(struct.pack("<3I", *(remap[i] for i in face)))
        for shape in SHAPES:
            key = basis[f"shape_{shape}"]
            for index in vertices:
                delta = direction @ (key.data[index].co - basis[0].data[index].co)
                q = [round(value / METERS_PER_DELTA_UNIT) for value in coordinates(delta)]
                output_file.write(struct.pack("<3h", *q))

    print(f"Cooked {len(vertices)} positions, {len(faces)} triangles, {len(SHAPES)} shape keys")


if __name__ == "__main__":
    main()
