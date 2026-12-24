"""Cook an editable MHR v1.2.2 LOD1 body study from the rigged Tripo muscular man.

Run in Blender background mode and pass the MHR lod1.fbx, the rigged Tripo GLB,
and an output directory after --. The Tripo file supplies surface measurements
only. The MHR topology, weights, rig and source blendshapes remain in the study.
"""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


FIT_PREFIX = "Fit - "
FRONT = np.array([0., -1., 0.])
# Bare skin on this particular reference. The waistband starts above 0.572 m
# and the hem descends below 0.41 m in the normalized Tripo source scene.
SHORTS_HEM = 0.393
SHORTS_WAIST = 0.580


def smoothstep(low, high, value):
    x = np.clip((value - low) / (high - low), 0., 1.)
    return x * x * (3. - 2. * x)


def load_character(path):
    initial = set(bpy.data.objects)
    if path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    objects = set(bpy.data.objects) - initial
    mesh, = (o for o in objects if o.type == "MESH" and
             any(mod.type == "ARMATURE" for mod in o.modifiers))
    rig, = (o for o in objects if o.type == "ARMATURE")
    bpy.context.view_layer.update()
    matrix = mesh.matrix_world.copy()
    vertices = np.asarray([tuple(matrix @ v.co) for v in mesh.data.vertices])
    mesh.data.calc_loop_triangles()
    faces = [tuple(face.vertices) for face in mesh.data.loop_triangles]
    joints = {bone.name: np.asarray(tuple(rig.matrix_world @ bone.head_local))
              for bone in rig.data.bones}
    return mesh, rig, vertices, faces, joints, objects


def surface_deltas(points, base_bvh, source_bvh, centers, aim, mask, scale, limit, trust):
    updates = np.zeros_like(points)
    requested = np.flatnonzero(mask > 0.001)
    sampled = 0
    for i in requested:
        ray = points[i] - centers[i]
        distance = np.linalg.norm(ray)
        if distance < 0.009:
            continue
        radial = ray / distance
        source_ray = aim[i]
        source_hit, _, _, source_distance = source_bvh.ray_cast(
            Vector(source_ray[0]), Vector(source_ray[1]), (distance + limit + 0.03) / scale)
        _, _, _, neutral_distance = base_bvh.ray_cast(
            Vector(centers[i]), Vector(radial), distance + 0.02)
        if source_hit is None or neutral_distance is None or abs(neutral_distance - distance) > .014:
            continue
        if source_distance < 0.006 or not trust(source_hit):
            continue
        amount = np.clip(scale * source_distance - neutral_distance, -limit, limit)
        updates[i] = radial * amount
        sampled += 1
    return updates, [int(len(requested)), sampled]


def torso_fit(points, base_bvh, source_bvh):
    z = points[:, 2]
    # Chest and waist landmarks tied to sternum, shoulder and neck heights in
    # both rigs. The forward axis is shared, while their neutral pelvic tilts differ.
    source_z = np.interp(z, [1.00, 1.08, 1.17, 1.26, 1.37, 1.44, 1.50],
                        [.581, .616, .665, .710, .754, .790, .822])
    centers = np.column_stack((np.zeros_like(z), np.interp(z, [1., 1.12, 1.26, 1.44, 1.5],
                                                          [-.013, -.008, .013, .016, .012]), z))
    source_centers = np.column_stack((np.zeros_like(z), np.interp(
        source_z, [.581, .657, .716, .765, .822], [-.003, -.009, -.005, .010, .015]), source_z))
    ray = points - centers
    ray /= np.maximum(np.linalg.norm(ray, axis=1)[:, None], 1e-9)
    x = abs(points[:, 0])
    outer = np.interp(z, [1., 1.20, 1.30, 1.40, 1.49], [.14, .151, .151, .173, .161])
    mask = (smoothstep(1.009, 1.135, z) * (1. - smoothstep(1.449, 1.510, z)) *
            (1. - smoothstep(outer - .012, outer + .039, x)))
    aim = np.stack((source_centers, ray), axis=1)
    delta, coverage = surface_deltas(
        points, base_bvh, source_bvh, centers, aim, mask, 1.80, .033,
        lambda p: SHORTS_WAIST < p.z < .824 and abs(p.x) < .133)
    return delta, mask, coverage


def segment_frame(first, second):
    direction = second - first
    length = np.linalg.norm(direction)
    direction /= length
    front = FRONT - np.dot(FRONT, direction) * direction
    front /= np.linalg.norm(front)
    side = np.cross(direction, front)
    return direction, front, side, length


def limb_fit(points, base_bvh, source_bvh, joints, reference, segment, side):
    bone1, bone2, source1, source2, limit = segment
    prefix = f"{side[0].lower()}_"
    first, second = (joints[prefix + name] for name in (bone1, bone2))
    source_first, source_second = (reference["mixamorig:" + side + name]
                                    for name in (source1, source2))
    along, front, across, length = segment_frame(first, second)
    source_along, source_front, source_across, source_length = segment_frame(
        source_first, source_second)
    t = (points - first) @ along / length
    centers = first + t[:, None] * length * along
    source_centers = source_first + t[:, None] * source_length * source_along
    radial = points - centers
    ray = ((radial @ front)[:, None] * source_front +
           (radial @ across)[:, None] * source_across)
    radius = np.linalg.norm(radial, axis=1)
    ray /= np.maximum(radius[:, None], 1e-9)
    z = points[:, 2]
    same_side = points[:, 0] * (1. if side == "Left" else -1.)
    mask = smoothstep(.015, .23, t) * (1. - smoothstep(.68, .99, t))
    if bone1 == "uparm":
        mask = (smoothstep(-.21, .10, t) * (1. - smoothstep(.75, 1.01, t)) *
                smoothstep(.166, .230, same_side) * (1. - smoothstep(.079, .116, radius)))
    elif bone1 == "lowarm":
        mask *= smoothstep(.273, .328, same_side) * (1. - smoothstep(.058, .087, radius))
    elif bone1 == "upleg":
        # Source shorts cover the upper thigh and seat. Feather inward from the hem.
        mask *= (1. - smoothstep(SHORTS_HEM - .04, SHORTS_HEM, source_centers[:, 2]))
        mask *= (1. - smoothstep(.676, .727, z)) * smoothstep(.04, .08, same_side)
    else:
        mask *= smoothstep(.044, .090, same_side) * (1. - smoothstep(.070, .100, radius))
    aim = np.stack((source_centers, ray), axis=1)
    delta, coverage = surface_deltas(
        points, base_bvh, source_bvh, centers, aim, mask, 1.80, limit,
        lambda p: bone1 != "upleg" or p.z < SHORTS_HEM)
    if bone1 == "lowarm":
        delta *= .86
    return delta, mask, coverage


def smooth_deltas(delta, mask, faces):
    links = np.asarray(faces)
    a, b, c = links.T
    edges = np.unique(np.vstack((np.c_[a, b], np.c_[b, c], np.c_[c, a],
                                 np.c_[b, a], np.c_[c, b], np.c_[a, c])), axis=0)
    src, dst = edges.T
    count = np.maximum(1, np.bincount(src, minlength=len(delta)))
    for _ in range(10):
        average = np.stack([
            np.bincount(src, weights=delta[dst, i], minlength=len(delta)) / count for i in range(3)
        ], axis=1)
        delta = .43 * delta + .57 * average
    return delta * mask[:, None]


def shape_key(mesh, name, delta):
    basis = mesh.data.shape_keys.reference_key
    coords = np.empty(len(delta) * 3, dtype=np.float32)
    basis.points.foreach_get("co", coords)
    inverse = np.asarray(mesh.matrix_world.inverted().to_3x3())
    key = mesh.shape_key_add(name=FIT_PREFIX + name, from_mix=False)
    key.points.foreach_set("co", (coords.reshape(-1, 3) + delta @ inverse.T).astype(np.float32).ravel())
    key.slider_min = 0.
    key.slider_max = 1.
    key.value = 1.
    mesh.data.update()


def make_study_scene(mesh, points):
    scene = bpy.context.scene
    color = (.54, .44, .34)
    mat = bpy.data.materials.new("Warm clay")
    mat.diffuse_color = (*color, 1.)
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1.)
    shader.inputs["Roughness"].default_value = .78
    mesh.data.materials.clear()
    mesh.data.materials.append(mat)
    for face in mesh.data.polygons:
        face.use_smooth = True
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 650
    scene.render.resolution_y = 850
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.display.shading.light = "MATCAP"
    scene.display.shading.studio_light = "clay_studio.exr"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = color
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"
    scene.display.shading.cavity_ridge_factor = .82
    scene.display.shading.cavity_valley_factor = .78
    scene.display.shading.show_object_outline = False
    scene.display.shading.background_type = "WORLD"
    scene.world = bpy.data.worlds.new("Slate")
    scene.world.color = (.04, .05, .07)
    center = Vector((0., -.035, (points[:,2].max() + points[:,2].min()) / 2.))
    for name, direction in [("Front", (0., -1., 0.)), ("Profile", (-1., 0., 0.))]:
        data = bpy.data.cameras.new(name)
        data.type = "ORTHO"
        data.ortho_scale = 1.99
        camera = bpy.data.objects.new(name, data)
        scene.collection.objects.link(camera)
        camera.location = center + Vector(direction) * 5.
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        if name == "Front":
            scene.camera = camera
    return scene


def render_study(scene, output):
    panels = []
    width, height = scene.render.resolution_x, scene.render.resolution_y
    for name in ("Front", "Profile"):
        scene.camera = bpy.data.objects[name]
        path = output / f"clay-{name.lower()}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(path))
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        panels.append(pixels.reshape(height, width, 4))
        bpy.data.images.remove(image)
    sheet = bpy.data.images.new("Front and profile", width * 2, height, alpha=True)
    sheet.pixels.foreach_set(np.concatenate(panels, axis=1).ravel())
    sheet.filepath_raw = str(output / "clay-front-profile.png")
    sheet.file_format = "PNG"
    sheet.save()


def main():
    source, tripo, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh, rig, points, faces, joints, base_objects = load_character(source)
    _, _, ref, ref_faces, reference, ref_objects = load_character(tripo)
    assert (len(points), len(faces), len(joints)) == (18439, 36874, 126), (len(points), len(faces), len(joints))
    assert (len(ref), len(ref_faces)) == (5581, 9088), (len(ref), len(ref_faces))
    assert points[:, 2].max() > 1.72 and ref[:, 2].max() > .97
    for obj in ref_objects | (base_objects - {mesh, rig}):
        bpy.data.objects.remove(obj, do_unlink=True)

    base_bvh = BVHTree.FromPolygons(points.tolist(), faces, all_triangles=True)
    source_bvh = BVHTree.FromPolygons(ref.tolist(), ref_faces, all_triangles=True)
    torso, mask, coverage = torso_fit(points, base_bvh, source_bvh)
    z = points[:, 2]
    front = 1. - smoothstep(-.033, .041, points[:, 1])
    layers = [
        ("Chest and abs", smooth_deltas(torso, mask * front, faces), coverage),
        ("Back and lats", smooth_deltas(torso, mask * (1. - front), faces), coverage),
    ]
    for name, segment in [
        ("Upper arms", ("uparm", "lowarm", "Arm", "ForeArm", .040)),
        ("Forearms", ("lowarm", "wrist", "ForeArm", "Hand", .030)),
        ("Lower thighs", ("upleg", "lowleg", "UpLeg", "Leg", .027)),
        ("Calves", ("lowleg", "foot", "Leg", "Foot", .029)),
    ]:
        delta = np.zeros_like(points)
        coverage = np.zeros(2, dtype=int)
        for side in ("Left", "Right"):
            values, mask, count = limb_fit(points, base_bvh, source_bvh, joints, reference, segment, side)
            delta += smooth_deltas(values, mask, faces)
            coverage += count
        layers.append((name, delta, coverage.tolist()))

    metrics = []
    total = np.zeros_like(points)
    for name, delta, coverage in layers:
        total += delta
        magnitude = np.linalg.norm(delta, axis=1)
        assert (magnitude > .001).sum() > 60 and np.isfinite(delta).all(), name
        metrics.append(dict(name=name, candidates=coverage[0], sampled=coverage[1],
                            vertices_over_1mm=int((magnitude > .001).sum()),
                            max_mm=round(float(magnitude.max()) * 1000, 2)))
        shape_key(mesh, name, delta)
    assert np.max(abs(total[z > 1.53])) == 0.
    assert np.max(abs(total[(.727 < z) & (z < 1.007) & (abs(points[:, 0]) < .22)])) == 0.
    mesh.name = "Persona muscular male - MHR LOD1"
    rig.name = "Momentum Human Rig"
    mesh["persona_reference"] = tripo.name
    mesh["persona_base"] = "Meta Momentum Human Rig v1.2.2 LOD1"
    scene = make_study_scene(mesh, points)
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    mesh.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    # Select the front camera in saved viewport workspaces and expose the shape keys.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
            elif area.type == "PROPERTIES":
                area.spaces.active.context = "DATA"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "persona-muscular-male.blend"), compress=True)
    bpy.ops.export_scene.gltf(
        filepath=str(output / "persona-muscular-male.glb"), export_format="GLB",
        use_selection=True, export_animations=False, export_morph=True,
        export_morph_normal=False, export_morph_tangent=False, export_try_sparse_sk=True,
        export_extras=True)
    # A neutral clay check captures what the authored fit changes in the same scene.
    for key in mesh.data.shape_keys.key_blocks:
        if key.name.startswith(FIT_PREFIX):
            key.value = 0.
    scene.render.filepath = str(output / "clay-neutral-front.png")
    bpy.ops.render.render(write_still=True)
    for key in mesh.data.shape_keys.key_blocks:
        if key.name.startswith(FIT_PREFIX):
            key.value = 1.
    render_study(scene, output)
    (output / "fit-receipt.json").write_text(json.dumps({
        "vertices": len(points), "triangles": len(faces), "joints": len(joints),
        "source_morphs": 117, "fit": metrics,
    }, indent=2) + "\n")
    print("Persona fit receipt:", metrics, flush=True)


if __name__ == "__main__":
    main()
