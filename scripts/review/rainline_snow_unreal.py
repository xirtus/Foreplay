# SPDX-License-Identifier: GPL-3.0-only
"""Capture a Rainline triangle fixture in a disposable Unreal Editor project.

Set RAINLINE_SNOW_UE_INPUT to the exported JSON and RAINLINE_SNOW_UE_OUTPUT to
an existing output directory. Enable PythonScriptPlugin and GeometryScripting.
Scenes share measured Foreplay mesh positions and cameras. This compares the
geometry's appearance under an independent renderer with its own lighting.
"""
import json
import math
import os
import time
from pathlib import Path

import unreal


class Capture:
    def __init__(self):
        self.data = json.loads(Path(os.environ['RAINLINE_SNOW_UE_INPUT']).read_text())
        self.directory = Path(os.environ['RAINLINE_SNOW_UE_OUTPUT'])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        self.world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        self.width, self.height = self.data['resolution']
        self.index = 0
        self.results = []
        self.current = []
        self.deadline = 0.0
        self.stage = 'load'
        self.materials = {}

    @staticmethod
    def xyz(values, scale=100.0):
        x, y, z = values
        return unreal.Vector(z*scale, -x*scale, y*scale)

    def material(self, layer):
        name = layer['material']
        if name in self.materials:
            return self.materials[name]
        lib = unreal.MaterialEditingLibrary
        material = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, '/Game/RainlineSnowOracle', unreal.Material, unreal.MaterialFactoryNew())
        expression = lib.create_material_expression(material, unreal.MaterialExpressionConstant3Vector, -180, 0)
        expression.set_editor_property('constant', unreal.LinearColor(*layer['albedo'], 1.0))
        lib.connect_material_property(expression, '', unreal.MaterialProperty.MP_BASE_COLOR)
        rough = lib.create_material_expression(material, unreal.MaterialExpressionConstant, -180, 120)
        rough.set_editor_property('r', layer['roughness'])
        lib.connect_material_property(rough, '', unreal.MaterialProperty.MP_ROUGHNESS)
        material.set_editor_property('two_sided', True)
        lib.recompile_material(material)
        self.materials[name] = material
        return material

    def layer(self, data):
        actor = self.actors.spawn_actor_from_class(unreal.DynamicMeshActor, unreal.Vector())
        component = actor.get_editor_property('dynamic_mesh_component')
        component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        buffers = unreal.GeometryScriptSimpleMeshBuffers()
        # DynamicMesh rejects non-manifold source edges. Per-corner vertices
        # preserve the triangle coordinates and shading normals at those edges.
        corners = [i for triangle in data['triangles'] for i in triangle]
        buffers.set_editor_property('vertices', [self.xyz(data['vertices'][i]) for i in corners])
        buffers.set_editor_property('normals', [self.xyz(data['normals'][i], 1.0) for i in corners])
        buffers.set_editor_property('triangles', [unreal.IntVector(i, i + 1, i + 2)
                                                  for i in range(0, len(corners), 3)])
        unreal.GeometryScript_MeshEdits.append_buffers_to_mesh(component.get_dynamic_mesh(), buffers, 0)
        component.set_material(0, self.material(data))
        self.current.append(actor)

    def setup(self):
        for actor in self.actors.get_all_level_actors():
            self.actors.destroy_actor(actor)
        light_direction = self.xyz(self.data['sun_direction'], 1.0)
        sun = self.actors.spawn_actor_from_class(
            unreal.DirectionalLight, unreal.Vector(),
            unreal.MathLibrary.find_look_at_rotation(light_direction, unreal.Vector()))
        sun.light_component.set_intensity(4.0)
        fill = self.actors.spawn_actor_from_class(unreal.SpotLight, unreal.Vector(-330, -480, 660),
                                                 unreal.Rotator(pitch=-53, yaw=55))
        fill.light_component.set_intensity(135.0)
        self.camera = self.actors.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector())
        self.sensor = self.camera.get_editor_property('capture_component2d')
        self.target = unreal.RenderingLibrary.create_render_target2d(
            self.world, self.width, self.height, unreal.TextureRenderTargetFormat.RTF_RGBA8,
            unreal.LinearColor(0.07,0.10,0.13,1))
        self.sensor.set_editor_property('texture_target', self.target)
        self.sensor.set_editor_property('capture_source', unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
        self.sensor.set_editor_property('capture_every_frame', False)
        self.sensor.set_editor_property('capture_on_movement', False)
        self.sensor.set_editor_property('always_persist_rendering_state', True)
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def load(self, shot):
        for actor in self.current:
            self.actors.destroy_actor(actor)
        self.current.clear()
        eye, target = self.xyz(shot['eye']), self.xyz(shot['target'])
        self.camera.set_actor_location(eye, False, False)
        self.camera.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(eye, target), False)
        fov = math.degrees(2 * math.atan(math.tan(math.radians(shot['fov_deg']) / 2) * self.width / self.height))
        self.sensor.set_editor_property('fov_angle', fov)
        for layer in shot['layers']:
            self.layer(layer)
        unreal.log(f'Rainline comparison loaded {shot["name"]}')

    def finish(self, error=None):
        unreal.unregister_slate_post_tick_callback(self.handle)
        report = {'engine': unreal.SystemLibrary.get_engine_version(), 'error': error, 'captures': self.results,
                  'method': 'Unreal Metal SceneCapture2D, shared static triangle buffers and matched camera'}
        (self.directory/'unreal-receipt.json').write_text(json.dumps(report, indent=2))
        unreal.EditorPythonScripting.set_keep_python_script_alive(False)
        unreal.SystemLibrary.quit_editor()

    def tick(self, _):
        try:
            if self.index >= len(self.data['shots']):
                self.finish()
                return
            shot = self.data['shots'][self.index]
            if self.stage == 'load':
                self.load(shot)
                self.deadline = time.monotonic() + 6
                self.stage = 'capture'
            elif self.stage == 'capture' and time.monotonic() >= self.deadline:
                self.sensor.capture_scene()
                self.stage = 'export'
                self.deadline = time.monotonic() + 0.25
            elif self.stage == 'export' and time.monotonic() >= self.deadline:
                filename = f"unreal-{shot['name']}.png"
                unreal.RenderingLibrary.export_render_target(self.world, self.target, str(self.directory), filename)
                with (self.directory / filename).open('rb') as output:
                    if output.read(8) != b'\x89PNG\r\n\x1a\n':
                        raise RuntimeError(f'Unreal did not export an LDR PNG for {shot["name"]}')
                self.results.append({'file': filename, 'fixture': shot['name'], 'resolution': [self.width, self.height],
                                     'source_triangles': sum(len(layer['triangles']) for layer in shot['layers'])})
                self.index += 1
                self.stage = 'load'
        except Exception as error:
            unreal.log_error(str(error))
            self.finish(str(error))


_CAPTURE = Capture()
_CAPTURE.setup()
unreal.EditorPythonScripting.set_keep_python_script_alive(True)
