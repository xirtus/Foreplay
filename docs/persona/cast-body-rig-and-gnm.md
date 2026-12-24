# Body rigging for the athletic cast and GNM

## Verified athletic cast rigs

The new local Lean Athletic Woman and Bodybuilder Woman copies use a 23-joint deform rig. Their original GLB binary data remains an identical prefix, including positions, indices, UVs, maps and four gaze targets. Blender's heat solver works on a welded disposable proxy, then only joint and weight attributes, inverse binds and the test animation enter the output. The four strongest weights are normalized. Both eyes bind to the head and retain independent gaze morphs.

The two original live-gaze files have no skin. A recursive inventory found an already rigged Runway Woman with 66 joints and a separate fuller-figure export with 87 joints. They differ from the exact target surfaces and arm poses. Their existing skin weights do not match the target vertex indices.

Reproduce each rig with Blender. Choose the `lean` or `bodybuilder` preset with its matching original export.

```sh
blender --background --factory-startup --python-exit-code 1 \
    --python scripts/bind_persona_cast.py -- lean /path/to/source.glb /path/to/new-rig.glb
```

The exporter reopens the resulting GLB and evaluates the included two-second forearm clip. Lean Athletic binds 12,885 source vertices and Bodybuilder binds 12,853. The maximum neutral error was 6.37e-8 and 9.66e-8 source units, respectively. The evaluated forearm pose moved vertices by up to 0.245 and 0.277 source units. The feet and the full return-to-rest frame matched exactly in both tests. Persona also rendered the original, rebound neutral, and flexed geometry with the same source materials.

## Unreal Engine 5.9 acceptance

In a temporary project, Unreal Engine 5.9.0 imported each GLB through Interchange as one skeleton with separate body and eye meshes, eight textures, and the two-second arm-flex test clip. With the pelvis as the retarget root, Unreal's IK Retargeter matched eight chains for each rig covering the spine, head, arms, legs, and clavicles. It generated a 1.5-second `MF_Unarmed_Walk_Fwd` animation for each target from the installed Third Person template's `SKM_Manny_Simple`. [Epic IK Rig animation retargeting](https://dev.epicgames.com/documentation/en-us/unreal-engine/ik-rig-animation-retargeting-in-unreal-engine)

The largest local rotation changes from the first frame across eleven samples were as follows. The exported clips use their respective target skeletons. All 23 imported joint reference transforms, the body LOD 0 vertex counts, and both GLB checksums matched before and after the probe.

| Target | Upper arm | Forearm | Thigh | Calf | Foot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lean Athletic Woman | 29.73° | 43.25° | 33.01° | 14.79° | 32.26° |
| Bodybuilder Woman | 29.73° | 43.27° | 33.01° | 16.61° | 29.95° |

Interchange generated new names for the eye morph channels. A production Unreal adapter needs to map those names back to the directional controls. The walk verifies body retargeting through an IK Retargeter. Visual deformation and foot contact need a rendered check. Finger articulation, twist joints, and cloth collisions need separate authoring.

## Eyelid topology and blink study

The separate local **Pregnant Woman – Eyelid Blink Study** GLB contains
`Blink right` and `Blink left` targets authored on the existing eyelid
geometry. Both default to zero. The right and left targets displace 538 and
472 vertices respectively. Both modeled eye islands, Humanoit iris overlays,
gaze targets, all original body vertices, materials, textures and skinning
remain in the file. The original binary payload is byte-identical.

Native Persona rendered zero differing pixels at the same neutral camera and
zero differing pixels on the opposing half of the face during each wink.
Projection through the original geometry and alpha-tested iris overlays
measured 373 visible core samples per eye at rest and zero at full blink.
Twenty-one of 2,495 right-eye samples and thirty of 2,661 left-eye samples
remained along the aperture perimeter. The study includes matched-camera
front views at rest, halfway through the blink, at full closure, and for
both independent winks, plus a closed profile.

Lean Athletic Woman and Bodybuilder Woman have sparse triangulation spanning
the painted eyeballs and shared with the surrounding face. The topology
inspection found no independently deformable lid-and-eyeball construction
like the two raw ocular islands in the Pregnant Woman export. Their next
step is local eye and lid retopology that preserves the original rest
silhouette and UV appearance.

## GNM extraction and facial capture

Google currently releases **GNM Head** and **GNM Head Prediction**. The head model provides a 17,821-vertex template, 253 identity components, 383 expression components and neck, head and eye joints. The prediction pipeline accepts photos or monocular video. It provides landmarks, camera-space head pose, and face and gaze channels. Its OpenXR adapter emits 68 face expression weights. These components support capture and facial retargeting. They do not provide shoulder, arm, leg or body skinning for the two local static meshes. Google publishes the code and model assets under Apache 2.0. [GNM technical report](https://arxiv.org/abs/2607.23687) · [GNM repository and license](https://github.com/google/GNM) · [GNM Prediction](https://google.github.io/GNM/prediction/index.html)

1. Pin the upstream release and record notices. Run the prediction tools locally on a synthetic or explicitly approved local eye and face sequence. Compare the lightweight detector and temporal fitter on the same frames.
2. Import a versioned capture take with timestamps, a neutral reference frame, face and eye channels, head pose and confidence. Map only controls that the target has. Test gaze direction and amount against the existing cast morphs. Treat an eyelid channel as unresolved until verified closure geometry exists.
3. Keep the body and GNM face adapters separate. Drive an arm motion without changing the face, drive facial motion without shifting the body, then play the combined take with undo and reload. Export a native rig with its original silhouette and source attachments.
