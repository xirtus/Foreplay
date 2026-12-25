# Swell under water

Andreas, 2026-12-24: "make sure that swimming and underwater scene is visually rich with incredible swimming, the best swimming".
This is the reef below the wave in `crates/foreplay-swell` (`src/dive/`, `src/look/deep.*`).

## One authority for each thing

| What | Who knows it |
| --- | --- |
| Floor, rocks, timbers, waves above, surge below | `dive::site::Site`; the shader repeats its five swells |
| Where rocks, corals and plants stand | `dive::garden` |
| Movement, air, breath | `dive::swim::Diver` |
| Health, strength, breath held | Oxide `PlayerVitals` in `dive::world::Dive` |
| Strokes | Instinct (`foreplay-motion::swim`), mixed by what the diver does |
| Shark decisions | an Eris `Mind` in `dive::shark` |
| Spear in flight and what it does to flesh | Sisko (`sisko-core`), called from `dive::harpoon` |
| Shapes | RockForge (`foreplay-reef`), `foreplay-seaflora`, `foreplay-fauna`, Persona |

## The light

- Water takes red first: `DOWN` is lost on the way from the surface, `BEAM` on the way to the eye. A lamp close by brings the red back.
- The net of light on the floor is computed, not painted: rays bent by a surface of about 150 small waves, 24 pictures of a loop (`look::bake::nets`), sharpest a few metres down.
- Shafts are the same net and the shadow map summed along the eye's way at half size, then smoothed without crossing edges.
- From below the surface is a window on the sky inside about 48 degrees, and a mirror outside it.
- Exposure rises slowly with depth, as eyes do.

## The swimming

Forces, not a speed: fins push in pulses with the stroke, drag is far higher sideways than head first, breathing in lifts and out sinks,
the surge carries everybody. A fast swim changes to a dolphin kick, a slow one to a glide or a hover.
The blades are springs that the water bends. A gun in the hands turns the body with the aim.

## The sharks

They smell blood by distance and age of the cloud, follow it, circle, nudge, and only then rush. To look at one, to push it off,
a spear and dolphins all lower what a rush is worth. `T` shows the sums as Eris explains them.
They are Fauna's great white, three to four metres long here; the jaw opens on the last metres of a rush.
Its skin is `foreplay_fauna::skin`, tiny teeth that lie like the pile of a carpet: lighter with the lie, darker against it.
Leopard sharks of their real size live over the sand of the cove and harm nobody.

## Eyes

Every eye is grown by `foreplay_eyes`: `Eye::picture` gives the iris and the white as layers of one texture array, `EYE_WGSL` looks through the
cornea at the iris that lies behind it. `look::deep::EYES` lists the animals that have one; `Body::eyes` in Fauna says where it sits.
The diver's own come from Persona; they look ahead, jump a little as eyes do, and turn to a shark that means harm.
Close views: `a-otter@eye`, `@eyer`, `@eye+`, `m-eyes`.
From above, otters and kelp mirror in the sea by a short march over the picture, and what lies below is no longer smeared at its edge.

## Fur

The sea otter wears about 90,000 locks grown by `foreplay_fauna::fur`, laid along its body the way the hair lies.
`FUR_WGSL` draws each lock as a few hairs that end at their own lengths, and light runs along them by Matsynth's pile (`pile_glance`).
Under water and at the waterline the fur is dark and packed. Farther off, every third and then every ninth lock is drawn, and beyond that the skin with combed hair painted on it.
Close views: `a-otter@0.35`, `a-otter@0.6`, `a-otter@0.4u`.

## Blood

`dive::blood` keeps the wounds: each sits on one corner of the skin where the spear or the teeth went in, beats and closes. `look::blood`
mixes what flows out with `foreplay-ombre`, in at most two boxes of moving water that go with the wound; bodies near it stir the cloud.
The water between eye and scene is drawn in parts, cut where a cloud lies, so blood keeps its colour before open water and fades behind it.
It throws back a third of the light that Ombre reckons, or thin blood is pink before bright water. The sharks' noses still use `shark::Scent`.
Close views: `b-1.4` (metres from the newest cloud) with `--dive --shark --hit 3`, and `--armed` to shoot instead of being bitten.

## People's skin

`foreplay_persona::skin_near` gives the colour of every corner (lips, cheeks, knuckles) and its place at rest; `SKIN_NEAR_WGSL` draws pores,
furrows, lip lines, the folds over each finger joint and the nails from that place, so they stay on the skin as it moves.
The hem of the suit is a line in the shader (`kind::SUIT`), the hair hangs on the skull on the graphics card. Close views: `m-hand`, `m-nails`.

## The cove

In the south east, round (103, 38), cold water wells up (`Site::cold`): the water turns green, RockForge's granite takes the place of
coral rock (`cold_rock`, baked into `assets/cold.swell`), and Flora's giant kelp grows from it to the surface, with oarweed, walking kelp
and red weeds on the stones. Leaves between the camera and the diver are thinned out (`in_the_way`). The kelp is grown for whole metres of water and scaled to the rest; lanes stay open to swim through.
Otters sleep in its roof and salmon go between the stems. The salmon wear the red they have on the way to their river, not the silver of the open sea.

## Birds

`flock.rs`: Fauna's pelicans go in line over the crest and slowly overtake the surfer, terns fall on fish in front of the wave,
gulls and a frigatebird hang on the wind, others sit on the water and leave before the surfer or the broken water gets there.
Under water cormorants dive from the surface, take a fish and come up again.

## Numbers

807 rocks and about 23,000 corals in 20 shapes, each in four sizes of mesh; a step of the whole dive takes 0.07 ms on one core.
Not measured yet: a picture on a real graphics card. The window lowers its own resolution when the card cannot keep up.

## Next

Reef fish of more kinds; Fauna's reef sharks; birds in the air over the dive.
