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
They are Fauna's leopard shark, enlarged and greyed: a stand-in until Fauna's great white and reef sharks are ready.

## Numbers

807 rocks and about 23,000 corals in 20 shapes, each in four sizes of mesh; a step of the whole dive takes 0.07 ms on one core.
Not measured yet: a picture on a real graphics card. The window lowers its own resolution when the card cannot keep up.

## Next

A cold cove with giant kelp, otters and salmon; reef fish of more kinds; sea birds above and cormorants below; Fauna's sharks.
