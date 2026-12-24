# Flora: forests of half a million real trees

`crates/foreplay-flora` (MPL-2.0) grows, simulates and draws whole forests from
one seed. About 4,000 lines of Rust and WGSL make a 4 km world with 500,000
trees and 350,000 understory plants, every tree with real individual leaves.

Run it:

    cargo run --release -p foreplay-flora --bin flora_forest
    # stills, no window:
    cargo run --release -p foreplay-flora --bin flora_forest -- \
        --capture out --views floor,glade,canopy,vista,macro --season 0.66 --hour 16

Press H in the window for the controls (WASD/gamepad flight, F to walk,
1-4 seasons, R rain, N snow, T time of day, Y hold for a forest time-lapse).

## How it works

1. **Growing** (`grow.rs`). Broadleaves grow by space colonisation
   toward attraction points in a species crown shape; young ones have a slim
   shape of their own (`species::young`) until they are 7 to 10 m tall; shrubs
   grow arching rods from one foot; conifers grow whorls;
   ferns grow frond rosettes. Pipe-model radii, twigs on every branch end,
   then real leaves along the twigs. Leaf ambient occlusion comes from a
   leaf-density voxel grid. 11 species x 3-6 variants = 47 archetypes, grown
   in parallel at start-up (a few seconds). Oak has about 90,000 leaves.
2. **Stochastic leaf LOD**. Every leaf gets a spatially stratified rank. A tree
   drawn at fraction f keeps the leaves with rank < f and scales them by
   1/sqrt(f), so total leaf area, colour and shadow stay the same at every
   distance: no popping, no LOD meshes to author. Bark is sorted thick-first so
   every LOD level is a prefix of one index buffer.
3. **GPU-driven culling** (`cull.wgsl`). One compute pass per view (camera and
   two shadow cascades) frustum-tests every plant and appends it into buckets
   (archetype x 4 mesh levels + impostor) with indirect draw args. The CPU
   issues the same fixed list of indirect draws every frame.
4. **No transparency sorting**. Leaves are alpha-tested quads cut by an
   analytic leaf shape in the shader (oval, lobed oak, palmate maple, birch,
   spruce shoot, pine tuft, fern, hazel), with alpha-to-coverage under MSAA.
5. **Impostors** past ~100 px: hemi-octahedral 8x8 views baked at start-up
   from the real tree, with normal, depth, leaf rank and AO, so impostors
   change with the season too. Mesh and impostor cross-fade by dither.
6. **Light**. Sun/moon path from latitude and season, sky ambient, leaf
   translucency (sun and sky), two shadow cascades, a canopy cover map beyond
   them, wet specular and drop glints, ACES tone map.
7. **Weather and seasons** (`env.rs`). Leaf share, autumn colour, leaf fall,
   litter, snow cover, wetness that builds in rain and dries in sun, puddles
   in hollows with ripples and screen-space reflections, wind gusts. Haze hangs between the trees
   (`Env::haze`, 0 to 1): it takes the colour of the season's leaves, thins with height, and shows
   the sun's shafts from the shadow maps.
8. **Living forest** (`world.rs`). Trees grow, age, die from age and shade,
   fall (3 s in real time), lie as logs for ~22 years, then vanish; seedlings
   of nearby species take the gaps.
9. **Sound**: the shared foreplay-audio `IslandSoundscape` (birds, rain, wind,
   footsteps on leaf litter and snow, both new).
10. **Ground realism** (from Codex's Threadline BMX forest). CC0 Poly Haven
   scans (`materials.rs`, `templates/coastal-materials`) in one texture array:
   triplanar soil, leaf litter and rock, scanned bark. A 64 m relief grid
   follows the camera (banks, root ridges, clods) so nothing near is flat.
   Trees, shrubs and rocks near the eye are raised onto those banks.
   With `FLORA_MATERIALS=matsynth` the grown materials carry height (normal
   layer alpha) and ground, bark and rock get parallax occlusion mapping with
   binary-search refinement and sun self-shadowing, at true depth (metres of
   relief over metres of tile), fading out by 7 m. `FLORA_RELIEF=0` turns it
   off for A/B. Close-up views `ground` and `rockface` show it.
11. **Forest floor** (`floor.rs`, `floor.wgsl`). Moss mats, wood sorrel, grass, ferns, fallen
   leaves, twigs and mushrooms are Tessera's undergrowth meshes, drawn by its scatter renderer in
   Flora's own pass, light and seasons. Tiles of 4 m are made as the eye comes near, always the
   same for the same place: moss, sorrel and leaves in the shade, grass where the sky is open,
   nothing inside trunks and rocks. Within 46 m Flora's own ferns give way to Tessera's.
12. **Rocks** (`rocks.rs`, `stones.rs`). Eight shapes quarried by RockForge (granite and bands of
   gneiss), scattered as outcrop clusters on slopes plus loose boulders, half buried, with moss
   tufts on their shoulders in the shade. All of them are on the GPU, which picks their detail.
   Quarrying takes many seconds the first time; the shapes are then kept in the computer's folder
   for temporary files (`foreplay-flora/`).

## For games

Every plant with sliders, for a tool or a single tree: [Land plants with sliders](design/land-flora.md).

- `Forest::trees_in(min, max) -> Vec<TrunkCollider>`: trunk cylinders for
  collision (bikes, cars, players).
- `Forest::rocks_in(min, max) -> Vec<Rock>`: rock blocks for collision.
- `Forest::height_of` / `Terrain::height` for ground.
- `FloraRenderer` draws into its own targets today; hooking it into the
  shared foreplay-render frame graph is the next step.

## Known limits and next steps

- No hardware ray tracing yet: puddles use screen-space reflections, shadows
  are cascades. Next: a ray-traced leaf-voxel shadow/GI volume.
- No Hi-Z occlusion culling yet (frustum only). Dense forest floors would gain
  the most from it.
- Impostors pick the nearest view (no blend between views).
- Only tested headless on llvmpipe in the cloud; the window app has not yet
  run on a real GPU.
