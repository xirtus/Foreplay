# foreplay-causeway

Causeway's road surfaces, down to the single stone: country asphalt, a street with a kerb and
concrete pavement, and a dirt track. Nothing is a repeating tile and no picture is loaded; the
surface follows from how the road was built and what it went through.

## How a road comes about

`Road::new(Build)` works on a 1 cm field, 32 m long (mirrored beyond), 12 m wide:

1. **Traffic.** Wheels wander about their lane, so load falls in soft bands. The bands polish the
   stones, press ruts and tire the asphalt; soft ground under the road tires it faster.
2. **Cracks.** `Net::fracture` is a layer on an elastic bed: a net of springs that resists both
   pull and shear, each node tied to the ground. As the layer shrinks the most overloaded spring
   breaks, its load moves on, and the crack runs. The same solver gives the long cracks of cold
   winters (`reach` 1.1 m), the alligator pattern in the wheel tracks (8.5 cm) and the plates of
   drying mud (3.4 cm). No crack is drawn by hand.
3. **Potholes.** Where alligator pieces are small and loose they are gone, so a pothole has the
   outline its cracks gave it, with the broken edge and the gravel base showing.
4. **Loose stone.** Stones plucked out of the asphalt lie about; on dirt 170,000 stones are
   flicked aside by 70 wheel passes until the tracks are bare and berms line them.
5. **Rain.** `Road::rain` fills the low places of the real heights; `Road::contact` tells a tyre
   height, slope, water depth, looseness and grip.

A cut through a hill lays its rock open (`bank`): beds that run through the whole hill, broken into
many-sided lumps. Most lumps hang together in masses, and each mass broke off along one slanting
face, further out or in than the next, so big slabs stand beside rubble and no grid shows.
It is a volume meshed with RockForge's
grid, so ledges, niches and overhangs are real shape. `Things::lay_open` cooks what is near the
eye: about a minute for a stretch of road on 4 cores, some 3 million triangles, so bake it with the land, not in a frame.

`lie::Lie` then lays the road into rolling land: climbs, dips, banked bends and hillsides. Nothing
is ever flat; a test holds it to that.

## On real land

`land::Land` takes a grid of heights and a road's middle line, as TerrainForge's
`carve_with_routes` gives them (`Land::formed`, feature `terrain`). The land keeps its shape: crown,
wheel ruts, rollers, berms, cuts, fill and ditches are TerrainForge's, and `Build::gravel_on_land`
and `Build::trail_on_land` add only what is finer. `shaders/road_land.wgsl` bends the road's own
frame along the route and covers the ground beside it: grass where roots can hold, loose stones on
fill and in ditches, and where a cut is too steep for soil the beds of rock, broken into blocks.
Small paths come from TerrainForge's `PathNetwork` (`Land::lay_trails`): bike trails of packed
earth with a ridden line, knobbly prints and stones thrown to the edges; narrow animal paths with
cloven prints and grass pressed over the way they run; two-rut tracks and scuffed climbs. The grass
wears off by use, so a faint path stays mostly grown over.
`Land::rain` lets water run off and stand, level, only where the ground has no way out.

Bike trails carry tyre tracks (`Trail::rides`): `foreplay_terrain::landform::tyres::ride` lets four riders go over
the trail, each with their own line, and gives where the wheels press, brake, skid or leave the ground at a jump.
The shader draws knobs, ruts and skids from that. `landshots --path N:M:UP` looks at metre M of trail N.

```sh
cargo run --release -p foreplay-causeway --features terrain --bin landshots -- DIR
#   --at 0:36,1:84 looks along route 0 from 36 m and along route 1 from 84 m
#   --list names the small paths, --path 28:20:1.5 looks along number 28 from 20 m in, 1.5 m up
```

`road_skin(p, px)` in `shaders/road_surface.wgsl` turns that field into millimetres: four sizes of
crushed stone, each with its own outline, sink, tilt, mineral and wear, bitumen between them, worn
paint that runs over the stones, sealed cracks, broomed concrete with joints, crust, lichen and
gum, tyre prints and gravel in fines. `px` is the width of a sample; finer detail fades into its
average instead of flickering, and a test holds that average to the colour seen up close.

## Drawing it (`render`, headless)

- **Tessera** scatter draws the loose stones (up to 390,000), grass blades, leaves, twigs and a tyre
  as real meshes, in the picture and in the maps that shade the ground.
- The ground is worked out on eight nested squares, the finest under the lens (0.15 to 0.5 mm),
  and found with a ray, so cracks and stones have real depth and cast shadows.
- Light: a sun half a degree wide, sky over the horizon each point really sees, light from
  neighbours, `foreplay-wetness` for wet stone, films and puddles, then lens blur and film.

## A wheel on it (`iguazu`)

`wheel::Spray` spins a wheel on the road. The stones it throws are the road's own; they fly as
**Iguazu** particles over the real heights and lie down as road again. On dirt it digs, and the rut
holds just the volume of the freed stones and the dust. A test checks both counts.

```sh
cargo test --release -p foreplay-causeway --features iguazu
cargo run --release -p foreplay-causeway --features iguazu --bin roadshots -- DIR   # all pictures
#   --only asphalt-low,wheel   --size 960x540 --samples 1 --ground 1024 (quick)
```

## What the numbers rest on

- Crack widths, block sizes, where edge and fatigue cracks sit, pothole size and depth: the FHWA
  *Distress Identification Manual for the Long-Term Pavement Performance Program*.
- Asphalt pales and concrete darkens with age until they meet: NCAT, *Pavement Albedo*.
- Wear, crust and dust amounts and the friction fit in `contact` are plausible settings chosen by
  eye, not measurements.

## Not yet

- Not measured on a real graphics card: this renderer is for stills (about a minute for a full HD
  picture on a processor), not a game frame.
- One road at a time is laid on `Land`; the other routes there are bare earth.
- Rock beds are raised on a grid of heights, so they cannot overhang and look drawn out at the foot
  of the steepest cuts.
- TerrainForge's coming `wear` (a faint line of bent grass up to bare earth) is not read yet.
- Rainline draws the asphalt and gravel, but not yet the cracks, potholes and loose stones.
- Cobbles, bridges, junctions.

## Pictures

In `docs/design/causeway-road-surfaces/`. `land-*` and `trail-*` are on TerrainForge's hills. `forest-*-before-after` is Rainline, the drivable forest,
from one camera. In `pavement-before-after` the place and the camera differ.
