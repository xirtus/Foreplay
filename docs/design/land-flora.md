# Land plants with sliders

`foreplay_flora::garden` gives every land plant of Flora one interface: 21 trees and shrubs (with stone pine, cypress, olive,
coconut palm, mastic, bougainvillea, hibiscus and banana for a warm coast), 6 ferns,
5 grasses, 15 flowers, wood sorrel, ribwort, moss, mushrooms, fallen leaves and twigs. A plant has 8 to
15 sliders, and a colour or two that a person can pick. Trees that shed have seasons, leaves can be made
of something else (waxy, velvet, dry paper, white edges, pale spots, red edges, frost).

```rust
use foreplay_flora::garden::{Dial, LandLod, LandPlant, Season, Style, knobs};

let mut style = Style::new(LandPlant::Oak);
style.set(Dial::Height, 14.0);          // metres; it stops at the ends of the slider
style.set(Dial::Wind, 0.7);
style.season = Season::Autumn;
let tree = style.grow(7, LandLod::Near); // positions, normals, linear colours, tissue
for k in knobs(LandPlant::Oak) { /* label, hint, unit, least, usual, most, basic */ }
```

- The same seed stays the same plant while a slider moves. Trees are grown once and kept; bending,
  leaves and colours are done again, which takes 15 to 80 ms
  on one processor core for the level shown while a slider is held.
- `Style::varied(0.3, seed)` shakes the shape so that no two plants in a wood are alike.
- `style.model(seed)` is the forest's own model under a tree, for `foreplay_flora::render`. It is not
  shaped by the sliders.
- `habit(plant)` says how far apart it stands, on what slope and in how much water.

## On a map

`garden::kinds()` puts all of them on the shelf of the drawing tool (`foreplay-bouquet`), as `tree.oak`,
`plant.sword_fern` and so on. Leaves, petals and bark are separate parts, so a picked colour is applied
without growing anything again. `Grown::native` holds a `LandGrown` with the style and the meshes.

## Bark at the growing site

`Style::grow` and `Style::grow_within` bake bark into the linear vertex colours
of trees and shrubs. The default is a partly exposed, moderately damp site.
To use a map, sample the ground at the roots after the latest weather event.
The inputs are normalized to 0 through 1.

```rust
use foreplay_flora::garden::{BarkSite, LandLod, LandPlant, Style};
let mut style = Style::new(LandPlant::Fir);
style.bark_site = BarkSite {
    exposure: ground.sunlight.get_f32(x, z),
    moisture: ground.moisture.get_f32(x, z),
    nutrients: ground.nutrients.get_f32(x, z),
    weathering: ground.weathering.get_f32(x, z),
    wetness: 0.0,
};
let fir = style.grow_within(465, LandLod::Distant, 12_000);
```

Broad bleaching follows open faces and stem thickness over roughly two metres.
Damp recesses and nutrient-rich ground favour lichen patches 18–32 cm across.
The nearest mesh adds streaks about 24 mm wide. The distant mesh drops both
finer layers. Each band uses the same seed and tree-local coordinates across
detail levels. Existing species patterns, the moss slider and colour overrides
remain in effect. This is a vertex approximation, so sparse rings limit the
smallest visible detail.

`weathering` measures accumulated exposure. Regenerating a mesh never advances
the clock. Set `wetness` for temporary surface water only when baking wet
albedo and wood roughness. Leave it at zero when the renderer applies wetting.
The winter crossing shares one fir prototype and weights its site by tree cover
across the map. The raw forest model from `Style::model` keeps its own shader.

## Triangles

| | Near | Middle | Far | Distant |
|---|---|---|---|---|
| Trees and hazel | 100,000 to 610,000 | 38,000 to 170,000 | 10,000 to 48,000 | 2,000 to 18,000 |
| Ferns | 3,000 to 165,000 | 1,200 to 58,000 | 400 to 17,000 | |
| Grass tuft | 10,000 to 18,000 | 1,000 to 1,600 | 150 to 200 | |
| Flowers | 9,000 to 143,000 | 2,300 to 37,000 | 640 to 10,000 | |
| Moss, mushrooms, litter, small herbs | 2,300 to 11,000 | 800 to 4,700 | 130 to 2,200 | |

`Style::grow_within(seed, lod, leaf_vertices)` grows a tree to a budget of your own. Under Flora's
smallest one the wood is thinned to its largest branches too, about 600 triangles for a whole tree on a
far hill. Fernbank Island draws all its 6,200 trees and its bushes this way, in five steps of detail
(`crates/foreplay-showcase/src/trees.rs`; which plant and sliders each name has is in `data/trees.json`).

`Near` is for a tree right at the camera. For whole forests use Flora's own renderer.

## Plants that follow a shape

A window box, a pot, a pergola or a wall with a climber is not a plant of one size. `garden::spray`
has the pieces: a `Patch` says where leaves may be and which way is out, a `Sprig` which plant
they belong to (bougainvillea, geranium, petunia, ivy, vine, citrus, herb), and `stem`, `leaf`, `fruit`
and `rosette` make the rest. `crates/foreplay-showcase/src/town_plants.rs` builds the plants of the
island's towns from them.

## Pictures

    cargo run --release -p foreplay-flora --example land_gallery -- OUT \
        "oaks:oak+oak,wind=1+oak,season=autumn,height=9" "poppies:corn_poppy,stems=9"

## Not done

- The wind of `Dial::Wind` is years of growth, always towards +x of the plant. Bouquet turns every plant
  its own way, so a row of windswept trees does not lean one way yet.
- Frame time on a real graphics card has not been measured.
- The fruit, the eelgrass and the second redwood of the older modules have no sliders.
