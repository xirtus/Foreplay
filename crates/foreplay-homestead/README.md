# Homestead

Whole suburban houses, inside and out, from a short brief.

```rust
use foreplay_homestead::{dress::{dress, DressOptions}, plan::{house, HouseBrief, HouseForm}};

let building = house(&HouseBrief { seed: 4, ..HouseBrief::new(HouseForm::Colonial) });
let mesh = dress(&building, &DressOptions::default());
```

- `plan` makes a `foreplay_hometown` building: rooms, walls, doors, windows, stairs, roofs and
  furniture as data. That is the model to click on, edit and smash.
- `dress` draws any such building with finish carpentry, furniture, roofs, brick or boards and a
  garden. Metres, Z up, the ground outside at 0.
- `HouseForm` is `Colonial`, `Ranch` or `Victorian`. `Victorian` is a Queen Anne house of about 1890
  with a corner tower, wraparound porch, bay and eight fireplaces. `victorian` has its parts:
  slates and patterned shingles, bargeboards, brackets, cresting, turned posts and spindles, tall
  doors, coloured sashes, wallpaper, curtains, carved sofas, gas lights and a panelled stair. Any
  building with `Era::Victorian` gets them.
- `masonry` lays brick with Polymour's bonds and wedge-brick arches, and adds stone sills,
  chimneys, worn steps and iron railings. `craft` has the joiner's shapes: swept curves, moulded
  tops, turned legs, balusters, the scroll handrail, dining and Windsor chairs.
- Every piece is a closed solid with its own axes, look, colour, seed and owner, so a solid
  Matsynth material runs through it and `HouseMesh::cut` can saw the house open.
- The garden is real soil (`Look::Ground`, `Look::Bed`, `Look::Lawn`): dark topsoil, pale subsoil and
  stones at the right depth when the ground is cut.
- `HouseMesh::stains` lists the edges rain drips from, `look::Frames::shade` weathers the walls
  below them. `HouseMesh::plants` lists places for plants; fill them with Flora.

- `breakable::breakable` hangs all finishes on the Hometown frame as parts: bricks, boards,
  sashes, shingles, chimney and porch outside; floor boards, tiles, trim, doors, stairs and
  furniture inside. Give its `frame` to `foreplay_hometown::wreck::Wreck` (feature `collapse`)
  and draw the result at any moment with `Breakable::draw`.

The seed picks the cladding (brick, brick front or boards), brick and paint colours, roof,
cabinets, counters, oak and furniture; for a Victorian the paint colours and wallpapers.

```sh
cargo run --release -p foreplay-homestead --example house_pictures -- OUT corner,porch,living,cut --street --grass 400 --size 1200x750 --spp 24
# three swings of a wrecking ball
cargo run --release -p foreplay-homestead --example house_pictures -- OUT hit --smash 3.6 --grass 400
```

`DressOptions::age` (`--age`) runs from 0, new, to 1, tired. Paint rubs off where hands, shoes and
weather reach, and from 0.4 on the oak floors are old wide boards, each one different.
