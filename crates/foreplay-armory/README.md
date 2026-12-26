# foreplay-armory

Game weapons of our own design, grown from code: a carbine with a see-through reflex sight, a
pistol, a pump shotgun, a marksman rifle with a hollow scope, a coil gun; a machete, a great sword,
paired blades, a staff, a spear, a dagger and a hatchet; and gloved hands with sleeves for a
first-person view. They are drawings of the outside. No real maker's gun is copied, and nothing in
them works.

- `gun(Gun::Carbine)` gives a `BuildingModel` and `Marks` (muzzle, sight, ejection port, left hand).
- `blade(Blade::Spear)` gives a `BuildingModel`.
- `drone::drone()` and `drone::rotor(back)` give a flying enemy and its rotors, made apart so they spin.
- `finds::find(Find::Jerrycan, seed, step)` gives a thing to find: jerrycan, cable reel, spark plug, scrap,
  watch, sea glass, ribbon pole, or an outdoor air conditioner (three steps of detail).
- `laundry::wash(Wash::Shirt, seed, step)` gives washing and its width; `peg`, `hook` and `cord` hang it up.
- `smash::smashable(Smashable::Crate, seed, step)` gives a thing to run over, and the pieces it falls into:
  every board, tray and bolt of the whole one, each with its middle and size for the physics.
- `spot::{ledge, flat_bar, kicker}` build a skate spot to the sizes the physics grinds on.
- `colour(stuff, tint)` gives the colour and finish of each part.

The grip frame: the palm at the origin, +Z along the barrel or blade, +Y up, the gun's right at -X.
Long guns share the fore-end `FORE` and the grip's axis `RAKE`, so one pose of the arms fits them.

Pictures in seconds, without a graphics card:

```sh
cargo run --release -p foreplay-riviera --example coastshot -- OUT.png --what guns   # or blades, hands, drone, finds, laundry, smash, spot
```
