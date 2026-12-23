# The adventure at Giza: the first secret door

**Everything here is invented.** The accurate monuments are in [README.md](README.md); no room, door
or machine from this page may move there.

`secret_tomb(&TombSpec { open })` in `crates/foreplay-polyamour/src/secret_tomb.rs` builds a rock tomb
near the Sphinx, all in solid pieces that can be demolished:

* a painted room, 7.2 by 4.2 m and 3.2 m high, that ends in a false door;
* the false door, which stands on a column of sand. The sand runs out into a side chamber and the
  door sinks into the floor. `open` goes from 0 (shut) to 1 (open), and the sand moves with it;
* a hall of dark granite, 10 by 10 m and 5 m high, with four pillars and a machine of rings.

Pictures: `cargo run --release -p foreplay-tessera-scatter --example tomb -- --view shut --walls DIR`
(views `shut`, `half`, `open`, `hall`, `machine`, `wall`). The example lights rooms with lamps only:
each lamp has shadow maps on six sides, and the dusty air shows the beams.

The reliefs come from Matsynth (`--example tomb` there, with `--files`). `DIR` holds `NAME_color.png`,
`NAME_height.png`, `NAME_metal.png` and `NAME_glow.png` for `room_west`, `room_north`, `room_south`,
`room_east`, `hall_west`, `hall_north`, `hall_south`, `hall_east` and `hall_ceiling`. So far
`room_west` and `hall_west` are painted; a wall without pictures is plain, chiselled stone.

![The false door](tomb_shut.jpg)
![The door sinks](tomb_half.jpg)
![The hall](tomb_hall.jpg)
![The lost signs](tomb_wall.jpg)
