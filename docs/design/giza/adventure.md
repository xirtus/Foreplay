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
(views `shut`, `half`, `open`, `hall`, `machine`, `wall`, `sleepers`, `gates`, `seals`). The example lights rooms with lamps only:
each lamp has shadow maps on six sides, and the dusty air shows the beams.

The reliefs come from Matsynth (`--example tomb` there, with `--files`). `DIR` holds `NAME_color.png`,
`NAME_height.png`, `NAME_metal.png` and `NAME_glow.png`. A wall without pictures is plain, chiselled
stone. Painted so far: `room_west`, `hall_west`, `hall_north`, `hall_south`, `hall_ceiling`,
`hall_pillar`, `gate_0` to `gate_5`, `kings_west`, `kings_north`, `kings_south`, `kings_night`.
Still plain: `room_north`, `room_south`, `room_east`, `hall_east`.

## The machine

It is a clock that moves the world outside. Each ring sets one part of the sky, and together they set
the age that Giza stands in. Turning the rings lets sand bury the valley or blow it free, so doors that
are lost in one age stand open in another. The ball is its power and dims with every turn. The north
wall is the manual: six ages, each with the ring positions that call it. The south wall tells how the
builders came. They sleep in the gold caskets along both sides, and one casket is open and empty.

## The rich rooms and the empty ones

The Grand Gallery and the King's Chamber exist twice, on the same stones:

* views `gallery` and `kings`: bare, as they really are. In the game they are the empty puzzle rooms;
* views `gates` and `seals`: the adventure's versions, painted and full of goods (`tomb_goods.rs`).

The clue: six painted gates divide the gallery. Each has a colour, a number and a sign: boat 1, beetle
2, jackal 3, eye 4, falcon 5, star 6. The end wall of the King's Chamber shows the same six signs in
another order, and that order opens the way down.

The puzzle, the turning rings and the change of ages are drawn here but not yet playable.

![The six gates of the gallery](gallery_gates.jpg)
![The six seals of the King's Chamber](kings_seals.jpg)
![The sleepers](hall_sleepers.jpg)
![The false door](tomb_shut.jpg)
![The door sinks](tomb_half.jpg)
![The hall](tomb_hall.jpg)
![The lost signs](tomb_wall.jpg)
