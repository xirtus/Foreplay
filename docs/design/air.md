# Air: one wind for the engine

Everything that feels wind asks the same `foreplay_ground::Air`, so a tornado that bends a fire also
carries its smoke, tears at the tent next to it and pushes the player.

- **Steady wind and gusts** (`Wind`): as before; plants already read it.
- **`Puff`** (96 bytes, same struct in WGSL): a soft ball or an expanding shell. Place, three radii
  and a turn, velocity at the middle, spin round an axis, speed outwards, lift. A Gaussian falls off
  smoothly, so puffs can be added without seams.
- **`Block`** (48 bytes): a box the wind goes round. Nothing goes through, the sides speed up, and
  it is calm behind for some eight times its height.

## Cause and effect

| Rule | How |
|---|---|
| Nothing is felt before it can arrive | `reach` grows with the speed of sound |
| Puffs move each other | each rides on the sum of the others |
| No momentum from nowhere | a puff that widens slows down by its volume |
| A body takes the wind out of a gust | `Air::on_body` subtracts what it hands over |
| Moving bodies make wind | `Air::stir` leaves a wake with the drag of the body |

It is a model for games, not a flow solver: puffs do not split at corners, and pressure is only
felt through the shapes above. Gas solvers (storm, fire) take the sum as a push on their cells.

## Use

```rust
air.puffs.push(Puff::gust(mouth, 0.3, breath));
air.step(dt);
velocity += air.on_body(&Body { at, velocity, area: 0.7, mass: 75.0 }, dt) / 75.0;
queue.write_buffer(&puffs, 0, bytemuck::cast_slice(&air.near(lo, hi, 64)));
```

**Blasts.** The front crosses a person in milliseconds. Mark its shell `front`: gas, dust and cloth
feel it, `on_body` skips it, and whoever makes the blast gives bodies the impulse itself.
