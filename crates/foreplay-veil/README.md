# Veil

One renderer for fire, smoke and dust that stand in boxes of 3D texture. MPL-2.0.

```rust
let veil = Veil::new(&dev, &queue, hdr_format);
let mut drawn = veil.drawn(&dev, volume.cells);
// every picture
veil.prepare(&dev, &queue, &mut enc, &volume, &look, &shot, &mut drawn);
// draw the scene here, with drawn.surface() bound (SURFACE_WGSL)
veil.draw(&dev, &mut enc, &[&drawn], &depth_view, &hdr_view);
```

- A `Volume` holds heat, soot, fuel and dust, and the speed that carries the fine detail. Take it
  from `foreplay_flame::gas::Gas::volume()` or fill the two textures yourself.
- Soot glows by Planck's law. Every burning block of 8 x 8 x 8 cells becomes a lamp that lights the
  smoke, and the scene through `veil_fire`. `veil_sun` and `veil_sky` give the shadow of the smoke.
- `Veil::shrink` 2 or 3 walks fewer rays. `Look::steps` sets the looks per cell: 1.3 for play, 2.5
  for films.
- `Shot::reversed_depth` says which depth is near.

It asks for no more than WebGPU's default limits.

Not there yet: boxes that overlap are drawn one over the other; pictures are not averaged over time.
