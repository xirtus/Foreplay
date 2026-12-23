# Fauna

Animals for Foreplay, grown from measurements. No models and no animation clips.

- **`Plan`** is an animal on paper: joints, flesh on the bones, coat. `Plan::deer(seed)` and `Plan::buck(seed)` are white-tailed deer; no two seeds are the same.
- **`Plan::grow(cell)`** makes one closed, skinned mesh with colour, hair length and hair direction in every vertex. `cell` is the smallest detail: 0.005 for a close look, 0.02 for a deer across a meadow.
- **`Walker`** moves it over any ground. Speed and size choose the walk, trot or gallop. A hoof on the ground never slides. The leg above it bends through the shoulder blade, elbow, knee and fetlock, or hip, stifle and hock.
- **`Intent`** is what it wants: a speed, a turn, what the head does (easy, up, look at something, lips to the ground) and how alarmed it is. Ears and tail show it.

See one without a graphics card:

```sh
cargo run --release -p foreplay-fauna --example fauna_stills -- deer.png buck walk 8
```

The last words can be `deer` or `buck`, then `stand`, `walk`, `trot`, `gallop`, `graze` or `alert`, the number of pictures in one stride, and `side`, `front`, `back`, `head`, `legs` or `hill`.

Not here yet: a coat for the graphics card, lying down, other animals.
