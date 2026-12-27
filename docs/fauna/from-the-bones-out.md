# From the bones out: a body, then its fur

How the bodies of the lynx, the big cats, the lean wolves and the lean fox were
made. Read it before you touch the body or the coat of any furred animal.

**The fault to avoid.** A photograph shows fur. Flesh that is fitted to that
outline and then gets a coat on top weighs up to twice what the animal weighs,
and looks fat and baggy.

## Steps

1. **Weigh what is there:** `cargo run --release -p foreplay-fauna --example weigh -- "red fox"`.
   A litre is a kilogram. It prints the animal of seed 4, which is 1.155 times as
   heavy as the average.
2. **Measured bones:** shoulder height, body length, weight, chest girth and the
   length of each leg bone, of real grown animals. Write the source beside the
   numbers. For the dog family start from the lean wolf (`wolf::lean`, `wolf::BARE`).
3. **The bare body** as one table of rows: bone, from, to, radius from, radius to,
   width over depth, softness. A deep narrow chest (0.55 to 0.75), a belly drawn up
   behind it, then what lies on it: back muscles, blade, triceps, thigh, calf, sinew.
   Softness 0.03 to 0.06 where muscle runs into muscle, 0.004 to 0.02 along a limb.
4. **Look at it bare and grey:** `--example clay -- OUT.png NAME 0.004 body`, or
   `--example fauna_stills -- OUT.png NAME stand 1 side 1 clay 0.009`. A dark spot in
   the coat is often a pit in the shape. Weigh again.
5. **Muscle lines** (`src/ridge.rs`): ribs, tendons and the edges of muscles can't be
   made of soft flesh, the blend swallows them. They show under hair shorter than
   about 10 mm only.
6. **Fur of measured length**, never of the length that fills the outline. The
   coats are in `src/*_coat.rs`, how one hair is drawn is in
   `examples/portrait/beast.rs`: `hair()` for wolf, fox and lion's mane, `pelt()`
   for the lynx, the leopard and the tiger.
7. **An undercoat holds long hair up.** A right body with long hair and no wool
   looked starved. `Skin::lean` switches the wool on (`wool` in `hair()`), puts
   longer hair on legs, neck and tail, and draws more hairs on the tail.
8. **Compare** with a reference from the same side, at the same height from the
   ground to the back.

## What Andreas decided

- When a lighter body changes an animal he likes, make it a second one beside it
  (`Plan::wolf_lean`, `Plan::fox_lean`) and let him choose. The fuller wolves stayed
  the normal ones.
- His generated reference pictures decide which muscles show, how strongly, and how
  fur looks. Lengths, weights and proportions come from real animals.
- Always show ours beside the reference, from the same side, and say what does not
  match yet and what is a guess.

## Lessons

- A house cat with 9 mm of hair looked misshapen and far too skinny. Real hair is
  25 to 30 mm. Check hair length before you change a shape.
- A lion's mane needs long hair that hangs by its weight, stands up on the head, and
  parts in locks. One length combed one way looks like a carpet.
- A tiger's throat is deep: loose skin and a ruff, with dark bands that run round to
  the front.
- Big cats' hind legs stood 10 cm too far forward, which looked like a crouch. Lay
  knee and heel over a drawn skeleton.
- Paws: the long foot bones fan out and the hair gets shorter step by step, or the
  paw looks like a boot.
- Muscles show in sun only. `PLAIN=1` and `CLOUDY=1` flatten them.
- A different stance changes how an animal walks: run the tests `a_cat`, `a_hunter`
  and `sitting` first.
- Bones of the face are the last ones in a plan. Add none after them.

## Drawing and testing

```
DRAFT=1 cargo run --release -p foreplay-fauna --example portrait -- OUT.png fox_lean-side 1300 20
crates/foreplay-fauna/tools/test_all.sh
```

`-side`, `-front`, `-head`, `-bust` and `-face` are views. A lion's head takes four
minutes, a whole fox one. Draw one or two at a time with 16 GB of memory, and
not while tests run. GitHub does not run this crate's tests, so run all of them before
you merge.

## The coyote (2026-12-27)

`Plan::coyote_lean` is the fox's recipe with two changes. Its chest and belly are 24 mm (of a wolf) deeper: with its fur a
standing coyote's trunk is half as deep as it is high at the withers (0.46, 0.49 and 0.51 in three photographs), and a
lean wolf's body came out at 0.42. Its tail reaches below the hocks. Its coat, and the lean fox's, is even: the locks
hardly show, unlike a wolf's (`together` and `apart` in `examples/portrait/beast.rs`). Both coyotes are kept, and
`Plan::coyote` stays the normal one, as Andreas chose for the wolf and the fox. A guess: how long the winter hair is.

## The dogs (2026-12-27)

Every dog is `wolf::lean(false)` stretched by the dials of its breed (`Shape` in `src/dog.rs`); before, it was the fuller
wolf's body, and too heavy by half. What is particular to them:

- Their weight is measured, not written down: `Plan::dog` weighs the body it has made. `tests/weights.rs` holds each
  breed to the range of its standard. Height at the withers decides how large it is drawn, and short legs make the body
  larger for its height: a dachshund needs `leg.long` near its end, or it weighs like a cat.
- `MUSCLES` is read off plate 2 of Ellenberger, Baum and Dittrich's dog and stretched with the breed. How far they stand
  out is a guess after Andreas's muscle sheets. Narrow, high ones look like cuts in the skin; broad, low ones like muscle.
- A coat longer than the dial's middle stands on wool (`skin.lean`), as on the lean wolf; the tail's bones are thin and
  the brush is hair.
- Guesses: Labrador, dachshund and bulldog were shaped by weight and by eye, without a sheet of Andreas's.
