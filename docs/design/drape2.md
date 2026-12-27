# Drape 2 is Savile

The clothing tool has its own repository since 2026-12-27: **<https://github.com/xirtus/savile>**. It was
`crates/foreplay-drape` here, and Foreplay's code still calls it `foreplay_drape` (see the root `Cargo.toml`).

- The study, what was measured, what is a guess, and the plan: [DESIGN.md](https://github.com/xirtus/savile/blob/main/docs/DESIGN.md).
- What stays here: the garments (`closet.rs`), the people who wear them (`wardrobe.rs`, `ready.rs`, `attire.rs`) and the pictures.
- To move Foreplay to its newest version: `scripts/roll.py --to savile`, then raise `MADE` in `crates/foreplay-people/src/attire.rs`.
- To try changes to Savile here before they are merged:
  `cargo ... --config 'patch."https://github.com/xirtus/savile".savile.path="/path/to/savile"'`.
