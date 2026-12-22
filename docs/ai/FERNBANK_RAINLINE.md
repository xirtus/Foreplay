# Fernbank and Rainline are reference scenes

They are valuable, working areas of the engine, but they are not drop-in
libraries. Start with a runnable check before copying code:

```sh
cargo run --locked -p foreplay-player --bin fernbank_island -- --smoke
cargo run --locked -p foreplay-player --bin rainline -- --verify-snow-drive
```

## Fernbank

- **`fernbank_island`** is the current all-in-one island executable
  ([entry and flags](../../crates/foreplay-player/src/bin/fernbank_island.rs)).
  It combines terrain, waterfalls, vehicles, Flora, snow/weather, caves and
  combat at a scale that is useful as a reference.
- The older [Fernbank overview](../ports/fernbank/README.md) is a strategy
  record from before much of the current work. The Track H `--hyper`/Hyper
  port, Track F Fernbank asset replacements and Track X Convergence systems
  have separate evidence and branding rules. Do not use a result from one
  track as proof for another.
- **Player-facing brand isolation applies.** Do not copy source-project names
  or logos into Fernbank-facing UI. Read
  [brand identity](../ports/fernbank/brand-identity.md) and the
  [asset register](../ports/fernbank/assets.md) before touching assets.
- Useful seams here include `sandbox.rs` (`SandboxTerrain`), the terrain/river
  generator, the map config at
  [island_config.json](../../templates/fernbank-island/island_config.json) and
  the `foreplay-gameplay` rigs. Copy a seam, not a private player module, into
  a new game.

## Rainline

- **`rainline`** is an original environment study, with a gravel approach,
  causeway, wet broadleaf ravine, creek, falls and plunge pool. Its
  [README](../../crates/foreplay-player/src/bin/rainline/README.md) is the
  authoritative command map.
- It is the current reference for seasonal snow and ice, persistent
  footprint/tire contact trails, Neptune drainage, winter ledge/snow-clump
  state and save/reopen. Those flows are larger than a single crate and are
  partly scene-specific.
- Use its **state ownership**, authoring rules and persisted contracts as a
  recipe for a new scene. Do not copy `rainline/` wholesale into a game; it
  contains a reference world, renderer and tuning, not a shared library API.
  If a reusable seam is missing, extract it in ENGINE R&D and verify both
  Rainline and the new consumer.

## Choosing a start

Ask what you need from a new game. For a minimal correct contract use the
headless [agent starter](../../crates/foreplay-physics/examples/agent_starter.rs).
For a visual starting point, use the game generator/template that matches the
project's licensing and selected systems. Do not fork the whole Fernbank or
Rainline executable and delete pieces until it looks like a new game.

The current in-tree `foreplay-harness template` generator creates only small
FSCN data scenes (`sandbox`, `combat-arena`); the richer system-picker work is
still an unmerged worktree. Check
[the starter guide](../FOREPLAY_GAME_STARTER.md) and the root
[AGENTS.md](../../AGENTS.md) before choosing a generation path.

## Verify after copying a seam

Run the original scene's targeted test first, then your new consumer's replay.
At minimum check terrain/water contact, one authoritative state digest, and a
save/reopen when persistence is claimed. Fernbank brand checks and Rainline
winter checks are not interchangeable evidence.
