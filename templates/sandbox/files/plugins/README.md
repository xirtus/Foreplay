# Project systems

Keep the implementation of a game-owned mechanic in Rust and give reusable
systems an ID in `Game.fpproject`. For each game-owned ID, add a matching
`<id>.fplugin` in this directory using Foreplay's existing JSON plugin card
format. Start with `id`, `name`, `category`, `summary`, `paths` and `entry`.
Use paths relative to the game directory and keep IDs distinct from the
engine's catalog. Add dependencies and links to a runnable check as the
mechanic evolves.

These cards describe systems in the build map. The game still registers its
mechanics through its Rust runner.
