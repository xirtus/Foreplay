# Wayfarer light painting

Open Wayfarer at arrival 179 and walk up to the row of eight boards. Face a board and tap **Comma** to focus. Tap **Period** to light it up. Tap **Comma** again to release, then turn toward the next board. The first colour on each board counts for one point. Earn eight points by lighting every board.

Each new colour costs 4 mana. Wait 0.6 seconds between applications. A successful application flashes for 0.4 seconds. Trying the same board again, attempting another during recharge, or trying without sufficient mana leaves both score and resource cost unchanged. Opening the inventory or losing sight of the board releases focus. The colours stay in the campaign.

## Implementation boundary

The mounted level provides eight static actor placements from class 148, exports 394–401, with meshes 8001 and 8002. [The activity](../../../crates/foreplay-player/src/hyper/session/palette.rs) resolves the mounted component transforms, checks the visible side and range, and tests obstructions against the current floor and camera collision data. The visibility test samples the path every eight centimetres or less. Thin features absent from the collision data may be missed.

The scoring, marker heights, 13 metre reach, timing and controls are Foreplay rules. The activity gives no inventory, XP or campaign rewards. It adds no sound or asset dependencies. It demonstrates selection and visual feedback for audit row 13 in an optional variant. It does not implement a general vendor event system. The two additional mobile exhibits are excluded. The original campaign keeps its controls and default state hash.

Checkpoints save the set of lit boards, last colour event and active focus when present. Replay data includes an activation tick in Wayfarer. On older recordings the initial playback remains unchanged through the final recorded command. New inputs can then use light painting. Invalid board references, impossible timing and unavailable focus reject the checkpoint.

## Verification

The [guided route](../../../crates/foreplay-player/src/hyper_play/navigation/palette.rs) visits two boards using movement and view controls after selecting the authored start. It restores five checkpoints and verifies the complete command tape. A second walk takes an inner lane to reach all eight boards. Neither walk places the player directly at an objective.

| Check | Ticks | Final digest |
| --- | ---: | --- |
| Two boards, focus, repeat attempt and release | 3,797 | `e1a15c527fc7b24c` |
| All eight boards | 5,028 | `f37052bc54748f95` |

Run with the local archive present. The third test covers an old tape ending on the focus key, occlusion, invalid state, cross-board cooldown, empty mana and menu cancellation.

```sh
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- palette --include-ignored --test-threads=1 --nocapture
```
