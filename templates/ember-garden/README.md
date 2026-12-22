# Ember Garden

Free the copper and iris wisps, retrieve both seeds, then plant them at the moonwell. The player showcase reads the keeper, wisp and moonwell locations, health, mana and rewards from [ember_garden.fscn](ember_garden.fscn). Run the adventure through the showcase so the quest controller and input bindings are active.

| Input | Action |
| --- | --- |
| W A S D | Walk through the orchard. W heads toward the moonwell. |
| Space | Pulse the nearest wisp within 2.3 m for 18 damage and recover 10 mana. |
| F | Cast Bloom at the nearest wisp within 6.5 m. It costs 15 mana, deals 28 damage at level 1 and has a half-second cooldown. |
| Shift | Guard while held. Time a fresh guard to the last eight ticks of a closing red ring to deflect. Holding guard longer reduces damage from 20 to 2. Release to attack. |
| G | Collect a nearby gold seed. At the moonwell, spend both seeds to restore the garden. |

The completed quest grants a Dawn charm, 32 gold and 120 XP. Each 100 XP adds one level. This trial ends at level 2, with 110 maximum HP and Bloom upgraded to rank 2.

The replay uses the same controls at 120 Hz. It attempts an unaffordable third cast, takes a direct hit, deflects, restores mana through pulses and completes both objectives. Separate tests check a late guard and an idle defeat. All state is local to the session.
