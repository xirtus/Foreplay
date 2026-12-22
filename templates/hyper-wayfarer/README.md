# Wayfarer

An optional single-player utility magic example for a local Hyper mount. See [setup and evidence](../../docs/ports/hyper-gamedev-suite/wayfarer.md). Start the player with `--hyper showcase --wayfarer` and open F10. Choose a class, then activate a spell. Wait for all cooldowns to expire before switching class.

* **Tidekeeper** restores health over time. **Trail guide** restores stamina. **Rune weaver** reduces negative health pulses.
* **Gale** increases travel speed. **Aegis** reduces negative health pulses and stacks multiplicatively with Rune weaver. **Spring** restores stamina and energy once per second for four seconds. **Mend** restores missing health immediately.

The names, class pairings, costs, effects and balance are Foreplay examples. The game embeds [rules.json](rules.json) at build time. Editing the file requires a rebuild and changes the save and replay identity.

## A working day at the inlet

Run `--hyper --wayfarer --homestead` for a guided walk. To play independently start `--hyper showcase --wayfarer --arrival 1873`, choose a class with F10, and visit the vendors. Buy a potato, watering can and fertilizer or plant cure from the farmer, a stick from the general merchant and a fishing rod from the fisher. Cross the low rail on the north side of the paved market with a jump. Look for **Seed bed**, **Willow coppice** and **Fishing bank** on the chart.

Work within 2.6 m of a site using **Backslash**. Equip one care tool or the rod at a time from inventory.

1. Plant one potato and water it. Fertilize early for faster growth and a larger harvest. Untreated plants stop growing at halfway until you use plant cure.
2. Root a stick at the coppice. After 20 seconds, thin the willow for a log and a new cutting. Plant the cutting to keep it growing.
3. Cast from the bank. Watch for the bobber to dip, set the line, wait for it to settle and reel in. Use Backslash once for each step. Taking too long, walking away, swimming or opening inventory loses the catch.
4. Return for the harvest. Every successful harvest, coppice or catch adds one mastery point. From three points onward, a crop gives one extra potato.

Growth uses simulation time, including time spent moving between sites. The plants and line are saved with the campaign. The [field notes](../../docs/ports/hyper-gamedev-suite/wayfarer.md) distinguish the mounted materials and tools from these original gameplay rules.
