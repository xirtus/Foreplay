# Schema-first Hyper research reports

Research reports for the Hyper port. They follow the
[schema-first, behavior-driven rubric](../schema-first-porting.md): Hyper is a
design specification and data-schema source, not a Blueprint-to-Rust
translation target. Each report covers how the Hyper systems work, what
remains, better Rust/ECS designs, and speculative moonshots (10x/1000x
efficiency) with explicit risks and measurement ideas.

This directory is research only; reports never change code or source assets.

| Report | Domain / scope | Status |
| :--- | :--- | :--- |
| [domain-01-locomotion.md](domain-01-locomotion.md) | D1 Locomotion, Traversal, First-Person & Physics | complete |
| [domain-02-abilities.md](domain-02-abilities.md) | D2 Abilities, Attributes, Health & Status | complete |
| [domain-03-combat.md](domain-03-combat.md) | D3 Combat, Equipment, Attachments & Targeting | complete |
| [domain-04-inventory.md](domain-04-inventory.md) | D4 Inventory, Items, Crafting, Vendors & Economy | complete |
| [domain-05-quests.md](domain-05-quests.md) | D5 Quests, Dialogue, Narrative & Knowledge | complete |
| [domain-06-ai.md](domain-06-ai.md) | D6 AI, NPCs, Companions, Perception & Factions | complete |
| [domain-07-interaction.md](domain-07-interaction.md) | D7 Interaction, Lockpicking & World Activities | complete |
| [domain-08-world.md](domain-08-world.md) | D8 World, Time, Weather, Maps & Navigation | complete |
| [domain-09-ui-audio.md](domain-09-ui-audio.md) | D9 UI, HUD, CommonUI, Prompts & Audio/VFX Feedback | complete |
| [domain-10-save.md](domain-10-save.md) | D10 Save, Respawn & Persistence | complete |
| [domain-11-multiplayer.md](domain-11-multiplayer.md) | D11 Multiplayer, Sessions, Players, Chat & Guilds | complete |
| [domain-12-events-core.md](domain-12-events-core.md) | D12 Events, Sequences, Avatars, Tag Mapping & Core Utilities | complete |
| [domain-13-performance.md](domain-13-performance.md) | D13 Performance, Pooling, Instancing & Streaming | complete |
| [domain-14-ai-tooling.md](domain-14-ai-tooling.md) | D14 AI Agent & Editor Tooling | complete |
| [ported-review.md](ported-review.md) | Review of what is already ported against the schema-first rubric | complete |

**Status (2026-12-15):** all 15 reports are complete. Start with the
[synthesis brief](SUMMARY.md) for the cross-cutting findings and the domain
quick hits.

## Periodic re-run — Gemini (required, not one-off)

This research is a living process: **Gemini must re-run the full report set
periodically through development** to keep improving the game. Minimum cadence:
at the start of every major wave/milestone, after `HYPER_SPEC.md`/
`foreplay-sim` migrations, after each Windows oracle capture, and before any
release/parity claim. Re-run sooner for any domain whose code or plan changed
materially.

Use the reusable [research prompt](RESEARCH_PROMPT.md). Each run regenerates
the 14 domain reports, the [ported-work review](ported-review.md) and the
[synthesis brief](SUMMARY.md) from the *current* code/docs/source — never
copy stale findings. Compare against the previous run, record what changed
and the new priorities, and feed the sharper designs/moonshots back into
`PLAN.md` and `HYPER_SPEC.md`. Reports remain research only (no code/source
edits) and every moonshot stays speculative and unmeasured.
