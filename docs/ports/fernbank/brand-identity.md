# Fernbank brand identity, typography and interaction plan

**Status (2026-12-15):** Planned; not implemented. The current Fernbank build
still carries inherited source-era credits and "Coast"-named fonts.

## Goal

Fernbank must read immediately as its own new Rust/Foreplay-engine game, not a
Hyper clone. Every player-facing surface is Foreplay/Fernbank identity:
typography, modern interaction language, slick gallery/menu effects, original
copy, icons, app metadata and audio cues.

## Non-negotiables

- **No source branding in Fernbank.** No player-visible "Unreal Engine",
  "Unreal", "UE", "UE5", "Hyper", or source-project names, logos, character
  names or inherited UI look in menus, HUD, prompts, loading screens, credits,
  settings, galleries, store metadata, icons, notifications, errors or
  shipped docs. Internal source-compatibility identifiers and Track H
  receipts may retain source names for provenance; they never reach the
  Fernbank-facing UI.
- **This is Fernbank only.** Track H keeps source-faithful UI where parity
  requires it. Track F's brand pass does not change Track H assets or tests.
- **Legal attribution stays honest.** Confirm which licences require notice
  and place required attributions in a proper legal/credits location; never
  use source branding as Fernbank marketing. That boundary is an open
  question below.
- **Own assets.** Foreplay/Fernbank-owned fonts, colours, motion tokens and
  icons; record font/asset provenance and licences.

## Current surfaces and known gaps (verified 2026-12-15)

- [play-guide.md](../hyper-gamedev-suite/play-guide.md) still says the Hyper
  credits remain in the credits screen — must change in the brand pass.
- Typography uses egui `"Coast"` families backed by Geist assets in
  `crates/foreplay-player/assets/geist` (`Coast`, `Coast Display`,
  `Coast Figures` mapped in `showcase_hud/golden.rs`; many modules reference
  `FontFamily::Name("Coast*")`). The naming and look are inherited.
- Player UI and gallery text/widgets live around
  `crates/foreplay-player/src/hyper_view.rs`, `hyper_widgets*`,
  `hyper_walk_menu.rs`, `hyper_loading*`, `hyper_inspect.rs`,
  `hyper_story.rs`, `hyper_slots.rs`, `hyper_chart.rs`,
  `showcase_hud/golden.rs`, audio/notices and the guides. App metadata/icon
  come from `scripts/build_coastal_trials.py` and the packaged
  `Resources/Foreplay.json` / `Info.plist`.
- Current gallery effects/transitions are inherited from the source-UI
  adaptation; they need a modern Fernbank motion language.
- The current status text in this directory and the play guide still
  describes the source-era credits; update them when the code lands.

## Workstreams

1. **Brand string audit and sweep.** Search every player-visible surface for
   `Unreal`, `UE5`, `UE`, `Hyper` and source-project names (case-insensitive),
   including gallery JSON/PNG overlays, menus, HUD, prompts, loading,
   settings, credits, app bundle metadata and errors. Add an automated audit
   (test or verifier gate) so new strings cannot regress.
2. **Foreplay/Fernbank type system.** Define display, UI, numeric and mono
   families plus a consistent type scale; replace the `Coast*` family naming
   in the Fernbank profile with Foreplay/Fernbank-owned naming and assets;
   bundle and licence the fonts; apply across egui surfaces and galleries;
   keep contrast/accessibility.
3. **Interaction and motion identity.** Modern focus/hover/selection and
   transition language, consistent timing/easing and depth/light behaviour,
   gamepad/keyboard prompt consistency, reduced-motion support, and original
   copy/menus instead of inherited wording.
4. **Gallery and showcase effects.** Slick modern reveals/transitions for
   menu and guided-walk galleries, custom capture frames/overlays, and gallery
   artifacts that display only Fernbank/Foreplay identity.
5. **Packaging and credits.** App name, icon, identifier, splash/loading,
   About/credits (legal attribution handled separately), and store metadata.

## Acceptance

- Automated player-visible string/metadata audit reports zero banned source
  tokens for the Fernbank profile.
- Menus, HUD and gallery screenshots are reviewed; the type system loads from
  Fernbank-owned assets and no inherited `Coast` family remains in the
  Fernbank UI.
- Reduced-motion/accessibility checks pass; existing menu/walk tests stay
  green (widget rect keys preserved or tests updated deliberately).
- Track H remains unchanged.

## Open questions

- Exact legal attribution required by the licences of any source-derived
  content; where it may live without using source branding.
- Custom-commissioned fonts vs licensed open fonts; licence records.
- Which galleries (main menu, guided walks, showcase tours, Wayfarer) get the
  first identity pass.
