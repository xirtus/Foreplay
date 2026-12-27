# Ecosystem Map — Real Nature AMOK

| In-House System | Role | Integration Point |
| --- | --- | --- |
| `foreplay-ground` | Single ground-change authority (`GroundMap`, `Cell`, 32×32 tiles) | `foreplay-nature::PatchField` syncs 1:1 via `update`/`update_in` |
| `foreplay-rive` | Skin/wall sheets, volumetric `Meat`, blood threads | `eat_kg`/`crumbs_kg`/`remaining_kg`/`Grain::with_tear_scale` consumed by `haunch.rs` & `Wound` |
| `foreplay-fauna` | Bodies, bones, `Wound` (`#960`), `unlace`, `Soft` (`#974`), `salmon`/`dolphin`/`whale` | `S1` (`Wound::eats_conserved`) & `S4` (`marine_innards` exact hull + SVG dump) |
| `foreplay-flora` | Blade-by-blade `GrassSpecies` ×4, `Env`, shaders | `GrassPose::with_sward` consumes `PatchField::flora_sample()` |
| `foreplay-rushes` | BootsTAPIR point tracker, `Bird`/`Swimmer`/`Head` motion measurement | `Kind::Head` reuses `foreplay_nature::FeedingHeadSpots` |
| `foreplay-eris` | Living-world AI, hunger, carcasses, salmon run | `Act::Carcass(c.of)`, hunger-capped `try_kill`, `CARCASS_OFFER_MEAT`, `danger.rs` guard |
| `scripts/handover.py` | `#980` envelope, rooms, inbox, work board | Used to coordinate `#889`, `#979`, `#962`, `#953` |
