# AMOK State — `starlight-kotor` (Cycle 4 — Promoted Rainline + Fernbank Island + Neptune GPU AAA Basis)

- **Updated:** 2026-12-31
- **Engine R&D Milestone (Option A):** Promoted BOTH `crates/foreplay-player/src/bin/rainline/` (`foreplay_player::rainline`) and `crates/foreplay-player/src/bin/fernbank_island/` (`foreplay_player::fernbank_island`) into reusable `MPL-2.0` library modules in `crates/foreplay-player/src/lib.rs`, preserving thin binary wrappers (`--bin rainline` and `--bin fernbank_island`) and updating `docs/ai/README.md` + `docs/ai/FERNBANK_RAINLINE.md`.
- **Re-Based `starlight-kotor`:**
  - **Waldaria (`05`, `09`, `10` Frames 1–6):** Runs directly inside promoted `foreplay_player::rainline` (4.6M+ tris Hornbeam/beech/fern botanical forest, 1K PBR mossy RockForge boulders, Causeway, **16 Neptune GPU waterfall lips / 40,960 whitewater streaks + billowing plunge mist + Jerlov refractive creek**) with dynamic 54k-tri Bramble, 15k-tri Star Light, 3k-tri Chime-01, 30k-tri 3-phase Dobrai Boss, all 7 TekkaJem pillars, 120 Hz Sisko ballistics, 48 kHz CPAL Harmonix audio, and crisp KOTOR 3 HUD.
  - **Ahto Pacific / Earth Coastal (`06`, `10` Frames 7–8):** Runs directly inside promoted `foreplay_player::fernbank_island` (Rayleigh/Mie sky, coastal highway, Great Basalt Triple Waterfalls, Walled Old Town, Surf Cove, built-in SupraSurfer `SURFING` / swimming / wingsuit / vehicles / skate) with The Platinum Dove soaring overhead.
- **Standalone Review:** `docs/amok/starlight-kotor/review.html` (`10/10` PNGs verified on disk)
- **Flywheel Factory Gate:** `python3 projects/starlight-kotor/scripts/verify_starlight_factory.py`
