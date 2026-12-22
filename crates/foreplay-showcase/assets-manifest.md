# SupraSurfer models used by the island play mode

The island game (`suprasurfer_island`, `src/play/`) loads Andreas's SupraSurfer
models from `crate::play::asset_root()`:
`<repo>/assets-local/suprasurfer/` (override: `FP_SUPRASURFER_ASSETS=<dir>`).
**These files are not in git and must never be committed.** Without them the
game falls back to the procedural cars and guns, and the asset-gated tests
return early.

On the Mac, `scripts/fetch_suprasurfer_assets.sh` copies them from the
SupraSurfer checkout (default `~/Projects/suprasurfer`, override with
`SUPRASURFER_DIR`) into `assets-local/suprasurfer/` using the layout below.

The licences come from `vehicles/CREDITS.md`, `vehicles/LICENSE.txt` (MIT,
Copyright (c) 2026 Andreas Xirtus and Shanergy), `vehicles/manifest.json` and
the GLBs' own `asset.extras`. Flags:
**NC** = non-commercial. **?** = licence not verified. **3P** = third-party
store licence, not ours. Clear every flagged model before a commercial release.

Mac source: the files sit in the SupraSurfer web build's asset folder
(`~/Projects/suprasurfer/game/public/assets/<dir>/<file>`; CREDITS.md calls it
`public/assets/vehicles/`). The fetch script also tries `public/assets/`,
`assets/` and finally searches the checkout by file name.

## Vehicles (`vehicles/`), used by `src/play/drive/fit.rs`

| File | In game | Licence | Author / source |
|---|---|---|---|
| `bronco.glb` | Bronco, 4x4 | MIT (own) | Andreas Xirtus & Shanergy |
| `land-cruiser.glb` | Land Cruiser, 4x4 | MIT (own) | Andreas Xirtus & Shanergy |
| `tacoma.glb` | Tacoma, 4x4 | MIT (own) | Andreas Xirtus & Shanergy |
| `cherokee.glb` | Cherokee, 4x4 | MIT (own) | Andreas Xirtus & Shanergy (glTF-Transform build). CREDITS.md lists an earlier `jeep-cherokee.glb` shell from xtricky with unknown author, so confirm which one this is. |
| `jeep-wrangler.glb` | Wrangler YJ, 4x4 | **?** unverified | Unknown author; came with the xtricky source (`yj.glb`) |
| `toyota-4runner.glb` | 4Runner, 4x4 | **?** unverified | Unknown author; came with the xtricky source (`4runner_3g.glb`) |
| `vw-beetle.glb` | Beetle, light RWD | CC-BY-4.0 | AlessioPassera, https://sketchfab.com/3d-models/vw-beetle-b8d6c9706f0746628cdf184d268c0e56 |
| `porsche-930.glb` | 930 Turbo, light RWD | **NC** CC-BY-NC-SA-4.0 | vecarz, https://sketchfab.com/3d-models/porsche-911930-turbo-1975-wwwvecarzcom-1b576d8b56e445fe8595e1b3fc07bcfe |
| `crownvic.glb` | Crown Victoria, heavy sedan | CC-BY-4.0 | 8sianDude, https://sketchfab.com/3d-models/2001-cvpi-sheriff-game-prop-219e25d6174745ae8d9c37f53aafea03 |
| `vw-bus.glb` | T1 bus, van | CC-BY-4.0 | Libau Media, https://sketchfab.com/3d-models/vw-t1-style-bus-free-c6dc0d2275524bb1a43ddc398d2be3bc |
| `custom-van.glb` | Lightning-bolt van | own (tekkajem project asset) | tekkajem "Misfits van" (`misfits-van.glb`) |
| `4x4ROCKCRAWLER_VEHICLE.glb` | Rock crawler (crawler tune) | **3P** Sketchfab Standard | austincj1239, "Trophy Truck Chassis", https://sketchfab.com/3d-models/trophy-truck-chassis-a743331b146449089cabcea7fbe88bc4 (taken from the GLB's `asset.extras`) |
| `../weapons/katana_rig.glb` | "Katana" sport car (the file is a car, not a blade) | own (SupraSurfer) **?** no licence file | SupraSurfer weapons folder |

Required by the loader as well: `vehicles/CREDITS.md`, `vehicles/LICENSE.txt` and
`vehicles/manifest.json` (kept as references).

## Weapons (`weapons/`), used by `src/play/combat/models.rs`

| File | In game | Licence | Author / source |
|---|---|---|---|
| `m4_fp.glb` | Carbine (1P and 3P) | **3P ?** made by Fab's model conversion, so presumably the Fab Standard licence. Confirm. | Fab marketplace asset |
| `sniper_tp_v2.glb` | Marksman rifle (3P, and 1P mesh) | own (SupraSurfer) **?** no licence file | SupraSurfer |
| `sniper_fp_v2.glb` | Marksman rifle 1P rig (loaded; at rest its gun bone is far off scale, so the 3P mesh is drawn instead) | own (SupraSurfer) **?** | SupraSurfer |
| `coil_tp_v2.glb` | Coil gun (3P, and 1P mesh) | own (SupraSurfer) **?** | SupraSurfer |
| `coil_fp_v2.glb` | Coil gun 1P rig (same fallback as the sniper) | own (SupraSurfer) **?** | SupraSurfer |

Characters (`characters/`, `npcs/`, `anims/`, `props/`) belong to the CHARS
worker. Their credits are in `characters/ATTRIBUTION.md` (all CC-BY-4.0
Sketchfab models with author and URL), and the fetch script copies those
folders too.
