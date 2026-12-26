# Kotor · Markov Rt

The first playable covers a 450 m coastal centerline between Prčanj and Donji Stoliv. The encounter is a blind bend, the uphill driveway fifteen metres back, an oncoming RainGame 601, and a parked RainGame Transporter. The worktree starts from Foreplay PR #9 at `7f7812b`, with Neptune v0.4.1 and Oxide v0.1.0.

## Play and reproduce

```sh
CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo build --locked -p foreplay-showcase --bin kotor
target/debug/kotor
target/debug/kotor --verify-kotor
target/debug/kotor --verify-kotor --capture captures/kotor --width 1280 --height 720
```

W accelerates, S brakes and reverses from slow speed, A and D steer, Space is the handbrake, F leaves or enters the player car at a clear door, and V changes camera. Use `--spawn on-foot` for Graphene Andreas at the car or `--spawn blocked-driveway` to put the van in the primary refuge. The reported replay drives with the same input API as the interactive game. Each capture is rendered from the moving car state on the replay tick.

## Original donors

Use the gitignored `assets-local/kotor` mount, or set `FP_KOTOR_ASSETS` to an equivalent root. The importer requires these exact donors and confirms their fitted geometry at startup.

| Mount path | Existing source | Measured load |
| --- | --- | --- |
| `vehicles/car.glb` | RainGame Berlin `public/car.glb`, 601 Saloon | 41,252 triangles, 1.842 m across mirrors, 2.020 m wheelbase |
| `vehicles/car2.glb` | RainGame Berlin `public/car2.glb`, 601 Touring | 42,688 triangles, 1.842 m across mirrors, 2.020 m wheelbase |
| `vehicles/bus.glb` | RainGame Berlin `public/bus.glb`, Transporter T2b | 50,194 triangles, 2.125 m across mirrors, 2.400 m wheelbase |
| `characters/andreas_graphene.glb` | SupraSurfer `game/public/models/andreas_graphene.glb` | Original Meshy rig, 30,845 triangles, driven by the shared pose rig |

Without that mount the scene uses the engine's own Muslin, Chambray and Calico and its own player.

The working mounts point to RainGame at `ba25512cb7a25211ab4edc12ba1f55d36122c7bc` and SupraSurfer at `0a07338afa89b815889556db7c21332f0df62df8`. They are local-development assets. Confirm applicable distribution rights before bundling. Future residents and drivers use the existing SupraSurfer Meshy roster.

## Location and detail

The centerline is derived from [OpenStreetMap way 197886345](https://www.openstreetmap.org/way/197886345), © OpenStreetMap contributors under [ODbL 1.0](https://www.openstreetmap.org/copyright). Elevation, lane width, grade, façade placement, driveways and bay bed are authored prototype values. The native scene and wheel contact sample the same crown, crossfall, concave gutter and shaped aprons. The reused Foreplay roof and stone frontage system supplies the roadside buildings. The prototype uses the shared showcase render path and Neptune's calm coastal query for physics.

The treatment uses real stone edge geometry and locally placed moss and grit. Use [Rock Face 04](https://polyhaven.com/a/rock_face_04) for the existing MatSynth rock recipe comparison. [Mossy Stone Wall](https://polyhaven.com/a/mossy_stone_wall) and [Mossy Cobblestone](https://polyhaven.com/a/mossy_cobblestone) give mottling and joint references. [Asphalt Track](https://polyhaven.com/a/asphalt_track) and [Road Damaged](https://polyhaven.com/a/road_damaged) give base aggregate and repair-mask references. Judge the procedural output in matched cockpit and axle-height light before retiring the scan reference.

## First playable receipt

The same-build deterministic replay backed 11.36 m into the primary driveway
and cleared the opposing car in 43.71 seconds. The occupied-driveway case
backed 36.41 m to the alternate refuge and rejoined in 89.64 seconds.
Both completed with zero impacts above 1 kN·s. The Metal run captured five
frames across the approach, yielding, backing, pass and rejoin. The cockpit
uses the original donor glass with its imported blended material.

The 450 m scene is a pilot. The building footprints and distant skyline are
authored, and some vertical wall colliders use provisional heights. The
occupied interiors, peninsula coverage and comparable frame-time budgets
remain later gates. See [MATERIALS.md](MATERIALS.md) for the source scan and
fitted natural-rock bake.

## Film first

The film is the next review gate before adding districts or interiors.
It edits the same 120 Hz input replay into five 24 fps shots. The simulator
drives both cars and supplies the suspension, road contacts and sounds.

| Shot | Source time | Check |
| --- | --- | --- |
| Blind corner | 1.00–5.50 s | The cockpit sees the oncoming car and the wall edge in time to choose the driveway. |
| Reverse to the driveway | 10.50–14.00 s | Chase shows the car giving up the lane and turning backwards onto the uphill apron. |
| Driveway lip | 14.00–16.00 s | Axle-height camera shows the grade, tire, rough gutter edge and stepped wall at contact scale. |
| Mirror clearance | 26.50–33.50 s | The forward-mounted cabin view keeps attention on the touring car as it approaches, passes the windshield, and clears the pocket. |
| Return to the road | 39.58–43.54 s | Chase confirms the exit and rejoin after the other car clears. |

Record into an unused output directory. The capture writes picture, source
audio and shot timecodes with the fixed-step replay receipt.

```sh
FP_AUDIO_WAV=/absolute/path/kotor-film/game-audio.wav \
  target/debug/kotor --kotor-film --capture /absolute/path/kotor-film --width 1280 --height 720
```

To edit the audio, trim the source WAV to the frame intervals in
`film.json`, join those sections in the same order and mux to
`picture.mp4`. Review against the roadside and encounter storyboard sheets.
Match the white limestone joint scale, patchy moss, wet-asphalt response,
bay color and actual mirror gap before setting the final art baseline.

The first review cut has 431 frames at 1280×720, 24 fps, and stereo vehicle
audio. The capture uses the primary replay digest. The fitted horizontal
vehicle envelopes retained about 0.61 m of minimum separation on the primary
run. The blocked-driveway run had an approximately 8 mm lower bound at its
closest pair, which merits a clearance review before promoting that variation.

The second film cut uses a forward cabin camera and a longer interior pass.
The film-only material setup is listed in [MATERIALS.md](MATERIALS.md).
