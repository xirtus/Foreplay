# Causeway tire marks and shoulder dust

The standalone CPU reference draws anisotropic rubber splats on the road surface and renders dust as advecting 3D Gaussian extinction. Review the [matched perspective captures](review/index.html) to compare dry, damp, standing water, and a reloaded and aged map. The fixture uses deterministic wheel contacts and feeds synthetic card rates into the same contact-shaped inputs that the native tour can supply.

## Persistence to tune first

| Process | Initial tuning |
| --- | --- |
| Passive weathering | **14 in-game days** for asphalt to reach half its initial optical depth, **8 days** for concrete. Strong asphalt marks can remain faintly visible for several in-game weeks on a quiet, dry route. |
| Rain and traffic | Every 3 cumulative hours at full rain intensity halves the remaining deposit. Every 4,000 equivalent passes on the individual support page halves it again. Road maintenance changes the support revision. |
| Paging and reload | Save the support and its revision, mark orientation, original optical depth and exposure baselines. Evaluate cumulative exposure lazily and discard faint marks. The reference caps storage at 256 pages of 16 m per side and 192 records per page. Capacity pressure drops the faintest local splats or the page with the weakest surviving peak. Reload rejects obsolete support revisions. |
| Dust | Evolve the finite 3D extinction as each puff drifts, lofts and expands. Cap at 96 puffs and remove them by 8 seconds. Save ground marks between sessions. Dust is simulation-local. |

These are game values for the first playtest. Real-world mark visibility depends on traffic, road material and weather. The EPA unpaved-road report supports loose surface material, passage and moisture as qualitative dust factors. It does not calibrate visual opacity. [JP Forensics on mark wear](https://www.jp-forensics.com/resources/how-long-do-skid-marks-last/) · [EPA AP-42 unpaved-road documentation](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P100RH7T.TXT)

## Causal inputs and native hookup

1. Feed per-wheel contact position, normal, vertical load, ground-relative velocity, measured slip work, width, classified surface and committed water depth from the wheel's support. The shared `WheelContactTelemetry` exposes solved slip work. The active tour has a per-wheel support/water capture and needs the matching slip-work field or a shared-vehicle adapter. Reset the rubber streak on contact loss, a support or material change, a large gap, and standing water. Use support ID plus mesh revision when evaluating the splat so the bridge and the road below stay independent. [Shared telemetry](../../crates/foreplay-gameplay/src/vehicle/mod.rs) · [Causeway contact replay](../../../causeway-fernbank-showcase/crates/foreplay-player/src/bin/fernbank_island/paved_replay.rs)
2. Bind the Gaussian footprint to the opaque road's material shading, using the renderer's clustered decal path as the integration model. Use support identity and opaque depth for eligibility and modify albedo, roughness and reflectance while retaining the road grain. Cull pages before uploading splats. The CPU reference only darkens the albedo and evaluates the original grain underneath. [Clustered decals](../../crates/foreplay-render/src/clustered_decals.rs) · [Causal splat format](../../crates/foreplay-render/src/gaussian_causal_splats.rs)
3. Consume the solved `CausalSurfaceEvaluation.particle_rates.dust` of dirt or gravel and gate by the same contact's measured film. Damp ground suppresses dust and standing water leaves that contact to water or mud effects. In the proof, integrate a 3D Gaussian kernel to the opaque hit point, then apply Beer–Lambert transmittance. Include the localized Gaussian extinction in the froxel pass for native integration. Use the existing local ellipsoid fog path as the GPU starting point. [Causal surface evaluation](../../crates/foreplay-gameplay/src/surface.rs) · [Gaussian kernel](../../crates/foreplay-core/src/causal_field/gaussian.rs) · [Local volumetric fog](../../crates/foreplay-render/src/volumetric_fog.rs) · [Analytic Gaussian transmittance](https://arxiv.org/abs/2412.03378)

This is a runnable review fixture. It uses an isolated render path and gradient-free marks. Live island bindings, streaming policy beyond the bounded archive, fog lighting and GPU performance require native verification.

## Reproduce

```sh
cargo test --offline --locked --manifest-path examples/causeway-road-fx/Cargo.toml
cargo run --release --offline --locked --manifest-path examples/causeway-road-fx/Cargo.toml -- examples/causeway-road-fx/review
```

| Matched case | Rubber splats | Live dust volumes |
| --- | ---: | ---: |
| Fresh dry | 212 | 45 |
| Damp, 0.8 mm film | 212, each with 64% of the matched dry deposit | 18 |
| Standing water, 5 mm | 0 | 0 |
| Fresh save after reload and 7 quiet dry days | 212, at about 71% of their fresh optical depth | 0 |
| 7 days plus 3 hours of full rain and 4,000 passes on the route pages | 158 above cutoff | 0 |

The six effects tests cover contact discontinuities, split-level ownership, weathering, rain and traffic, moisture and extinction, persistence, and storage caps. Five shared Gaussian kernel tests also run.
