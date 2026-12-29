# Fernbank foot contacts

The Fernbank player advances one gait phase at 120 Hz. Its mounted actor
samples that phase for playback. [The stance solver](../../crates/foreplay-player/src/hyper_support.rs)
also supplies the bind-space heel and toe probes for walk, run, backward and
lateral motion. On actor setup, each available loop is sampled 32 times with
root motion removed. These cached offsets require no GPU readback.

The mounted walk loops span different numbers of strides. The strongest
harmonic of left minus right foot lift estimates the number of strides
(one through six) and the phase of left-foot swing. Timing uses duration
per stride. The walk and run poses map that common stride clock into their
own loop times, as do directional clips. A pause, focus loss or warp clears
pending touchdown edges while preserving the gait phase.

[Steps](../../crates/foreplay-player/src/fernbank_footsteps.rs) arms a foot
after 30 mm of lift and fires when it returns within 22 mm of that shoe's
lowest point in the cycle. Successive hits alternate with a 90 ms minimum
gap. The thresholds are tuning choices. Unusable curves fall back to the previous 0.92 m cadence and 0.11 m lateral offset.
The effective floor under the shoe must be within the existing solver's
0.235 m reach. Slides, riding, vehicles and active sports suppress footfalls.

The foot samples its own water surface and ground elevation. Sound, marks,
step splashes and energetic surface bursts consume that event. Body drag,
water entry and continuous wake still follow the capsule. The surface label
uses the existing Fernbank elevation, nearby slope and rain heuristics.
The modal step uses actual speed. Foliage and wood use dedicated audio
materials. Wet ground uses the wet asphalt proxy, dry sand uses stone and
a splash uses the matching contact intensity. The independent 0.88 m
sample timer remains active only outside Fernbank.

A directional role change blends the previous shoe offsets into the new
curve with the mounted player's default 120 ms smoothstep. Stopping clears
pending strikes. After airborne motion, the first 90 ms are reserved for
the separate landing transient. The soundscape bridge processes 200 frames
per block, giving two complete blocks per tick when rendering offline at
48 kHz. Device buffering can still add delay.

The curves describe cyclic motion before start/stop overlays and final IK. They do not measure the last rendered mesh. This applies to the
Fernbank player path in `hyper_view`. Separate island executables, Powder,
Rainline and Hyper playback keep their own behavior.

From the repository root, run the standalone contact checks with

```sh
rustc --edition=2024 --test crates/foreplay-player/src/fernbank_micro_realism.rs -o /tmp/fernbank-foot-tests
/tmp/fernbank-foot-tests
```

The synthetic 120 Hz fixture spans 15 strides and expects 30 alternating
touchdowns. Another fixture crosses a shoreline while the capsule stays dry.
