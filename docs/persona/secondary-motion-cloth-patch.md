# Reciprocal contact on a dynamic garment patch

The test-only fixture couples one four-point tissue cage to a four-vertex garment patch. The patch uses two triangles with two driven boundary vertices and two free vertices. A compression driver moves the boundary 20 mm toward the cage, holds the position, and releases it. Tissue and garment edges supply shape restoration. The two arrays have separate masses and movement. One compliant XPBD constraint applies reciprocal normal corrections to the barycentric tissue sample and cloth triangle.

Each 240 Hz step projects three tissue probes onto the posed garment patch, finds the closest eligible triangle, then holds its normal and barycentrics for eight iterations. Shared diagonal ties use the lower triangle index. A 0.1 mm edge band admits nearby outer-edge samples and rejects points farther outside the patch. Terminal diagnostics sample all eligible triangles. [Patch fixture](../../crates/foreplay-persona/src/secondary_motion/contact/cloth_experiment/patch.rs) · [Barycentric constraint](../../crates/foreplay-persona/src/secondary_motion/contact/cloth_experiment.rs)

| Measurement | Result |
| --- | --- |
| Initial, lowest, and final measured gaps | 8.000001 mm, 1.999151 mm, 8.000339 mm |
| Lowest gap during the 120-step dwell | 1.999151 mm against a 2 mm requested margin |
| Lowest gap with contact disabled | −12.157202 mm |
| Peak inward motion of the tracked tissue point during dwell | 1.6225 mm |
| Peak lift of the tracked garment vertex versus contact-disabled control | 8.3969 mm |
| Minimum cage signed-volume ratio | 0.97467 |
| Positive contact samples on the first and second face | 241 and 264 |
| Apple M5 optimized step, p50 and p95 | 1.92 µs and 2.88 µs |

The 600-step test verifies separation after release and stable orientation of the garment triangles and tissue cage. The timing covers prediction, contact discovery, and eight solve iterations. Measurements cover three probes on the synthetic patch. Foreplay Player continues to use the kinematic collider path. Moving this experiment into playback requires persistent manifold pairing, discovery under folds and crossings, material setup and cloth mesh ownership, and full render-surface clearance checks.

Run the test from the Foreplay checkout.

```sh
cargo test --locked --offline -p foreplay-persona --lib secondary_motion_contact_patch -- --nocapture
```

The measurements above come from this optimized direct Rust gate, using the cached `bevy_math` dependency in the tested checkout. All four tests in the experiment passed, including the centroid, shared diagonal, and outer-edge coverage test.

```sh
rustc --edition 2024 -C opt-level=3 --test -L dependency=target/debug/deps \
  --extern bevy_math=target/debug/deps/libbevy_math-3ce440a5f92ebbb3.rlib \
  crates/foreplay-persona/src/secondary_motion/contact/cloth_experiment.rs \
  -o /tmp/foreplay-cloth-patch-tests
/tmp/foreplay-cloth-patch-tests --nocapture
```
