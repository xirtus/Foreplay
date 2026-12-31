// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The locks of src/fur.rs from near: each is a bundle of single hairs that end one by one.
struct FurLock {
    open: f32,  // below 0 there is no hair here
    side: f32,  // which side of its hair is seen, -1 .. 1
    shade: f32,
};
fn fur_luck(a: f32) -> f32 { return fract(sin(a * 12.9898 + 4.1) * 43758.547); }
// `across` -1 .. 1 and `along` 0 .. 1 as the lock's corners have them, `seen` how much of `across` a pixel covers,
// `wet` 0 .. 1: wet hairs cling together
fn fur_lock(across: f32, along: f32, luck: f32, wet: f32, seen: f32) -> FurLock {
    let w = clamp(wet, 0.0, 1.0);
    let edge = min(1.0, (1.0 - along) / 0.283); let x = across / max(edge, 1e-3);
    let many = 4.0 + floor(luck * 4.0); let bent = x + mix(0.16, 0.06, w) * sin(along * 5.0 + luck * 6.3) * (1.0 - abs(x));
    let q = (bent * 0.5 + 0.5) * many; let i = clamp(floor(q), 0.0, many - 1.0); let c = q - i - 0.5;
    let own = fur_luck(i + 17.0 * luck); let ends = 0.58 + 0.42 * own;
    // far away the bundle is one pointed shape
    let far = smoothstep(0.08, 0.24, seen / max(edge, 0.1));
    let t = clamp(along / ends, 0.0, 1.0); let half = mix(0.52, 0.60, w) * sqrt(max(1.0 - t * t * t, 0.0));
    let open = mix(half - abs(c), 1.0, far);
    return FurLock(open, clamp(c / max(half, 0.05), -1.0, 1.0) * (1.0 - far), mix((0.72 + 0.56 * own) * (1.0 - 0.45 * c * c * 4.0), 0.92, far));
}
