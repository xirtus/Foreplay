//! One person's afternoon: every tool used once, always the same way. For pictures and for tests.
use super::{Camera, Input, Play, Tool};

/// When something changes, in frames of a sixtieth, and what.
type Cue = (u32, fn(&mut Play, &mut Input));
const CUES: &[Cue] = &[
    (0, |p, _| p.you.pitch = -0.75),
    (30, |_, i| i.scoop = true),
    (70, |_, i| i.scoop = false),
    (140, |_, i| i.pack = true),
    (200, |p, _| p.you.pitch = -0.25),
    (210, |_, i| i.fire = true),
    (245, |_, i| i.fire = false),
    (300, |p, _| {
        p.set_tool(Tool::Spade);
        (p.you.yaw, p.you.pitch) = (0.9, -0.85);
    }),
    (330, |_, i| i.fire = true),
    (335, |_, i| i.fire = false),
    (420, |_, i| i.fire = true),
    (425, |_, i| i.fire = false),
    (500, |p, _| {
        p.set_tool(Tool::Bucket);
        (p.you.yaw, p.you.pitch) = (0.0, -0.95);
    }),
    (510, |_, i| i.scoop = true),
    (640, |_, i| i.scoop = false),
    (650, |p, _| p.you.yaw = -0.7),
    (680, |_, i| i.fire = true),
    (685, |_, i| i.fire = false),
    // down to where the beach shines
    (900, |p, i| {
        (p.you.yaw, p.you.pitch) = (0.5, -0.3);
        i.walk[0] = 1.0;
    }),
    (1040, |p, i| {
        i.walk[0] = 0.0;
        p.set_tool(Tool::Drip);
        p.you.pitch = -0.95;
    }),
    (1060, |_, i| i.scoop = true),
    (1120, |_, i| i.scoop = false),
    (1160, |p, i| {
        p.you.yaw = 0.75;
        i.fire = true;
    }),
    (1420, |_, i| i.fire = false),
    (1470, |p, i| {
        p.set_tool(Tool::Hands);
        p.camera = Camera::Third;
        (p.you.yaw, p.you.pitch) = (3.6, -0.3);
        i.walk[0] = 1.0;
        i.run = true;
    }),
    (1530, |_, i| i.jump = true),
    (1600, |p, i| {
        *i = Input::default();
        p.camera = Camera::Orbit;
    }),
    (1680, |p, _| {
        p.camera = Camera::First;
        p.you.pitch = -0.8;
    }),
    (1700, |_, i| i.smooth = true),
    (1800, |_, i| i.smooth = false),
];
/// Moments worth a picture.
pub const SHOTS: [(u32, &str); 13] = [
    (90, "scooped"),
    (190, "packed"),
    (262, "thrown"),
    (375, "spade"),
    (450, "tossed"),
    (590, "filling"),
    (740, "turning"),
    (860, "tower"),
    (1110, "soaked"),
    (1400, "dripping"),
    (1535, "third"),
    (1660, "orbit"),
    (1780, "smoothing"),
];
pub const LAST: u32 = 1830;
/// Do what belongs to frame `n`, before that frame.
pub fn cue(n: u32, p: &mut Play, i: &mut Input) {
    (i.jump, i.pack, i.put, i.arch) = (false, false, false, false);
    for (_, f) in CUES.iter().filter(|c| c.0 == n) {
        f(p, i);
    }
}
