//! One person's afternoon: every tool used once, always the same way. For pictures and for tests.
use super::{Camera, Input, Play, Tool};
use std::f32::consts::FRAC_PI_2;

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
    // a big ball down where the sand is damp, then a smaller one on top
    (1820, |p, _| {
        p.set_tool(Tool::Roller);
        let x = p.body.pos.x - 1.0;
        if let Some(at) = super::roll::damp_spot(&p.st, x, 2.4) {
            // stand a little up the beach from the line, facing along it
            p.stand(at.x - 0.6, at.z, -FRAC_PI_2);
        }
        p.you.pitch = -0.7;
    }),
    (1830, |_, i| i.scoop = true),
    (1840, |p, i| {
        i.scoop = false;
        i.walk[0] = 1.0;
        p.camera = Camera::Third;
    }),
    (2040, |_, i| i.walk[0] = 0.0),
    (2050, |_, i| i.fire = true),
    (2060, |p, i| {
        i.fire = false;
        // the next one starts two metres back along the same damp line
        if let Some(b) = p.rolling.last {
            let at = super::roll::damp_spot(&p.st, b.x - 2.4, 1.0).unwrap_or(b);
            p.stand(at.x - 0.6, at.z, -FRAC_PI_2);
        }
        p.you.pitch = -0.8;
    }),
    (2080, |_, i| i.scoop = true),
    (2090, |_, i| {
        i.scoop = false;
        i.walk[0] = 1.0;
    }),
    (2200, |p, i| {
        i.walk[0] = 0.0;
        // turn to the first ball and look at its top
        if let Some(b) = p.rolling.last {
            let d = b - p.eye.0;
            p.you.yaw = (-d.x).atan2(-d.z);
            p.you.pitch = (d.y + p.rolling.r.r * 0.3).atan2(d.x.hypot(d.z));
        }
    }),
    (2210, |_, i| i.fire = true),
    (2220, |p, i| {
        i.fire = false;
        // step back to look at the sand man
        if let Some(b) = p.rolling.last {
            p.stand(b.x - 1.6, b.z + 0.7, (-1.6f32).atan2(0.7) + 0.5);
            p.you.pitch = -0.5;
        }
        p.camera = Camera::Third;
    }),
    // the big shovel on damp sand: a load thrown, a load laid as a block
    (2310, |p, _| {
        p.set_tool(Tool::Shovel);
        if let Some(at) = super::roll::damp_spot(&p.st, p.body.pos.x + 4.0, 1.0) {
            p.stand(at.x - 0.6, at.z, -FRAC_PI_2);
        }
        (p.you.pitch, p.camera) = (-0.85, Camera::First);
    }),
    (2330, |_, i| i.fire = true),
    (2335, |_, i| i.fire = false),
    (2400, |_, i| i.fire = true),
    (2405, |_, i| i.fire = false),
    (2470, |p, i| {
        p.you.yaw += 0.6;
        i.fire = true;
    }),
    (2475, |_, i| i.fire = false),
    (2540, |p, i| {
        p.you.yaw += 0.6;
        i.scoop = true;
    }),
    (2545, |_, i| i.scoop = false),
    // a fort further up: the first course by hand, the rest skipped, then the last two
    (2620, |p, _| {
        p.set_tool(Tool::Fort);
        p.stand(4.0, 4.6, 0.0);
        p.you.pitch = -0.25;
    }),
    (2630, |_, i| i.fire = true),
    (2635, |_, i| i.fire = false),
    (2640, |_, i| i.fire = true),
    (2880, |p, _| {
        if let Some(g) = &mut p.fort.g {
            g.placed = g.blocks.len() - 2;
        }
    }),
    (3000, |p, i| {
        i.fire = false;
        p.set_tool(Tool::Hands);
        p.stand(6.6, 5.2, 0.85);
        p.you.pitch = -0.15;
    }),
];
/// Moments worth a picture.
pub const SHOTS: [(u32, &str); 22] = [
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
    (1990, "rolling"),
    (2055, "ball set"),
    (2180, "second ball"),
    (2280, "sand man"),
    (2385, "shovel"),
    (2432, "heaved"),
    (2600, "block"),
    (2860, "fort"),
    (3030, "fort done"),
];
pub const LAST: u32 = 3040;
/// Do what belongs to frame `n`, before that frame.
pub fn cue(n: u32, p: &mut Play, i: &mut Input) {
    (i.jump, i.pack, i.put, i.arch) = (false, false, false, false);
    for (_, f) in CUES.iter().filter(|c| c.0 == n) {
        f(p, i);
    }
}
