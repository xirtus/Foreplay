//! What soccer, hacky sack and ice hockey are played with, as models: balls,
//! sticks, skates, goals and the ice itself. The game draws them as
//! [`crate::mesh::Mesh`]es; `examples/sports_stills.rs` photographs the same shapes.
//!
//! Each thing lies in the axes that [`foreplay_motion`] moves it by.
use super::things::{Build, Stuff, noise, rough};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::ball::{Goal, Make};
use foreplay_motion::hockey::Stick;
use foreplay_motion::ice::{BLADE, Runners};
use std::f32::consts::{PI, TAU};

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const fn solid(rough: f32, coat: f32) -> Stuff {
    Stuff::Solid { rough, coat }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn soft(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A globe of `rows` by twice as many points; `look` gives place and colour
/// for each direction.
fn globe(s: &mut impl Build, rows: usize, stuff: Stuff, look: impl Fn(Vec3) -> (Vec3, Vec3)) {
    let cols = 2 * rows;
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (a, b) = ((i / cols) as f32 / (rows - 1) as f32 * PI, (i % cols) as f32 / cols as f32 * TAU);
            look(v(a.sin() * b.sin(), a.cos(), a.sin() * b.cos()))
        })
        .collect();
    s.painted(rows, cols, true, &all, stuff);
}

/// Middles of the 12 five-sided and 20 six-sided panels of a sewn ball, each
/// with how far its flat is from the middle.
fn panels() -> Vec<(Vec3, f32)> {
    let g = 0.5 * (1.0 + 5f32.sqrt());
    let signs = [1.0f32, -1.0];
    let mut five = vec![];
    for a in signs {
        for b in signs {
            five.extend([v(0.0, a, b * g), v(a, b * g, 0.0), v(b * g, 0.0, a)]);
        }
    }
    let mut six = vec![];
    for a in signs {
        for b in signs {
            six.extend([v(0.0, a * g, b / g), v(a / g, 0.0, b * g), v(a * g, b / g, 0.0)]);
            six.extend(signs.map(|c| v(a, b, c)));
        }
    }
    let with = |far: f32| move |d: Vec3| (d.normalize(), far);
    five.into_iter().map(with(2.3274)).chain(six.into_iter().map(with(2.2673))).collect()
}

/// A ball of 32 panels, scuffed and grass-stained.
pub fn soccer_ball(s: &mut impl Build, rows: usize) {
    let r = Make::SOCCER.radius;
    let panels = panels();
    globe(s, rows, solid(0.35, 0.5), |d| {
        let (mut best, mut next) = ((-1.0f32, 0), -1.0f32);
        for (i, (c, far)) in panels.iter().enumerate() {
            let q = d.dot(*c) * 2.4 / far;
            if q > best.0 {
                (next, best) = (best.0, (q, i));
            } else if q > next {
                next = q;
            }
        }
        let seam = (best.0 - next) * r;
        let deep = (1.0 - (seam / 0.0021).powi(2)).clamp(0.0, 1.0);
        // Each panel swells a little between its seams.
        let swell = 0.0011 * soft(0.0, 0.012, seam);
        let grain = noise(d * 150.0) - 0.5;
        let c = if best.1 < 12 { v(0.018, 0.018, 0.021) } else { v(0.72, 0.71, 0.67) };
        let dirt = soft(0.50, 0.85, noise(d * 4.0 + 3.0) + 0.35 * rough(d * 14.0));
        let c = c.lerp(v(0.16, 0.17, 0.07), 0.42 * dirt) * (0.95 + 0.10 * grain);
        (d * (r - 0.0011 - 0.0015 * deep + swell + 0.00012 * grain), c.lerp(v(0.05, 0.05, 0.045), 0.75 * deep))
    });
}

/// A suede bag of eight panels, sagging round its filling.
pub fn footbag(s: &mut impl Build, rows: usize) {
    let r = Make::FOOTBAG.radius;
    globe(s, rows, solid(0.95, 0.2), |d| {
        let seam = d.x.abs().min(d.y.abs()).min(d.z.abs()) * r;
        let deep = (1.0 - (seam / 0.0016).powi(2)).clamp(0.0, 1.0);
        let stitch = 0.5 + 0.5 * ((d.x + d.y + d.z) * 46.0).sin();
        let lumps = noise(d * 9.0) - 0.5;
        let own = usize::from(d.x > 0.0) + usize::from(d.y > 0.0) + usize::from(d.z > 0.0);
        let c = if own % 2 == 0 { v(0.46, 0.055, 0.030) } else { v(0.055, 0.115, 0.24) };
        let nap = 0.78 + 0.44 * noise(d * 38.0);
        let at = d * v(1.03, 0.94, 1.03) * (r * (1.0 + 0.07 * lumps) - 0.0014 * deep);
        (at, (c * nap).lerp(v(0.55, 0.50, 0.38), 0.75 * deep * stitch))
    });
}

/// Black rubber, scarred by sticks and ice, with snow in its knurl.
pub fn puck(s: &mut impl Build) {
    let (r, h) = (Make::PUCK.radius, Make::PUCK_HIGH);
    let e = 0.0022;
    // From the middle of the top round to the middle below.
    let side: Vec<(f32, f32)> = vec![(0.0, h), (r * 0.5, h), (r - e, h), (r - 0.3 * e, h - 0.3 * e), (r, h - e), (r, 0.5 * h), (r, 0.0), (r, -0.5 * h), (r, e - h), (r - 0.3 * e, 0.3 * e - h), (r - e, -h), (r * 0.5, -h), (0.0, -h)];
    let cols = 96;
    let all: Vec<_> = (0..side.len() * cols)
        .map(|i| {
            let (q, y) = side[i / cols];
            let a = (i % cols) as f32 / cols as f32 * TAU;
            let rim = q > r - 1e-5;
            let knurl = if rim && y.abs() < h - 1.5 * e { 0.0005 * (i % 2) as f32 } else { 0.0 };
            let p = v(a.sin() * (q - knurl), y, a.cos() * (q - knurl));
            let scar = soft(0.62, 0.80, noise(p * v(260.0, 90.0, 260.0)));
            (p, v(0.016, 0.016, 0.017).lerp(v(0.30, 0.32, 0.34), 0.35 * scar))
        })
        .collect();
    s.painted(side.len(), cols, true, &all, solid(0.6, 0.6));
}

/// A stick for somebody `size` times 1.75 m whose lower hand is `low`, as
/// [`Stick::frame`] places it.
pub fn stick(s: &mut impl Build, size: f32, low: usize) {
    let long = Stick::long(size);
    let forehand = if low == 1 { 1.0 } else { -1.0 };
    let toe = v(0.0, Stick::LIE, (1.0 - Stick::LIE * Stick::LIE).sqrt());
    let over = v(0.0, toe.z, -toe.y);
    let (wood, tape) = (v(0.42, 0.25, 0.115), v(0.022, 0.021, 0.021));
    // The shaft: a rounded bar, wrapped where the upper hand is.
    let (rows, cols) = (150, 28);
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (row, a) = (i / cols, (i % cols) as f32 / cols as f32 * TAU);
            let y = mix(0.055, long, row as f32 / (rows - 1) as f32);
            let wrapped = y > long - 0.17;
            let knob = soft(long - 0.030, long - 0.020, y);
            let turn = ((y - long) / 0.019 + a / TAU).rem_euclid(1.0);
            let more = if wrapped { 0.0011 + 0.0009 * soft(0.75, 1.0, turn) + 0.0045 * knob } else { 0.0 };
            let (hx, hz) = (0.0098 + more, 0.0142 + more);
            // Rounded like a bar, not like a pipe.
            let k = (a.cos().abs().powi(6) / hx.powi(6) + a.sin().abs().powi(6) / hz.powi(6)).powf(-1.0 / 6.0);
            let shut = if row == 0 || row == rows - 1 { 0.0 } else { 1.0 };
            let bow = 0.0025 * (y * 2.3).sin();
            let p = v(a.cos() * k * shut + bow, y, a.sin() * k * shut);
            let grain = 0.72 + 0.35 * noise(v(p.x * 260.0, y * 7.0, p.z * 260.0)) + 0.12 * rough(v(a, y * 3.0, 0.0));
            // Two painted bands, worn where the lower hand slides.
            let band = (0.40..0.60).contains(&(y / long)) && !(0.47..0.53).contains(&(y / long));
            let worn = soft(0.45, 0.75, noise(p * v(90.0, 26.0, 90.0)));
            let c = if band { v(0.30, 0.020, 0.018).lerp(wood * grain, 0.65 * worn) } else { wood * grain };
            let c = if wrapped { v(0.62, 0.60, 0.55) * (0.72 + 0.3 * noise(p * 60.0)) } else { c };
            (p, c)
        })
        .collect();
    s.painted(rows, cols, true, &all, solid(0.45, 0.6));
    // The blade grows out of the shaft, curves to the forehand and is taped.
    let (rows, cols) = (90, 30);
    let whole = 2.0 * Stick::HALF + 0.012;
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / cols as f32 * TAU);
            let z = whole * u;
            let high = 0.066 * (1.0 - 0.10 * u);
            // The toe is round.
            let end = (1.0 - ((u - 0.90) / 0.10).max(0.0).powi(2)).max(0.0).sqrt();
            let rocker = 0.006 * (2.0 * u - 1.0).powi(2);
            let taped = u > 0.12 && u < 0.93;
            let wrap = (u * whole / 0.021 + 0.12 * a.sin()).rem_euclid(1.0);
            let thick = 0.5 * Stick::THICK * (1.15 - 0.40 * u) * 0.72 + if taped { 0.0005 + 0.0005 * soft(0.8, 1.0, wrap) } else { 0.0 };
            let shut = if i / cols == 0 || i / cols == rows - 1 { 0.0 } else { 1.0 };
            let (c, d) = (a.cos(), a.sin());
            let flat = |x: f32| x.signum() * x.abs().powf(0.45);
            let up = rocker + 0.5 * high + 0.5 * high * end * flat(d) * shut;
            let curve = forehand * 0.030 * soft(0.20, 1.15, u) * 1.6;
            let x = curve + thick * flat(c) * shut * (0.55 + 0.45 * (1.0 - d.abs().powi(4)));
            let p = Vec3::X * x + toe * z + over * up;
            let grain = 0.72 + 0.35 * noise(v(x * 260.0, up * 200.0, z * 9.0));
            let snow = soft(0.55, 0.8, noise(p * 70.0) + 0.25 * (1.0 - up / high));
            let c = if taped { tape.lerp(v(0.55, 0.57, 0.60), 0.45 * snow) * (0.8 + 0.4 * noise(p * 240.0)) } else { wood * grain };
            (p, c)
        })
        .collect();
    s.painted(rows, cols, true, &all, solid(0.75, 0.35));
    // The heel, where shaft and blade are one piece.
    let (rows, cols) = (16, 28);
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / cols as f32 * TAU);
            let from = toe * 0.030 + over * 0.036;
            let to = Vec3::Y * 0.085;
            let mid = from.lerp(to, u) + (Vec3::Y - toe) * (0.006 * (u * PI).sin());
            let ahead = over.lerp(Vec3::Z, 0.5 * u).normalize();
            let wide = mix(0.031, 0.0146, soft(0.0, 0.9, u));
            let k = (a.cos().abs().powi(5) / 0.0099f32.min(0.0060 + 0.006 * u).powi(5) + a.sin().abs().powi(5) / wide.powi(5)).powf(-0.2);
            let p = mid + (Vec3::X * a.cos() + ahead * a.sin()) * k * if i / cols == 0 || i / cols == rows - 1 { 0.0 } else { 1.0 };
            (p, wood * (0.72 + 0.35 * noise(p * v(260.0, 30.0, 200.0))))
        })
        .collect();
    s.painted(rows, cols, true, &all, solid(0.45, 0.6));
}

/// The holder and the steel under the boot of a skate, for somebody `size`
/// times 1.75 m, as [`foreplay_motion::ice::Edge::frame`] places them.
pub fn runner(s: &mut impl Build, size: f32) {
    let (back, front) = (-0.088 * size, 0.168 * size);
    let white = v(0.60, 0.60, 0.58);
    let sole = BLADE - 0.006;
    let line = |u: f32| mix(back, front, u);
    // Steel: hollow ground, with a rocker, both ends swept up.
    let (rows, cols) = (80, 14);
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / cols as f32 * TAU);
            let q = 2.0 * u - 1.0;
            let low = 0.0016 * q * q + 0.014 * (q.abs() - 0.86).max(0.0).powi(2) / 0.0196;
            let top = 0.024;
            let shut = if i / cols == 0 || i / cols == rows - 1 { 0.0 } else { 1.0 };
            let (c, d) = (a.cos().signum() * a.cos().abs().powf(0.4), a.sin().signum() * a.sin().abs().powf(0.4));
            let half = 0.5 * (top - low).max(0.001);
            let p = v(0.00185 * c * shut, low + half + half * d * shut, line(u));
            (p, v(0.56, 0.57, 0.59) * (0.86 + 0.22 * noise(p * v(10.0, 900.0, 60.0))))
        })
        .collect();
    s.painted(rows, cols, true, &all, Stuff::Metal { rough: 0.16 });
    // The holder: a rail over the steel, and two towers up to the sole.
    let rail: Vec<_> = (0..60 * 20)
        .map(|i| {
            let (u, a) = ((i / 20) as f32 / 59.0, (i % 20) as f32 / 20.0 * TAU);
            let q = 2.0 * u - 1.0;
            let shut = if i / 20 == 0 || i / 20 == 59 { 0.0 } else { 1.0 };
            let up = 0.0245 + 0.006 * (q.abs() - 0.8).max(0.0) / 0.2;
            let p = v(0.0052 * a.cos() * shut, up + 0.0082 * a.sin() * shut, line(mix(0.035, 0.965, u)));
            (p, white * (0.80 + 0.25 * noise(p * 120.0)))
        })
        .collect();
    s.painted(60, 20, true, &rail, solid(0.38, 0.8));
    for (at, deep, wide) in [(0.17, 0.034, 0.024), (0.76, 0.044, 0.032)] {
        let all: Vec<_> = (0..18 * 32)
            .map(|i| {
                let (u, a) = ((i / 32) as f32 / 17.0, (i % 32) as f32 / 32.0 * TAU);
                // Narrow at the rail, and spread out under the sole.
                let open = soft(0.15, 1.0, u);
                let (x, z) = (mix(0.0052, wide * size, open.powf(1.6)), mix(deep * 0.62, deep, open) * size);
                let shut = if i / 32 == 0 || i / 32 == 17 { 0.0 } else { 1.0 };
                let n = |c: f32| c.signum() * c.abs().powf(0.7);
                let p = v(x * n(a.cos()) * shut, mix(0.022, sole, u), line(at) + z * n(a.sin()) * shut);
                (p, white * (0.78 + 0.28 * noise(p * 90.0)))
            })
            .collect();
        s.painted(18, 32, true, &all, solid(0.38, 0.8));
    }
}

/// A thing turned on a lathe round X, through the middle `at`: `line` is its
/// outline as (along X, out from the axle), with a colour.
fn turned(s: &mut impl Build, at: Vec3, cols: usize, line: &[(f32, f32, Vec3)], stuff: Stuff) {
    let all: Vec<_> = line
        .iter()
        .flat_map(|(x, r, c)| {
            (0..cols).map(move |k| {
                let a = k as f32 / cols as f32 * TAU;
                let p = v(*x, r * a.cos(), r * a.sin());
                // Street dust, in the grain of rolling.
                (at + p, *c * (0.86 + 0.22 * noise(p * v(500.0, 60.0, 60.0))))
            })
        })
        .collect();
    s.painted(line.len(), cols, true, &all, stuff);
}

/// A box with soft edges from `lo` to `hi`, narrower by `slim` at the bottom.
fn block(s: &mut impl Build, lo: Vec3, hi: Vec3, slim: Vec2, c: Vec3, stuff: Stuff) {
    let (rows, cols) = (16, 40);
    let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / cols as f32 * TAU);
            let n = |c: f32| c.signum() * c.abs().powf(0.24);
            let up = -(u * PI).cos();
            let shut = (1.0 - up.powi(8)).max(0.0).powf(0.2) * if i / cols == 0 || i / cols == rows - 1 { 0.0 } else { 1.0 };
            let less = Vec2::ONE - slim * (0.5 - 0.5 * up);
            let p = mid + v(half.x * n(a.cos()) * shut * less.x, half.y * n(up), half.z * n(a.sin()) * shut * less.y);
            (p, c * (0.88 + 0.18 * noise(p * v(60.0, 260.0, 60.0))))
        })
        .collect();
    s.painted(rows, cols, true, &all, stuff);
}

/// One wheel of urethane round a hub, `r` high and `wide`, on bearings.
fn wheel(s: &mut impl Build, at: Vec3, r: f32, wide: f32, round: f32, c: Vec3) {
    let w = 0.5 * wide;
    let hub = r * 0.56;
    let mut line = vec![(-0.80 * w, hub, c * 0.8)];
    // The tread: round for a row of wheels, flat for two and two.
    line.extend((0..=22).map(|i| {
        let a = (i as f32 / 22.0 - 0.5) * PI;
        let (x, y) = (a.sin(), a.cos());
        let x = x.signum() * x.abs().powf(1.0 - 0.3 * (1.0 - round));
        let worn = 1.0 - 0.35 * y.powi(6);
        (w * x, r - (r - hub) * 0.55 * round * (1.0 - y) - 0.10 * r * (1.0 - round) * x.abs().powi(8), c * worn)
    }));
    line.push((0.80 * w, hub, c * 0.8));
    turned(s, at, 72, &line, solid(0.34, 0.7));
    let grey = v(0.52, 0.52, 0.50);
    let steel = v(0.50, 0.51, 0.53);
    turned(s, at, 48, &[(-0.76 * w, 0.0, grey), (-0.76 * w, 0.33 * r, grey * 0.5), (-0.80 * w, 0.36 * r, grey), (-0.66 * w, 0.48 * r, grey * 0.8), (-0.82 * w, hub * 1.01, grey), (0.82 * w, hub * 1.01, grey), (0.66 * w, 0.48 * r, grey * 0.8), (0.80 * w, 0.36 * r, grey), (0.76 * w, 0.33 * r, grey * 0.5), (0.76 * w, 0.0, grey)], solid(0.4, 0.6));
    let nut = 0.0042;
    turned(s, at, 6, &[(-w - 0.004, 0.0, steel), (-w - 0.004, nut, steel), (w + 0.004, nut, steel), (w + 0.004, 0.0, steel)], Stuff::Metal { rough: 0.30 });
}

/// What is under the boot, whatever it is: see [`runner`]. `c` is the colour
/// of the wheels.
pub fn under(s: &mut impl Build, size: f32, on: Runners, c: Vec3) {
    let sole = on.stand() - 0.006;
    let (alloy, dark) = (v(0.42, 0.43, 0.45), v(0.035, 0.036, 0.040));
    match on {
        Runners::Blades => runner(s, size),
        Runners::Inline => {
            // Four in a row, 74 mm high.
            let r = 0.037;
            let at = [-1.5f32, -0.5, 0.5, 1.5].map(|k| v(0.0, r, 0.040 * size + 0.079 * k));
            for w in at {
                wheel(s, w, r, 0.024, 1.0, c);
            }
            let (back, front) = (at[0].z - 0.010, at[3].z + 0.010);
            for side in [1.0f32, -1.0] {
                // A cheek of the frame: deep between the wheels, cut out over them.
                let (rows, cols) = (56, 14);
                let all: Vec<_> = (0..rows * cols)
                    .map(|i| {
                        let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / cols as f32 * TAU);
                        let z = mix(back, front, u);
                        let axle = at.iter().map(|w| (z - w.z).abs()).fold(1.0, f32::min);
                        let low = r - 0.008 + 0.014 * soft(0.012, 0.036, axle);
                        let ends = ((u - 0.5).abs() * 2.0).powi(6);
                        let high = mix(sole - 0.010, r + 0.010, ends);
                        let shut = if i / cols == 0 || i / cols == rows - 1 { 0.0 } else { 1.0 };
                        let n = |c: f32| c.signum() * c.abs().powf(0.5);
                        let y = mix(low, high, 0.5 + 0.5 * n(a.sin()) * shut);
                        // It leans out up to the sole.
                        let x = side * (0.0165 + 0.010 * soft(r + 0.012, sole, y)) + 0.0014 * n(a.cos()) * shut;
                        (v(x, y, z), alloy * (0.82 + 0.25 * noise(v(x, y, z) * v(30.0, 500.0, 30.0))))
                    })
                    .collect();
                s.painted(rows, cols, true, &all, Stuff::Metal { rough: 0.34 });
            }
            for (z, long) in [(-0.045, 0.034), (0.112, 0.040)] {
                block(s, v(-0.030 * size, sole - 0.014, (z - long) * size), v(0.030 * size, sole, (z + long) * size), Vec2::new(0.1, 0.1), alloy * 0.9, Stuff::Metal { rough: 0.38 });
            }
        }
        Runners::Quads => {
            // Two and two, 62 mm high, on trucks that steer as they lean.
            let r = 0.031;
            let plate = sole - 0.011;
            block(s, v(-0.021, plate, -0.082 * size), v(0.021, sole, 0.150 * size), Vec2::ZERO, dark, solid(0.45, 0.6));
            for z in [-0.045f32, 0.115].map(|z| z * size) {
                for side in [1.0, -1.0] {
                    wheel(s, v(0.044 * side, r, z), r, 0.032, 0.0, c);
                }
                turned(s, v(0.0, r, z), 20, &[(-0.030, 0.0, alloy), (-0.030, 0.0075, alloy), (-0.012, 0.0105, alloy), (0.012, 0.0105, alloy), (0.030, 0.0075, alloy), (0.030, 0.0, alloy)], Stuff::Metal { rough: 0.36 });
                block(s, v(-0.011, r, z - 0.013), v(0.011, plate + 0.002, z + 0.013), Vec2::new(-0.4, -0.3), alloy, Stuff::Metal { rough: 0.36 });
                // The cushion of the truck.
                block(s, v(-0.012, 0.5 * (r + plate) - 0.006, z - 0.016), v(0.012, 0.5 * (r + plate) + 0.006, z + 0.016), Vec2::ZERO, c, solid(0.4, 0.5));
            }
            // The stopper under the toes, on a slant.
            let first = v(0.0, plate - 0.016, 0.158 * size);
            block(s, first - v(0.019, 0.014, 0.014), first + v(0.019, 0.016, 0.014), Vec2::new(-0.25, -0.25), c, solid(0.6, 0.3));
            block(s, v(-0.008, plate - 0.004, 0.130 * size), v(0.008, sole - 0.002, 0.166 * size), Vec2::ZERO, dark, solid(0.45, 0.5));
        }
    }
}

/// A cord along points, thin enough to need few sides.
fn cord(s: &mut impl Build, way: &[Vec3], r: f32, c: Vec3, stuff: Stuff) {
    let n = way.len();
    let ahead = |i: usize| (way[(i + 1).min(n - 1)] - way[i.saturating_sub(1)]).normalize_or(Vec3::Y);
    let side = ahead(0).any_orthonormal_vector();
    s.sheet(n, 5, true, c, stuff, |i, k| {
        let d = ahead(i);
        let x = side.reject_from_normalized(d).normalize_or(d.any_orthonormal_vector());
        let a = k as f32 / 5.0 * TAU;
        way[i] + (x * a.cos() + d.cross(x) * a.sin()) * r
    });
}

/// A pipe through points, its corners bent round by `r`.
fn bent(way: &[Vec3], r: f32) -> Vec<Vec3> {
    let mut out = vec![way[0]];
    for w in way.windows(3) {
        let (a, b) = ((w[0] - w[1]).normalize() * r, (w[2] - w[1]).normalize() * r);
        out.extend((0..=8).map(|k| k as f32 / 8.0).map(|t| w[1] + a * (1.0 - t).powi(2) + b * t * t));
    }
    out.push(way[way.len() - 1]);
    // Close enough that no stretch is a plain cylinder.
    let mut fine = vec![out[0]];
    for w in out.windows(2) {
        let n = (w[0].distance(w[1]) / 0.12).ceil().max(1.0) as usize;
        fine.extend((1..=n).map(|k| w[0].lerp(w[1], k as f32 / n as f32)));
    }
    fine.iter().map(|p| *p + (v(noise(*p * 1.7), noise(*p * 1.7 + 9.0), noise(*p * 1.7 + 18.0)) - 0.5) * 0.004).collect()
}

/// The frame and the net of a goal, seen as [`Goal::local`] sees it: left, up
/// and out. Hockey goals are red pipe, others white.
pub fn goal(s: &mut impl Build, g: &Goal, hockey: bool) {
    let (half, high, deep) = (0.5 * g.wide + g.post, g.high + g.post, g.deep);
    let paint = if hockey { v(0.42, 0.018, 0.016) } else { v(0.68, 0.68, 0.65) };
    let shell = solid(0.38, 0.7);
    let bend = if hockey { 0.10 } else { 0.05 };
    s.pipe(&bent(&[v(half, 0.0, 0.0), v(half, high, 0.0), v(-half, high, 0.0), v(-half, 0.0, 0.0)], bend), g.post, paint, shell);
    // The top shelf is shallower than the base.
    let shelf = if hockey { 0.52 * deep } else { 0.35 * deep };
    let thin = 0.6 * g.post;
    let back = if hockey { paint } else { v(0.55, 0.55, 0.53) };
    let base = if hockey { v(0.55, 0.55, 0.54) } else { back };
    s.pipe(&bent(&[v(half, thin, 0.0), v(0.92 * half, thin, -deep), v(-0.92 * half, thin, -deep), v(-half, thin, 0.0)], 0.28 * deep), thin, base, shell);
    for x in [1.0, -1.0] {
        s.pipe(&bent(&[v(x * half, high, 0.0), v(x * 0.96 * half, high - 0.01, -shelf), v(x * 0.92 * half, thin, -deep * 0.98)], 0.12), thin * 0.8, back, shell);
    }
    s.pipe(&bent(&[v(0.96 * half, high - 0.01, -shelf), v(-0.96 * half, high - 0.01, -shelf)], 0.1), thin * 0.8, back, shell);
    // The net: over the top, down the back, and both sides. It hangs.
    let mesh = if hockey { 0.052 } else { 0.11 };
    let (r, white) = (if hockey { 0.0013 } else { 0.0016 }, v(0.62, 0.62, 0.59));
    let slope = v(0.0, high, -shelf).distance(v(0.0, 0.0, -deep));
    let over = shelf + slope;
    let place = |x: f32, d: f32| {
        // `d` metres along the way from the bar to the ground.
        let p = if d < shelf { v(0.0, high, -d) } else { v(0.0, high, -shelf).lerp(v(0.0, 0.02, -deep), (d - shelf) / slope) };
        let u = d / over;
        let sag = (1.0 - x * x) * (u * PI).sin() * if hockey { 0.05 } else { 0.10 };
        let own = 0.014 * (noise(v(x * 9.0, d * 6.0, 1.0)) - 0.5);
        v(x * half * mix(1.0, 0.92, u), p.y - sag * f32::from(d < shelf) - 0.3 * sag, p.z - sag * f32::from(d >= shelf) + own)
    };
    let (nx, nd) = ((2.0 * half / mesh) as usize, (over / mesh) as usize);
    let step = |k: usize, n: usize| k as f32 / n as f32;
    let knots = 2 * nd.max(nx);
    for i in 0..=nx {
        let way: Vec<Vec3> = (0..=knots).map(|k| place(2.0 * step(i, nx) - 1.0, over * step(k, knots))).collect();
        cord(s, &way, r, white, solid(0.9, 0.2));
    }
    for i in 0..=nd {
        let way: Vec<Vec3> = (0..=knots).map(|k| place(2.0 * step(k, knots) - 1.0, over * step(i, nd))).collect();
        cord(s, &way, r, white, solid(0.9, 0.2));
    }
    for x in [1.0f32, -1.0] {
        // How far back the side reaches at a height.
        let far = |y: f32| mix(deep, shelf, (y / high).clamp(0.0, 1.0));
        let at = |y: f32, z: f32| v(x * (half * mix(1.0, 0.94, z / deep) + 0.03 * (y / high * PI).sin() * (z / far(y) * PI).sin()), y, -z);
        let ny = (high / mesh) as usize;
        for i in 0..=ny {
            let y = high * step(i, ny);
            let way: Vec<Vec3> = (0..=16).map(|k| at(y, far(y) * step(k, 16))).collect();
            cord(s, &way, r, white, solid(0.9, 0.2));
        }
        let nz = (deep / mesh) as usize;
        for i in 0..=nz {
            let z = deep * step(i, nz);
            // Up to where the frame is.
            let top = if z < shelf { high } else { high * (deep - z) / (deep - shelf).max(1e-3) };
            if top > 0.05 {
                let way: Vec<Vec3> = (0..=16).map(|k| at(top * step(k, 16), z.min(far(top * step(k, 16))))).collect();
                cord(s, &way, r, white, solid(0.9, 0.2));
            }
        }
    }
}

/// How much snow lies on a pond at `p`, 0 to 1: swept off by skates in the
/// middle, blown into the lee of the banks.
#[must_use]
pub fn dusting(p: Vec3, inside: f32) -> f32 {
    let drift = noise(p * 0.55 + 4.0) + 0.45 * rough(p * v(2.3, 0.0, 1.1)) + 0.25 * rough(p * 9.0);
    soft(0.55, 1.05, drift + 0.9 * (1.0 - soft(0.0, 1.6, inside)))
}

/// Ice from `lo` to `hi`, a point every `step` metres, `inside` telling how
/// far from the bank a place is: black ice with bubbles and pale cracks, cut
/// by blades, with snow on it.
pub fn ice(s: &mut impl Build, lo: Vec2, hi: Vec2, step: f32, inside: impl Fn(Vec3) -> f32) {
    let (cols, rows) = (((hi.x - lo.x) / step) as usize + 1, ((hi.y - lo.y) / step) as usize + 1);
    // Every cut is a wide round, as an edge leaves it.
    let cuts: Vec<(Vec2, f32, f32)> = (0..90)
        .map(|i| {
            let d = |k: f32| noise(v(i as f32 * 7.31, k, 2.5)) * 1.4 - 0.2;
            let r = 1.5 + 9.0 * d(3.0).abs();
            let on = Vec2::new(mix(lo.x, hi.x, d(1.0)), mix(lo.y, hi.y, d(2.0)));
            (on + Vec2::from_angle(d(4.0) * TAU) * r, r, 0.35 + 0.65 * d(5.0).clamp(0.0, 1.0))
        })
        .collect();
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let p = v(lo.x + (i % cols) as f32 * step, 0.0, lo.y + (i / cols) as f32 * step);
            let snow = dusting(p, inside(p));
            let cut = cuts.iter().fold(0.0f32, |m, (c, r, w)| {
                let off = (Vec2::new(p.x, p.z).distance(*c) - r).abs();
                let gone = soft(0.35, 0.65, noise(p * 0.8 + *w * 40.0));
                m.max(w * gone * (1.0 - off / (0.75 * step).max(0.0022)).max(0.0))
            });
            let crack = (rough(p * 0.55 + 2.0) + 0.22 * rough(p * 4.0)).abs();
            let crack = (1.0 - crack / 0.010).clamp(0.0, 1.0) * f32::from(noise(p * 0.3 + 7.0) > 0.42);
            let milk = soft(0.45, 0.95, noise(p * 1.3 + 11.0));
            let bubble = soft(0.80, 0.93, noise(p * 26.0)) * soft(0.5, 0.8, noise(p * 0.9 + 30.0));
            let deep = v(0.020, 0.036, 0.044).lerp(v(0.085, 0.125, 0.140), 0.55 * milk);
            let c = deep.lerp(v(0.42, 0.50, 0.54), 0.75 * crack.max(0.5 * bubble));
            let c = c.lerp(v(0.72, 0.76, 0.80), (0.8 * cut).max(soft(0.05, 0.75, snow)));
            // Frozen in the wind it is never quite flat.
            let y = 0.0035 * rough(p * 0.6) - 0.0007 * cut + 0.006 * snow * (0.4 + noise(p * 60.0));
            (p + Vec3::Y * (y - 0.002), c)
        })
        .collect();
    s.painted(rows, cols, false, &all, solid(0.22, 1.0));
}

/// Turns and moves what a goal's own axes hold to where it stands.
#[must_use]
pub fn stands(g: &Goal) -> (Vec3, Quat) {
    (g.at, Quat::from_rotation_y(g.out.x.atan2(g.out.z)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;

    fn made(f: impl Fn(&mut Mesh)) -> (Mesh, Vec3, Vec3) {
        let mut m = Mesh::default();
        f(&mut m);
        let ends = m.vertices.iter().map(|q| Vec3::from(q.pos)).fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
        assert!(m.vertices.iter().all(|q| q.pos.iter().chain(&q.normal).all(|x| x.is_finite())));
        (m, ends.0, ends.1)
    }

    /// The models are as large as what physics moves.
    #[test]
    fn models_are_the_size_of_their_physics() {
        let r = Make::SOCCER.radius;
        let (_, lo, hi) = made(|m| soccer_ball(m, 60));
        assert!((hi - lo - Vec3::splat(2.0 * r)).abs().max_element() < 0.008);
        let (_, lo, hi) = made(|m| footbag(m, 30));
        assert!((hi - lo).max_element() < 2.3 * Make::FOOTBAG.radius);
        let (_, lo, hi) = made(puck);
        assert!((hi.y - lo.y - 2.0 * Make::PUCK_HIGH).abs() < 1e-4 && (hi.x - Make::PUCK.radius).abs() < 1e-3);
        let (_, lo, hi) = made(|m| runner(m, 1.0));
        assert!(lo.y.abs() < 0.002 && hi.y < BLADE && hi.y > BLADE - 0.012);
        for on in [Runners::Inline, Runners::Quads] {
            let (_, lo, hi) = made(|m| under(m, 1.0, on, Vec3::ONE));
            assert!(lo.y.abs() < 0.001 && (hi.y - on.stand() + 0.006).abs() < 0.002, "{on:?}: {lo} {hi}");
        }
        let (_, _, hi) = made(|m| stick(m, 1.0, 1));
        assert!((hi.y - Stick::long(1.0)).abs() < 0.01);
        let g = Goal::hockey(Vec3::ZERO, 0.0);
        let (_, lo, hi) = made(|m| goal(m, &g, true));
        assert!((hi.x - 0.5 * g.wide - 2.0 * g.post).abs() < 0.03 && (-lo.z - g.deep).abs() < 0.15);
    }

    /// 32 panels, each nearest to its own middle.
    #[test]
    fn a_ball_has_its_panels() {
        let all = panels();
        assert_eq!(all.len(), 32);
        for (i, (c, _)) in all.iter().enumerate() {
            let best = (0..32).max_by(|a, b| (c.dot(all[*a].0) / all[*a].1).total_cmp(&(c.dot(all[*b].0) / all[*b].1)));
            assert_eq!(best, Some(i));
        }
    }
}
