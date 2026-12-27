//! What the player reads on the screen, as shapes with smooth edges: [`Mark`]s.
//!
//! A mark hangs on a point of the screen (`anchor`, 0..1) and is measured from there in
//! *points*, 1080 of them to the height of the picture, so the display keeps its size and its
//! distance to the edge on every screen. `play/hud.rs` draws them.
//!
//! Rules of the display: nothing that a player does not need right now. Full bars fade, keys are
//! shown where they do something, test numbers stay in [`super::PlayFrame::numbers`] until the
//! settings panel asks for them.

use super::hud::text_width;
use bevy_math::Vec2;
use std::f32::consts::{PI, TAU};

pub type Rgba = [f32; 4];

/// Warm white of everything that is well.
pub const PAPER: Rgba = [0.97, 0.96, 0.92, 0.96];
/// Second rank: units, reserves, labels.
pub const QUIET: Rgba = [0.86, 0.87, 0.86, 0.72];
/// Danger, and names of people and tasks.
pub const EMBER: Rgba = [0.98, 0.42, 0.26, 0.98];
pub const GOLD: Rgba = [0.99, 0.82, 0.42, 0.98];
pub const SEA: Rgba = [0.42, 0.86, 0.92, 0.95];
pub const LEAF: Rgba = [0.55, 0.92, 0.55, 0.96];
/// Behind bars and panels.
pub const NIGHT: Rgba = [0.03, 0.045, 0.06, 0.46];

#[must_use]
pub fn faded(c: Rgba, a: f32) -> Rgba {
    [c[0], c[1], c[2], c[3] * a.clamp(0.0, 1.0)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Centre,
    Right,
}

#[derive(Clone, Debug)]
pub enum Shape {
    /// Rounded box about its middle; `line` > 0 draws only its edge, that wide.
    Box { half: Vec2, round: f32, line: f32 },
    /// Piece of a ring with round ends, angles clockwise from the top.
    Arc { radius: f32, width: f32, from: f32, to: f32 },
    /// Stroke with round ends from the mark's place.
    Line { by: Vec2, width: f32 },
    /// One line of text; the mark's place is at the middle of its capitals.
    Text { text: String, size: f32, align: Align },
}

#[derive(Clone, Debug)]
pub struct Mark {
    pub anchor: Vec2,
    pub at: Vec2,
    pub shape: Shape,
    pub rgba: Rgba,
    /// Soft shadow under it, 0..1: what keeps it readable against a bright sky.
    pub shade: f32,
}

/// The marks of one frame.
#[derive(Clone, Debug, Default)]
pub struct Screen {
    pub marks: Vec<Mark>,
}

/// Corners of the screen, a safe margin in.
pub const LEFT_LOW: Vec2 = Vec2::new(0.0, 1.0);
pub const RIGHT_LOW: Vec2 = Vec2::new(1.0, 1.0);
pub const RIGHT_TOP: Vec2 = Vec2::new(1.0, 0.0);
pub const LEFT_TOP: Vec2 = Vec2::new(0.0, 0.0);
pub const TOP: Vec2 = Vec2::new(0.5, 0.0);
pub const LOW: Vec2 = Vec2::new(0.5, 1.0);
pub const MIDDLE: Vec2 = Vec2::new(0.5, 0.5);
pub const MARGIN: f32 = 54.0;

/// Direction of an angle measured clockwise from the top (y down).
fn clock(a: f32) -> Vec2 {
    Vec2::new(a.sin(), -a.cos())
}

impl Screen {
    /// Every word on it, in the order drawn (for logs and tests).
    pub fn words(&self) -> impl Iterator<Item = &str> {
        self.marks.iter().filter_map(|m| match &m.shape {
            Shape::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
    }

    fn put(&mut self, anchor: Vec2, at: Vec2, shape: Shape, rgba: Rgba, shade: f32) {
        if rgba[3] > 0.004 {
            self.marks.push(Mark { anchor, at, shape, rgba, shade });
        }
    }

    pub fn text(&mut self, anchor: Vec2, at: Vec2, size: f32, align: Align, rgba: Rgba, text: impl Into<String>) {
        self.put(anchor, at, Shape::Text { text: text.into(), size, align }, rgba, 0.7);
    }

    /// Filled box from its top left corner.
    pub fn fill(&mut self, anchor: Vec2, corner: Vec2, size: Vec2, round: f32, rgba: Rgba) {
        self.put(anchor, corner + size * 0.5, Shape::Box { half: size * 0.5, round, line: 0.0 }, rgba, 0.0);
    }

    pub fn edge(&mut self, anchor: Vec2, corner: Vec2, size: Vec2, round: f32, line: f32, rgba: Rgba) {
        self.put(anchor, corner + size * 0.5, Shape::Box { half: size * 0.5, round, line }, rgba, 0.4);
    }

    pub fn arc(&mut self, anchor: Vec2, at: Vec2, radius: f32, width: f32, from: f32, to: f32, rgba: Rgba) {
        self.put(anchor, at, Shape::Arc { radius, width, from, to }, rgba, 0.4);
    }

    pub fn ring(&mut self, anchor: Vec2, at: Vec2, radius: f32, width: f32, rgba: Rgba) {
        self.arc(anchor, at, radius, width, 0.0, TAU, rgba);
    }

    pub fn line(&mut self, anchor: Vec2, from: Vec2, to: Vec2, width: f32, rgba: Rgba) {
        self.put(anchor, from, Shape::Line { by: to - from, width }, rgba, 0.4);
    }

    pub fn dot(&mut self, anchor: Vec2, at: Vec2, radius: f32, rgba: Rgba) {
        self.line(anchor, at, at, radius * 2.0, rgba);
    }

    /// A bar that fills from the left.
    pub fn bar(&mut self, anchor: Vec2, corner: Vec2, size: Vec2, full: f32, rgba: Rgba) {
        let r = size.y * 0.5;
        self.fill(anchor, corner - Vec2::splat(2.0), size + Vec2::splat(4.0), r + 2.0, faded(NIGHT, rgba[3] * 1.15));
        let f = full.clamp(0.0, 1.0);
        if f > 0.0 {
            self.fill(anchor, corner, Vec2::new((size.x * f).max(size.y), size.y), r, rgba);
        }
    }

    /// A key cap with what it does beside it, about the middle of the two. Returns its width.
    pub fn key(&mut self, anchor: Vec2, at: Vec2, key: &str, does: &str, a: f32) -> f32 {
        const SIZE: f32 = 23.0;
        let cap = (text_width(key, SIZE) + 20.0).max(36.0);
        let label = text_width(does, SIZE);
        let width = cap + 12.0 + label;
        let x = at.x - width * 0.5;
        self.fill(anchor, Vec2::new(x - 7.0, at.y - 25.0), Vec2::new(width + 24.0, 50.0), 12.0, faded(NIGHT, a));
        self.fill(anchor, Vec2::new(x, at.y - 18.0), Vec2::new(cap, 36.0), 7.0, faded(PAPER, a));
        self.put(anchor, Vec2::new(x + cap * 0.5, at.y), Shape::Text { text: key.into(), size: SIZE, align: Align::Centre }, faded([0.06, 0.08, 0.10, 1.0], a), 0.0);
        self.text(anchor, Vec2::new(x + cap + 12.0, at.y), SIZE, Align::Left, faded(PAPER, a), does);
        width
    }

    /// Who is looked at, what they do, and what is wrong with them, the worst first.
    pub fn somebody(&mut self, name: &str, doing: &str, ails: &[String]) {
        let lines: Vec<&str> = ails.iter().take(4).map(String::as_str).collect();
        let wide = lines.iter().chain([&doing]).map(|l| text_width(l, 20.0) + 24.0).fold(text_width(name, 26.0), f32::max) + 40.0;
        let high = 78.0 + 29.0 * lines.len() as f32;
        self.fill(LEFT_TOP, Vec2::splat(MARGIN), Vec2::new(wide, high), 12.0, NIGHT);
        let x = MARGIN + 20.0;
        self.text(LEFT_TOP, Vec2::new(x, MARGIN + 27.0), 26.0, Align::Left, PAPER, name);
        self.text(LEFT_TOP, Vec2::new(x, MARGIN + 55.0), 20.0, Align::Left, QUIET, doing);
        for (k, l) in lines.into_iter().enumerate() {
            let y = MARGIN + 86.0 + 29.0 * k as f32;
            self.dot(LEFT_TOP, Vec2::new(x + 5.0, y), 4.0, if k == 0 { EMBER } else { GOLD });
            self.text(LEFT_TOP, Vec2::new(x + 20.0, y), 20.0, Align::Left, PAPER, l);
        }
    }

    /// "E  Take off the lamp     O  Open the bonnet": each key as a cap, side by side about `at`.
    /// Text without a key is news.
    pub fn prompt(&mut self, anchor: Vec2, at: Vec2, text: &str, a: f32) {
        let parts: Vec<_> = text.split("     ").map(|p| {
            let (k, does) = p.split_once("  ").or_else(|| p.split_once(": "))?;
            (k.len() <= 5 && !k.contains(' ')).then_some((k, does))
        }).collect();
        if parts.iter().any(Option::is_none) {
            self.news(anchor, at, faded(PAPER, a), text);
            return;
        }
        // as wide as the longest of them each
        let wide = parts.iter().flatten().map(|(k, d)| text_width(k, 23.0).max(36.0) + text_width(d, 23.0)).fold(0.0, f32::max) + 80.0;
        for (i, (k, does)) in parts.iter().flatten().enumerate() {
            let x = (i as f32 - (parts.len() as f32 - 1.0) * 0.5) * wide;
            self.key(anchor, at + Vec2::X * x, k, does, a);
        }
    }

    /// A line of news on a soft strip.
    pub fn news(&mut self, anchor: Vec2, at: Vec2, rgba: Rgba, text: &str) {
        // long news in smaller letters, or it runs off a narrow screen
        let size = 25.0 * (1300.0 / text_width(text, 25.0)).min(1.0);
        let w = text_width(text, size);
        self.fill(anchor, at - Vec2::new(w * 0.5 + 20.0, 22.0), Vec2::new(w + 40.0, 44.0), 22.0, faded(NIGHT, rgba[3]));
        self.text(anchor, at, size, Align::Centre, rgba, text);
    }

    /// Life and breath, low on the left. Both rest quietly while they are full.
    pub fn vitals(&mut self, health: f32, stamina: f32) {
        let (x, y) = (MARGIN, -MARGIN);
        let hurt = 1.0 - health.clamp(0.0, 1.0);
        let c = if health < 0.3 { EMBER } else { PAPER };
        let a = 0.62 + (hurt * 3.0).min(0.38);
        // a small cross
        for d in [Vec2::X, Vec2::Y] {
            let m = Vec2::new(x + 8.0, y - 5.0);
            self.line(LEFT_LOW, m - d * 7.0, m + d * 7.0, 4.5, faded(c, a));
        }
        self.bar(LEFT_LOW, Vec2::new(x + 28.0, y - 10.0), Vec2::new(290.0, 10.0), health, faded(c, a));
        // a quarter each
        for k in 1..4 {
            let q = Vec2::new(x + 28.0 + 72.5 * k as f32, y - 10.0);
            self.fill(LEFT_LOW, q - Vec2::new(1.5, 0.0), Vec2::new(3.0, 10.0), 0.0, [0.03, 0.045, 0.06, 0.7 * a]);
        }
        let tired = ((1.0 - stamina) * 12.0).clamp(0.0, 1.0);
        if tired > 0.0 {
            self.bar(LEFT_LOW, Vec2::new(x + 28.0, y + 10.0), Vec2::new(290.0, 5.0), stamina, faded(if stamina < 0.2 { GOLD } else { SEA }, tired));
        }
    }

    /// Food, water and rest (0..1): each shows itself as a small ring once it is half gone.
    pub fn needs(&mut self, needs: [f32; 3]) {
        let mut at = Vec2::new(MARGIN + 366.0, -MARGIN - 4.0);
        for (k, n) in needs.into_iter().enumerate() {
            let a = ((0.55 - n) * 12.0).clamp(0.0, 1.0);
            if a <= 0.0 {
                continue;
            }
            let c = faded(if n < 0.2 { EMBER } else { PAPER }, a);
            self.dot(LEFT_LOW, at, 24.0, faded(NIGHT, a));
            self.ring(LEFT_LOW, at, 20.0, 3.0, faded(PAPER, a * 0.2));
            self.arc(LEFT_LOW, at, 20.0, 3.5, 0.0, TAU * n.max(0.02), c);
            let mut stroke = |pts: &[[f32; 2]]| {
                for w in pts.windows(2) {
                    self.line(LEFT_LOW, at + Vec2::from(w[0]), at + Vec2::from(w[1]), 2.4, c);
                }
            };
            match k {
                // a fish
                0 => stroke(&[[9.0, -5.0], [3.0, 1.0], [-2.0, 4.5], [-7.0, 3.5], [-10.0, 0.0], [-7.0, -3.5], [-2.0, -4.5], [3.0, -1.0], [9.0, 5.0], [9.0, -5.0]]),
                // a drop
                1 => stroke(&[[0.0, -10.0], [4.5, -2.5], [6.0, 2.5], [4.0, 7.0], [0.0, 8.8], [-4.0, 7.0], [-6.0, 2.5], [-4.5, -2.5], [0.0, -10.0]]),
                // a moon
                _ => stroke(&[[3.0, -9.0], [-3.5, -7.0], [-7.5, -1.5], [-6.5, 4.5], [-1.5, 8.5], [4.5, 8.0], [8.5, 4.0], [2.5, 4.0], [-1.0, 0.0], [-0.5, -5.0], [3.0, -9.0]]),
            }
            at.x += 58.0;
        }
    }

    /// The gun in hand: rounds in it, rounds left, and the magazine as a row of cartridges.
    pub fn ammo(&mut self, name: &str, loaded: usize, holds: usize, left: usize, shots: usize) {
        let (x, y) = (-MARGIN, -MARGIN);
        let low = loaded * 4 <= holds;
        let c = if low { EMBER } else { PAPER };
        let rest = format!("{left}");
        self.text(RIGHT_LOW, Vec2::new(x, y - 34.0), 30.0, Align::Right, QUIET, rest.clone());
        let w = text_width(&rest, 30.0);
        self.line(RIGHT_LOW, Vec2::new(x - w - 16.0, y - 22.0), Vec2::new(x - w - 8.0, y - 48.0), 2.0, QUIET);
        self.text(RIGHT_LOW, Vec2::new(x - w - 28.0, y - 42.0), 62.0, Align::Right, c, format!("{loaded}"));
        self.text(RIGHT_LOW, Vec2::new(x, y - 88.0), 20.0, Align::Right, QUIET, name);
        // one cartridge for a single shot, three for a burst, a row for a full trigger
        for k in 0..shots {
            let p = Vec2::new(x - text_width(name, 20.0) - 14.0 - 6.0 * k as f32, y - 88.0);
            self.line(RIGHT_LOW, p - Vec2::Y * 5.0, p + Vec2::Y * 5.0, 2.6, QUIET);
        }
        if holds == 0 {
            return;
        }
        let step = (220.0 / holds as f32).min(12.0);
        for k in 0..holds {
            let p = Vec2::new(x - step * (k as f32 + 0.5), y);
            let full = k < loaded;
            self.fill(RIGHT_LOW, p - Vec2::new(step * 0.32, 5.0), Vec2::new(step * 0.64, 10.0), 1.5, if full { faded(c, 0.9) } else { faded(PAPER, 0.2) });
        }
    }

    /// Four strokes around the aim, `gap` out, and a point.
    pub fn crosshair(&mut self, gap: f32, a: f32) {
        let c = faded([1.0, 1.0, 1.0, 0.92], a);
        for d in [Vec2::X, -Vec2::X, Vec2::Y, -Vec2::Y] {
            self.line(MIDDLE, d * gap, d * (gap + 9.0), 2.2, c);
        }
        self.dot(MIDDLE, Vec2::ZERO, 1.4, c);
    }

    /// Four slanting strokes: a shot went home.
    pub fn hit(&mut self, out: f32, long: f32, rgba: Rgba) {
        for d in [Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0), Vec2::new(1.0, -1.0), Vec2::new(-1.0, -1.0)] {
            let d = d * std::f32::consts::FRAC_1_SQRT_2;
            self.line(MIDDLE, d * out, d * (out + long), 2.8, rgba);
        }
    }

    /// Where a blow came from: a bow around the aim, `angle` clockwise from straight ahead.
    pub fn blow(&mut self, angle: f32, a: f32) {
        self.arc(MIDDLE, Vec2::ZERO, 150.0, 7.0, angle - 0.32, angle + 0.32, faded(EMBER, a * 0.9));
        let (tip, side) = (clock(angle) * 168.0, clock(angle + PI * 0.5) * 9.0);
        let foot = clock(angle) * 158.0;
        self.line(MIDDLE, foot - side, tip, 4.0, faded(EMBER, a * 0.9));
        self.line(MIDDLE, foot + side, tip, 4.0, faded(EMBER, a * 0.9));
    }

    /// The driver's dial: speed as a bow, the gear under it.
    pub fn dial(&mut self, kmh: f32, top_kmh: f32, gear: &str) {
        const R: f32 = 98.0;
        const FROM: f32 = -PI * 0.75;
        const SWEEP: f32 = PI * 1.5;
        let at = Vec2::new(-MARGIN - R - 4.0, -MARGIN - R + 14.0);
        let full = (top_kmh.max(40.0) / 20.0).ceil() * 20.0;
        self.dot(RIGHT_LOW, at, R + 14.0, faded(NIGHT, 0.8));
        self.arc(RIGHT_LOW, at, R, 6.0, FROM, FROM + SWEEP, faded(PAPER, 0.16));
        let f = (kmh.abs() / full).clamp(0.0, 1.0);
        if f > 0.004 {
            self.arc(RIGHT_LOW, at, R, 6.0, FROM, FROM + SWEEP * f, if f > 0.85 { EMBER } else { PAPER });
        }
        let n = (full / 20.0) as usize;
        for k in 0..=n {
            let d = clock(FROM + SWEEP * k as f32 / n as f32);
            let long = if k % 2 == 0 { 10.0 } else { 5.0 };
            self.line(RIGHT_LOW, at + d * (R - 9.0 - long), at + d * (R - 9.0), 2.0, faded(PAPER, if k % 2 == 0 { 0.7 } else { 0.4 }));
        }
        self.text(RIGHT_LOW, at - Vec2::Y * 8.0, 58.0, Align::Centre, PAPER, format!("{:.0}", kmh.abs()));
        self.text(RIGHT_LOW, at + Vec2::Y * 32.0, 18.0, Align::Centre, QUIET, "km/h");
        self.text(RIGHT_LOW, at + Vec2::Y * 76.0, 30.0, Align::Centre, GOLD, gear);
    }

    /// Speed of whoever flies, skates, surfs or rides: a number low on the right.
    pub fn pace(&mut self, kmh: f32, what: &str) {
        let (x, y) = (-MARGIN, -MARGIN);
        self.text(RIGHT_LOW, Vec2::new(x, y - 14.0), 20.0, Align::Right, QUIET, "km/h");
        self.text(RIGHT_LOW, Vec2::new(x - 58.0, y - 24.0), 54.0, Align::Right, PAPER, format!("{kmh:.0}"));
        if !what.is_empty() {
            self.text(RIGHT_LOW, Vec2::new(x, y - 70.0), 20.0, Align::Right, QUIET, what);
        }
    }

    /// The time of day, high on the right, with the sun or the moon.
    pub fn time(&mut self, hour: f32) {
        let m = (hour * 60.0) as u32 % (24 * 60);
        let y = MARGIN;
        self.text(RIGHT_TOP, Vec2::new(-MARGIN, y), 25.0, Align::Right, faded(PAPER, 0.85), format!("{:02}:{:02}", m / 60, m % 60));
        let at = Vec2::new(-MARGIN - text_width("00:00", 25.0) - 24.0, y);
        if (6 * 60..20 * 60).contains(&m) {
            self.dot(RIGHT_TOP, at, 5.0, faded(GOLD, 0.9));
            for k in 0..8 {
                let d = clock(k as f32 * PI / 4.0);
                self.line(RIGHT_TOP, at + d * 8.5, at + d * 11.5, 2.0, faded(GOLD, 0.9));
            }
        } else {
            self.arc(RIGHT_TOP, at, 7.0, 3.6, PI * 0.72, PI * 1.9, faded(PAPER, 0.85));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Screen {
        let mut s = Screen::default();
        s.vitals(0.2, 0.1);
        s.needs([0.1, 0.3, 0.5]);
        s.ammo("Carbine", 7, 30, 120, 3);
        s.crosshair(12.0, 1.0);
        s.dial(88.0, 180.0, "3");
        s.time(22.5);
        s.key(LOW, Vec2::new(0.0, -300.0), "E", "Talk to Marta", 1.0);
        s
    }

    #[test]
    fn a_player_who_is_well_sees_little() {
        let mut s = Screen::default();
        s.needs([1.0, 0.9, 0.8]);
        assert!(s.marks.is_empty());
        s.vitals(1.0, 1.0);
        let well = s.marks.len();
        s.marks.clear();
        s.vitals(1.0, 0.5);
        assert!(s.marks.len() > well, "breath shows once it is used");
    }

    #[test]
    fn everything_stays_on_a_narrow_screen() {
        // 4:3, the narrowest anybody plays on
        let screen = Vec2::new(1440.0, 1080.0);
        for m in all().marks {
            let at = m.anchor * screen + m.at;
            let half = match &m.shape {
                Shape::Box { half, .. } => *half,
                Shape::Arc { radius, width, .. } => Vec2::splat(radius + width),
                Shape::Line { width, .. } => Vec2::splat(*width * 0.5),
                Shape::Text { size, .. } => Vec2::splat(*size * 0.5),
            };
            assert!((at - half).min_element() >= 20.0 && (screen - at - half).min_element() >= 20.0, "{m:?} at {at}");
        }
    }

    #[test]
    fn every_letter_can_be_drawn() {
        for m in all().marks {
            if let Shape::Text { text, .. } = m.shape {
                assert!(text.chars().all(|c| c == ' ' || super::super::hud::glyph_segments(c).is_some()), "{text}");
            }
        }
    }
}
