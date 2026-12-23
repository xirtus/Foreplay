// SPDX-License-Identifier: MPL-2.0
//! The Boughward mail route and the traveler's wrist astrolabe.

use std::io::{self, ErrorKind};

use bevy_math::Vec3;
use egui::{Align2, Color32, FontId, Pos2, Stroke, StrokeKind, Vec2, vec2};
use foreplay_platform::save_slot::SaveSlot;
use serde::{Deserialize, Serialize};

use super::Vertex;

const SAVE_VERSION: u8 = 1;
const BRASS: Color32 = Color32::from_rgb(226, 191, 117);
const MINT: Color32 = Color32::from_rgb(160, 237, 199);
const INK: Color32 = Color32::from_rgba_premultiplied(11, 25, 24, 235);
const PAPER: Color32 = Color32::from_rgb(229, 239, 222);
const FLIGHT_ROUTE: [(&str, RouteStage); 4] = [
    ("Bark crossing", RouteStage::Branch),
    ("Windway", RouteStage::Windway),
    ("Vine rail", RouteStage::Vine),
    ("Lantern House", RouteStage::Landing),
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum RouteStage {
    #[default]
    Branch,
    Windway,
    Vine,
    Landing,
    Complete,
}

impl RouteStage {
    fn objective(self) -> &'static str {
        match self {
            Self::Branch => "Take the lantern message across the bough.",
            Self::Windway => "Open your wings and fly through the windway.",
            Self::Vine => "Catch the living vine beyond the windway.",
            Self::Landing => "Follow the vine to Lantern House and land on the porch.",
            Self::Complete => "Lantern House received your message.",
        }
    }

    fn advice(self, mode: &str) -> &'static str {
        match self {
            Self::Branch => "Leave the hearth through the open porch and step onto the bough.",
            Self::Windway if matches!(mode, "Powered flight" | "Glide") => {
                "Aim through the center of the glowing ring."
            }
            Self::Windway => "Follow the bough uphill before opening your wings.",
            Self::Vine => "Brake, descend, and catch the vine near its high end.",
            Self::Landing if mode == "Vine grind" => {
                "Follow the curl all the way to the end of the vine."
            }
            Self::Landing => "Land on the porch and walk in through the open doorway.",
            Self::Complete => "The delivery is recorded in your Chronicle.",
        }
    }
}

#[derive(Default)]
pub(super) struct RouteSignals {
    pub reached_branch: bool,
    pub passed_windway: bool,
    pub caught_vine: bool,
    pub reached_house: bool,
}

#[derive(Clone, Copy)]
pub(super) enum MenuInput {
    Toggle,
    Previous,
    Next,
    AdjustDown,
    AdjustUp,
    Close,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Jewel {
    #[default]
    Wayfinder,
    Chronos,
    Chronicle,
    Traveler,
}

impl Jewel {
    const ALL: [Self; 4] = [
        Self::Wayfinder,
        Self::Chronos,
        Self::Chronicle,
        Self::Traveler,
    ];

    fn title(self) -> &'static str {
        match self {
            Self::Wayfinder => "Wayfinder",
            Self::Chronos => "Chronos",
            Self::Chronicle => "Chronicle",
            Self::Traveler => "Traveler",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Progress {
    version: u8,
    completed_once: bool,
    solar_minutes: u16,
    reduced_roll: bool,
}

impl Default for Progress {
    fn default() -> Self {
        Self {
            version: SAVE_VERSION,
            completed_once: false,
            solar_minutes: 450,
            reduced_roll: false,
        }
    }
}

impl Progress {
    fn read(bytes: &[u8]) -> io::Result<Self> {
        let value: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))?;
        if let Some(version) = value.get("version").and_then(serde_json::Value::as_u64)
            && version != u64::from(SAVE_VERSION)
        {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                format!("Fantasia save version {version} requires a different game version"),
            ));
        }
        let progress: Self = serde_json::from_value(value)
            .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))?;
        if progress.solar_minutes >= 1440 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "invalid Fantasia save clock",
            ));
        }
        Ok(progress)
    }
}

#[derive(Clone, Copy)]
struct WaypointReading {
    distance_m: f32,
    height_m: f32,
    relative_bearing: f32,
}

pub(super) struct GameFlow {
    progress: Progress,
    revision: u64,
    save: Option<SaveSlot>,
    stage: RouteStage,
    jewel: Jewel,
    inspect: bool,
    waypoint: Option<WaypointReading>,
}

impl GameFlow {
    pub fn session() -> Self {
        Self {
            progress: Progress::default(),
            revision: 0,
            save: None,
            stage: RouteStage::Branch,
            jewel: Jewel::Wayfinder,
            inspect: false,
            waypoint: None,
        }
    }

    pub fn new(save: Option<SaveSlot>) -> io::Result<Self> {
        let mut game = Self::session();
        if let Some(slot) = &save {
            let candidates = slot.candidates()?;
            if let Some(head) = candidates.first() {
                game.revision = head.revision;
                let mut restored = None;
                for candidate in candidates {
                    match Progress::read(&candidate.payload) {
                        Ok(progress) => {
                            restored = Some(progress);
                            break;
                        }
                        Err(error) if error.kind() == ErrorKind::Unsupported => return Err(error),
                        Err(_) => (),
                    }
                }
                game.progress = restored.ok_or_else(|| {
                    io::Error::new(ErrorKind::InvalidData, "unrecognized Fantasia save")
                })?;
            }
        }
        game.save = save;
        Ok(game)
    }

    pub fn stage(&self) -> RouteStage {
        self.stage
    }

    pub fn completed_once(&self) -> bool {
        self.progress.completed_once
    }

    pub fn is_open(&self) -> bool {
        self.inspect
    }

    pub fn reduced_roll(&self) -> bool {
        self.progress.reduced_roll
    }

    pub fn solar_hour(&self) -> f32 {
        f32::from(self.progress.solar_minutes) / 60.0
    }

    /// An authored scene supplies the initial clock for a fresh traveler.
    /// An existing journal retains its last clock preference.
    pub fn seed_solar_hour(&mut self, hour: f32) {
        if self.revision == 0 && hour.is_finite() {
            self.progress.solar_minutes = ((hour.clamp(0.0, 24.0) * 60.0).round() as u16) % 1440;
        }
    }

    pub fn restart(&mut self) {
        self.stage = RouteStage::Branch;
        self.inspect = false;
        self.waypoint = None;
    }

    pub fn point_to(&mut self, feet: Vec3, yaw: f32, target: Vec3) {
        let delta = target - feet;
        let distance = delta.length();
        let bearing = delta.x.atan2(delta.z) - yaw;
        self.waypoint = (delta.is_finite() && distance.is_finite() && bearing.is_finite())
            .then_some(WaypointReading {
                distance_m: distance,
                height_m: delta.y,
                relative_bearing: bearing,
            });
    }

    pub fn observe(&mut self, signals: RouteSignals) -> io::Result<()> {
        // Ordered objectives consume persistent per-attempt facts. Reaching a later
        // location cannot bypass an earlier action, and one sampled tick may cross
        // several objectives on a fast traversal.
        while let Some(next) = match self.stage {
            RouteStage::Branch if signals.reached_branch => Some(RouteStage::Windway),
            RouteStage::Windway if signals.passed_windway => Some(RouteStage::Vine),
            RouteStage::Vine if signals.caught_vine => Some(RouteStage::Landing),
            RouteStage::Landing if signals.reached_house => Some(RouteStage::Complete),
            _ => None,
        } {
            self.stage = next;
            if next == RouteStage::Complete && !self.progress.completed_once {
                self.commit(Progress {
                    completed_once: true,
                    ..self.progress
                })?;
            }
        }
        Ok(())
    }

    fn commit(&mut self, progress: Progress) -> io::Result<()> {
        if self.progress != progress {
            // Complete the journey in memory even when the journal is unavailable.
            // The caller can surface the error without retrying disk I/O every tick.
            self.progress = progress;
            if let Some(slot) = &self.save {
                let bytes = serde_json::to_vec(&progress).map_err(io::Error::other)?;
                self.revision = slot.publish(self.revision, &bytes)?;
            }
        }
        Ok(())
    }

    pub fn key(&mut self, input: MenuInput) -> io::Result<()> {
        match input {
            MenuInput::Toggle => self.inspect = !self.inspect,
            MenuInput::Close => self.inspect = false,
            _ if !self.inspect => (),
            MenuInput::Previous | MenuInput::Next => {
                let offset = if matches!(input, MenuInput::Next) {
                    1
                } else {
                    3
                };
                self.jewel = Jewel::ALL[(self.jewel as usize + offset) % Jewel::ALL.len()];
            }
            MenuInput::AdjustDown | MenuInput::AdjustUp => {
                let mut progress = self.progress;
                match self.jewel {
                    Jewel::Chronos => {
                        let minutes = if matches!(input, MenuInput::AdjustUp) {
                            30
                        } else {
                            1410
                        };
                        progress.solar_minutes = (progress.solar_minutes + minutes) % 1440;
                    }
                    Jewel::Traveler => progress.reduced_roll = !progress.reduced_roll,
                    _ => (),
                }
                self.commit(progress)?;
            }
        }
        Ok(())
    }

    pub fn draw(&self, ui: &mut egui::Ui, mode: &str, speed: f32, paused: bool) {
        if self.inspect {
            self.draw_astrolabe(ui);
            return;
        }
        let rect = ui.max_rect();
        let painter = ui.painter();
        let width = (rect.width() - 32.0).clamp(100.0, 530.0);
        let objective = painter.layout(
            self.stage.objective().to_owned(),
            FontId::proportional(16.0),
            PAPER,
            width - 28.0,
        );
        let advice = painter.layout(
            self.stage.advice(mode).to_owned(),
            FontId::proportional(13.0),
            BRASS,
            width - 28.0,
        );
        let next_line = 35.0 + objective.rect.height();
        let summary = egui::Rect::from_min_size(
            rect.min + vec2(16.0, 16.0),
            vec2(width, next_line + advice.rect.height() + 10.0),
        );
        painter.rect(
            summary,
            10.0,
            INK,
            Stroke::new(1.0, BRASS.gamma_multiply(0.5)),
            StrokeKind::Inside,
        );
        painter.text(
            summary.min + vec2(14.0, 11.0),
            Align2::LEFT_TOP,
            "BOUGHWARD  /  LANTERN COURIER",
            FontId::monospace(12.0),
            BRASS,
        );
        painter.galley(summary.min + vec2(14.0, 31.0), objective, PAPER);
        painter.galley(summary.min + vec2(14.0, next_line), advice, BRASS);

        let motion = format!("{}   {:.1} m/s", mode, speed.max(0.0));
        painter.text(
            rect.left_bottom() + vec2(18.0, -18.0),
            Align2::LEFT_BOTTOM,
            motion,
            FontId::monospace(14.0),
            PAPER,
        );
        painter.text(
            rect.right_bottom() + vec2(-18.0, -18.0),
            Align2::RIGHT_BOTTOM,
            "TAB  Astrolabe",
            FontId::monospace(14.0),
            BRASS,
        );

        if paused {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "PAUSED",
                FontId::monospace(15.0),
                BRASS,
            );
        }
    }

    fn draw_astrolabe(&self, ui: &egui::Ui) {
        let area = ui.max_rect();
        let paint = ui.painter();
        let scale = (area.width() / 660.0)
            .min(area.height() / 530.0)
            .clamp(0.45, 1.3);
        let center = area.center() + vec2(0.0, 14.0 * scale);
        let rim = 167.0 * scale;
        paint.circle_filled(center, rim + 7.0 * scale, INK);
        paint.circle_stroke(center, rim, Stroke::new(1.5, BRASS));
        paint.circle_stroke(
            center,
            rim - 7.0 * scale,
            Stroke::new(1.0, BRASS.gamma_multiply(0.35)),
        );
        for tick in 0..48 {
            let angle = (tick as f32) * std::f32::consts::TAU / 48.0;
            let direction = Vec2::angled(angle);
            let outer = center + direction * (rim - 9.0 * scale);
            let length = if tick % 6 == 0 { 8.0 } else { 3.0 } * scale;
            paint.line_segment(
                [outer - direction * length, outer],
                Stroke::new(0.8, BRASS.gamma_multiply(0.6)),
            );
        }
        let headings = [Vec2::Y, -Vec2::Y, Vec2::X, -Vec2::X];
        for (index, jewel) in Jewel::ALL.into_iter().enumerate() {
            let direction = headings[index];
            let jewel_center = center + direction * rim;
            let active = self.jewel == jewel;
            let fill = if active {
                MINT
            } else {
                Color32::from_rgb(68, 104, 87)
            };
            paint.circle_filled(jewel_center, 6.5 * scale, fill);
            paint.circle_stroke(jewel_center, 8.0 * scale, Stroke::new(1.0, BRASS));
            paint.text(
                center + direction * (rim + 25.0 * scale),
                Align2::CENTER_CENTER,
                jewel.title(),
                FontId::proportional(13.0 * scale),
                if active { MINT } else { BRASS },
            );
        }
        paint.text(
            center - vec2(0.0, 105.0 * scale),
            Align2::CENTER_CENTER,
            self.jewel.title(),
            FontId::proportional(26.0 * scale),
            BRASS,
        );

        match self.jewel {
            Jewel::Wayfinder => self.draw_route(paint, center, scale),
            Jewel::Chronos => {
                let time = format!(
                    "{:02}:{:02}",
                    self.progress.solar_minutes / 60,
                    self.progress.solar_minutes % 60
                );
                paint.text(
                    center - vec2(0.0, 12.0 * scale),
                    Align2::CENTER_CENTER,
                    time,
                    FontId::monospace(44.0 * scale),
                    MINT,
                );
                let angle = (self.solar_hour() / 24.0 - 0.5) * std::f32::consts::TAU;
                let line_center = center + vec2(0.0, 59.0 * scale);
                paint.line_segment(
                    [
                        line_center - vec2(80.0, 0.0) * scale,
                        line_center + vec2(80.0, 0.0) * scale,
                    ],
                    Stroke::new(1.0, BRASS),
                );
                paint.circle_filled(
                    line_center + vec2(80.0 * angle.sin(), -17.0 * angle.cos()) * scale,
                    5.0 * scale,
                    if (6.0..18.0).contains(&self.solar_hour()) {
                        BRASS
                    } else {
                        PAPER
                    },
                );
                paint.text(
                    center + vec2(0.0, 88.0 * scale),
                    Align2::CENTER_CENTER,
                    "↑ / ↓  Adjust by half an hour",
                    FontId::monospace(11.0 * scale),
                    PAPER,
                );
            }
            Jewel::Chronicle => {
                self.draw_chronicle(paint, center, scale);
            }
            Jewel::Traveler => {
                paint.text(
                    center - vec2(0.0, 24.0 * scale),
                    Align2::CENTER_CENTER,
                    "Boughward Lantern Courier",
                    FontId::proportional(15.0 * scale),
                    PAPER,
                );
                let roll = if self.reduced_roll() {
                    "Camera roll  /  Reduced"
                } else {
                    "Camera roll  /  Full"
                };
                paint.text(
                    center + vec2(0.0, 14.0 * scale),
                    Align2::CENTER_CENTER,
                    roll,
                    FontId::proportional(15.0 * scale),
                    MINT,
                );
                paint.text(
                    center + vec2(0.0, 54.0 * scale),
                    Align2::CENTER_CENTER,
                    "↑ / ↓  Change camera comfort",
                    FontId::monospace(11.0 * scale),
                    PAPER,
                );
            }
        }
        paint.text(
            center + vec2(0.0, rim + 57.0 * scale),
            Align2::CENTER_CENTER,
            "← / →  Turn bezel     TAB / ESC  Stow",
            FontId::monospace(12.0 * scale),
            PAPER,
        );
    }

    fn chronicle_entries(&self) -> impl Iterator<Item = (&'static str, &'static str)> {
        const ENTRIES: [(RouteStage, &str, &str); 5] = [
            (
                RouteStage::Branch,
                "Hearth House",
                "Carry a lantern message to the far porch.",
            ),
            (
                RouteStage::Windway,
                "Old Bark Road",
                "The living bough winds above the valley.",
            ),
            (
                RouteStage::Vine,
                "The Windway",
                "Air surges through the canopy opening.",
            ),
            (
                RouteStage::Landing,
                "Lantern Vine",
                "The last curl opens toward a landing.",
            ),
            (
                RouteStage::Complete,
                "Lantern House",
                "The courier reached the second house.",
            ),
        ];
        let discovered = if self.completed_once() {
            RouteStage::Complete
        } else {
            self.stage()
        };
        ENTRIES
            .into_iter()
            .filter_map(move |(stage, title, description)| {
                (stage <= discovered).then_some((title, description))
            })
    }

    fn draw_chronicle(&self, paint: &egui::Painter, center: Pos2, scale: f32) {
        for (index, (title, description)) in self.chronicle_entries().enumerate() {
            let y = center.y + (-70.0 + 34.0 * index as f32) * scale;
            paint.text(
                Pos2::new(center.x, y),
                Align2::CENTER_TOP,
                title,
                FontId::proportional(14.0 * scale),
                MINT,
            );
            paint.text(
                Pos2::new(center.x, y + 15.0 * scale),
                Align2::CENTER_TOP,
                description,
                FontId::proportional(11.0 * scale),
                PAPER,
            );
        }
    }

    fn draw_route(&self, paint: &egui::Painter, center: Pos2, scale: f32) {
        let rail = center + vec2(-89.0, -42.0) * scale;
        paint.line_segment(
            [rail, rail + vec2(0.0, 87.0 * scale)],
            Stroke::new(1.0, BRASS.gamma_multiply(0.7)),
        );
        for (index, (label, stage)) in FLIGHT_ROUTE.into_iter().enumerate() {
            let pin = rail + vec2(0.0, 29.0 * scale * index as f32);
            let active = self.stage() == stage;
            let color = if active { MINT } else { BRASS };
            if self.stage() > stage {
                paint.circle_filled(pin, 4.0 * scale, color);
            } else {
                paint.circle_stroke(
                    pin,
                    (if active { 6.0 } else { 4.0 }) * scale,
                    Stroke::new(1.5, color),
                );
            }
            paint.text(
                pin + vec2(19.0 * scale, 0.0),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(15.0 * scale),
                if active { MINT } else { PAPER },
            );
        }
        if self.stage() == RouteStage::Complete {
            paint.text(
                center + vec2(0.0, 92.0 * scale),
                Align2::CENTER_CENTER,
                "Message delivered",
                FontId::proportional(15.0 * scale),
                MINT,
            );
        } else if let Some(reading) = self.waypoint {
            let pin = center + vec2(-77.0, 92.0) * scale;
            let (sin, cos) = reading.relative_bearing.sin_cos();
            let direction = vec2(sin, -cos);
            let side = vec2(-direction.y, direction.x);
            paint.add(egui::Shape::convex_polygon(
                vec![
                    pin + direction * (9.0 * scale),
                    pin - direction * (5.0 * scale) + side * (4.0 * scale),
                    pin - direction * (5.0 * scale) - side * (4.0 * scale),
                ],
                MINT,
                Stroke::NONE,
            ));
            let reading = format!(
                "{:.0} m   /   {:+.0} m elevation",
                reading.distance_m, reading.height_m
            );
            paint.text(
                pin + vec2(15.0 * scale, 0.0),
                Align2::LEFT_CENTER,
                reading,
                FontId::monospace(11.0 * scale),
                MINT,
            );
        }
    }
}

/// An original brass ring, crystal face and raised wayfinder marker. Axes are
/// supplied by the renderer so first person can pin it to a forearm pose and
/// inspect mode can raise the same object into the camera's foreground.
pub(super) fn astrolabe(
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    open: bool,
) -> Vec<Vertex> {
    const SEGMENTS: usize = 32;
    const BRONZE: [f32; 3] = [0.48, 0.29, 0.10];
    const GOLD: [f32; 3] = [0.88, 0.62, 0.24];
    const GLASS: [f32; 3] = [0.05, 0.28, 0.23];
    const JEWEL: [f32; 3] = [0.32, 0.94, 0.68];
    let size = if open { 0.132 } else { 0.093 };
    let face = -forward;
    let mut mesh = Vec::with_capacity(864);
    let point = |x: f32, y: f32, depth: f32| origin + (right * x + up * y - forward * depth) * size;
    let ring = |angle: f32, radius: f32, depth: f32| {
        point(radius * angle.cos(), radius * angle.sin(), depth)
    };
    let mut triangle = |points: [Vec3; 3], normal: Vec3, color: [f32; 3]| {
        mesh.extend(points.into_iter().map(|position| Vertex {
            position: position.to_array(),
            normal: normal.to_array(),
            color,
            material: 0,
        }));
    };
    for segment in 0..SEGMENTS {
        let a = segment as f32 * std::f32::consts::TAU / SEGMENTS as f32;
        let b = (segment + 1) as f32 * std::f32::consts::TAU / SEGMENTS as f32;
        let outer_a = ring(a, 1.0, 0.0);
        let outer_b = ring(b, 1.0, 0.0);
        let inner_a = ring(a, 0.83, 0.08);
        let inner_b = ring(b, 0.83, 0.08);
        let radial = |angle: f32| right * angle.cos() + up * angle.sin();
        triangle([outer_a, outer_b, inner_b], face, GOLD);
        triangle([outer_a, inner_b, inner_a], face, GOLD);
        triangle([inner_a, inner_b, point(0.0, 0.0, 0.045)], face, GLASS);
        triangle(
            [ring(a, 1.0, -0.19), ring(b, 1.0, -0.19), outer_b],
            radial((a + b) * 0.5),
            BRONZE,
        );
        triangle(
            [ring(a, 1.0, -0.19), outer_b, outer_a],
            radial((a + b) * 0.5),
            BRONZE,
        );
    }
    for (x, y) in [(0.0, 0.96), (0.96, 0.0), (0.0, -0.96), (-0.96, 0.0)] {
        let tip = point(x, y, 0.26);
        let edges = [
            point(x + 0.11, y, 0.07),
            point(x, y + 0.11, 0.07),
            point(x - 0.11, y, 0.07),
            point(x, y - 0.11, 0.07),
        ];
        for i in 0..edges.len() {
            let a = edges[i];
            let b = edges[(i + 1) % edges.len()];
            let normal = ((b - a).cross(tip - a)).normalize_or_zero();
            if normal.dot(face) < 0.0 {
                triangle([b, a, tip], -normal, JEWEL);
            } else {
                triangle([a, b, tip], normal, JEWEL);
            }
        }
    }
    triangle(
        [
            point(-0.14, -0.33, 0.10),
            point(0.14, -0.33, 0.10),
            point(0.0, 0.60, 0.16),
        ],
        face,
        JEWEL,
    );
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    fn complete() -> RouteSignals {
        RouteSignals {
            reached_branch: true,
            passed_windway: true,
            caught_vine: true,
            reached_house: true,
        }
    }

    fn scratch_slot() -> (std::path::PathBuf, SaveSlot) {
        let directory = std::env::temp_dir().join(format!(
            "fantasia-flow-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let slot = SaveSlot::in_directory(&directory, "boughward").unwrap();
        (directory, slot)
    }

    #[test]
    fn later_locations_do_not_bypass_a_missed_objective() {
        let mut game = GameFlow::session();
        assert_eq!(game.chronicle_entries().count(), 1);
        game.observe(RouteSignals {
            reached_house: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(game.stage(), RouteStage::Branch);
        game.observe(RouteSignals {
            reached_branch: true,
            passed_windway: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(game.stage(), RouteStage::Vine);
        assert_eq!(game.chronicle_entries().count(), 3);
        game.observe(complete()).unwrap();
        assert_eq!(game.stage(), RouteStage::Complete);
        assert!(game.completed_once());
        game.restart();
        assert_eq!(game.stage(), RouteStage::Branch);
        assert!(game.completed_once());
        assert_eq!(game.chronicle_entries().count(), 5);
    }

    #[test]
    fn wrist_controls_are_scoped_to_open_menu_and_active_jewel() {
        let mut game = GameFlow::session();
        game.key(MenuInput::AdjustUp).unwrap();
        assert_eq!(game.solar_hour(), 7.5);
        game.key(MenuInput::Toggle).unwrap();
        assert!(game.is_open());
        game.key(MenuInput::Next).unwrap();
        game.key(MenuInput::AdjustUp).unwrap();
        assert_eq!(game.solar_hour(), 8.0);
        game.key(MenuInput::Previous).unwrap();
        game.key(MenuInput::Previous).unwrap();
        game.key(MenuInput::AdjustDown).unwrap();
        assert!(game.reduced_roll());
        game.key(MenuInput::Close).unwrap();
        assert!(!game.is_open());
    }

    #[test]
    fn save_reloads_preferences_and_durable_completion_at_start_anchor() {
        let (directory, slot) = scratch_slot();
        let mut game = GameFlow::new(Some(slot.clone())).unwrap();
        game.observe(complete()).unwrap();
        game.observe(complete()).unwrap();
        assert_eq!(slot.candidates().unwrap().len(), 1);
        game.key(MenuInput::Toggle).unwrap();
        game.key(MenuInput::Next).unwrap();
        game.key(MenuInput::AdjustDown).unwrap();
        let restored = GameFlow::new(Some(slot)).unwrap();
        assert_eq!(restored.stage(), RouteStage::Branch);
        assert!(restored.completed_once());
        assert_eq!(restored.solar_hour(), 7.0);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn rejected_save_still_finishes_once_in_the_live_session() {
        let (directory, slot) = scratch_slot();
        let mut game = GameFlow::new(Some(slot.clone())).unwrap();
        let other_writer = serde_json::to_vec(&Progress::default()).unwrap();
        slot.publish(0, &other_writer).unwrap();
        let err = game.observe(complete()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::AlreadyExists);
        assert_eq!(game.stage(), RouteStage::Complete);
        assert!(game.completed_once());
        game.observe(complete()).unwrap();
        assert_eq!(slot.candidates().unwrap()[0].payload, other_writer);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn future_version_does_not_fall_back_and_enable_overwriting_the_newer_save() {
        let (directory, slot) = scratch_slot();
        let bytes = serde_json::to_vec(&Progress::default()).unwrap();
        slot.publish(0, &bytes).unwrap();
        let future = br#"{"version":2,"game":"larger Fantasia campaign"}"#;
        slot.publish(1, future).unwrap();
        let result = GameFlow::new(Some(slot.clone()));
        assert!(matches!(result, Err(ref err) if err.kind() == ErrorKind::Unsupported));
        assert_eq!(slot.candidates().unwrap()[0].payload, future);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn malformed_head_recovers_an_earlier_readable_generation() {
        let (directory, slot) = scratch_slot();
        let mut game = GameFlow::new(Some(slot.clone())).unwrap();
        game.observe(complete()).unwrap();
        slot.publish(1, b"bad save json").unwrap();
        let mut recovered = GameFlow::new(Some(slot.clone())).unwrap();
        assert!(recovered.completed_once());
        recovered.key(MenuInput::Toggle).unwrap();
        recovered.key(MenuInput::Next).unwrap();
        recovered.key(MenuInput::AdjustUp).unwrap();
        assert_eq!(slot.candidates().unwrap()[0].revision, 3);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn waypoint_uses_horizontal_bearing_and_separate_elevation() {
        let mut game = GameFlow::session();
        game.seed_solar_hour(24.0);
        assert_eq!(game.solar_hour(), 0.0);
        game.point_to(Vec3::ZERO, 0.0, Vec3::new(0.0, 3.0, 4.0));
        let reading = game.waypoint.unwrap();
        assert_eq!(
            [
                reading.distance_m,
                reading.height_m,
                reading.relative_bearing
            ],
            [5.0, 3.0, 0.0]
        );
        game.restart();
        assert!(game.waypoint.is_none());
    }

    #[test]
    fn wrist_geometry_is_bounded_and_uses_finite_vertices() {
        let mesh = astrolabe(Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::NEG_Z, true);
        assert!(mesh.len() > 300 && mesh.len() < 1000);
        assert_eq!(mesh.len() % 3, 0);
        assert!(
            mesh.iter()
                .all(|v| Vec3::from_array(v.position).length() < 0.2
                    && Vec3::from_array(v.normal).is_normalized())
        );
    }
}
