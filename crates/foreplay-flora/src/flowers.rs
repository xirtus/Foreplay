// SPDX-License-Identifier: MPL-2.0
//! Seeded flower architecture with metric organ charts and a rooted wind pose.

use crate::rng::Rng;
use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

#[path = "flowers_wave_a.rs"]
mod wave_a;
pub use wave_a::FlowerWaterSample;

/// Species represented by authored morphological recipes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FlowerSpecies {
    DogRose,
    ApothecaryRose,
    WildGeranium,
    MothOrchid,
    NakedLady,
    RedSpiderLily,
    OxeyeDaisy,
    SeaThrift,
    EnglishBluebell,
    BeardedIris,
    CornPoppy,
    Daffodil,
    YellowLadysSlipper,
    CommonSunflower,
    FragrantWaterLily,
}

impl FlowerSpecies {
    pub const ALL: [Self; 12] = [
        Self::DogRose,
        Self::ApothecaryRose,
        Self::WildGeranium,
        Self::MothOrchid,
        Self::NakedLady,
        Self::RedSpiderLily,
        Self::OxeyeDaisy,
        Self::SeaThrift,
        Self::EnglishBluebell,
        Self::BeardedIris,
        Self::CornPoppy,
        Self::Daffodil,
    ];

    /// Additional morphology fixtures. `ALL` remains the twelve-specimen gallery.
    pub const WAVE_A: [Self; 3] = [
        Self::YellowLadysSlipper,
        Self::CommonSunflower,
        Self::FragrantWaterLily,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::DogRose => "Dog rose",
            Self::ApothecaryRose => "Apothecary rose",
            Self::WildGeranium => "Wild geranium",
            Self::MothOrchid => "White moth orchid",
            Self::NakedLady => "Naked lady",
            Self::RedSpiderLily => "Red spider lily",
            Self::OxeyeDaisy => "Oxeye daisy",
            Self::SeaThrift => "Sea thrift",
            Self::EnglishBluebell => "English bluebell",
            Self::BeardedIris => "Bearded iris",
            Self::CornPoppy => "Corn poppy",
            Self::Daffodil => "Wild daffodil",
            Self::YellowLadysSlipper => "Yellow lady's-slipper",
            Self::CommonSunflower => "Common sunflower",
            Self::FragrantWaterLily => "Fragrant water lily",
        }
    }

    pub const fn scientific_name(self) -> &'static str {
        match self {
            Self::DogRose => "Rosa canina",
            Self::ApothecaryRose => "Rosa gallica 'Officinalis'",
            Self::WildGeranium => "Geranium maculatum",
            Self::MothOrchid => "Phalaenopsis amabilis",
            Self::NakedLady => "Amaryllis belladonna",
            Self::RedSpiderLily => "Lycoris radiata",
            Self::OxeyeDaisy => "Leucanthemum vulgare",
            Self::SeaThrift => "Armeria maritima",
            Self::EnglishBluebell => "Hyacinthoides non-scripta",
            Self::BeardedIris => "Iris germanica",
            Self::CornPoppy => "Papaver rhoeas",
            Self::Daffodil => "Narcissus pseudonarcissus",
            Self::YellowLadysSlipper => "Cypripedium parviflorum",
            Self::CommonSunflower => "Helianthus annuus",
            Self::FragrantWaterLily => "Nymphaea odorata",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::DogRose => "dog-rose",
            Self::ApothecaryRose => "apothecary-rose",
            Self::WildGeranium => "wild-geranium",
            Self::MothOrchid => "moth-orchid",
            Self::NakedLady => "naked-lady",
            Self::RedSpiderLily => "red-spider-lily",
            Self::OxeyeDaisy => "oxeye-daisy",
            Self::SeaThrift => "sea-thrift",
            Self::EnglishBluebell => "english-bluebell",
            Self::BeardedIris => "bearded-iris",
            Self::CornPoppy => "corn-poppy",
            Self::Daffodil => "daffodil",
            Self::YellowLadysSlipper => "yellow-ladys-slipper",
            Self::CommonSunflower => "common-sunflower",
            Self::FragrantWaterLily => "fragrant-water-lily",
        }
    }

    /// Nominal measure from the planted root to the flowering axis, in metres.
    pub const fn height_m(self) -> f32 {
        match self {
            Self::DogRose => 0.79,
            Self::ApothecaryRose => 0.59,
            Self::WildGeranium => 0.48,
            Self::MothOrchid => 0.51,
            Self::NakedLady => 0.62,
            Self::RedSpiderLily => 0.56,
            Self::OxeyeDaisy => 0.59,
            Self::SeaThrift => 0.21,
            Self::EnglishBluebell => 0.33,
            Self::BeardedIris => 0.71,
            Self::CornPoppy => 0.65,
            Self::Daffodil => 0.31,
            Self::YellowLadysSlipper => 0.32,
            Self::CommonSunflower => 1.55,
            Self::FragrantWaterLily => 0.34,
        }
    }
}

/// Opening controls angular deployment continuously from a bud to full anthesis.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FlowerStage {
    Bud,
    Opening(f32),
    #[default]
    Open,
    Spent,
}

impl FlowerStage {
    fn development(self) -> Development {
        let spread = match self {
            Self::Bud => 0.0,
            Self::Opening(spread) if spread.is_finite() => spread.clamp(0.0, 1.0),
            Self::Opening(_) => 1.0,
            Self::Open | Self::Spent => 1.0,
        };
        Development {
            spread: spread * spread * (3.0 - 2.0 * spread),
            spent: if self == Self::Spent { 1.0 } else { 0.0 },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlowerLod {
    #[default]
    Close,
    Mid,
    Far,
}

impl FlowerLod {
    fn chart_subdivisions(self) -> (u32, u32) {
        match self {
            Self::Close => (16, 8),
            Self::Mid => (8, 4),
            Self::Far => (4, 2),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowerRecipe {
    pub species: FlowerSpecies,
    pub seed: u64,
    pub stage: FlowerStage,
    /// Uniform scale applied to the nominal metric species dimensions.
    pub scale: f32,
}

impl FlowerRecipe {
    pub const fn new(species: FlowerSpecies, seed: u64) -> Self {
        Self {
            species,
            seed,
            stage: FlowerStage::Open,
            scale: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowerWind {
    pub direction: Vec3,
    pub speed_mps: f32,
    pub time_s: f32,
}

impl FlowerWind {
    pub const fn still() -> Self {
        Self {
            direction: Vec3::ZERO,
            speed_mps: 0.0,
            time_s: 0.0,
        }
    }
}

impl Default for FlowerWind {
    fn default() -> Self {
        Self::still()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowerOrgan {
    Stem,
    Leaf,
    Sepal,
    Petal,
    Stamen,
    Center,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowerVertex {
    pub position: Vec3,
    pub normal: Vec3,
    /// Linear RGB, including analytical pigment patterns.
    pub color: [f32; 3],
    /// Longitudinal and transverse chart coordinates, both in [0, 1].
    pub uv: [f32; 2],
    pub organ: FlowerOrgan,
    /// Relative transmission weight for a two-sided foliage material.
    pub transmission: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowerMesh {
    pub vertices: Vec<FlowerVertex>,
    pub indices: Vec<u32>,
}

impl FlowerMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = self.vertices.first()?.position;
        Some(
            self.vertices
                .iter()
                .fold((first, first), |(min, max), vertex| {
                    (min.min(vertex.position), max.max(vertex.position))
                }),
        )
    }
}

/// A persistent, seed-stable organ skeleton. Detail and wind do not regrow it.
#[derive(Clone, Debug)]
pub struct FlowerPlant {
    parts: Vec<Part>,
    height: f32,
    phase: f32,
    bend: f32,
    head_load: f32,
    floating: Option<wave_a::Lily>,
}

impl FlowerPlant {
    pub fn mesh(&self, lod: FlowerLod, wind: FlowerWind) -> FlowerMesh {
        self.mesh_at_water(lod, wind, FlowerWaterSample::flat(self.height))
    }

    /// Pose floating organs against a surface sample in plant-local metres.
    /// Terrestrial recipes ignore the sample.
    pub fn mesh_with_water(
        &self,
        lod: FlowerLod,
        wind: FlowerWind,
        water: FlowerWaterSample,
    ) -> FlowerMesh {
        self.mesh_at_water(lod, wind, water)
    }

    fn mesh_at_water(
        &self,
        lod: FlowerLod,
        wind: FlowerWind,
        water: FlowerWaterSample,
    ) -> FlowerMesh {
        let mut mesher = Mesher {
            mesh: FlowerMesh::default(),
            lod,
            pose: Pose::new(self, wind),
        };
        for &part in &self.parts {
            mesher.part(part);
        }
        if let Some(lily) = &self.floating {
            mesher.lily(lily, water);
        }
        mesher.mesh
    }
}

#[derive(Clone, Copy, Debug)]
struct Development {
    spread: f32,
    spent: f32,
}

#[derive(Clone, Copy, Debug)]
struct Pigment {
    root: Vec3,
    tip: Vec3,
    mark: Vec3,
    vein: f32,
    eye: f32,
}

impl Pigment {
    fn color(self, t: f32, q: f32, phase: f32) -> Vec3 {
        let gradient = self.root.lerp(self.tip, (t * 1.07).min(1.0).sqrt());
        let midrib = (-108.0 * q * q).exp() * (PI * t).sin().max(0.0).sqrt();
        let side_veins = ((t - 0.21 * q.abs() * (1.0 - 0.42 * t)) * 6.0 * TAU)
            .cos()
            .max(0.0)
            .powi(13)
            * (1.0 - q.abs()).sqrt();
        let eye = self.eye * ((0.56 - t) * 2.9).clamp(0.0, 1.0) * (1.0 - 0.72 * q.abs());
        let relief = 0.96 + 0.04 * (8.0 * t + 3.0 * q + phase).sin();
        let coverage = (self.vein * (0.8 * midrib + 0.28 * side_veins) + eye).min(1.0);
        gradient.lerp(self.mark, coverage) * relief
    }
}

fn pigment(root: [f32; 3], tip: [f32; 3], mark: [f32; 3], vein: f32, eye: f32) -> Pigment {
    Pigment {
        root: Vec3::from_array(root),
        tip: Vec3::from_array(tip),
        mark: Vec3::from_array(mark),
        vein,
        eye,
    }
}

fn plain(color: [f32; 3]) -> Pigment {
    pigment(color, color, color, 0.0, 0.0)
}

fn green() -> Pigment {
    pigment(
        [0.027, 0.082, 0.016],
        [0.067, 0.186, 0.039],
        [0.123, 0.237, 0.061],
        0.58,
        0.0,
    )
}

fn stem_green() -> Pigment {
    pigment(
        [0.034, 0.059, 0.014],
        [0.078, 0.148, 0.042],
        [0.125, 0.170, 0.050],
        0.05,
        0.0,
    )
}

#[derive(Clone, Copy, Debug)]
struct Chart {
    // Shape stations at t = 0, 1/5, ... 1. Values are relative half widths.
    width: [f32; 6],
    // Out-of-plane arch, terminal hook, transverse cup, and edge relief.
    arch: f32,
    hook: f32,
    cup: f32,
    ripple: f32,
    lobes: f32,
    // Longitudinal travel lost to a strong terminal hook.
    recurvature: f32,
    torsion: f32,
}

impl Chart {
    fn width_at(self, t: f32) -> f32 {
        let s = t * 5.0;
        let i = (s as usize).min(4);
        let u = s - i as f32;
        let [a, b] = [self.width[i], self.width[i + 1]];
        let slope = |j: usize| match j {
            0 => self.width[1] - self.width[0],
            5 => self.width[5] - self.width[4],
            _ => {
                let left = self.width[j] - self.width[j - 1];
                let right = self.width[j + 1] - self.width[j];
                if left * right <= 0.0 {
                    0.0
                } else {
                    2.0 * left * right / (left + right)
                }
            }
        };
        (a + u
            * (slope(i)
                + u * (3.0 * (b - a) - 2.0 * slope(i) - slope(i + 1)
                    + u * (2.0 * (a - b) + slope(i) + slope(i + 1)))))
        .max(0.005)
    }
}

const BROAD: Chart = Chart {
    width: [0.045, 0.43, 0.75, 0.94, 1.00, 0.49],
    arch: -0.065,
    hook: 0.14,
    cup: 0.13,
    ripple: 0.014,
    lobes: 3.0,
    recurvature: 0.0,
    torsion: 0.0,
};
const OVAL: Chart = Chart {
    width: [0.024, 0.61, 0.93, 0.96, 0.71, 0.012],
    arch: 0.085,
    hook: -0.05,
    cup: -0.09,
    ripple: 0.009,
    lobes: 8.0,
    recurvature: 0.0,
    torsion: 0.0,
};
const STRAP: Chart = Chart {
    width: [0.36, 0.81, 0.95, 0.86, 0.55, 0.009],
    arch: 0.10,
    hook: -0.32,
    cup: -0.055,
    ripple: 0.005,
    lobes: 2.0,
    recurvature: 0.02,
    torsion: 0.0,
};
const SWORD: Chart = Chart {
    width: [0.48, 0.86, 0.93, 0.70, 0.36, 0.009],
    arch: 0.04,
    hook: -0.08,
    cup: 0.09,
    ripple: 0.005,
    lobes: 2.0,
    recurvature: 0.0,
    torsion: 0.0,
};
const RAY: Chart = Chart {
    width: [0.12, 0.62, 0.94, 0.98, 0.91, 0.61],
    arch: 0.035,
    hook: -0.19,
    cup: 0.045,
    ripple: 0.012,
    lobes: 2.0,
    recurvature: 0.0,
    torsion: 0.0,
};
const TEPAL: Chart = Chart {
    width: [0.16, 0.62, 0.95, 1.0, 0.67, 0.025],
    arch: 0.105,
    hook: -0.24,
    cup: 0.12,
    ripple: 0.035,
    lobes: 4.0,
    recurvature: 0.02,
    torsion: 0.0,
};
const SPIDER: Chart = Chart {
    width: [0.31, 0.72, 0.98, 0.89, 0.56, 0.044],
    arch: 0.26,
    hook: -0.49,
    cup: 0.025,
    ripple: 0.056,
    lobes: 6.0,
    recurvature: 0.20,
    torsion: 0.0,
};

#[derive(Clone, Copy, Debug)]
struct Blade {
    origin: Vec3,
    axis: Vec3,
    side: Vec3,
    normal: Vec3,
    length: f32,
    width: f32,
    chart: Chart,
    phase: f32,
    pigment: Pigment,
    organ: FlowerOrgan,
}

impl Blade {
    fn point(self, t: f32, q: f32) -> Vec3 {
        let chart = self.chart;
        let edge = (TAU * (chart.lobes * t + 0.053 * q) + self.phase).sin();
        let width_scale = chart.width_at(t)
            * (1.0 + 0.06 * q * t * (self.phase + 3.4 * t).sin() + chart.ripple * edge * q.powi(4));
        let camber = chart.arch * (PI * t).sin()
            + chart.hook * t.powi(3)
            + chart.cup * width_scale * q * q * (0.25 + 0.75 * t)
            + chart.ripple * edge * q.powi(4) * (PI * t).sin();
        let midrib = (-84.0 * q * q).exp() * (PI * t).sin() * 0.0075;
        let veins = ((t - 0.21 * q.abs() * (1.0 - 0.42 * t)) * 6.0 * TAU)
            .cos()
            .max(0.0)
            .powi(12)
            * (1.0 - 0.61 * q.abs())
            * (PI * t).sin()
            * 0.0025;
        // Hem-round the wide profiles at the exposed distal margin.
        // Narrow, pointed blades already close at the apex.
        let tip_round = 0.22 * chart.width[5] * t.powi(5) * q * q;
        let side = if self.chart.torsion == 0.0 {
            self.side
        } else {
            let roll = self.chart.torsion * t * (0.65 + 0.35 * t);
            let (sin_roll, cos_roll) = roll.sin_cos();
            self.side * cos_roll + self.normal * sin_roll
        };
        self.origin
            + self.axis * (self.length * (t - chart.recurvature * t.powi(4) - tip_round))
            + side * (width_scale * q * self.width * 0.5)
            + self.normal * (self.length * (camber + self.pigment.vein * (midrib + veins)))
    }
}

#[derive(Clone, Copy, Debug)]
struct Tube {
    origin: Vec3,
    control: Vec3,
    end: Vec3,
    root_radius: f32,
    tip_radius: f32,
    pigment: Pigment,
    organ: FlowerOrgan,
}

impl Tube {
    fn center(self, t: f32) -> Vec3 {
        let a = self.origin.lerp(self.control, t);
        let b = self.control.lerp(self.end, t);
        a.lerp(b, t)
    }
}

/// A connected rolled corolla, including the tube and its flared lobed rim.
#[derive(Clone, Copy, Debug)]
struct Corolla {
    base: Vec3,
    axis: Vec3,
    right: Vec3,
    front: Vec3,
    length: f32,
    radii: [f32; 3],
    lobes: u32,
    split: f32,
    flare: f32,
    pigment: Pigment,
}

#[derive(Clone, Copy, Debug)]
enum Part {
    Blade(Blade),
    Tube(Tube),
    Corolla(Corolla),
    Slipper(wave_a::Slipper),
    SunDisk(wave_a::SunDisk),
}

const GOLDEN_ANGLE: f32 = 2.399_963_1;

fn circular(angle: f32) -> Vec3 {
    Vec3::new(angle.cos(), 0.0, angle.sin())
}

fn frame(axis: Vec3) -> [Vec3; 2] {
    let reference = if axis.y.abs() > 0.88 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let right = reference.cross(axis).normalize();
    [right, axis.cross(right)]
}

#[derive(Clone, Copy, Debug)]
struct Head {
    root: Vec3,
    axis: Vec3,
    right: Vec3,
    up: Vec3,
}

impl Head {
    fn new(root: Vec3, axis: Vec3) -> Self {
        let axis = axis.normalize();
        let [right, up] = frame(axis);
        Self {
            root,
            axis,
            right,
            up,
        }
    }

    fn radial(self, angle: f32) -> Vec3 {
        self.right * angle.cos() + self.up * angle.sin()
    }
}

struct Grower {
    rng: Rng,
    scale: f32,
    stage: Development,
    parts: Vec<Part>,
}

impl Grower {
    fn varied(&mut self, magnitude: f32) -> f32 {
        self.rng.range(-magnitude, magnitude)
    }

    fn tube(
        &mut self,
        origin: Vec3,
        control: Vec3,
        end: Vec3,
        radii: [f32; 2],
        pigment: Pigment,
        organ: FlowerOrgan,
    ) -> Tube {
        let tube = Tube {
            origin,
            control,
            end,
            root_radius: radii[0],
            tip_radius: radii[1],
            pigment,
            organ,
        };
        self.parts.push(Part::Tube(tube));
        tube
    }

    fn stem(&mut self, origin: Vec3, control: Vec3, end: Vec3, radii: [f32; 2]) -> Tube {
        self.tube(origin, control, end, radii, stem_green(), FlowerOrgan::Stem)
    }

    fn blade(
        &mut self,
        origin: Vec3,
        axis: Vec3,
        facing: Vec3,
        dimensions: [f32; 2],
        mut chart: Chart,
        mut pigment: Pigment,
        organ: FlowerOrgan,
    ) -> Blade {
        let axis = axis.normalize();
        let mut side = facing.cross(axis).normalize_or_zero();
        if side == Vec3::ZERO {
            side = frame(axis)[0];
        }
        if matches!(organ, FlowerOrgan::Petal) {
            chart.hook -= 0.47 * self.stage.spent;
            pigment.tip = pigment
                .tip
                .lerp(Vec3::new(0.28, 0.107, 0.054), 0.34 * self.stage.spent);
        }
        let blade = Blade {
            origin,
            axis,
            side,
            normal: axis.cross(side).normalize(),
            length: dimensions[0] * (1.0 + self.rng.gauss() * 0.046),
            width: dimensions[1] * (1.0 + self.rng.gauss() * 0.057),
            chart,
            phase: self.rng.range(0.0, TAU),
            pigment,
            organ,
        };
        self.parts.push(Part::Blade(blade));
        blade
    }

    fn leaf(&mut self, origin: Vec3, axis: Vec3, dimensions: [f32; 2], chart: Chart) {
        self.blade(
            origin,
            axis,
            Vec3::Y,
            dimensions,
            chart,
            green(),
            FlowerOrgan::Leaf,
        );
    }

    fn petal(
        &mut self,
        head: Head,
        phase: f32,
        root_radius: f32,
        tilt: f32,
        dimensions: [f32; 2],
        mut chart: Chart,
        pigment: Pigment,
    ) -> Blade {
        let radial = head.radial(phase);
        let tilt = tilt + (1.30 - tilt) * (1.0 - self.stage.spread) + self.varied(0.072);
        let opening = 0.48 + 0.52 * self.stage.spread;
        chart.cup += (1.0 - self.stage.spread) * 0.16;
        self.blade(
            head.root + radial * root_radius,
            radial * tilt.cos() + head.axis * tilt.sin(),
            head.axis,
            [
                dimensions[0] * opening,
                dimensions[1] * (0.51 + 0.49 * self.stage.spread),
            ],
            chart,
            pigment,
            FlowerOrgan::Petal,
        )
    }

    fn whorl(
        &mut self,
        head: Head,
        count: u32,
        start: f32,
        radius: f32,
        tilt: f32,
        dimensions: [f32; 2],
        chart: Chart,
        pigment: Pigment,
    ) {
        for i in 0..count {
            let angle = start + TAU * i as f32 / count as f32 + self.varied(0.086);
            self.petal(head, angle, radius, tilt, dimensions, chart, pigment);
        }
    }

    fn sepals(&mut self, head: Head, count: u32, length: f32) {
        for i in 0..count {
            let radial = head.radial(TAU * i as f32 / count as f32);
            let origin = head.root - 0.07 * length * head.axis + radial * 0.095 * length;
            self.blade(
                origin,
                radial - 0.1 * head.axis,
                -head.axis,
                [length, 0.31 * length],
                SWORD,
                green(),
                FlowerOrgan::Sepal,
            );
        }
    }

    // Quadratic filaments carry a distinct pollen-bearing anther segment.
    fn stamens(
        &mut self,
        head: Head,
        count: u32,
        radius: f32,
        height: f32,
        flare: f32,
        palette: [Pigment; 2],
    ) {
        for i in 0..count {
            let angle = TAU * i as f32 / count as f32 + self.varied(0.13);
            let radial = head.radial(angle);
            let foot = head.root + radial * radius;
            let rise = height * (0.76 + self.rng.f() * 0.31);
            let crest = foot + head.axis * rise + radial * flare;
            let control = foot + head.axis * (0.53 * rise) + radial * (0.23 * flare);
            let thickness = (height * 0.051).min(0.00095 * self.scale);
            self.tube(
                foot,
                control,
                crest,
                [thickness, thickness * 0.51],
                palette[0],
                FlowerOrgan::Stamen,
            );
            let tangent = (crest - control).normalize();
            let anther = crest + tangent * (thickness * 2.9) + radial * (thickness * 1.6);
            self.tube(
                crest,
                crest.lerp(anther, 0.55),
                anther,
                [thickness * 1.5, thickness * 0.91],
                palette[1],
                FlowerOrgan::Stamen,
            );
        }
    }

    fn corolla(
        &mut self,
        head: Head,
        length: f32,
        radii: [f32; 3],
        rim: [f32; 2],
        lobes: u32,
        pigment: Pigment,
    ) {
        self.parts.push(Part::Corolla(Corolla {
            base: head.root,
            axis: head.axis,
            right: head.right,
            front: head.up,
            length,
            radii,
            lobes,
            split: rim[0],
            flare: rim[1],
            pigment,
        }));
    }
}

impl Grower {
    fn fan_leaves(&mut self, bases: &[Vec3], phase: f32, dimensions: [f32; 2], chart: Chart) {
        for (i, &base) in bases.iter().enumerate() {
            let outward = circular(phase + i as f32 * GOLDEN_ANGLE + self.varied(0.24));
            let elevation = 0.43 + 0.48 * (i % 3) as f32;
            let axis = outward * elevation.cos() + Vec3::Y * elevation.sin();
            self.leaf(base, axis, dimensions, chart);
        }
    }

    fn rose_foliage(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..7 {
            let base = stem.center(0.13 + i as f32 * 0.105);
            let outward = circular(phase + i as f32 * GOLDEN_ANGLE);
            let tip = base + (outward * 0.099 + Vec3::Y * 0.038) * s;
            let axis = (tip - base).normalize();
            let rachis = self.stem(
                base,
                base.lerp(tip, 0.51) + Vec3::Y * 0.008 * s,
                tip,
                [0.00145 * s, 0.00048 * s],
            );
            for pair in 0..2 {
                let station = rachis.center(0.36 + pair as f32 * 0.28);
                for sign in [-1.0, 1.0] {
                    let side = Vec3::Y.cross(outward) * sign;
                    self.leaf(
                        station,
                        axis * 0.63 + side * 0.76 + Vec3::Y * 0.08,
                        [(0.043 - 0.004 * pair as f32) * s, 0.025 * s],
                        OVAL,
                    );
                }
            }
            self.leaf(tip, axis, [0.048 * s, 0.027 * s], OVAL);
        }
    }

    fn roses(&mut self, stem: Tube, phase: f32, double: bool) {
        let s = self.scale;
        self.rose_foliage(stem, phase);
        let head = Head::new(stem.end, Vec3::Y + circular(phase) * 0.34);
        self.sepals(head, 5, 0.028 * s);
        let pink = pigment(
            [0.66, 0.20, 0.31],
            [0.86, 0.47, 0.57],
            [0.74, 0.31, 0.46],
            0.18,
            0.2,
        );
        let crimson = pigment(
            [0.31, 0.016, 0.070],
            [0.67, 0.073, 0.22],
            [0.50, 0.029, 0.16],
            0.16,
            0.13,
        );
        if double {
            for (i, count) in [7, 8, 6, 5].into_iter().enumerate() {
                let row = i as f32;
                let inner = Head {
                    root: head.root + head.axis * (row * 0.0027 * s),
                    ..head
                };
                self.whorl(
                    inner,
                    count,
                    phase + row * 0.51,
                    (0.010 - row * 0.00155) * s,
                    -0.08 + row * 0.30,
                    [(0.046 - row * 0.0071) * s, (0.036 - row * 0.0048) * s],
                    Chart {
                        cup: 0.20,
                        ripple: 0.022,
                        ..BROAD
                    },
                    crimson,
                );
            }
        } else {
            self.whorl(
                head,
                5,
                phase,
                0.004 * s,
                0.04,
                [0.039 * s, 0.035 * s],
                BROAD,
                pink,
            );
        }
        self.stamens(
            head,
            if double { 15 } else { 26 },
            0.0057 * s,
            0.011 * s,
            0.0079 * s,
            [plain([0.59, 0.41, 0.074]), plain([0.96, 0.68, 0.11])],
        );
        let tip = head.root + head.axis * 0.006 * s;
        self.tube(
            head.root,
            head.root.lerp(tip, 0.65),
            tip,
            [0.0063 * s, 0.0044 * s],
            plain([0.44, 0.28, 0.065]),
            FlowerOrgan::Center,
        );
    }

    fn geranium(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..5 {
            let outward = circular(phase + i as f32 * GOLDEN_ANGLE);
            let start = stem.center(0.14 + i as f32 * 0.132);
            let hub = start + (outward * 0.068 + Vec3::Y * 0.028) * s;
            self.stem(
                start,
                start.lerp(hub, 0.58) - Vec3::Y * 0.011 * s,
                hub,
                [0.00125 * s, 0.00064 * s],
            );
            for lobe in -2_i32..=2 {
                let radial = circular(phase + i as f32 * GOLDEN_ANGLE + lobe as f32 * 0.77);
                let shrink = 1.0 - 0.14 * lobe.abs() as f32;
                self.leaf(
                    hub,
                    radial + Vec3::Y * 0.16,
                    [0.070 * shrink * s, 0.029 * shrink * s],
                    Chart {
                        width: [0.17, 0.82, 1.0, 0.77, 0.61, 0.03],
                        ripple: 0.018,
                        lobes: 8.0,
                        ..OVAL
                    },
                );
            }
        }
        let petals = pigment(
            [0.78, 0.56, 0.68],
            [0.62, 0.30, 0.63],
            [0.32, 0.055, 0.27],
            0.63,
            0.4,
        );
        for i in 0..3 {
            let az = phase + i as f32 * TAU / 3.0;
            let outward = circular(az);
            let base = stem.center(0.79 + i as f32 * 0.069);
            let end = base + (outward * (0.094 - 0.013 * i as f32) + Vec3::Y * 0.044) * s;
            self.stem(
                base,
                base.lerp(end, 0.44) + Vec3::Y * 0.016 * s,
                end,
                [0.0012 * s, 0.00056 * s],
            );
            let head = Head::new(end, Vec3::Y + outward * 0.38);
            self.sepals(head, 5, 0.013 * s);
            self.whorl(
                head,
                5,
                az,
                0.0018 * s,
                0.10,
                [0.0195 * s, 0.0125 * s],
                BROAD,
                petals,
            );
            self.stamens(
                head,
                10,
                0.0014 * s,
                0.0067 * s,
                0.003 * s,
                [plain([0.44, 0.28, 0.38]), plain([0.24, 0.07, 0.17])],
            );
        }
    }

    fn orchid(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..5 {
            let az = phase + (i % 2) as f32 * PI + self.varied(0.28);
            let leaf_size = s * (1.0 - 0.080 * i as f32);
            self.leaf(
                Vec3::Y * (0.016 + i as f32 * 0.0037) * s,
                circular(az) + Vec3::Y * (0.34 + i as f32 * 0.14),
                [0.262 * leaf_size, 0.069 * leaf_size],
                STRAP,
            );
        }
        let white = pigment(
            [0.54, 0.54, 0.29],
            [0.90, 0.89, 0.81],
            [0.74, 0.69, 0.46],
            0.10,
            0.17,
        );
        let lip = pigment(
            [0.90, 0.47, 0.039],
            [0.91, 0.87, 0.74],
            [0.45, 0.012, 0.14],
            0.59,
            0.45,
        );
        for i in 0..4 {
            let outward = circular(phase + (i % 2) as f32 * 1.18 - 0.35);
            let start = stem.center(0.50 + i as f32 * 0.155);
            let end = start
                + (outward * (0.100 - i as f32 * 0.011) + Vec3::Y * (0.025 - i as f32 * 0.012)) * s;
            self.stem(
                start,
                start.lerp(end, 0.62) + Vec3::Y * 0.015 * s,
                end,
                [0.0019 * s, 0.00125 * s],
            );
            let head = Head::new(end, outward + Vec3::Y * 0.34);
            let head = Head {
                right: head.up,
                up: -head.right,
                ..head
            };
            let size = (1.0 - 0.10 * i as f32) * s;
            for (i, az) in [0.0, 2.20, -2.20].into_iter().enumerate() {
                let radial = head.radial(az);
                let tilt = -0.10 + 1.40 * (1.0 - self.stage.spread);
                let chart = if i == 0 {
                    Chart {
                        width: [0.023, 0.56, 0.89, 0.98, 0.79, 0.34],
                        ..OVAL
                    }
                } else {
                    OVAL
                };
                self.blade(
                    head.root + radial * 0.002 * s,
                    radial * tilt.cos() + head.axis * tilt.sin(),
                    head.axis,
                    [0.052 * size, (0.012 + 0.011 * self.stage.spread) * size],
                    chart,
                    white,
                    FlowerOrgan::Sepal,
                );
            }
            let center = Head {
                root: head.root + head.axis * 0.004 * s,
                ..head
            };
            for az in [1.22, -1.22] {
                self.petal(
                    center,
                    az,
                    0.0025 * s,
                    0.02,
                    [0.048 * size, 0.042 * size],
                    Chart {
                        width: [0.039, 0.38, 0.87, 1.0, 0.91, 0.39],
                        cup: 0.085,
                        ..BROAD
                    },
                    white,
                );
            }
            let labellum = self.petal(
                center,
                PI,
                0.0009 * s,
                0.63,
                [0.024 * size, 0.019 * size],
                Chart {
                    hook: -0.27,
                    cup: 0.44,
                    ..BROAD
                },
                lip,
            );
            for az in [PI - 0.50, PI + 0.50] {
                self.petal(
                    center,
                    az,
                    0.0008 * s,
                    0.68,
                    [0.013 * size, 0.0088 * size],
                    OVAL,
                    lip,
                );
            }
            for side in [-1.0, 1.0] {
                let base = labellum.point(0.93, side * 0.38);
                let end = base + (center.axis * 0.006 + center.up * (side * 0.012)) * size;
                let control = base.lerp(end, 0.61) - center.right * 0.007 * size;
                self.tube(
                    base,
                    control,
                    end,
                    [0.00084 * size, 0.00025 * size],
                    lip,
                    FlowerOrgan::Petal,
                );
            }
            let column = center.root + center.axis * 0.017 * size + center.right * 0.003 * size;
            self.tube(
                center.root,
                center.root.lerp(column, 0.55),
                column,
                [0.004 * size, 0.0029 * size],
                lip,
                FlowerOrgan::Center,
            );
        }
    }

    fn lilies(&mut self, stem: Tube, phase: f32, spider: bool) {
        let s = self.scale;
        let petals = if spider {
            pigment(
                [0.32, 0.008, 0.016],
                [0.79, 0.025, 0.046],
                [0.88, 0.16, 0.12],
                0.19,
                0.0,
            )
        } else {
            pigment(
                [0.77, 0.63, 0.44],
                [0.84, 0.29, 0.41],
                [0.75, 0.21, 0.34],
                0.52,
                0.01,
            )
        };
        let count = if spider {
            4 + self.rng.below(3) as u32
        } else {
            6 + self.rng.below(3) as u32
        };
        for i in 0..count {
            let az = phase + i as f32 * TAU / count as f32 + self.varied(0.13);
            let outward = circular(az);
            let end =
                stem.end + (outward * if spider { 0.046 } else { 0.066 } + Vec3::Y * 0.033) * s;
            self.stem(
                stem.end,
                stem.end.lerp(end, 0.53) + Vec3::Y * 0.007 * s,
                end,
                [0.0026 * s, 0.0014 * s],
            );
            let head = Head::new(end, outward * 0.79 + Vec3::Y * (0.75 + self.varied(0.23)));
            if spider {
                self.whorl(
                    head,
                    6,
                    0.4,
                    0.003 * s,
                    0.12,
                    [0.073 * s, 0.008 * s],
                    SPIDER,
                    petals,
                );
                self.stamens(
                    head,
                    6,
                    0.003 * s,
                    0.092 * s,
                    0.048 * s,
                    [petals, plain([0.78, 0.34, 0.035])],
                );
            } else {
                let axis = head.axis;
                let mouth = Head {
                    root: head.root + axis * 0.013 * s,
                    ..head
                };
                self.corolla(
                    head,
                    0.015 * s,
                    [0.0027 * s, 0.008 * s, 0.014 * s],
                    [0.01, 0.04],
                    6,
                    petals,
                );
                self.whorl(
                    mouth,
                    6,
                    0.6,
                    0.011 * s,
                    0.30,
                    [0.065 * s, 0.026 * s],
                    TEPAL,
                    petals,
                );
                self.stamens(
                    mouth,
                    6,
                    0.0045 * s,
                    0.037 * s,
                    0.012 * s,
                    [plain([0.78, 0.47, 0.40]), plain([0.69, 0.28, 0.062])],
                );
            }
        }
    }

    fn daisy(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..9 {
            let az = phase + i as f32 * GOLDEN_ANGLE;
            let size = 1.0 - i as f32 * 0.062;
            self.leaf(
                stem.center(0.02 + i as f32 * 0.075),
                circular(az) + Vec3::Y * 0.47,
                [0.084 * size * s, 0.023 * size * s],
                Chart {
                    width: [0.13, 0.39, 0.60, 0.92, 0.91, 0.041],
                    ripple: 0.033,
                    ..OVAL
                },
            );
        }
        let head = Head::new(stem.end, Vec3::Y + circular(phase) * 0.34);
        let rays = pigment(
            [0.69, 0.73, 0.45],
            [0.91, 0.92, 0.86],
            [0.69, 0.73, 0.61],
            0.28,
            0.13,
        );
        self.sepals(head, 12, 0.015 * s);
        let count = 18 + self.rng.below(4) as u32;
        self.whorl(
            head,
            count,
            phase,
            0.0115 * s,
            0.05,
            [0.032 * s, 0.0064 * s],
            RAY,
            rays,
        );
        let top = head.root + head.axis * 0.0047 * s;
        let disk = pigment(
            [0.52, 0.26, 0.011],
            [0.86, 0.57, 0.041],
            [0.94, 0.63, 0.07],
            0.2,
            0.0,
        );
        self.corolla(
            head,
            0.0051 * s,
            [0.0108 * s, 0.0132 * s, 0.0014 * s],
            [0.0, 0.0],
            5,
            disk,
        );
        for i in 0..67 {
            let r = ((i as f32 + 0.41) / 67.0).sqrt();
            let az = phase + i as f32 * GOLDEN_ANGLE;
            let foot = top + head.radial(az) * (r * 0.0124 * s) - head.axis * (r * r * 0.0046 * s);
            let tip = foot + head.axis * 0.00165 * s;
            self.tube(
                foot,
                foot.lerp(tip, 0.47),
                tip,
                [0.00056 * s, 0.00082 * s],
                disk,
                FlowerOrgan::Center,
            );
        }
    }

    fn thrift(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        self.fan_leaves(
            &[Vec3::Y * 0.004 * s; 18],
            phase,
            [0.119 * s, 0.0044 * s],
            STRAP,
        );
        let pink = pigment(
            [0.67, 0.27, 0.32],
            [0.89, 0.44, 0.62],
            [0.75, 0.16, 0.36],
            0.37,
            0.26,
        );
        for i in 0..24 {
            let az = phase + i as f32 * GOLDEN_ANGLE;
            let y = 1.0 - (i as f32 + 0.5) * (0.97 / 24.0);
            let axis = circular(az) * (1.0 - y * y).sqrt() + Vec3::Y * y;
            let end = stem.end + axis * (0.016 * s);
            self.stem(
                stem.end,
                stem.end.lerp(end, 0.5),
                end,
                [0.001 * s, 0.0005 * s],
            );
            let head = Head::new(end, axis);
            self.corolla(
                head,
                0.0074 * s * (0.61 + 0.39 * self.stage.spread),
                [
                    0.00067 * s,
                    0.0013 * s,
                    (0.0022 + 0.0021 * self.stage.spread) * s,
                ],
                [0.18, 0.36],
                5,
                pink,
            );
        }
    }

    fn bluebell(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        self.fan_leaves(
            &[Vec3::Y * 0.007 * s; 5],
            phase,
            [0.258 * s, 0.0148 * s],
            STRAP,
        );
        let blue = pigment(
            [0.18, 0.15, 0.41],
            [0.30, 0.24, 0.69],
            [0.19, 0.15, 0.55],
            0.49,
            0.0,
        );
        for i in 0..6 {
            let outward = circular(phase + self.varied(0.57));
            let base = stem.center(0.51 + i as f32 * 0.087);
            let end = base + (outward * (0.039 - i as f32 * 0.0037) + Vec3::Y * 0.0037) * s;
            self.stem(
                base,
                base.lerp(end, 0.58) + Vec3::Y * 0.017 * s,
                end,
                [0.00107 * s, 0.00058 * s],
            );
            let head = Head::new(end, -Vec3::Y + outward * (0.24 + self.varied(0.12)));
            self.corolla(
                head,
                (0.034 - i as f32 * 0.0027) * s,
                [
                    0.0028 * s,
                    0.0061 * s,
                    (0.004 + 0.006 * self.stage.spread) * s,
                ],
                [0.13, 0.47],
                6,
                blue,
            );
        }
    }

    fn iris(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..7 {
            let angle = phase + i as f32 * 0.46 - 1.38;
            let axis = Vec3::Y + circular(angle) * (0.22 + (i as f32 - 3.0).abs() * 0.18);
            self.blade(
                Vec3::Y * 0.007 * s,
                axis,
                circular(phase + PI / 2.0),
                [0.49 * s, 0.032 * s],
                SWORD,
                green(),
                FlowerOrgan::Leaf,
            );
        }
        let head = Head::new(stem.end, Vec3::Y + circular(phase) * 0.15);
        let violet = pigment(
            [0.38, 0.34, 0.32],
            [0.36, 0.20, 0.59],
            [0.13, 0.051, 0.31],
            0.58,
            0.18,
        );
        let beard = pigment(
            [0.88, 0.68, 0.15],
            [0.33, 0.17, 0.53],
            [0.96, 0.78, 0.17],
            0.42,
            0.56,
        );
        self.sepals(head, 3, 0.026 * s);
        for i in 0..3 {
            let az = phase + i as f32 * TAU / 3.0;
            self.petal(
                head,
                az,
                0.006 * s,
                0.14,
                [0.094 * s, 0.049 * s],
                Chart {
                    arch: 0.10,
                    hook: -0.61,
                    ripple: 0.041,
                    ..TEPAL
                },
                beard,
            );
            self.petal(
                head,
                az + TAU / 6.0,
                0.0041 * s,
                1.20,
                [0.080 * s, 0.044 * s],
                Chart {
                    arch: 0.04,
                    hook: 0.15,
                    cup: 0.24,
                    ripple: 0.035,
                    ..BROAD
                },
                violet,
            );
            if self.stage.spread > 0.05 {
                let radial = head.radial(az);
                let start = head.root + head.axis * (0.010 * s) + radial * 0.015 * s;
                let end = start + radial * 0.027 * s + head.axis * 0.006 * s;
                self.tube(
                    start,
                    start.lerp(end, 0.5) + head.axis * 0.0036 * s,
                    end,
                    [0.003 * s, 0.0011 * s],
                    plain([0.84, 0.48, 0.031]),
                    FlowerOrgan::Center,
                );
            }
        }
    }

    fn poppy(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..6 {
            let angle = phase + i as f32 * GOLDEN_ANGLE;
            let base = stem.center(i as f32 * 0.105);
            self.leaf(
                base,
                circular(angle) + Vec3::Y * 0.39,
                [0.112 * s, 0.028 * s],
                Chart {
                    ripple: 0.031,
                    lobes: 5.0,
                    ..OVAL
                },
            );
        }
        let head = Head::new(stem.end, Vec3::Y + circular(phase) * 0.30);
        let red = pigment(
            [0.12, 0.012, 0.021],
            [0.86, 0.075, 0.043],
            [0.16, 0.014, 0.032],
            0.34,
            0.72,
        );
        let chart = Chart {
            arch: 0.01,
            hook: 0.20,
            cup: 0.15,
            ripple: 0.054,
            lobes: 4.6,
            ..BROAD
        };
        self.whorl(
            head,
            2,
            phase,
            0.003 * s,
            0.09,
            [0.057 * s, 0.066 * s],
            chart,
            red,
        );
        self.whorl(
            head,
            2,
            phase + PI / 2.0,
            0.0034 * s,
            0.24,
            [0.055 * s, 0.061 * s],
            chart,
            red,
        );
        self.stamens(
            head,
            31,
            0.0075 * s,
            0.013 * s,
            0.008 * s,
            [plain([0.16, 0.038, 0.047]), plain([0.058, 0.016, 0.035])],
        );
        let capsule = plain([0.17, 0.27, 0.081]);
        let top = head.root + head.axis * 0.0146 * s;
        self.tube(
            head.root,
            head.root.lerp(top, 0.61),
            top,
            [0.0068 * s, 0.005 * s],
            capsule,
            FlowerOrgan::Center,
        );
        self.corolla(
            Head { root: top, ..head },
            0.002 * s,
            [0.005 * s, 0.0065 * s, 0.00065 * s],
            [0.0, 0.04],
            8,
            capsule,
        );
    }

    fn daffodil(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        self.fan_leaves(
            &[Vec3::Y * 0.009 * s; 5],
            phase,
            [0.255 * s, 0.013 * s],
            SWORD,
        );
        let head = Head::new(stem.end, circular(phase) + Vec3::Y * 0.04);
        let tepals = pigment(
            [0.80, 0.64, 0.18],
            [0.91, 0.84, 0.37],
            [0.86, 0.69, 0.22],
            0.26,
            0.0,
        );
        let corona = pigment(
            [0.82, 0.49, 0.044],
            [0.96, 0.70, 0.075],
            [0.89, 0.59, 0.017],
            0.39,
            0.13,
        );
        self.whorl(
            head,
            6,
            0.31,
            0.005 * s,
            -0.03,
            [0.036 * s, 0.022 * s],
            TEPAL,
            tepals,
        );
        self.corolla(
            head,
            0.034 * s,
            [
                0.0045 * s,
                0.0084 * s,
                (0.008 + 0.012 * self.stage.spread) * s,
            ],
            [0.056, 0.19],
            7,
            corona,
        );
        self.stamens(
            head,
            6,
            0.0026 * s,
            0.028 * s,
            0.0036 * s,
            [plain([0.85, 0.60, 0.045]), plain([0.96, 0.78, 0.12])],
        );
    }
}

/// Grow a specimen from a recipe. The reference metric is metres with +Y up.
pub fn grow_flower(recipe: &FlowerRecipe) -> FlowerPlant {
    let mut rng = Rng::new(recipe.seed);
    let scale = if recipe.scale.is_finite() {
        recipe.scale.clamp(0.05, 25.0)
    } else {
        1.0
    };
    let height = recipe.species.height_m() * scale * rng.range(0.88, 1.12);
    let phase = rng.range(0.0, TAU);
    let mut grower = Grower {
        rng,
        scale,
        stage: recipe.stage.development(),
        parts: Vec::new(),
    };
    if recipe.species == FlowerSpecies::FragrantWaterLily {
        let lily = grower.water_lily(phase);
        return FlowerPlant {
            parts: grower.parts,
            height,
            phase,
            bend: 0.0,
            head_load: 0.0,
            floating: Some(lily),
        };
    }
    let [lean, twist, radius, bend] = match recipe.species {
        FlowerSpecies::DogRose | FlowerSpecies::ApothecaryRose => [0.20, 0.028, 0.0067, 0.065],
        FlowerSpecies::MothOrchid => [0.39, 0.18, 0.0048, 0.10],
        FlowerSpecies::EnglishBluebell => [0.23, -0.15, 0.0033, 0.18],
        FlowerSpecies::Daffodil => [0.15, -0.10, 0.0039, 0.15],
        FlowerSpecies::NakedLady | FlowerSpecies::RedSpiderLily => [0.065, -0.037, 0.0060, 0.07],
        FlowerSpecies::BeardedIris => [0.070, -0.022, 0.0069, 0.075],
        FlowerSpecies::WildGeranium => [0.12, -0.092, 0.0037, 0.12],
        FlowerSpecies::OxeyeDaisy | FlowerSpecies::CornPoppy => [0.11, -0.073, 0.0030, 0.17],
        FlowerSpecies::SeaThrift => [0.17, -0.11, 0.0018, 0.19],
        FlowerSpecies::YellowLadysSlipper => [0.14, 0.035, 0.0043, 0.09],
        FlowerSpecies::CommonSunflower => [0.15, -0.13, 0.0123, 0.068],
        FlowerSpecies::FragrantWaterLily => unreachable!("floating habit uses anchored tethers"),
    };
    let control = height * (Vec3::Y * 0.74 + circular(phase - 0.4) * twist);
    let end = height * (Vec3::Y + circular(phase) * lean);
    let stem = grower.stem(
        Vec3::ZERO,
        control,
        end,
        [radius * scale, radius * scale * 0.42],
    );
    match recipe.species {
        FlowerSpecies::DogRose => grower.roses(stem, phase, false),
        FlowerSpecies::ApothecaryRose => grower.roses(stem, phase, true),
        FlowerSpecies::WildGeranium => grower.geranium(stem, phase),
        FlowerSpecies::MothOrchid => grower.orchid(stem, phase),
        FlowerSpecies::NakedLady => grower.lilies(stem, phase, false),
        FlowerSpecies::RedSpiderLily => grower.lilies(stem, phase, true),
        FlowerSpecies::OxeyeDaisy => grower.daisy(stem, phase),
        FlowerSpecies::SeaThrift => grower.thrift(stem, phase),
        FlowerSpecies::EnglishBluebell => grower.bluebell(stem, phase),
        FlowerSpecies::BeardedIris => grower.iris(stem, phase),
        FlowerSpecies::CornPoppy => grower.poppy(stem, phase),
        FlowerSpecies::Daffodil => grower.daffodil(stem, phase),
        FlowerSpecies::YellowLadysSlipper => grower.ladys_slipper(stem, phase),
        FlowerSpecies::CommonSunflower => grower.sunflower(stem, phase),
        FlowerSpecies::FragrantWaterLily => unreachable!("floating habit uses anchored tethers"),
    }
    FlowerPlant {
        parts: grower.parts,
        height,
        phase,
        bend,
        head_load: if recipe.species == FlowerSpecies::CommonSunflower {
            0.55
        } else {
            0.0
        },
        floating: None,
    }
}

#[derive(Clone, Copy)]
struct Pose {
    direction: Vec3,
    lateral: Vec3,
    lag: f32,
    speed: f32,
    deflection: f32,
    height: f32,
    head_load: f32,
}

impl Pose {
    fn new(plant: &FlowerPlant, wind: FlowerWind) -> Self {
        let direction = if wind.direction.is_finite() {
            Vec3::new(wind.direction.x, 0.0, wind.direction.z).normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let time = if wind.time_s.is_finite() {
            wind.time_s
        } else {
            0.0
        };
        let speed = if wind.speed_mps.is_finite() && direction != Vec3::ZERO {
            (wind.speed_mps.max(0.0) / 8.0).min(2.0)
        } else {
            0.0
        };
        let lag = (time * (1.6 + speed * 0.6)).rem_euclid(TAU) + plant.phase - plant.head_load;
        Self {
            direction,
            lateral: Vec3::Y.cross(direction),
            lag,
            speed,
            deflection: plant.height * plant.bend * speed * (0.67 + 0.30 * lag.sin()),
            height: plant.height,
            head_load: plant.head_load,
        }
    }

    fn bend(self, point: Vec3) -> Vec3 {
        let h = (point.y / self.height).clamp(0.0, 1.35);
        let direction = self.direction + self.lateral * (0.16 * (self.lag - 2.2 * h).sin());
        let sway = h * h * self.deflection;
        let dip = sway * h * h * self.head_load * (0.36 + 0.12 * self.lag.cos());
        point + direction * sway - Vec3::Y * dip
    }

    fn flutter(self, blade: Blade, t: f32, q: f32) -> Vec3 {
        let stiffness = match blade.organ {
            FlowerOrgan::Petal => 0.097,
            FlowerOrgan::Leaf => 0.116,
            FlowerOrgan::Sepal => 0.026,
            _ => 0.0,
        };
        let load =
            self.direction.dot(blade.normal) * 0.66 + self.direction.dot(blade.axis) * 0.26 + 0.15;
        let oscillation = (2.7 * self.lag + blade.phase - 3.5 * t + q * 0.55).sin()
            + 0.29 * (5.8 * self.lag - 4.0 * t + blade.phase).sin();
        // Clamp displacement at the blade's root while allowing the thin margin
        // to twist around a less flexible centerline.
        let tip_flex = blade.length * t * t * stiffness;
        let twist = 0.26 * q * (1.0 - 0.43 * t);
        blade.normal * (tip_flex * self.speed * load * (0.63 + 0.33 * oscillation + twist))
    }
}

struct Mesher {
    mesh: FlowerMesh,
    lod: FlowerLod,
    pose: Pose,
}

impl Mesher {
    fn part(&mut self, part: Part) {
        match part {
            Part::Blade(blade) => self.blade(blade),
            Part::Tube(tube) => self.tube(tube),
            Part::Corolla(corolla) => self.corolla(corolla),
            Part::Slipper(slipper) => self.slipper(slipper),
            Part::SunDisk(disk) => self.sun_disk(disk),
        }
    }

    fn vertex(
        &mut self,
        point: Vec3,
        normal: Vec3,
        color: Vec3,
        uv: [f32; 2],
        organ: FlowerOrgan,
        transmission: f32,
    ) {
        self.mesh.vertices.push(FlowerVertex {
            position: point,
            normal,
            color: color.to_array(),
            uv,
            organ,
            transmission,
        });
    }

    fn grid_indices(&mut self, start: u32, rows: u32, cols: u32, flip: bool) {
        let stride = cols + 1;
        for i in 0..rows {
            for j in 0..cols {
                let a = start + i * stride + j;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                let triangles = if flip {
                    [a, c, b, b, c, d]
                } else {
                    [a, b, c, b, d, c]
                };
                self.mesh.indices.extend_from_slice(&triangles);
            }
        }
    }

    fn blade(&mut self, blade: Blade) {
        let start = self.mesh.vertices.len() as u32;
        let (rows, cols) = self.lod.chart_subdivisions();
        let pose = self.pose;
        let point = |t: f32, q: f32| {
            let position = blade.point(t, q);
            pose.bend(position + pose.flutter(blade, t, q))
        };
        let transmission = match blade.organ {
            FlowerOrgan::Petal => 0.72,
            FlowerOrgan::Leaf => 0.26,
            _ => 0.12,
        };
        for i in 0..=rows {
            let t = i as f32 / rows as f32;
            for j in 0..=cols {
                let u = j as f32 / cols as f32;
                let q = u.mul_add(2.0, -1.0);
                let along = point((t + 0.001).min(1.0), q) - point((t - 0.001).max(0.0), q);
                let across = point(t, (q + 0.003).min(1.0)) - point(t, (q - 0.003).max(-1.0));
                let normal = along.cross(across).try_normalize().unwrap_or(blade.normal);
                self.vertex(
                    point(t, q),
                    normal,
                    blade.pigment.color(t, q, blade.phase),
                    [t, u],
                    blade.organ,
                    transmission,
                );
            }
        }
        self.grid_indices(start, rows, cols, true);
    }

    fn tube(&mut self, tube: Tube) {
        let start = self.mesh.vertices.len() as u32;
        let (chart_rows, chart_sides) = self.lod.chart_subdivisions();
        let straight = tube.origin.lerp(tube.end, 0.5).distance(tube.control);
        let curved = straight > 0.0012 * self.pose.height;
        let rows = if curved { chart_rows / 2 } else { 1 };
        let sides = if tube.organ == FlowerOrgan::Stem {
            chart_sides.max(4)
        } else {
            4
        };
        let pose = self.pose;
        let axis = (tube.end - tube.origin).normalize();
        let [right, _] = frame(axis);
        let point = |t: f32, theta: f32| {
            let center = tube.center(t);
            let tangent = ((tube.control - tube.origin) * (1.0 - t)
                + (tube.end - tube.control) * t)
                .normalize();
            let cross = (right - tangent * tangent.dot(right)).normalize();
            let front = tangent.cross(cross);
            let prime = (1.0 - t) * tube.root_radius + t * tube.tip_radius;
            let radius = prime * (0.975 + 0.028 * (3.0 * theta + 2.1 * t).cos());
            pose.bend(center + (cross * theta.cos() + front * theta.sin()) * radius)
        };
        for i in 0..=rows {
            let t = i as f32 / rows as f32;
            for j in 0..=sides {
                let q = j as f32 / sides as f32;
                let theta = if j == sides { 0.0 } else { TAU * q };
                let position = point(t, theta);
                let along = point((t + 0.009).min(1.0), theta) - point((t - 0.009).max(0.0), theta);
                let across = point(t, theta + 0.03) - point(t, theta - 0.03);
                let fallback = (position - pose.bend(tube.center(t))).normalize_or_zero();
                let normal = across.cross(along).try_normalize().unwrap_or(fallback);
                self.vertex(
                    position,
                    normal,
                    tube.pigment.color(t, 0.0, theta * 2.0),
                    [t, q],
                    tube.organ,
                    0.0,
                );
            }
        }
        self.grid_indices(start, rows, sides, false);
    }

    fn corolla(&mut self, corolla: Corolla) {
        let start = self.mesh.vertices.len() as u32;
        let (chart_rows, chart_sides) = self.lod.chart_subdivisions();
        let rows = chart_rows / 2;
        let sides = corolla.lobes * chart_sides;
        let pose = self.pose;
        let point = |t: f32, angle: f32| {
            let [base, middle, lip] = corolla.radii;
            let edge = (0.5 + 0.5 * (angle * corolla.lobes as f32).cos()).powi(2);
            let axial = t - corolla.split * t.powi(5) * (1.0 - edge);
            let radius = base * (1.0 - t).powi(2) + 2.0 * middle * t * (1.0 - t) + lip * t * t;
            let rolled = radius * (1.0 + corolla.flare * t.powi(5) * edge);
            let vector = corolla.right * angle.cos() + corolla.front * angle.sin();
            let flutter = vector.dot(pose.direction)
                * (2.7 * pose.lag - 2.5 * t + angle).sin()
                * pose.speed
                * lip
                * 0.078
                * t.powi(3);
            pose.bend(
                corolla.base
                    + corolla.axis * (axial * corolla.length)
                    + vector * (rolled + flutter),
            )
        };
        for i in 0..=rows {
            let t = i as f32 / rows as f32;
            for j in 0..=sides {
                let q = j as f32 / sides as f32;
                let angle = if j == sides { 0.0 } else { TAU * q };
                let along = point((t + 0.003).min(1.0), angle) - point((t - 0.003).max(0.0), angle);
                let across = point(t, angle + 0.004) - point(t, angle - 0.004);
                let normal = across.cross(along).try_normalize().unwrap_or(corolla.right);
                let lobe = (angle * corolla.lobes as f32).sin();
                self.vertex(
                    point(t, angle),
                    normal,
                    corolla.pigment.color(t, lobe, angle),
                    [t, q],
                    FlowerOrgan::Petal,
                    0.62,
                );
            }
        }
        self.grid_indices(start, rows, sides, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_recipe_builds_a_finite_indexed_mesh_with_nested_lod() {
        for species in FlowerSpecies::ALL {
            let plant = grow_flower(&FlowerRecipe::new(species, 128));
            let close = plant.mesh(FlowerLod::Close, FlowerWind::still());
            let mid = plant.mesh(FlowerLod::Mid, FlowerWind::still());
            let far = plant.mesh(FlowerLod::Far, FlowerWind::still());
            assert!(close.triangle_count() > mid.triangle_count(), "{species:?}");
            assert!(mid.triangle_count() > far.triangle_count(), "{species:?}");
            assert!(far.triangle_count() > 50, "{species:?}");
            for mesh in [&close, &mid, &far] {
                let (min, max) = mesh.bounds().unwrap();
                assert!(
                    min.y > -0.006 && max.y > species.height_m() * 0.75,
                    "{species:?}"
                );
                assert!(
                    mesh.vertices.iter().any(|v| v.organ == FlowerOrgan::Petal),
                    "{species:?}"
                );
                assert!(
                    mesh.vertices.iter().all(|v| v.position.is_finite()
                        && v.normal.is_finite()
                        && (v.normal.length() - 1.0).abs() < 1.0e-3
                        && v.uv.iter().all(|x| (0.0..=1.0).contains(x))
                        && v.color.iter().all(|x| (0.0..=1.0).contains(x))),
                    "{species:?}"
                );
                for indices in mesh.indices.chunks_exact(3) {
                    let a = mesh.vertices[indices[0] as usize].position;
                    let b = mesh.vertices[indices[1] as usize].position;
                    let c = mesh.vertices[indices[2] as usize].position;
                    assert!((b - a).cross(c - a).length_squared() > 0.0, "{species:?}");
                }
            }
            for vertex in &far.vertices {
                // The first ring of a given 4-sided stem may have a different
                // local normal at lower detail, but its sample is identical.
                assert!(
                    close
                        .vertices
                        .iter()
                        .any(|v| v.position == vertex.position && v.organ == vertex.organ),
                    "{species:?}: {vertex:?}"
                );
            }
        }
    }

    #[test]
    fn wind_changes_surface_pose_without_moving_the_root_or_rebuilding_organs() {
        let recipe = FlowerRecipe::new(FlowerSpecies::WildGeranium, 314);
        let plant = grow_flower(&recipe);
        let still = plant.mesh(FlowerLod::Mid, FlowerWind::still());
        let copy = grow_flower(&recipe).mesh(FlowerLod::Mid, FlowerWind::still());
        assert_eq!(still, copy);
        let wind = FlowerWind {
            direction: Vec3::X,
            speed_mps: 5.0,
            time_s: 1.0,
        };
        let first = plant.mesh(FlowerLod::Mid, wind);
        let next = plant.mesh(
            FlowerLod::Mid,
            FlowerWind {
                time_s: 1.5,
                ..wind
            },
        );
        assert_eq!(still.indices, first.indices);
        assert_eq!(first.indices, next.indices);
        assert!((still.vertices[0].position - first.vertices[0].position).length() < 1.0e-5);
        assert!(
            still
                .vertices
                .iter()
                .zip(&first.vertices)
                .any(|(a, b)| (a.position - b.position).length() > 0.012)
        );
        assert!(
            first
                .vertices
                .iter()
                .zip(&next.vertices)
                .any(|(a, b)| (a.position - b.position).length() > 0.003)
        );
        assert!(
            first
                .vertices
                .iter()
                .zip(&next.vertices)
                .all(|(a, b)| a.uv == b.uv && a.organ == b.organ)
        );
    }

    #[test]
    fn anthesis_opens_the_corolla_and_spent_petals_lose_turgor() {
        let recipe = FlowerRecipe::new(FlowerSpecies::DogRose, 92);
        let mesh_at = |stage| {
            grow_flower(&FlowerRecipe { stage, ..recipe }).mesh(FlowerLod::Mid, FlowerWind::still())
        };
        let bud = mesh_at(FlowerStage::Bud);
        let opening = mesh_at(FlowerStage::Opening(0.5));
        let open = mesh_at(FlowerStage::Open);
        let spent = mesh_at(FlowerStage::Spent);
        let horizontal_extent = |mesh: &FlowerMesh| {
            let points = mesh
                .vertices
                .iter()
                .filter(|v| v.organ == FlowerOrgan::Petal);
            let (lo, hi) = points.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p.position.x), hi.max(p.position.x))
            });
            hi - lo
        };
        assert!(horizontal_extent(&bud) < horizontal_extent(&opening));
        assert!(horizontal_extent(&opening) < horizontal_extent(&open));
        assert_ne!(open, spent);
        assert_eq!(bud.indices, open.indices);
        assert_eq!(bud.vertices[0], open.vertices[0]);
    }

    #[test]
    fn leafless_scaped_species_keep_flowers_on_pedicels_and_lack_foliage() {
        for species in [FlowerSpecies::NakedLady, FlowerSpecies::RedSpiderLily] {
            let plant = grow_flower(&FlowerRecipe::new(species, 9));
            let mesh = plant.mesh(FlowerLod::Mid, FlowerWind::still());
            assert!(!mesh.vertices.iter().any(|v| v.organ == FlowerOrgan::Leaf));
            assert!(
                plant
                    .parts
                    .iter()
                    .filter(|part| matches!(part, Part::Tube(t) if t.organ == FlowerOrgan::Stem))
                    .count()
                    > 4
            );
        }
    }
}
