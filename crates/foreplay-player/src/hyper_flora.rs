// SPDX-License-Identifier: MPL-2.0
//! Golden canopy and living ground cover. All trunk origins and axes
//! come from placed GDS trees. The render layer owns no gameplay state.
//! A local implementation of the same root / child scatter used on the
//! coast adds soft plants only on exposed, load-bearing landscape.
use crate::{
    hyper_draw::climate::Sky,
    hyper_geometry::HyperGeometry,
    showcase_grove::stock::{self, Form},
};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use foreplay_core::biome_patch::{PatchConfig, PatchSite, PatchSpecies};
use foreplay_player::hyper::{ground::Ground, session::Campaign};
use std::{collections::BTreeMap, ops::Range};
use wgpu::{util::DeviceExt, *};

#[path = "hyper_canopy.rs"]
mod canopy;
#[path = "hyper_groundcover.rs"]
mod groundcover;
#[path = "hyper_sprays.rs"]
mod sprays;
use groundcover::Profile;

const CELL: f32 = 12.;
const SIDE: i32 = 35;
const LIMIT: usize = 25 * (SIDE * SIDE) as usize + 25 * 42 * 3 + 512;
const VARIETY: usize = 3;
const FORMS: [Form; 8] = [
    Form::Broadleaf,
    Form::Fir,
    Form::Palm,
    Form::Bay,
    Form::Fern,
    Form::Flowers,
    Form::Tuft,
    Form::Sedge,
];
const ANCHORS: usize = 3 * VARIETY;
const TREES: usize = 2 * ANCHORS;
const TUFT: usize = ANCHORS + 6 * VARIETY;
const MEADOW: usize = ANCHORS + FORMS.len() * VARIETY;
const BATCHES: usize = MEADOW + VARIETY;
const FAR: f32 = 25.;
type Point = [f32; 8];
type Cell = (i32, i32);
type Field = BTreeMap<Cell, Vec<(usize, Point)>>;
fn scramble(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}
fn fraction(x: u32) -> f32 {
    (scramble(x) >> 8) as f32 / 16777216.
}
fn instance(p: Vec3, scale: f32, yaw: f32, seed: u32) -> Point {
    let (s, c) = yaw.sin_cos();
    [
        p.x,
        p.y,
        p.z,
        scale,
        s,
        c,
        0.80 + 0.39 * fraction(seed),
        fraction(seed ^ 0xa00b_cda9),
    ]
}
fn position(t: &Point) -> Vec3 {
    Vec3::new(t[0], t[1], t[2])
}
fn cell(p: Vec3) -> Cell {
    ((p.x / CELL).floor() as i32, (p.z / CELL).floor() as i32)
}
// Field instances store the fade distance in the integral part of spin.w.
// Two signed 8-bit slopes fit exactly in its fractional bits. The tree path
// reserves [0,1) there for the per-anchor detail radius.
fn soil(dx: f32, dz: f32) -> f32 {
    let byte = |a: f32| (128. + a.clamp(-1., 1.) * 127.).round();
    FAR - 1. + (byte(dx) * 256. + byte(dz)) / 65536.
}
fn expose(f: &Ground, water: f32, x: f32, z: f32) -> Option<f32> {
    let h = f.landscape.as_ref()?.sample(x, z)?;
    // Some exhibit floors sit just 57.5 mm off the ground. Keep living
    // cover out from under slabs and from boards or walls at the waterline.
    (h > water + 0.17
        && f.floor(x, z, h + 1.9) <= h + 0.018
        && !f.obstructed(Vec3::new(x, h + 0.19, z)))
    .then_some(h)
}
fn patch(
    f: &Ground,
    water: f32,
    (ix, iz): Cell,
    profile: Option<&Profile>,
) -> Result<Vec<(usize, Point)>, String> {
    let mut out = vec![];
    let Some(field) = &f.landscape else {
        return Ok(out);
    };
    let min = Vec2::new(ix as f32, iz as f32) * CELL;
    let cfg = PatchConfig {
        min,
        max: min + Vec2::splat(CELL),
        spacing: 1.23,
        wavelength: 7.9,
        min_normal_y: 0.84,
        seed: 0xcee9_a71e,
        root_limit: 42,
        children_per_root: 2,
    };
    let plant = |assembly, radius, weight, preferred_density| PatchSpecies {
        assembly,
        radius,
        weight,
        preferred_density,
    };
    let canopy = [
        plant("bay", 0.54, 0.8, 0.81),
        plant("fern", 0.45, 1.7, 0.66),
        plant("reed", 0.26, 2.9, 0.42),
    ];
    let child = [
        plant("reed", 0.24, 2.5, 0.42),
        plant("bloom", 0.24, 1., 0.64),
    ];
    let layers = cfg.scatter(&canopy, &child, |x, z| {
        let h = expose(f, water, x, z)?;
        let a = field.sample(x - 0.72, z)?;
        let b = field.sample(x + 0.72, z)?;
        let c = field.sample(x, z - 0.72)?;
        let d = field.sample(x, z + 0.72)?;
        let normal = Vec3::new(a - b, 1.44, c - d).normalize();
        let wet = ((a + b + c + d) * 0.25 - h).clamp(-0.22, 0.22);
        if [x - 0.46, x + 0.46]
            .into_iter()
            .any(|x| expose(f, water, x, z).is_none())
            || [z + 0.46, z - 0.46]
                .into_iter()
                .any(|z| expose(f, water, x, z).is_none())
        {
            return None;
        }
        Some(PatchSite {
            height: h,
            normal,
            clearance: 0.85,
            suitability: (0.87 + wet + normal.x * 0.22).clamp(0., 1.),
        })
    })?;
    let tile = profile.map(|p| p.tile((ix, iz)));
    for layer in layers {
        let p = &layer.placement.point;
        let seed = p.seed as u32;
        let (form, height) = if let Some(tile) = &tile {
            let Some(spray) = tile.spray(p.position, seed) else {
                continue;
            };
            spray
        } else {
            match layer.placement.assembly_id.as_str() {
                "bay" => (3, 0.8),
                "fern" => (4, 0.72),
                "bloom" => (5, 0.94),
                _ => (7, 0.86),
            }
        };
        out.push((
            ANCHORS + form * VARIETY + seed as usize % VARIETY,
            instance(
                p.position - Vec3::Y * 0.02,
                p.scale.x * height,
                p.rotation_yaw,
                seed,
            ),
        ));
    }
    blades(f, water, (ix, iz), profile.is_some(), false, &mut out);
    Ok(out)
}

/// One root in each 3×3 group stays visible into the middle distance.
/// Reuse the exact root, pigment, phase and slope in both cache bands.
/// A tile crossing cannot scatter previously visible grass a second time.
fn blades(
    f: &Ground,
    water: f32,
    (ix, iz): Cell,
    extended: bool,
    sparse: bool,
    out: &mut Vec<(usize, Point)>,
) {
    let Some(field) = &f.landscape else { return };
    let step = if sparse { 3 } else { 1 };
    for j in (0..SIDE).step_by(step) {
        for i in (0..SIDE).step_by(step) {
            let x = i + SIDE * ix;
            let z = j + SIDE * iz;
            let seed = scramble(
                (x as u32).wrapping_mul(0xcc48e02b) ^ (z as u32).wrapping_mul(0x3751aaed) ^ 475,
            );
            let x = (x as f32 + fraction(seed)) * CELL / SIDE as f32;
            let z = (z as f32 + fraction(seed ^ 85383)) * CELL / SIDE as f32;
            let lush = (0.52
                + 0.21 * (x * 0.86 - z * 0.38).sin()
                + 0.15 * (z * 1.63 + x * 0.21).sin()
                + 0.18 * (x * 0.27 + z * 0.61).cos())
            .clamp(0., 1.);
            if fraction(seed ^ 194) > lush * 0.93 + 0.23 {
                continue;
            }
            let Some(y) = expose(f, water, x, z) else {
                continue;
            };
            let Some(h) = field.sample(x + 0.28, z + 0.20) else {
                continue;
            };
            if (h - y).abs() > 0.14 {
                continue;
            }
            let variant = if lush < 0.32 {
                2
            } else if fraction(seed ^ 4) > 0.68 {
                0
            } else {
                1
            };
            let scale = (0.57 + 0.81 * lush) * (0.65 + 0.61 * fraction(seed ^ 1523));
            let mut point = instance(
                Vec3::new(x, y, z),
                scale,
                std::f32::consts::TAU * fraction(seed ^ 91),
                seed,
            );
            // Spin.w is otherwise an unused [0,1) value before slope packing.
            if extended {
                let perennial = i % 3 == 0 && j % 3 == 0;
                let life = fraction(seed ^ 0x6238);
                if perennial {
                    point[3] *= 1.13;
                    point[7] = (26. + 22. * life).floor();
                } else {
                    point[7] = (16. + 9. * life).floor();
                }
                // Warmer straw in dry pockets and cooler dense stands.
                point[6] = (point[6] + (0.6 - lush) * 0.26).clamp(0.73, 1.31);
            }
            out.push((TUFT + variant, point));
        }
    }
    // Align the footprint of broad sprays to the height field, even on
    // cross-slopes. Calculate gradients on entry to a cell only.
    for (_, point) in out {
        let [x, y, z, ..] = *point;
        let h = |a, b| field.sample(a, b).unwrap_or(y);
        let packed = soil(
            (h(x + 0.25, z) - h(x - 0.25, z)) * 2.,
            (h(x, z + 0.25) - h(x, z - 0.25)) * 2.,
        );
        point[7] = if point[7] >= 1. {
            point[7] + packed.fract()
        } else {
            packed
        };
    }
}

struct Cover {
    // (original draw index, assembly index and transform)
    trees: Vec<(usize, usize, Point)>,
    field: Field,
    profile: Option<Profile>,
    fringe: Field,
    near: Option<Cell>,
    sets: [Vec<Point>; BATCHES],
    active: Vec<Point>,
    scratch_plots: Vec<Vec3>,
}
impl Cover {
    fn mount(game: &Campaign, archive: &std::path::Path) -> Result<Self, String> {
        let mut trees = Vec::new();
        for (i, placement) in game.placements.iter().enumerate() {
            let (model, t, _) = placement.draw();
            // Mirrors the three measured canopy mesh bounds in scene/meshes.
            let form = match model {
                7216 => 0,
                7215 => 1,
                9464 => 2,
                _ => continue,
            };
            let scale = t.z_axis.truncate().length() * 100.;
            let root = t.w_axis.truncate();
            if !(0.10..=2.).contains(&scale) || !root.is_finite() {
                continue;
            }
            let yaw = t.y_axis.x.atan2(t.y_axis.z);
            let seed = scramble(i as u32);
            trees.push((
                i,
                form * VARIETY + seed as usize % VARIETY,
                instance(root, scale, yaw, seed),
            ));
        }
        Ok(Self {
            profile: Profile::load(archive, game.map)?,
            trees,
            field: Field::new(),
            fringe: Field::new(),
            near: None,
            sets: std::array::from_fn(|_| Vec::new()),
            active: Vec::new(),
            scratch_plots: Vec::new(),
        })
    }
    fn refresh(&mut self, floor: &Ground, water: f32, eye: Vec3) -> Result<(), String> {
        let (a, b) = cell(eye);
        if self.near == Some((a, b)) {
            return Ok(());
        }
        self.field
            .retain(|&(x, z), _| (a - x).abs() <= 2 && (b - z).abs() <= 2);
        for x in a - 2..=a + 2 {
            for z in b - 2..=b + 2 {
                if let std::collections::btree_map::Entry::Vacant(slot) = self.field.entry((x, z)) {
                    slot.insert(patch(floor, water, (x, z), self.profile.as_ref())?);
                }
            }
        }
        if self.profile.is_some() {
            let ring = |x: i32, z: i32| (3..=4).contains(&(x - a).abs().max((z - b).abs()));
            self.fringe.retain(|&(x, z), _| ring(x, z));
            for x in a - 4..=a + 4 {
                for z in b - 4..=b + 4 {
                    if ring(x, z) {
                        self.fringe.entry((x, z)).or_insert_with(|| {
                            let mut roots = Vec::new();
                            blades(floor, water, (x, z), true, true, &mut roots);
                            roots
                        });
                    }
                }
            }
        }
        self.near = Some((a, b));
        Ok(())
    }
    fn batch(
        &mut self,
        game: &Campaign,
        eye: Vec3,
        mut mask: impl FnMut(usize, bool),
    ) -> Result<[Range<u32>; BATCHES], String> {
        let water = game.water.map_or(-100., |w| w.1);
        self.refresh(&game.floor, water, eye)?;
        for batch in &mut self.sets {
            batch.clear();
        }
        for &(i, kind, t) in &self.trees {
            let d = position(&t).distance_squared(eye);
            let active = d < 255. * 255.;
            mask(i, active);
            if active {
                let radius = (47. + 10. * t[7]) * t[3].sqrt().clamp(0.67, 1.25);
                let lod = if d < radius * radius {
                    kind
                } else {
                    kind + ANCHORS
                };
                self.sets[lod].push(t);
            }
        }
        self.scratch_plots.clear();
        self.scratch_plots
            .extend(game.field_sites().map(|s| s.position));
        for &(kind, t) in self.field.values().chain(self.fringe.values()).flatten() {
            let at = position(&t);
            if self
                .scratch_plots
                .iter()
                .any(|p| p.distance_squared(at) < 1.65)
            {
                continue;
            }
            let d = eye.distance_squared(at);
            let radius = t[7].floor();
            let kind = if (TUFT..TUFT + VARIETY).contains(&kind) && d > 10.5 * 10.5 {
                MEADOW + kind - TUFT
            } else {
                kind
            };
            if d < radius * radius && !game.play.building_blocked(at, 0.10) {
                self.sets[kind].push(t);
            }
        }
        self.active.clear();
        let spans = std::array::from_fn(|i| {
            let first = self.active.len() as u32;
            self.active.extend_from_slice(&self.sets[i]);
            first..self.active.len() as u32
        });
        if self.active.len() > LIMIT {
            return Err("Plant instance budget exceeded".into());
        }
        Ok(spans)
    }
}

#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy)]
#[repr(C)]
struct Vertex {
    p: [f32; 3],
    color: u32,
    normal: [i8; 4],
}
fn stock_mesh() -> (Vec<Vertex>, [Range<u32>; BATCHES]) {
    let mut buffer = Vec::new();
    let spans = std::array::from_fn(|i| {
        let first = buffer.len() as u32;
        let (base, fine) = if i < ANCHORS {
            (i, true)
        } else if i < MEADOW {
            (i - ANCHORS, i >= TREES)
        } else {
            (TUFT - ANCHORS + i - MEADOW, false)
        };
        canopy::emit(&mut buffer, FORMS[base / VARIETY], base % VARIETY, fine);
        first..buffer.len() as u32
    });
    (buffer, spans)
}

/// Bounds of all wind phases in plant space, with an extra world-space
/// margin for player deflection. Include the origin as grass shrinks into it.
#[derive(Clone, Copy)]
struct Crown {
    height: f32,
    radius: f32,
}
impl Crown {
    fn bound(group: &[Vertex]) -> Self {
        let height = 0.5 * group.iter().map(|v| v.p[1]).fold(0., f32::max);
        let radius = group
            .iter()
            .map(|v| Vec3::from_array(v.p).distance_squared(Vec3::Y * height))
            .fold(height * height, f32::max)
            .sqrt();
        Self { height, radius }
    }
}

struct Planes([Vec4; 6]);
impl Planes {
    fn new(clip: Mat4) -> Self {
        let [x, y, z, w] = [0, 1, 2, 3].map(|i| clip.row(i));
        // WebGPU homogeneous coordinates have 0 <= z <= w.
        Self(
            [w + x, w - x, w + y, w - y, z, w - z]
                .map(|p| p / p.truncate().length().max(f32::EPSILON)),
        )
    }
    fn contains(&self, center: Vec3, r: f32) -> bool {
        let p = center.extend(1.);
        self.0.iter().all(|n| n.dot(p) >= -r)
    }
}

/// Single stream [camera only | both | shadow only | rejected]. Each pass
/// draws one contiguous span. Offscreen casters remain in the light frustum.
fn cull(
    points: &mut [Point],
    start: u32,
    shape: Crown,
    camera: &Planes,
    light: &Planes,
) -> [Range<u32>; 2] {
    let (mut shade, mut main, mut end) = (0, 0, 0);
    for i in 0..points.len() {
        let p = points[i];
        let center = position(&p) + Vec3::Y * shape.height * p[3];
        let radius = shape.radius * p[3] + if p[7] >= 1. { 0.83 } else { 0.38 };
        let visible = camera.contains(center, radius);
        let shadow = light.contains(center, radius);
        if !visible && !shadow {
            continue;
        }
        points[end] = p;
        if visible {
            points.swap(end, main);
            if !shadow {
                points.swap(main, shade);
                shade += 1;
            }
            main += 1;
        }
        end += 1;
    }
    [
        start..start + main as u32,
        start + shade as u32..start + end as u32,
    ]
}

pub(super) struct Grove {
    cover: Cover,
    enabled: bool,
    uniform: Buffer,
    group: BindGroup,
    vertices: Buffer,
    ranges: [Range<u32>; BATCHES],
    models: Buffer,
    instances: [Range<u32>; BATCHES],
    crowns: [Crown; BATCHES],
    spans: [[Range<u32>; 2]; BATCHES],
    main: RenderPipeline,
    depth: RenderPipeline,
}
pub(super) struct Lighting {
    pub clip: Mat4,
    pub sun: Mat4,
    pub eye: Vec3,
    pub sky: Sky,
    pub time: f32,
}
use crate::hyper_draw::precache::{Bank, Stage as Key};
use crate::showcase_draw::warmup::checked;
pub(super) fn compile(d: &Device, format: TextureFormat, bank: &mut Bank) -> Result<(), String> {
    let (layout, shader) = checked(d, || {
        let slot = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty,
            count: None,
        };
        let inputs = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                slot(
                    0,
                    BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: BufferSize::new(192),
                    },
                ),
                slot(
                    1,
                    BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                ),
                slot(2, BindingType::Sampler(SamplerBindingType::Filtering)),
            ],
        });
        let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&inputs), Some(&HyperGeometry::detail_layout(d))],
            immediate_size: 0,
        });
        let shader = d.create_shader_module(include_wgsl!("hyper_flora.wgsl"));

        (layout, shader)
    })?;
    let target = [Some(format.into())];
    let pipe = |shadow: bool| {
        d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(if shadow {
                "Botanical shade"
            } else {
                "Living cover"
            }),
            layout: Some(&layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some(if shadow { "sun" } else { "vs" }),
                compilation_options: Default::default(),
                buffers: &[
                    Some(VertexBufferLayout {
                        array_stride: 20,
                        step_mode: VertexStepMode::Vertex,
                        attributes: &vertex_attr_array![0=>Float32x3,1=>Uint32,2=>Snorm8x4],
                    }),
                    Some(VertexBufferLayout {
                        array_stride: 32,
                        step_mode: VertexStepMode::Instance,
                        attributes: &vertex_attr_array![3=>Float32x4,4=>Float32x4],
                    }),
                ],
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some(if shadow { "shadow" } else { "fs" }),
                compilation_options: PipelineCompilationOptions {
                    constants: &[("srgb", if format.is_srgb() { 1. } else { 0. })],
                    ..Default::default()
                },
                targets: if shadow { &[] } else { &target },
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };

    bank.compile(d, &[Key::Canopy, Key::CanopySun], |k| {
        pipe(k == Key::CanopySun)
    })
}
impl Grove {
    pub fn new(
        d: &Device,
        q: &Queue,
        bank: &Bank,
        game: &Campaign,
        archive: &std::path::Path,
    ) -> Result<Self, String> {
        let cover = Cover::mount(game, archive)?;
        let guard = d.push_error_scope(ErrorFilter::Validation);
        let (plants, ranges) = stock_mesh();
        let crowns = std::array::from_fn(|i| {
            let r = &ranges[i];
            Crown::bound(&plants[r.start as usize..r.end as usize])
        });
        let vertices = d.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Golden plant assemblies"),
            contents: bytemuck::cast_slice(&plants),
            usage: BufferUsages::VERTEX,
        });
        let models = d.create_buffer(&BufferDescriptor {
            label: Some("Root, scale, rotation and hue"),
            size: LIMIT as u64 * 32,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform = d.create_buffer(&BufferDescriptor {
            label: Some("Canopy climate"),
            size: 192,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spray = sprays::texture(d, q);
        let sampler = d.create_sampler(&SamplerDescriptor {
            label: Some("Branch lines"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 2,
            ..Default::default()
        });
        let main = bank.get(Key::Canopy);
        let depth = bank.get(Key::CanopySun);
        let inputs = main.get_bind_group_layout(0);
        let group = d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &inputs,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&spray),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        });
        if let Some(e) = pollster::block_on(guard.pop()) {
            return Err(e.to_string());
        }
        Ok(Self {
            cover,
            enabled: false,
            uniform,
            group,
            vertices,
            ranges,
            models,
            instances: std::array::from_fn(|_| 0..0),
            crowns,
            spans: std::array::from_fn(|_| [0..0, 0..0]),
            main,
            depth,
        })
    }
    pub fn prepare(
        &mut self,
        q: &Queue,
        scene: &HyperGeometry,
        game: &Campaign,
        lights: Lighting,
    ) -> Result<(), String> {
        if !scene.detail.enabled {
            if self.enabled {
                for &(index, _, _) in &self.cover.trees {
                    scene.set_hidden(index, false);
                }
            }
            self.enabled = false;
            return Ok(());
        }
        self.enabled = true;
        let Lighting {
            clip,
            sun,
            eye,
            sky,
            time,
        } = lights;
        let mut frame = [0f32; 48];
        frame[..16].copy_from_slice(&clip.to_cols_array());
        frame[16..32].copy_from_slice(&sun.to_cols_array());
        frame[32..36].copy_from_slice(&eye.extend(time).to_array());
        frame[36..40].copy_from_slice(&sky.light.extend(sky.day).to_array());
        let mut climate = [0.; crate::hyper_draw::climate::WORDS];
        sky.write(&mut climate);
        frame[40..44].copy_from_slice(&climate[12..16]);
        frame[44..].copy_from_slice(&game.player.position.extend(0.).to_array());
        q.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&frame));
        self.instances = self
            .cover
            .batch(game, eye, |i, flag| scene.set_hidden(i, flag))?;
        let camera = Planes::new(clip);
        let light = Planes::new(sun);
        for (i, r) in self.instances.iter().enumerate() {
            self.spans[i] = cull(
                &mut self.cover.active[r.start as usize..r.end as usize],
                r.start,
                self.crowns[i],
                &camera,
                &light,
            );
        }
        if !self.cover.active.is_empty() {
            q.write_buffer(&self.models, 0, bytemuck::cast_slice(&self.cover.active));
        }
        Ok(())
    }
    pub fn counts(&self) -> (usize, usize) {
        if !self.enabled {
            return (0, 0);
        }
        let trees = self.instances[..TREES]
            .iter()
            .map(|range| range.len())
            .sum::<usize>();
        (trees, self.cover.active.len() - trees)
    }
    pub fn draw(&self, pass: &mut RenderPass<'_>, surface: &HyperGeometry, shadow: bool) {
        if !self.enabled || self.cover.active.is_empty() {
            return;
        }
        pass.set_pipeline(if shadow { &self.depth } else { &self.main });
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_bind_group(1, &surface.detail.group, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_vertex_buffer(1, self.models.slice(..));
        for (geometry, spans) in self.ranges.iter().zip(&self.spans) {
            let instances = &spans[usize::from(shadow)];
            if !instances.is_empty() {
                pass.draw(geometry.clone(), instances.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plant_mesh_budget_and_finite_normals() {
        let (plants, ranges) = stock_mesh();
        assert_eq!(std::mem::size_of::<Vertex>(), 20);
        assert!(!plants.is_empty() && plants.len() * 20 < 4 << 20);
        for (i, r) in ranges.iter().enumerate() {
            let g = &plants[r.start as usize..r.end as usize];
            assert_eq!(g.len() % 3, 0);
            assert!(
                g.iter()
                    .all(|v| v.p.iter().all(|x| x.is_finite()) && (0..=3).contains(&v.normal[3]))
            );
            let h = g.iter().map(|v| v.p[1]).fold(0.0_f32, f32::max);
            assert!(h > 0.05 && h <= 21., "{i} {h}");
        }
        for i in 0..ANCHORS {
            let near = ranges[i].len();
            let far = ranges[i + ANCHORS].len();
            assert!(far * 3 < near && near < 5500 * 3);
            assert!(
                plants[ranges[i].start as usize..ranges[i].end as usize]
                    .iter()
                    .all(|v| {
                        let n = v.normal;
                        let len = Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32).length();
                        (125. ..=129.).contains(&len)
                    })
            );
        }
        eprintln!(
            "{} mesh bytes, {} instance capacity",
            plants.len() * 20,
            LIMIT * 32
        );
        let (again, _) = stock_mesh();
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&plants),
            bytemuck::cast_slice::<_, u8>(&again)
        );
    }
    #[test]
    fn footprints_pack_both_slope_signs() {
        for (x, z) in [(-1., 0.), (0.3, -0.7), (-0.5, 0.93), (0., 0.), (1., 1.)] {
            let packed = soil(x, z);
            assert_eq!(packed.floor(), FAR - 1.);
            let bytes = (packed.fract() * 65536.) as u32;
            let map = |v: u32| (v as f32 - 128.) / 127.;
            assert!((map(bytes >> 8) - x).abs() < 0.004);
            assert!((map(bytes & 255) - z).abs() < 0.004);
        }
    }
    #[test]
    fn offscreen_casters_survive_camera_culling() {
        let view = Planes::new(Mat4::IDENTITY);
        let sun = Planes::new(Mat4::from_translation(-Vec3::X));
        let mut points = [-4., 0.5, 1.7, -0.75, 20., 0.3, 1.8]
            .map(|x| instance(Vec3::new(x, 0., 0.5), 1., 0., 33));
        let [a, b] = cull(
            &mut points,
            0,
            Crown {
                height: 0.,
                radius: 0.01,
            },
            &view,
            &sun,
        );
        let extract = |r: Range<u32>| {
            let mut xs = r.map(|i| points[i as usize][0]).collect::<Vec<_>>();
            xs.sort_by(f32::total_cmp);
            xs
        };
        assert_eq!(extract(a), [-0.75, 0.3, 0.5]);
        assert_eq!(extract(b), [0.3, 0.5, 1.7, 1.8]);
    }
    #[test]
    #[ignore = "requires the private local GDS scene"]
    fn cover_stays_on_exposed_ground_and_regenerates_after_travel() -> Result<(), String> {
        use foreplay_player::hyper::Project;
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = Project::mount(&d)?;
        let game = Campaign::open(&d, &project, project.showcase, None)?;
        let eye = game.player.position;
        let mut cover = Cover::mount(&game, &d)?;
        let s = cover.batch(&game, eye, |_, _| {})?;
        let n = s[..TREES].iter().map(|v| v.len()).sum::<usize>();
        let first = cover.active.clone();
        assert_eq!(cover.trees.len(), 294);
        assert!(!first.is_empty() && first.len() > n + 80);
        let water = game.water.unwrap().1;
        for v in &first[n..] {
            let y = expose(&game.floor, water, v[0], v[2]).ok_or("outside exposed ground")?;
            assert!((y - v[1]).abs() < 0.021);
        }
        cover.batch(&game, eye + Vec3::X * 230., |_, _| {})?;
        cover.batch(&game, eye, |_, _| {})?;
        assert_eq!(first, cover.active);
        assert_eq!(cover.field.len(), 25);
        let (plants, ranges) = stock_mesh();
        let lens = Vec3::new(-3., 11., -612.);
        let aim = Vec3::new(6., 16., -629.);
        let camera = Planes::new(
            bevy_math::proj::perspective(72f32.to_radians(), 16. / 9., 0.04, 350.)
                * crate::showcase_draw::look_at(lens, aim),
        );
        let sun = Planes::new(crate::hyper_light::sunlight(
            lens,
            aim,
            Vec3::new(0.3, 0.68, 0.51).normalize(),
        ));
        let batches = cover.batch(&game, lens, |_, _| {})?;
        let mut totals = [0; 3];
        assert!(batches[..ANCHORS].iter().any(|v| !v.is_empty()));
        assert!(batches[ANCHORS..TREES].iter().any(|v| !v.is_empty()));
        for (r, instances) in ranges.iter().zip(batches) {
            let b = Crown::bound(&plants[r.start as usize..r.end as usize]);
            let count = instances.len();
            let points = &mut cover.active[instances.start as usize..instances.end as usize];
            let [main, shade] = cull(points, instances.start, b, &camera, &sun);
            for (t, n) in totals.iter_mut().zip([count, main.len(), shade.len()]) {
                *t += n * r.len() / 3;
            }
        }
        eprintln!("pine triangles [all, visible, sun] {totals:?}");
        assert!(
            totals[0] < 600_000
                && totals[1] > 0
                && totals[1] < totals[0]
                && totals[2] > 0
                && totals[2] <= totals[0]
        );
        eprintln!(
            "{} authored tree anchors, {n} nearby, {} soft plants",
            cover.trees.len(),
            first.len() - n
        );
        Ok(())
    }
}
