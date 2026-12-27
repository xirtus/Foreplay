// SPDX-License-Identifier: MPL-2.0

use super::live_cave::LiveCave;
use super::live_reach::{Authoring, CaveAssets, Publication, ReachChange, walking_support};
use super::mud_k10::K10Pose;
use super::mud_k10_model::{Model, POSE_COUNT};
use super::water::CaveWaterReceipts;
use super::water::bank_film::{self, BankFilm};
use super::{
    Mesh, Vertex, View, World, ambient,
    contact_play_review::{Review, ReviewAction},
    contact_trail::{
        drive::{DriveSession, SUPPORT_ID, base_height},
        render::{LiveProjection, RefinementReceipt},
    },
    foot_play_review::{Review as FootReview, ReviewAction as FootReviewAction},
    interchange,
    player_save::{PlayerSave, PlayerState, VehicleState},
    road,
    season_visual::{self, SeasonAtlas},
    seasonal_play::{self, RainlineSeason, Season, SnowContactWindow},
    seasonal_water::RiverFloes,
    snow_caps::{CapAnchor, Caps},
    view,
    walk::{WalkEvents, WalkInput, Walking},
};
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles, proj};
use bytemuck::{Pod, Zeroable};
use foreplay_flora::hornbeam::{HornbeamWindPose, HornbeamWindRig, HornbeamWindSway};
use foreplay_gameplay::{SIM_DT, VehicleInput};
use foreplay_render::precipitation::{
    PrecipitationFrame, PrecipitationLensPass, PrecipitationLensSettings, PrecipitationPass,
    PrecipitationWeather, RAIN_LENS_FULL_DIAMETER_PX, RAIN_LENS_MAX_SMEAR_DIAMETERS,
    RAIN_LENS_MIN_DIAMETER_PX, rain_lens_candidate, rain_lens_candidates, snow_lod_counts,
};
use foreplay_render::{PerspectiveCamera3D, SurfaceSwapchainPresenter};
use foreplay_terrain::contact_trail::ContactTrail;
use image::RgbaImage;
use neptune::vapor::FluidSprayVolumeFrame;
use neptune::{
    FluidParticleEmitter, FluidParticlesConfig, FluidParticlesGpu, FluidSprayVolume,
    FluidWaterfallStreaksCamera, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu,
};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

#[path = "snow_drive_motion.rs"]
mod snow_drive_motion;
pub(super) use snow_drive_motion::{capture_ledge_loads, capture_snow_drive, capture_snow_ledge};
#[path = "winter_shedding_review.rs"]
mod winter_shedding_review;
pub(super) use winter_shedding_review::capture_winter_shedding;

const SHADOW_SIZE: u32 = 2048;
const SNOW_SHADOW_SIZE: u32 = 512;
const SNOW_SHADOW_WIDTH_M: f32 = 4.0;
const TILE_SIZE: u32 = 512;
const CAPTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Uint32, 4 => Float32x2, 5 => Float32x3, 6 => Uint32, 7 => Uint32x2];

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameLayers {
    Full,
    FoliageMask,
    Opaque,
}

fn plunge_pool_emitters(lips: &[neptune::GpuLipSegment], pool: f32) -> Vec<FluidParticleEmitter> {
    lips.iter()
        .step_by(2)
        .map(|lip| {
            let impact = super::water::impact(lip);
            // Keep the plume over the pool when a ballistic hit lands on a ledge.
            let origin = impact.with_y(impact.y.clamp(pool, pool + 0.27) + 0.045);
            FluidParticleEmitter::plunge_pool_boil(
                origin.to_array(),
                (lip.outward_meta[2] * 1.64).clamp(0.32, 0.65),
                1.85,
                0.67,
            )
        })
        .collect()
}

fn environment_shader() -> String {
    let mut source = foreplay_flora::hornbeam::hornbeam_chart_wgsl();
    // brings foreplay_quarry::ROCK_LOOK_WGSL with it
    source.push_str(foreplay_soil::PIECE_LOOK_WGSL);
    source.push_str(foreplay_causeway::ROAD_STONE_WGSL);
    source.push_str(foreplay_fauna::fur::FUR_WGSL);
    source.push_str(include_str!("environment.wgsl"));
    source
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    view_projection: [[f32; 4]; 4],
    inverse_view_projection: [[f32; 4]; 4],
    sun_projection: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sun: [f32; 4],
    settings: [f32; 4],
    wind: [f32; 4],
    k10: [[[f32; 4]; 4]; POSE_COUNT],
    k10_wet: [f32; 4],
    k10_cake_m: [f32; 4],
    k10_contacts: [[f32; 4]; 4],
    mud_wakes: [[f32; 4]; 24],
    k10_film: [f32; 4],
    bank_film_coordinates: [f32; 4],
    season_coordinates: [f32; 4],
    season_climate: [f32; 4],
    season_detail_coordinates: [f32; 4],
    snow_shadow_projection: [[f32; 4]; 4],
    snow_shadow_settings: [f32; 4],
    bodies: [[f32; 4]; 17],
}

/// Where the sun stands.
pub(super) const SUN: Vec3 = Vec3::new(-0.46, 0.72, -0.52);

/// Room for the bones of a herd.
const WILDLIFE_BONES: usize = 2000;

struct Uploaded {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    count: u32,
}

/// One of the animals: its skin, and as much of its fur as can be seen.
struct Animal {
    skin: Uploaded,
    /// Its triangles, to leave some out where it was bitten.
    whole: Vec<u32>,
    bare: u32,
    /// Where its locks end and its whiskers begin.
    furred: u32,
    /// The bone its trunk hangs on.
    bone: usize,
    /// Its middle at rest, how far it reaches from there, and where that is now.
    rest: Vec3,
    reach: f32,
    at: Vec3,
}

impl Animal {
    /// Which of its indices are worth drawing: skin and locks, and whiskers. None out
    /// of sight, and fewer locks the smaller it looks.
    fn seen(&self, view: &View, aspect: f32, shade: bool) -> [std::ops::Range<u32>; 2] {
        let off = self.at - view.eye;
        let far = off.length();
        let tall = (0.5 * view.fov.to_radians()).tan();
        if !shade && far > self.reach + 0.5 {
            // From corner to corner of the picture.
            let half = tall * (1.0 + aspect * aspect).sqrt();
            let wide = half.atan() + (self.reach / far).min(1.0).asin();
            if off.angle_between(view.target - view.eye) > wide {
                return [0..0, 0..0];
            }
        }
        // All of them until it is a fifth of the picture high.
        let high = self.reach / (far * tall).max(1e-3);
        let share = (high / 0.2).clamp(0.2, 1.0) * if shade { 0.5 } else { 1.0 };
        let lock = super::wildlife::LOCK as u32;
        let locks = (self.furred - self.bare) / lock;
        let fur = self.bare + (locks as f32 * share) as u32 * lock;
        let end = if high > 0.45 { self.skin.count } else { self.furred };
        [0..fur, self.furred..end]
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, view: &View, aspect: f32, shade: bool) {
        let parts = self.seen(view, aspect, shade);
        if parts[0].is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, self.skin.vertex.slice(..));
        pass.set_index_buffer(self.skin.index.slice(..), wgpu::IndexFormat::Uint32);
        for part in parts.into_iter().filter(|p| !p.is_empty()) {
            pass.draw_indexed(part, 0, 0..1);
        }
    }
}

struct MudVehicleGraphics {
    solid: Uploaded,
    glass: Uploaded,
    pose: [[[f32; 4]; 4]; POSE_COUNT],
    wetness: [f32; 4],
    cake_m: [f32; 4],
    contacts: [[f32; 4]; 4],
}

impl Uploaded {
    fn new(device: &wgpu::Device, mesh: &Mesh, indices: &[u32], label: &str) -> Self {
        Self::buffers(device, &mesh.vertices, indices, label)
    }

    fn buffers(device: &wgpu::Device, vertices: &[Vertex], indices: &[u32], label: &str) -> Self {
        Self {
            vertex: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            index: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            count: indices.len() as u32,
        }
    }

    fn partitioned(device: &wgpu::Device, mesh: &Mesh, label: &str) -> Result<Vec<Self>, String> {
        let byte_limit = device.limits().max_buffer_size as usize;
        let vertex_limit = byte_limit / std::mem::size_of::<Vertex>();
        let index_limit = byte_limit / std::mem::size_of::<u32>();
        if mesh.vertices.len() <= vertex_limit && mesh.indices.len() <= index_limit {
            return Ok(vec![Self::new(device, mesh, &mesh.indices, label)]);
        }

        let mut meshes = Vec::new();
        let mut first = 0;
        let mut low = u32::MAX;
        let mut high = 0;
        let mut upload = |low: u32, high: u32, first: usize, end: usize| {
            let indices: Vec<_> = mesh.indices[first..end]
                .iter()
                .map(|index| index - low)
                .collect();
            meshes.push(Self::buffers(
                device,
                &mesh.vertices[low as usize..=high as usize],
                &indices,
                label,
            ));
        };
        for (triangle, indices) in mesh.indices.chunks_exact(3).enumerate() {
            let end = triangle * 3;
            let a = indices[0].min(indices[1]).min(indices[2]);
            let b = indices[0].max(indices[1]).max(indices[2]);
            if (b - a) as usize + 1 > vertex_limit {
                return Err(format!(
                    "{label} triangle exceeds the device vertex-buffer span"
                ));
            }
            if end > first
                && ((high.max(b) - low.min(a)) as usize + 1 > vertex_limit
                    || end - first + 3 > index_limit)
            {
                upload(low, high, first, end);
                first = end;
                low = a;
                high = b;
            } else {
                low = low.min(a);
                high = high.max(b);
            }
        }
        upload(low, high, first, mesh.indices.len());
        Ok(meshes)
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.vertex.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.count, 0, 0..1);
    }

    fn water(device: &wgpu::Device, mesh: &Mesh) -> Self {
        Self::ordered_surfaces(device, mesh, &[7, 9, 8], "Neptune creek")
    }

    fn ordered_surfaces(device: &wgpu::Device, mesh: &Mesh, surfaces: &[u32], label: &str) -> Self {
        let mut order = Vec::with_capacity(mesh.indices.len());
        for &surface in surfaces {
            for triangle in mesh.indices.chunks_exact(3) {
                if mesh.vertices[triangle[0] as usize].surface == surface {
                    order.extend_from_slice(triangle);
                }
            }
        }
        Self::new(device, mesh, &order, label)
    }
}

struct SnowLedgeUpload {
    mesh: Uploaded,
    topology: u64,
}

pub struct Graphics {
    adapter: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    lamina_material: [f32; 3],
    uniforms: wgpu::Buffer,
    wind_rig: HornbeamWindRig,
    patch_rig: foreplay_flora::patch::FloraPatchRig,
    patch_wind: Vec3,
    wind_poses: Vec<HornbeamWindPose>,
    wind_buffer: wgpu::Buffer,
    /// Animals: their skins, and where their bones start in the wind buffer.
    wildlife: Vec<Animal>,
    /// Torn skin, flesh and blood, in the world.
    sores: Option<Uploaded>,
    wildlife_bones: u64,
    /// Where the places they touch start in that buffer, and how many animals.
    wildlife_contacts: [f32; 2],
    /// Who presses the plants aside, as the shader reads it.
    bodies: [[f32; 4]; 17],
    frame_group: wgpu::BindGroup,
    material_group: wgpu::BindGroup,
    mud_coating: wgpu::Texture,
    bank_film_map: wgpu::Texture,
    season_map: wgpu::Texture,
    season_detail_map: wgpu::Texture,
    season_coordinates: [f32; 4],
    season_climate: [f32; 4],
    season_detail_coordinates: [f32; 4],
    seasonal_ice: Option<Uploaded>,
    river_floes: Option<Uploaded>,
    snow_impact: Option<Uploaded>,
    walk_body: Option<Uploaded>,
    snow_caps: Option<Uploaded>,
    snow_ledge: Option<SnowLedgeUpload>,
    mud_film: [f32; 4],
    precipitation: PrecipitationPass,
    precipitation_weather: PrecipitationWeather,
    precipitation_lens_pass: PrecipitationLensPass,
    precipitation_lens: PrecipitationLensSettings,
    /// Physically based raindrops: falling drops, splashes, creek ripples.
    rain_world: foreplay_raindrops::world::RainWorldPass,
    /// Second instance of the rain pass that only darkens/sheens wet surfaces, drawn into
    /// the opaque radiance before creek reflections, mist, water and falls go on top.
    rain_wet_layer: foreplay_raindrops::world::RainWorldPass,
    rain_world_settings: foreplay_raindrops::world::RainWorldSettings,
    /// (slow-motion factor, shutter in level seconds) for the rain pass.
    rain_world_clock: (f32, f32),
    /// Shallow focus for macro shots: the settings, the pass and the picture it reads.
    lens: Option<MacroLens>,
    rain_wet: super::rain_wet::LevelWetness,
    sky: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    snow_shadow: wgpu::RenderPipeline,
    local_snow_shadows: bool,
    camera_depth: wgpu::RenderPipeline,
    foliage_mask: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    solid: wgpu::RenderPipeline,
    transparent: wgpu::RenderPipeline,
    geometry: Vec<Uploaded>,
    interchange_vehicle: Option<Uploaded>,
    contact_trail: Option<Uploaded>,
    contact_trail_water: Option<Uploaded>,
    mud_vehicle: Option<MudVehicleGraphics>,
    wide_interchange: bool,
    plunge_pool_y: f32,
    fall_acoustics: ambient::FallAcoustics,
    reach_rock: Option<Uploaded>,
    reach_cover: Option<Uploaded>,
    reach_ditch: Option<Uploaded>,
    ditch_cover: Option<Uploaded>,
    reach_cave: Option<Uploaded>,
    cave_cover: Option<Uploaded>,
    flora_hero: Uploaded,
    scan_hero: Uploaded,
    liquid: Uploaded,
    mud_liquid: Option<Uploaded>,
    mud_deposits: Option<Uploaded>,
    fresh_mud_deposits: Option<Uploaded>,
    mud_spray: Option<Uploaded>,
    mud_wakes: [[f32; 4]; 24],
    falls: FluidWaterfallStreaksGpu,
    spray: FluidSprayVolume,
    particles: FluidParticlesGpu,
    previous_time: Option<f32>,
    shadow_view: wgpu::TextureView,
    snow_shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    targets: FrameTargets,
    depth_layout: wgpu::BindGroupLayout,
    opaque_layout: wgpu::BindGroupLayout,
}

struct FrameTargets {
    main_depth: wgpu::TextureView,
    sampled_depth: wgpu::TextureView,
    opaque: wgpu::TextureView,
    opaque_texture: wgpu::Texture,
    /// Copy of `opaque` the wet layer reads while it writes `opaque`.
    opaque_copy: wgpu::TextureView,
    opaque_copy_texture: wgpu::Texture,
    /// What rain and wetness land on: normals and kind of surface.
    receiver: wgpu::TextureView,
    geometry: wgpu::BindGroup,
    radiance: wgpu::BindGroup,
}

struct MacroLens {
    set: foreplay_raindrops::lens::LensSettings,
    pass: foreplay_raindrops::lens::LensPass,
    size: (u32, u32),
    picture: wgpu::TextureView,
}

struct ShadowInputs<'a> {
    broad: &'a wgpu::TextureView,
    snow: &'a wgpu::TextureView,
    compare: &'a wgpu::Sampler,
}

fn screen_layout(
    device: &wgpu::Device,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Rainline screen-space input"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            count: None,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        }],
    })
}

impl FrameTargets {
    fn new(
        device: &wgpu::Device,
        size: (u32, u32),
        format: wgpu::TextureFormat,
        depth_layout: &wgpu::BindGroupLayout,
        opaque_layout: &wgpu::BindGroupLayout,
        shadows: ShadowInputs<'_>,
    ) -> Self {
        let main_depth = depth(device, size.0, size.1, false);
        let sampled_depth = depth(device, size.0, size.1, true);
        let opaque_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Rainline opaque radiance"),
            size: extent(size.0, size.1, 1),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let opaque = opaque_texture.create_view(&Default::default());
        let opaque_copy_texture = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Rainline opaque radiance (wet layer input)"),
                size: extent(size.0, size.1, 1),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
        let opaque_copy = opaque_copy_texture.create_view(&Default::default());
        let receiver = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Rainline water receiver"),
                size: extent(size.0, size.1, 1),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: foreplay_raindrops::world::RECEIVER_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let geometry = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Rainline depth and sun visibility"),
            layout: depth_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&sampled_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(shadows.broad),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(shadows.compare),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(shadows.snow),
                },
            ],
        });
        let radiance = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Rainline opaque radiance"),
            layout: opaque_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&opaque),
            }],
        });
        Self {
            main_depth,
            sampled_depth,
            opaque,
            opaque_texture,
            opaque_copy,
            opaque_copy_texture,
            receiver,
            geometry,
            radiance,
        }
    }
}

fn device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|error| error.to_string())?;
    // Neptune's particle compute pass binds ten storage buffers. Request
    // the supported per-stage budget explicitly instead of wgpu's minimum.
    let available = adapter.limits().max_storage_buffers_per_shader_stage;
    if available < 10 {
        return Err(format!(
            "Neptune spray requires 10 compute storage buffers; adapter has {available}"
        ));
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Rainline"),
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: available.min(16),
            ..Default::default()
        },
        ..Default::default()
    }))
    .map_err(|error| error.to_string())?;
    Ok((adapter, device, queue))
}

fn extent(width: u32, height: u32, layers: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: layers,
    }
}

fn depth(device: &wgpu::Device, width: u32, height: u32, sampled: bool) -> wgpu::TextureView {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
    if sampled {
        usage |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(if sampled {
                "sun shadow depth"
            } else {
                "camera depth"
            }),
            size: extent(width, height, 1),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    title: &str,
    maps: &[Vec<u8>],
    srgb: bool,
) -> wgpu::TextureView {
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(title),
        size: extent(TILE_SIZE, TILE_SIZE, maps.len() as u32),
        mip_level_count: TILE_SIZE.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    for (layer, map) in maps.iter().enumerate() {
        let mut width = TILE_SIZE;
        let mut pixels =
            RgbaImage::from_raw(width, width, map.clone()).expect("MatSynth RGBA layers");
        for mip in 0..=TILE_SIZE.ilog2() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                pixels.as_raw(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(width),
                },
                extent(width, width, 1),
            );
            if width > 1 {
                width /= 2;
                pixels = image::imageops::resize(
                    &pixels,
                    width,
                    width,
                    image::imageops::FilterType::Triangle,
                );
            }
        }
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn road_bake(windrow: bool) -> (Vec<u8>, Vec<u8>) {
    use foreplay_matsynth::{ground, material};
    let mut recipe = ground::gravel(64 + u64::from(windrow));
    recipe.soil = [0.132, 0.105, 0.080];
    recipe.soil_damp = [0.076, 0.067, 0.056];
    recipe.soil_rough = if windrow { 0.91 } else { 0.78 };
    recipe.bed_relief *= if windrow { 1.20 } else { 0.47 };
    recipe.falls.truncate(3);
    recipe.falls[1].per_m2 *= if windrow { 1.20 } else { 0.34 };
    recipe.falls[2].per_m2 *= if windrow { 1.46 } else { 0.14 };
    if windrow {
        recipe.falls[2].size = (0.017, 0.056);
        recipe.falls[2].clump = 0.55;
    }
    let baked = ground::grow(&recipe, TILE_SIZE as usize);
    let encode = |value: f32| (value.clamp(0., 1.) * 255.).round() as u8;
    let mut colors = Vec::with_capacity(TILE_SIZE as usize * TILE_SIZE as usize * 4);
    let mut normals = Vec::with_capacity(colors.capacity());
    for (pixel, &roughness) in baked.albedo.iter().zip(&baked.rough.d) {
        colors.extend(pixel.map(|channel| encode(material::to_srgb(channel))));
        colors.push(encode(roughness));
    }
    for (normal, &height) in baked.normals().into_iter().zip(&baked.height.d) {
        normals.extend(normal.map(|component| encode(component * 0.5 + 0.5)));
        normals.push(encode(0.12 + height / 0.051));
    }
    (colors, normals)
}

// Extend opaque RGB into alpha padding before filtering. The coverage channel
// stays untouched, so oblique card edges no longer collect dark atlas pixels.
fn bleed_alpha(image: &RgbaImage) -> RgbaImage {
    if image.pixels().all(|p| p[3] == 255) {
        return image.clone();
    }
    let size = (image.width() as usize, image.height() as usize);
    let mut output = image.clone().into_raw();
    let mut seeds: Vec<bool> = image.pixels().map(|p| p[3] >= 230).collect();
    for _ in 0..5 {
        let previous = seeds.clone();
        for y in 1..size.1.saturating_sub(1) {
            for x in 1..size.0.saturating_sub(1) {
                let i = y * size.0 + x;
                if previous[i] {
                    continue;
                }
                for j in [i - 1, i + 1, i - size.0, i + size.0] {
                    if previous[j] {
                        output.copy_within(j * 4..j * 4 + 3, i * 4);
                        seeds[i] = true;
                        break;
                    }
                }
            }
        }
    }
    RgbaImage::from_raw(image.width(), image.height(), output).expect("image dimensions unchanged")
}

type MaterialMaps = (Vec<Vec<u8>>, Vec<Vec<u8>>);

#[derive(Default)]
pub(super) struct InterchangeAtlases(std::sync::OnceLock<MaterialMaps>);

fn cook_materials(scanned: &[(RgbaImage, RgbaImage)]) -> MaterialMaps {
    let mut maps = foreplay_matsynth::flora_layers(TILE_SIZE as usize, 7);
    maps.push(road_bake(false));
    maps.push(road_bake(true));
    let resolution = |image: &RgbaImage| {
        image::imageops::resize(
            image,
            TILE_SIZE,
            TILE_SIZE,
            image::imageops::FilterType::Lanczos3,
        )
        .into_raw()
    };
    maps.extend(
        scanned
            .iter()
            .map(|(color, normal)| (resolution(&bleed_alpha(color)), resolution(normal))),
    );
    maps.into_iter().unzip()
}

fn materials(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scanned: &[(RgbaImage, RgbaImage)],
    cache: Option<&InterchangeAtlases>,
    bank_film: &BankFilm,
) -> (
    wgpu::BindGroupLayout,
    wgpu::BindGroup,
    wgpu::Texture,
    wgpu::Texture,
) {
    let local;
    let (colors, normals) = if let Some(cache) = cache {
        cache.0.get_or_init(|| cook_materials(scanned))
    } else {
        local = cook_materials(scanned);
        &local
    };
    let color = atlas(
        device,
        queue,
        "MatSynth albedo with roughness alpha",
        colors,
        true,
    );
    let normal = atlas(device, queue, "MatSynth tangent normals", normals, false);
    let [coat_width, coat_height, coat_depth] = super::mud_coat::SIZE;
    let coating = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("K10 accumulated body-local mud"),
        size: extent(coat_width, coat_height, coat_depth),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let coating_view = coating.create_view(&Default::default());
    let film_map = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Rainline terrain bank film and support height"),
        size: extent(bank_film::SIDE, bank_film::SIDE, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg32Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    write_bank_film(queue, &film_map, bank_film);
    let film_view = film_map.create_view(&Default::default());
    let filtering = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("material repeat"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        min_filter: wgpu::FilterMode::Linear,
        mag_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: 8,
        ..Default::default()
    });
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    };
    let texture = |sample_type, view_dimension| wgpu::BindingType::Texture {
        sample_type,
        view_dimension,
        multisampled: false,
    };
    let color_type = texture(
        wgpu::TextureSampleType::Float { filterable: true },
        wgpu::TextureViewDimension::D2Array,
    );
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("terrain textures and sun visibility"),
        entries: &[
            entry(0, color_type),
            entry(1, color_type),
            entry(
                2,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(
                3,
                texture(
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D3,
                ),
            ),
            entry(
                4,
                texture(
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
            ),
        ],
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Rainline material maps"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&normal),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&filtering),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&coating_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&film_view),
            },
        ],
    });
    (layout, group, coating, film_map)
}

fn write_bank_film(queue: &wgpu::Queue, texture: &wgpu::Texture, bank_film: &BankFilm) {
    let side = bank_film::SIDE;
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&bank_film.texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(side * 8),
            rows_per_image: Some(side),
        },
        extent(side, side, 1),
    );
}

fn seasonal_texture(device: &wgpu::Device, side: u32, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent(side, side, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn write_season_texture(queue: &wgpu::Queue, texture: &wgpu::Texture, texels: &[[f32; 4]]) {
    let side = texture.width();
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(side * 16),
            rows_per_image: Some(side),
        },
        extent(side, side, 1),
    );
}

fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    label: &str,
    kind: PassKind,
) -> wgpu::RenderPipeline {
    let vertex = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRIBUTES,
    };
    let buffers = [Some(vertex)];
    let mut targets = vec![Some(wgpu::ColorTargetState {
        format,
        blend: if kind == PassKind::Transparent {
            Some(wgpu::BlendState::ALPHA_BLENDING)
        } else {
            None
        },
        write_mask: wgpu::ColorWrites::ALL,
    })];
    if matches!(kind, PassKind::Sky | PassKind::Solid) {
        targets.push(Some(wgpu::ColorTargetState {
            format: foreplay_raindrops::world::RECEIVER_FORMAT,
            blend: None,
            write_mask: if kind == PassKind::Solid { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::empty() },
        }));
    }
    let fragment = |name| wgpu::FragmentState {
        module: shader,
        entry_point: Some(name),
        targets: &targets,
        compilation_options: Default::default(),
    };
    let shadow = kind == PassKind::Shadow;
    let sky = matches!(kind, PassKind::Sky | PassKind::Composite);
    let depth_only = matches!(
        kind,
        PassKind::Shadow | PassKind::SnowShadow | PassKind::CameraDepth
    );
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(if shadow {
                "shadow_vertex"
            } else if kind == PassKind::SnowShadow {
                "snow_shadow_vertex"
            } else if matches!(kind, PassKind::CameraDepth | PassKind::FoliageMask) {
                "depth_vertex"
            } else if sky {
                "sky_vertex"
            } else {
                "scene_vertex"
            }),
            buffers: if sky { &[] } else { &buffers },
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_only || kind == PassKind::Solid),
            depth_compare: Some(if sky {
                wgpu::CompareFunction::Always
            } else {
                wgpu::CompareFunction::LessEqual
            }),
            stencil: Default::default(),
            bias: if shadow {
                wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.,
                }
            } else {
                Default::default()
            },
        }),
        multisample: Default::default(),
        fragment: match kind {
            PassKind::CameraDepth | PassKind::Shadow | PassKind::SnowShadow => {
                Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("coverage_fragment"),
                    targets: &[],
                    compilation_options: Default::default(),
                })
            }
            PassKind::Sky => Some(fragment("sky_fragment")),
            PassKind::FoliageMask => Some(fragment("foliage_mask_fragment")),
            PassKind::Composite => Some(fragment("composite_fragment")),
            PassKind::Solid => Some(fragment("scene_fragment")),
            PassKind::Transparent => Some(fragment("water_fragment")),
        },
        multiview_mask: None,
        cache: None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PassKind {
    Shadow,
    SnowShadow,
    CameraDepth,
    FoliageMask,
    Sky,
    Composite,
    Solid,
    Transparent,
}

impl Graphics {
    pub fn offscreen(world: &World, width: u32, height: u32) -> Result<Self, String> {
        let (adapter, device, queue) = device(&wgpu::Instance::default(), None)?;
        Ok(Self::new(
            adapter.get_info(),
            device,
            queue,
            (width, height),
            CAPTURE_FORMAT,
            world,
            None,
        )?)
    }

    pub(super) fn offscreen_interchange(
        world: &World,
        width: u32,
        height: u32,
        creek_offset_y: f32,
        atlases: &InterchangeAtlases,
    ) -> Result<Self, String> {
        let (adapter, device, queue) = device(&wgpu::Instance::default(), None)?;
        Self::new(
            adapter.get_info(),
            device,
            queue,
            (width, height),
            CAPTURE_FORMAT,
            world,
            Some((creek_offset_y, atlases)),
        )
    }

    fn new(
        adapter: wgpu::AdapterInfo,
        device: wgpu::Device,
        queue: wgpu::Queue,
        size: (u32, u32),
        format: wgpu::TextureFormat,
        world: &World,
        interchange: Option<(f32, &InterchangeAtlases)>,
    ) -> Result<Self, String> {
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Rainline frame"),
            size: std::mem::size_of::<Frame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let wind_rig = world.hero.wind_rig.clone();
        let wind_joints = wind_rig.joint_count();
        let wind_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Rainline hornbeam joint transforms"),
            size: ((wind_rig.joint_count() + world.hero.patch_rig.joint_count() + WILDLIFE_BONES)
                * std::mem::size_of::<HornbeamWindPose>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let season_map = seasonal_texture(
            &device,
            season_visual::SIDE as u32,
            "Rainline seasonal terrain",
        );
        let season_detail_map = seasonal_texture(
            &device,
            seasonal_play::DETAIL_SIDE,
            "Rainline seasonal footprints",
        );
        let season_view = season_map.create_view(&Default::default());
        let season_detail_view = season_detail_map.create_view(&Default::default());
        let season_binding = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            count: None,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        };
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Rainline frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    count: None,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    count: None,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                },
                season_binding(2),
                season_binding(3),
            ],
        });
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Rainline frame"),
            layout: &frame_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wind_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&season_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&season_detail_view),
                },
            ],
        });
        let shadow_view = depth(&device, SHADOW_SIZE, SHADOW_SIZE, true);
        let snow_shadow_view = depth(&device, SNOW_SHADOW_SIZE, SNOW_SHADOW_SIZE, true);
        let (material_layout, material_group, mud_coating, bank_film_map) = materials(
            &device,
            &queue,
            &world.scan_layers,
            interchange.map(|(_, atlases)| atlases),
            &world.bank_film,
        );
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Rainline comparison sampler"),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let layout = |label, bind_group_layouts: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts,
                immediate_size: 0,
            })
        };
        let base_layout = layout("sky layout", &[Some(&frame_layout)]);
        let coverage_layout = layout(
            "masked depth layout",
            &[Some(&frame_layout), Some(&material_layout)],
        );
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let depth_texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Rainline depth inputs"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fragment,
                    ty: depth_texture,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: fragment,
                    ty: depth_texture,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fragment,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: fragment,
                    ty: depth_texture,
                    count: None,
                },
            ],
        });
        let opaque_layout = screen_layout(
            &device,
            wgpu::TextureSampleType::Float { filterable: false },
        );
        let scene_layout = layout(
            "environment layout",
            &[
                Some(&frame_layout),
                Some(&material_layout),
                Some(&depth_layout),
            ],
        );
        let water_layout = layout(
            "water layout",
            &[
                Some(&frame_layout),
                Some(&material_layout),
                Some(&depth_layout),
                Some(&opaque_layout),
            ],
        );
        let composite_layout = layout(
            "opaque composite layout",
            &[None, None, None, Some(&opaque_layout)],
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Rainline materials"),
            source: wgpu::ShaderSource::Wgsl(environment_shader().into()),
        });
        let shadow = pipeline(
            &device,
            &shader,
            &coverage_layout,
            format,
            "Rainline sun",
            PassKind::Shadow,
        );
        let snow_shadow = pipeline(
            &device,
            &shader,
            &coverage_layout,
            format,
            "Rainline snow contact sun",
            PassKind::SnowShadow,
        );
        let camera_depth = pipeline(
            &device,
            &shader,
            &coverage_layout,
            format,
            "Rainline screen-space depth",
            PassKind::CameraDepth,
        );
        let foliage_mask = pipeline(
            &device,
            &shader,
            &coverage_layout,
            format,
            "Rainline isolated hero foliage",
            PassKind::FoliageMask,
        );
        let composite = pipeline(
            &device,
            &shader,
            &composite_layout,
            format,
            "Rainline opaque composite",
            PassKind::Composite,
        );
        let sky = pipeline(
            &device,
            &shader,
            &base_layout,
            format,
            "Rainline sky",
            PassKind::Sky,
        );
        let solid = pipeline(
            &device,
            &shader,
            &scene_layout,
            format,
            "Rainline surfaces",
            PassKind::Solid,
        );
        let transparent = pipeline(
            &device,
            &shader,
            &water_layout,
            format,
            "Rainline water and vapor",
            PassKind::Transparent,
        );
        let geometry = Uploaded::partitioned(&device, &world.solid, "terrain, road and Flora")?;
        let flora_hero = Uploaded::new(
            &device,
            &world.hero.flora,
            &world.hero.flora.indices,
            "procedural hornbeam",
        );
        let scan_hero = Uploaded::new(
            &device,
            &world.hero.control,
            &world.hero.control.indices,
            "original scan control",
        );
        let (reach_rock, reach_cover) = world.reach.as_ref().map_or((None, None), |reach| {
            let rock = reach.boulder().mesh();
            let cover = reach.cover().mesh();
            (
                Some(Uploaded::new(
                    &device,
                    rock,
                    &rock.indices,
                    "live RockForge boulder",
                )),
                Some(Uploaded::new(
                    &device,
                    cover,
                    &cover.indices,
                    "live river Flora",
                )),
            )
        });
        let (reach_ditch, ditch_cover) = world.reach.as_ref().map_or((None, None), |reach| {
            let ditch = reach.ditch().mesh();
            let cover = reach.ditch_cover().mesh();
            (
                Some(Uploaded::new(
                    &device,
                    ditch,
                    &ditch.indices,
                    "live Causeway ditch",
                )),
                Some(Uploaded::new(
                    &device,
                    cover,
                    &cover.indices,
                    "live ditch Flora",
                )),
            )
        });
        let (reach_cave, cave_cover) = world.reach.as_ref().map_or((None, None), |reach| {
            let (terrain, cover) = upload_cave(&device, reach.cave());
            (Some(terrain), cover)
        });
        let liquid = Uploaded::water(&device, &world.water);
        let mud_liquid = world.mud.as_ref().map(|(mesh, _)| {
            Uploaded::ordered_surfaces(&device, mesh, &[61], "Rainline Neptune puddles")
        });
        let mud_deposits = world.mud.as_ref().map(|(mesh, _)| {
            Uploaded::ordered_surfaces(&device, mesh, &[62], "Rainline mud deposits")
        });
        let targets = FrameTargets::new(
            &device,
            size,
            format,
            &depth_layout,
            &opaque_layout,
            ShadowInputs {
                broad: &shadow_view,
                snow: &snow_shadow_view,
                compare: &shadow_sampler,
            },
        );
        let precipitation = PrecipitationPass::new(&device, format, DEPTH_FORMAT);
        let precipitation_lens_pass = PrecipitationLensPass::new(&device, format, DEPTH_FORMAT);
        let mut rain_world = foreplay_raindrops::world::RainWorldPass::new(&device, format);
        let mut rain_wet_layer = foreplay_raindrops::world::RainWorldPass::new(&device, format);
        {
            // Top-down water heights from the creek and pool surfaces.
            let positions: Vec<[f32; 3]> = world.water.vertices.iter().map(|v| v.position).collect();
            if !positions.is_empty() {
                let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
                for p in &positions {
                    lo = [lo[0].min(p[0]), lo[1].min(p[2])];
                    hi = [hi[0].max(p[0]), hi[1].max(p[2])];
                }
                let size = (hi[0] - lo[0]).max(hi[1] - lo[1]) + 1.0;
                let map = foreplay_raindrops::world::WaterMap::from_triangles(
                    &positions,
                    &world.water.indices,
                    [lo[0] - 0.5, lo[1] - 0.5],
                    size,
                    1024,
                );
                rain_world.set_water_map(&device, &queue, &map);
                rain_wet_layer.set_water_map(&device, &queue, &map);
            }
        }
        let rain_wet = super::rain_wet::LevelWetness::build(world);
        rain_world.set_wet_map(&device, &queue, &rain_wet.map);
        rain_wet_layer.set_wet_map(&device, &queue, &rain_wet.map);
        let mut falls = FluidWaterfallStreaksGpu::new(
            &device,
            FluidWaterfallStreaksConfig {
                color_format: format,
                depth_format: DEPTH_FORMAT,
                droplet_count: 40_960,
                max_lip_segments: 128,
                min_streak_width_px: 0.54,
                max_streak_width_px: 1.55,
                refraction_strength: 0.017,
                sparkle_intensity: 0.31,
                sun_color: [1.34, 1.25, 1.13],
                sky_zenith_color: [0.12, 0.20, 0.20],
                sky_horizon_color: [0.32, 0.40, 0.36],
                ..Default::default()
            },
        )
        .map_err(|error| error.to_string())?;
        let lips = falls.upload_lip_segments(&queue, &world.lips);
        if lips == 0 || lips as usize != world.lips.len() {
            return Err("Neptune did not upload all waterfall lips".into());
        }
        eprintln!(
            "Rainline Neptune GPU · {lips} lip segments, {} configured streaks",
            falls.config().droplet_count
        );
        let plunge_pool_y =
            super::river_surface(-19.5) + interchange.map_or(0.0, |(offset, _)| offset);
        let emitters = plunge_pool_emitters(&world.lips, plunge_pool_y);
        let mut particles = FluidParticlesGpu::new(
            &device,
            FluidParticlesConfig {
                particle_count: 3_072,
                water_level_y: plunge_pool_y,
                wind_velocity: [0.38, 0.12, 0.31],
                mist_growth_rate: 0.43,
                mist_updraft: 0.70,
                curl_amplitude: 2.72,
                ..Default::default()
            },
            &emitters,
        );
        particles.set_niagara_params(neptune::FluidParticlesNiagaraParams {
            mist_max_radius_m: 1.02,
        });
        let mut spray = FluidSprayVolume::new(
            &device,
            particles.particle_buffer(),
            particles.alive_indices_buffer(),
            format,
            size.0,
            size.1,
            &targets.sampled_depth,
        );
        spray.params.k_ext = 0.41;
        spray.params.k_sun = 0.88;
        spray.params.mist_radius_scale = 0.48;
        spray.params.drop_radius_scale = 0.57;
        spray.params.sun_radiance = [0.83, 0.89, 0.77];
        spray.params.sky_ambient = [0.14, 0.20, 0.17];
        spray.params.rainbow_intensity = 0.19;
        spray.params.glory_intensity = 0.10;
        spray.params.sun_shaft_intensity = 0.43;
        spray.set_shadow_map(
            &device,
            &targets.sampled_depth,
            &shadow_view,
            &shadow_sampler,
            Mat4::IDENTITY.to_cols_array_2d(),
        );
        spray.ensure_curl_lut_uploaded(&queue);
        // The initial still and the first interactive frame should already have
        // suspended particles. Each step has its own submission and uniforms.
        for _ in 0..18 {
            let mut warm = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Neptune plunge pool pre-roll"),
            });
            particles.upload_uniforms(&queue, 1.0 / 30.0);
            particles.encode_step(&mut warm);
            queue.submit([warm.finish()]);
        }
        Ok(Self {
            adapter,
            device,
            queue,
            size,
            format,
            lamina_material: world.hero.lamina_material,
            uniforms,
            wind_rig,
            patch_rig: world.hero.patch_rig.clone(),
            patch_wind: world.hero.patch_wind,
            wind_poses: Vec::new(),
            wind_buffer,
            wildlife: Vec::new(),
            sores: None,
            wildlife_contacts: [0.0; 2],
            bodies: [[0.0; 4]; 17],
            wildlife_bones: ((wind_joints + world.hero.patch_rig.joint_count())
                * std::mem::size_of::<HornbeamWindPose>()) as u64,
            frame_group,
            material_group,
            mud_coating,
            bank_film_map,
            season_map,
            season_detail_map,
            season_coordinates: [0.0; 4],
            season_climate: [0.0; 4],
            season_detail_coordinates: [0.0; 4],
            seasonal_ice: None,
            river_floes: None,
            snow_impact: None,
            walk_body: None,
            snow_caps: None,
            snow_ledge: None,
            mud_film: [0.0; 4],
            precipitation,
            precipitation_weather: PrecipitationWeather::default(),
            precipitation_lens_pass,
            precipitation_lens: PrecipitationLensSettings::default(),
            rain_world,
            rain_wet_layer,
            rain_world_settings: foreplay_raindrops::world::RainWorldSettings {
                enabled: false,
                ..Default::default()
            },
            rain_world_clock: (1.0, 1.0 / 100.0),
            lens: None,
            rain_wet,
            sky,
            shadow,
            snow_shadow,
            local_snow_shadows: true,
            camera_depth,
            foliage_mask,
            composite,
            solid,
            transparent,
            geometry,
            interchange_vehicle: None,
            contact_trail: None,
            contact_trail_water: None,
            mud_vehicle: None,
            wide_interchange: interchange.is_some(),
            plunge_pool_y,
            fall_acoustics: ambient::FallAcoustics::from_lips(&world.lips),
            reach_rock,
            reach_cover,
            reach_ditch,
            ditch_cover,
            reach_cave,
            cave_cover,
            flora_hero,
            scan_hero,
            liquid,
            mud_liquid,
            mud_deposits,
            fresh_mud_deposits: None,
            mud_spray: None,
            mud_wakes: [[0.0; 4]; 24],
            falls,
            spray,
            particles,
            previous_time: None,
            shadow_view,
            snow_shadow_view,
            shadow_sampler,
            targets,
            depth_layout,
            opaque_layout,
        })
    }

    pub fn adapter(&self) -> &wgpu::AdapterInfo {
        &self.adapter
    }

    pub(super) fn live_rock_draw_counts(&self) -> Option<[usize; 2]> {
        Some([
            self.reach_rock.as_ref()?.count as usize,
            self.reach_cover.as_ref()?.count as usize,
        ])
    }

    pub(super) fn live_ditch_draw_counts(&self) -> Option<[usize; 2]> {
        Some([
            self.reach_ditch.as_ref()?.count as usize,
            self.ditch_cover.as_ref()?.count as usize,
        ])
    }

    pub fn hornbeam_sway(&self) -> HornbeamWindSway {
        self.wind_rig.sway(&self.wind_poses)
    }

    pub(super) fn set_interchange_vehicle(&mut self, mesh: &Mesh) {
        self.interchange_vehicle = Some(Uploaded::new(
            &self.device,
            mesh,
            &mesh.indices,
            "RainGame Interstate replay vehicle",
        ));
    }

    fn set_player_601(&mut self, mesh: &Mesh) {
        let vertices = bytemuck::cast_slice(&mesh.vertices);
        if let Some(geometry) = &self.interchange_vehicle {
            self.queue.write_buffer(&geometry.vertex, 0, vertices);
        } else {
            self.interchange_vehicle = Some(Uploaded {
                vertex: self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("RainGame 601 moving vertices"),
                        contents: vertices,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    }),
                index: self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("RainGame 601 fixed indices"),
                        contents: bytemuck::cast_slice(&mesh.indices),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
                count: mesh.indices.len() as u32,
            });
        }
    }

    pub(super) fn set_contact_trail(&mut self, ground: &Mesh, water: &Mesh) {
        self.contact_trail = Some(Uploaded::new(
            &self.device,
            ground,
            &ground.indices,
            "Persistent contact trail ground",
        ));
        self.contact_trail_water = (!water.indices.is_empty()).then(|| {
            Uploaded::new(
                &self.device,
                water,
                &water.indices,
                "Persistent contact trail puddles",
            )
        });
    }

    pub(super) fn set_neptune_mud(&mut self, mesh: &Mesh) {
        self.mud_liquid = Some(Uploaded::ordered_surfaces(
            &self.device,
            mesh,
            &[61],
            "Live Rainline Neptune puddles",
        ));
    }

    pub(super) fn set_season(&mut self, atlas: &SeasonAtlas, season: Season) {
        write_season_texture(&self.queue, &self.season_map, &atlas.texels);
        self.season_coordinates = atlas.coordinates;
        self.season_climate = seasonal_play::weights(season);
    }

    pub(super) fn set_precipitation_weather(&mut self, weather: PrecipitationWeather) {
        self.precipitation_weather = weather.sanitized();
    }

    pub(super) fn set_rain_world(
        &mut self,
        settings: foreplay_raindrops::world::RainWorldSettings,
        slowmo: f32,
        shutter_s: f32,
    ) {
        self.rain_world_settings = settings;
        self.rain_wet.into_settings(&mut self.rain_world_settings);
        self.rain_world_clock = (slowmo.max(1.0), shutter_s.max(1e-6));
    }

    /// Look through a macro lens with shallow focus, or `None` for the plain camera.
    pub(super) fn set_macro_lens(&mut self, set: Option<foreplay_raindrops::lens::LensSettings>) {
        self.lens = set.map(|set| {
            let size = self.size;
            let picture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Rainline before the lens"),
                size: extent(size.0, size.1, 1),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            MacroLens {
                set,
                pass: foreplay_raindrops::lens::LensPass::new(&self.device, self.format),
                size,
                picture: picture.create_view(&Default::default()),
            }
        });
    }

    /// Run the level's wetness `dt` seconds forward under `rain_mm_h` of rain (0 = drying).
    pub(super) fn advance_wetness(&mut self, dt: f32, rain_mm_h: f32) {
        self.rain_wet.step(dt, rain_mm_h);
        self.rain_world.set_wet_map(&self.device, &self.queue, &self.rain_wet.map);
        self.rain_wet_layer.set_wet_map(&self.device, &self.queue, &self.rain_wet.map);
        self.rain_wet.into_settings(&mut self.rain_world_settings);
    }

    /// Follow the beads on the rocks near the camera for `dt` seconds of level time.
    pub(super) fn advance_beads(&mut self, view: View, dt: f32, rain_mm_h: f32) {
        self.rain_wet.step_beads(view.eye, view.target - view.eye, dt, rain_mm_h);
        let far = 2.0 * super::rain_wet::LevelWetness::BEAD_REACH;
        self.rain_wet_layer.set_beads(&self.device, &self.queue, Some((&self.rain_wet.beads, view.eye.to_array(), far)));
    }

    pub(super) fn set_precipitation_lens(&mut self, lens: PrecipitationLensSettings) {
        self.precipitation_lens = lens.sanitized();
    }

    pub(super) fn set_season_detail(&mut self, detail: Option<([f32; 4], &[[f32; 4]])>) {
        self.season_detail_coordinates = [0.0; 4];
        if let Some((coordinates, texels)) = detail {
            write_season_texture(&self.queue, &self.season_detail_map, texels);
            self.season_detail_coordinates = coordinates;
        }
    }

    pub(super) fn set_local_snow_shadows(&mut self, enabled: bool) {
        self.local_snow_shadows = enabled;
    }

    pub(super) fn set_seasonal_ice(&mut self, ice: &Mesh) {
        self.seasonal_ice = (!ice.indices.is_empty())
            .then(|| Uploaded::new(&self.device, ice, &ice.indices, "Neptune standing ice"));
    }

    pub(super) fn set_river_floes(&mut self, mesh: &Mesh) {
        self.river_floes = (!mesh.indices.is_empty())
            .then(|| Uploaded::new(&self.device, mesh, &mesh.indices, "Neptune river floes"));
    }

    pub(super) fn set_snow_impact(&mut self, mesh: &Mesh) {
        self.snow_impact = (!mesh.indices.is_empty()).then(|| {
            Uploaded::new(
                &self.device,
                mesh,
                &mesh.indices,
                "Snow impact density surface",
            )
        });
    }

    /// Puts animals into the world. `bones` is how many they have together, and
    /// the first `walk` of them touch the ground.
    pub(super) fn set_wildlife(&mut self, skins: &[super::wildlife::Pelt], bones: usize, walk: usize) {
        self.wildlife_contacts = [0.0; 2];
        self.wildlife = if bones + 3 * walk > WILDLIFE_BONES {
            eprintln!("Rainline: {bones} animal bones are more than {WILDLIFE_BONES}");
            Vec::new()
        } else {
            let first = self.wildlife_bones / std::mem::size_of::<HornbeamWindPose>() as u64;
            self.wildlife_contacts = [(first + bones as u64) as f32, walk as f32];
            skins
                .iter()
                .map(|super::wildlife::Pelt { mesh: skin, bare, furred }| {
                    // Every skin counts its bones from the start of the buffer.
                    let first = (self.wildlife_bones
                        / std::mem::size_of::<HornbeamWindPose>() as u64)
                        as u32;
                    let mut vertices = skin.vertices.clone();
                    for v in &mut vertices {
                        v.hinge_axis += first;
                    }
                    let (low, high) = skin.vertices.iter().map(|v| Vec3::from(v.position)).fold(
                        (Vec3::INFINITY, Vec3::NEG_INFINITY),
                        |(low, high), p| (low.min(p), high.max(p)),
                    );
                    Animal {
                        skin: Uploaded {
                            index: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("Rainline animal"),
                                contents: bytemuck::cast_slice(&skin.indices),
                                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                            }),
                            count: skin.indices.len() as u32,
                            ..Uploaded::buffers(&self.device, &vertices, &[], "Rainline animal")
                        },
                        whole: skin.indices.clone(),
                        bare: *bare,
                        furred: *furred,
                        bone: skin.vertices.first().map_or(0, |v| v.hinge_axis as usize),
                        rest: 0.5 * (low + high),
                        // Legs and wings reach further than they do at rest.
                        reach: 0.7 * low.distance(high),
                        at: 0.5 * (low + high),
                    }
                })
                .collect()
        };
    }

    /// Leaves out the skin of those who were bitten, and draws what is there instead.
    pub(super) fn sore_wildlife(&mut self, sores: &mut super::sores::Sores) {
        for (i, gone) in sores.news() {
            let Some(animal) = self.wildlife.get(i) else {
                continue;
            };
            let stays = |t: &[u32]| if t.iter().any(|v| gone.contains(v)) { [0; 3] } else { [t[0], t[1], t[2]] };
            let left: Vec<[u32; 3]> = animal.whole.chunks_exact(3).map(stays).collect();
            self.queue.write_buffer(&animal.skin.index, 0, bytemuck::cast_slice(&left));
        }
        let mesh = sores.mesh();
        self.sores = (!mesh.indices.is_empty()).then(|| Uploaded::new(&self.device, &mesh, &mesh.indices, "Rainline wounds"));
    }

    /// Moves every bone of the animals, a turn and a shift from rest, and then
    /// for each animal its middle and its hooves.
    /// Bodies that plants go round: the two ends of each and how thick it is.
    pub(super) fn press_plants(&mut self, bodies: &[(Vec3, Vec3, f32)]) {
        self.bodies = [[0.0; 4]; 17];
        let all = &bodies[..bodies.len().min(8)];
        if all.is_empty() {
            return;
        }
        let middle = all.iter().map(|b| (b.0 + b.1) * 0.5).sum::<Vec3>() / all.len() as f32;
        let far = |b: &(Vec3, Vec3, f32)| {
            b.0.distance(middle).max(b.1.distance(middle)) + 8.0 * b.2
        };
        self.bodies[0] = middle.extend(all.iter().map(far).fold(0.0, f32::max)).to_array();
        for (to, b) in self.bodies[1..].chunks_exact_mut(2).zip(all) {
            to[0] = b.0.extend(b.2).to_array();
            to[1] = b.1.extend(0.0).to_array();
        }
    }

    pub(super) fn pose_wildlife(&mut self, poses: &[([f32; 4], [f32; 4])]) {
        if self.wildlife.is_empty() {
            return;
        }
        for animal in &mut self.wildlife {
            if let Some(&(turn, shift)) = poses.get(animal.bone) {
                animal.at = Quat::from_array(turn) * animal.rest + Vec3::from_slice(&shift[..3]);
            }
        }
        let poses: Vec<_> = poses
            .iter()
            .map(|&(rotation, translation)| HornbeamWindPose {
                rotation,
                translation,
            })
            .collect();
        self.queue.write_buffer(
            &self.wind_buffer,
            self.wildlife_bones,
            bytemuck::cast_slice(&poses),
        );
    }

    pub(super) fn set_walk_body(&mut self, mesh: &Mesh) {
        if mesh.indices.is_empty() {
            self.walk_body = None;
            return;
        }
        let vertices: &[u8] = bytemuck::cast_slice(&mesh.vertices);
        if let Some(body) = &self.walk_body
            && body.count as usize == mesh.indices.len()
            && body.vertex.size() == vertices.len() as u64
        {
            self.queue.write_buffer(&body.vertex, 0, vertices);
            return;
        }
        self.walk_body = Some(Uploaded {
            vertex: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Rainline walk pose vertices"),
                    contents: vertices,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
            index: self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Rainline walk pose indices"),
                    contents: bytemuck::cast_slice(&mesh.indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            count: mesh.indices.len() as u32,
        });
    }

    fn set_snow_caps(&mut self, mesh: &Mesh) {
        self.snow_caps = (!mesh.indices.is_empty()).then(|| {
            Uploaded::new(
                &self.device,
                mesh,
                &mesh.indices,
                "Winter branch and rock caps",
            )
        });
    }

    fn set_snow_ledge(&mut self, mesh: &Mesh, topology: u64) {
        if mesh.indices.is_empty() {
            self.snow_ledge = None;
            return;
        }
        let vertices: &[u8] = bytemuck::cast_slice(&mesh.vertices);
        let indices: &[u8] = bytemuck::cast_slice(&mesh.indices);
        if let Some(upload) = &mut self.snow_ledge
            && upload.mesh.vertex.size() >= vertices.len() as u64
            && upload.mesh.index.size() >= indices.len() as u64
        {
            self.queue.write_buffer(&upload.mesh.vertex, 0, vertices);
            if upload.topology != topology {
                self.queue.write_buffer(&upload.mesh.index, 0, indices);
                upload.mesh.count = mesh.indices.len() as u32;
                upload.topology = topology;
            }
            return;
        }
        let allocate = |bytes: &[u8], usage| {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Rainline voxel ledge"),
                size: bytes.len().next_power_of_two() as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, bytes);
            buffer
        };
        self.snow_ledge = Some(SnowLedgeUpload {
            mesh: Uploaded {
                vertex: allocate(vertices, wgpu::BufferUsages::VERTEX),
                index: allocate(indices, wgpu::BufferUsages::INDEX),
                count: mesh.indices.len() as u32,
            },
            topology,
        });
    }

    pub(super) fn set_mud_vehicle(&mut self, model: Option<&Model>) {
        self.mud_vehicle = model.map(|model| MudVehicleGraphics {
            solid: Uploaded::new(
                &self.device,
                &model.solid,
                &model.solid.indices,
                "Kotor K10 coach",
            ),
            glass: Uploaded::new(
                &self.device,
                &model.glass,
                &model.glass.indices,
                "Kotor K10 glass",
            ),
            pose: [Mat4::IDENTITY.to_cols_array_2d(); POSE_COUNT],
            wetness: [0.0; 4],
            cake_m: [0.0; 4],
            contacts: [[0.0; 4]; 4],
        });
    }

    pub(super) fn update_mud_pose(
        &mut self,
        pose: K10Pose,
        wetness: [f32; 4],
        cake_m: [f32; 4],
        contacts: [[f32; 4]; 4],
        wiper_angle: f32,
    ) {
        if let Some(truck) = &mut self.mud_vehicle {
            let [fl, fr, rl, rr] = pose.wheels;
            let [front, rear] = pose.axles;
            let [left_wiper, right_wiper] =
                [0, 1].map(|index| pose.body * super::mud_wiper::matrix(index, wiper_angle));
            truck.pose = [
                pose.body,
                fl,
                fr,
                rl,
                rr,
                front,
                rear,
                left_wiper,
                right_wiper,
            ]
            .map(|part| part.to_cols_array_2d());
            truck.wetness = wetness;
            truck.cake_m = cake_m;
            truck.contacts = contacts;
        }
    }

    pub(super) fn set_mud_deposits(&mut self, mesh: &Mesh) {
        self.fresh_mud_deposits = (!mesh.indices.is_empty()).then(|| {
            Uploaded::new(
                &self.device,
                mesh,
                &mesh.indices,
                "Rainline fresh tire deposits",
            )
        });
    }

    pub(super) fn set_mud_motion(&mut self, mesh: &Mesh, wakes: [[f32; 4]; 24]) {
        self.mud_wakes = wakes;
        if mesh.indices.is_empty() {
            if let Some(spray) = &mut self.mud_spray {
                spray.count = 0;
            }
            return;
        }
        let vertices = bytemuck::cast_slice(&mesh.vertices);
        let indices = bytemuck::cast_slice(&mesh.indices);
        let need_resize = self.mud_spray.as_ref().is_none_or(|spray| {
            spray.vertex.size() < vertices.len() as u64 || spray.index.size() < indices.len() as u64
        });
        if need_resize {
            let allocate = |size: usize, usage, label| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size.next_power_of_two() as u64,
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            self.mud_spray = Some(Uploaded {
                vertex: allocate(
                    vertices.len(),
                    wgpu::BufferUsages::VERTEX,
                    "Mud Gaussian vertices",
                ),
                index: allocate(
                    indices.len(),
                    wgpu::BufferUsages::INDEX,
                    "Mud Gaussian order",
                ),
                count: 0,
            });
        }
        if let Some(spray) = &mut self.mud_spray {
            self.queue.write_buffer(&spray.vertex, 0, vertices);
            self.queue.write_buffer(&spray.index, 0, indices);
            spray.count = mesh.indices.len() as u32;
        }
    }

    pub(super) fn set_mud_coating(&mut self, coating: &[u8], film: [f32; 4]) {
        self.mud_film = film;
        let [width, height, depth] = super::mud_coat::SIZE;
        assert_eq!(coating.len(), (width * height * depth) as usize);
        self.queue.write_texture(
            self.mud_coating.as_image_copy(),
            coating,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width),
                rows_per_image: Some(height),
            },
            extent(width, height, depth),
        );
    }

    pub(super) fn publish_reach(&mut self, edit: &Publication) {
        match &edit.change {
            ReachChange::Rock(edit) => {
                self.publish_boulder(edit.boulder.mesh(), edit.cover.mesh());
            }
            ReachChange::Ditch(edit) => {
                self.publish_ditch(edit.ditch.mesh(), edit.cover.mesh());
            }
            ReachChange::CavePortal(edit) => self.publish_cave(&edit.assets),
            ReachChange::CaveSelected(_) => return,
            ReachChange::Reload(assets) => {
                self.publish_boulder(assets.boulder.mesh(), assets.cover.mesh());
                self.publish_ditch(assets.ditch.mesh(), assets.ditch_cover.mesh());
                self.publish_cave(&assets.cave);
            }
        }
        self.publish_water(&edit.water, &edit.lips, &edit.bank_film);
    }

    fn publish_boulder(&mut self, rock: &Mesh, flora: &Mesh) {
        self.reach_rock = Some(Uploaded::new(
            &self.device,
            rock,
            &rock.indices,
            "live RockForge boulder",
        ));
        self.reach_cover = Some(Uploaded::new(
            &self.device,
            flora,
            &flora.indices,
            "live river Flora",
        ));
    }

    fn publish_ditch(&mut self, ditch: &Mesh, flora: &Mesh) {
        self.reach_ditch = Some(Uploaded::new(
            &self.device,
            ditch,
            &ditch.indices,
            "live Causeway ditch",
        ));
        self.ditch_cover = Some(Uploaded::new(
            &self.device,
            flora,
            &flora.indices,
            "live ditch Flora",
        ));
    }

    fn publish_cave(&mut self, cave: &CaveAssets) {
        let (terrain, cover) = upload_cave(&self.device, cave);
        self.reach_cave = Some(terrain);
        self.cave_cover = cover;
    }

    pub(super) fn publish_water(
        &mut self,
        mesh: &Mesh,
        lips: &[neptune::GpuLipSegment],
        film: &BankFilm,
    ) {
        self.liquid = Uploaded::water(&self.device, mesh);
        self.falls.upload_lip_segments(&self.queue, lips);
        self.particles
            .update_emitters(&self.queue, &plunge_pool_emitters(lips, self.plunge_pool_y));
        self.fall_acoustics = ambient::FallAcoustics::from_lips(lips);
        self.publish_bank_film(film);
    }

    pub(super) fn publish_bank_film(&self, film: &BankFilm) {
        write_bank_film(&self.queue, &self.bank_film_map, film);
    }

    /// `view` is whose eyes it is for, and `shade` whether it only throws shadows.
    fn draw_world(&self, pass: &mut wgpu::RenderPass<'_>, view: &View, shade: bool) {
        for geometry in &self.geometry {
            geometry.draw(pass);
        }
        if let Some(trail) = &self.contact_trail {
            trail.draw(pass);
        }
        for seasonal in [
            &self.seasonal_ice,
            &self.river_floes,
            &self.snow_impact,
            &self.snow_caps,
            &self.walk_body,
        ]
        .into_iter()
        .flatten()
        {
            seasonal.draw(pass);
        }
        for animal in &self.wildlife {
            animal.draw(pass, view, self.size.0 as f32 / self.size.1 as f32, shade);
        }
        if let Some(sores) = &self.sores {
            sores.draw(pass);
        }
        if let Some(ledge) = &self.snow_ledge {
            ledge.mesh.draw(pass);
        }
        if let Some(vehicle) = &self.interchange_vehicle {
            vehicle.draw(pass);
        }
        if let Some(vehicle) = &self.mud_vehicle {
            vehicle.solid.draw(pass);
        }
        for mesh in [
            &self.reach_rock,
            &self.reach_cover,
            &self.reach_ditch,
            &self.ditch_cover,
            &self.reach_cave,
            &self.cave_cover,
        ]
        .into_iter()
        .flatten()
        {
            mesh.draw(pass);
        }
    }

    fn draw(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        view: View,
        time: f32,
        scan_control: bool,
        layers: FrameLayers,
    ) {
        // Through the lens, the frame is drawn aside first.
        let through = self.lens.as_ref().filter(|l| layers == FrameLayers::Full && l.size == self.size).map(|l| l.picture.clone());
        let seen = target;
        let target = through.as_ref().unwrap_or(target);
        if !scan_control {
            self.wind_rig.sample(time, &mut self.wind_poses);
            self.patch_rig
                .append_pose(self.patch_wind, time, &mut self.wind_poses);
            self.queue
                .write_buffer(&self.wind_buffer, 0, bytemuck::cast_slice(&self.wind_poses));
        }
        let hero = if scan_control {
            &self.scan_hero
        } else {
            &self.flora_hero
        };
        let sun = SUN.normalize();
        let (pivot, light_distance, shadow_width, shadow_height, shadow_far, view_far) =
            if self.wide_interchange {
                let shadow_focus = if view.eye.y > 92.0 {
                    view.target
                } else {
                    view.eye + (view.target - view.eye).normalize_or_zero() * 42.
                };
                (shadow_focus, 156., 87., 93., 288., 760.)
            } else {
                (Vec3::new(0., 5., -5.), 104., 57., 72., 180., 280.)
            };
        let mut light = PerspectiveCamera3D::new(pivot + sun * light_distance, 90., 1.);
        light.look_at(pivot, Vec3::Y);
        let sun_projection = proj::orthographic(
            -shadow_width,
            shadow_width,
            -shadow_height,
            shadow_height,
            18.,
            shadow_far,
        ) * light.view_matrix();
        let [detail_x, detail_z, scale_x, scale_z] = self.season_detail_coordinates;
        let local_snow_trail = self.contact_trail.as_ref().filter(|_| {
            self.local_snow_shadows
                && self.season_climate[3] > 0.5
                && scale_x > 0.0
                && scale_z > 0.0
        });
        let snow_shadow_projection = local_snow_trail.map_or(Mat4::IDENTITY, |_| {
            let xz = Vec2::new(detail_x + 0.5 / scale_x, detail_z + 0.5 / scale_z);
            let midpoint = Vec3::new(xz.x, base_height(xz) + 0.25, xz.y);
            let right = Vec3::Y.cross(sun).normalize();
            let up = sun.cross(right);
            let pitch = SNOW_SHADOW_WIDTH_M / SNOW_SHADOW_SIZE as f32;
            let snap = |axis: Vec3| {
                let offset = midpoint.dot(axis);
                axis * ((offset / pitch).round() * pitch - offset)
            };
            let focus = midpoint + snap(right) + snap(up);
            let mut light = PerspectiveCamera3D::new(focus + sun * 6.0, 90., 1.);
            light.look_at(focus, Vec3::Y);
            let half = SNOW_SHADOW_WIDTH_M * 0.5;
            proj::orthographic(-half, half, -half, half, 0.1, 12.0) * light.view_matrix()
        });
        let mut camera =
            PerspectiveCamera3D::new(view.eye, view.fov, self.size.0 as f32 / self.size.1 as f32);
        camera.look_at(view.target, Vec3::Y);
        camera.near = 0.12;
        camera.far = view_far;
        let view_projection = camera.view_projection_matrix();
        self.queue.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&Frame {
                view_projection: view_projection.to_cols_array_2d(),
                inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
                sun_projection: sun_projection.to_cols_array_2d(),
                eye_time: view.eye.extend(time).to_array(),
                sun: sun
                    .extend(if self.wide_interchange { 1. } else { 0. })
                    .to_array(),
                settings: [
                    if self.format.is_srgb() { 0. } else { 1. },
                    self.lamina_material[0],
                    self.lamina_material[1],
                    self.lamina_material[2],
                ],
                wind: [
                    self.wind_rig.strength(),
                    self.wildlife_contacts[0],
                    self.wildlife_contacts[1],
                    0.0,
                ],
                k10: self
                    .mud_vehicle
                    .as_ref()
                    .map_or([Mat4::IDENTITY.to_cols_array_2d(); POSE_COUNT], |truck| {
                        truck.pose
                    }),
                k10_wet: self
                    .mud_vehicle
                    .as_ref()
                    .map_or([0.0; 4], |truck| truck.wetness),
                k10_cake_m: self
                    .mud_vehicle
                    .as_ref()
                    .map_or([0.0; 4], |truck| truck.cake_m),
                k10_contacts: self
                    .mud_vehicle
                    .as_ref()
                    .map_or([[0.0; 4]; 4], |truck| truck.contacts),
                mud_wakes: self.mud_wakes,
                k10_film: self.mud_film,
                bank_film_coordinates: [
                    bank_film::ORIGIN_XZ[0],
                    bank_film::ORIGIN_XZ[1],
                    1.0 / bank_film::CELL_M,
                    0.0,
                ],
                season_coordinates: self.season_coordinates,
                season_climate: self.season_climate,
                season_detail_coordinates: self.season_detail_coordinates,
                snow_shadow_projection: snow_shadow_projection.to_cols_array_2d(),
                snow_shadow_settings: [
                    if local_snow_trail.is_some() { 1.0 } else { 0.0 },
                    0.0,
                    0.0,
                    0.0,
                ],
                bodies: self.bodies,
            }),
        );
        let attachment = |view| wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        };
        if layers == FrameLayers::FoliageMask {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline projected leaf coverage"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(attachment(&self.targets.main_depth)),
                ..Default::default()
            });
            pass.set_pipeline(&self.foliage_mask);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.set_bind_group(1, &self.material_group, &[]);
            hero.draw(&mut pass);
            return;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(attachment(&self.shadow_view)),
                ..Default::default()
            });
            pass.set_pipeline(&self.shadow);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.set_bind_group(1, &self.material_group, &[]);
            self.draw_world(&mut pass, &view, true);
            hero.draw(&mut pass);
        }
        if let Some(trail) = local_snow_trail {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline local snow contact shadows"),
                color_attachments: &[],
                depth_stencil_attachment: Some(attachment(&self.snow_shadow_view)),
                ..Default::default()
            });
            pass.set_pipeline(&self.snow_shadow);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.set_bind_group(1, &self.material_group, &[]);
            trail.draw(&mut pass);
            if let Some(clumps) = &self.snow_impact {
                clumps.draw(&mut pass);
            }
            if let Some(body) = &self.walk_body {
                body.draw(&mut pass);
            }
            if let Some(ledge) = &self.snow_ledge {
                ledge.mesh.draw(&mut pass);
            }
            if let Some(caps) = &self.snow_caps {
                caps.draw(&mut pass);
            }
            if let Some(vehicle) = &self.interchange_vehicle {
                vehicle.draw(&mut pass);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline opaque depth prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(attachment(&self.targets.sampled_depth)),
                ..Default::default()
            });
            pass.set_pipeline(&self.camera_depth);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.set_bind_group(1, &self.material_group, &[]);
            self.draw_world(&mut pass, &view, false);
            hero.draw(&mut pass);
        }
        let color = |view| wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline sky and opaque surfaces"),
                color_attachments: &[Some(color(&self.targets.opaque)), Some(color(&self.targets.receiver))],
                depth_stencil_attachment: Some(attachment(&self.targets.main_depth)),
                ..Default::default()
            });
            pass.set_pipeline(&self.sky);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.solid);
            pass.set_bind_group(1, &self.material_group, &[]);
            pass.set_bind_group(2, &self.targets.geometry, &[]);
            self.draw_world(&mut pass, &view, false);
            hero.draw(&mut pass);
        }
        let (slowmo, shutter_s) = self.rain_world_clock;
        let rain_camera = foreplay_raindrops::world::RainWorldCamera {
                    view_proj: view_projection.to_cols_array_2d(),
                    inv_view_proj: view_projection.inverse().to_cols_array_2d(),
                    eye: view.eye.to_array(),
                    time_s: time,
                    slowmo,
                    shutter_s,
                    resolution: [self.size.0, self.size.1],
                    sun_dir: sun.to_array(),
                    sun_strength: 0.35,
                    sky_horizon: [0.66, 0.70, 0.72],
                    sky_zenith: [0.50, 0.55, 0.60],
        };
        // Wet surfaces belong to the opaque layer: darken and sheen it here, so creek
        // reflections, mist, water and falls are drawn over wet rock rather than painted over.
        if self.rain_world_settings.enabled && layers != FrameLayers::Opaque && self.rain_world_settings.debug & 16 == 0 {
            encoder.copy_texture_to_texture(
                self.targets.opaque_texture.as_image_copy(),
                wgpu::TexelCopyTextureInfo {
                    texture: &self.targets.opaque_copy_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                extent(self.size.0, self.size.1, 1),
            );
            let mut wet_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline wet surfaces"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.opaque,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            let mut settings = self.rain_world_settings.clone();
            settings.debug |= 32; // wet surfaces only
            self.rain_wet_layer.draw(
                &self.device,
                &self.queue,
                &mut wet_pass,
                &rain_camera,
                &settings,
                &self.targets.opaque_copy,
                &self.targets.sampled_depth,
                Some(&self.targets.receiver),
            );
        }
        let mut loaded = attachment(&self.targets.main_depth);
        loaded.depth_ops.as_mut().expect("depth ops").load = wgpu::LoadOp::Load;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Rainline creek reflections and vapor"),
            color_attachments: &[Some(color(target))],
            depth_stencil_attachment: Some(loaded),
            ..Default::default()
        });
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(3, &self.targets.radiance, &[]);
        pass.draw(0..3, 0..1);
        if layers == FrameLayers::Opaque {
            return;
        }
        let precipitation_frame = PrecipitationFrame::from_perspective_camera(
            &camera,
            [self.size.0, self.size.1],
            time,
            [0.95, 0.97, 1.0],
            [0.30, 0.34, 0.40],
            sun,
        );
        self.precipitation.draw_with_lens(
            &self.queue,
            &mut pass,
            &precipitation_frame,
            &self.precipitation_weather,
            Some(&self.precipitation_lens),
        );
        pass.set_pipeline(&self.transparent);
        pass.set_bind_group(0, &self.frame_group, &[]);
        pass.set_bind_group(1, &self.material_group, &[]);
        pass.set_bind_group(2, &self.targets.geometry, &[]);
        pass.set_bind_group(3, &self.targets.radiance, &[]);
        self.liquid.draw(&mut pass);
        for mud in [
            &self.mud_deposits,
            &self.fresh_mud_deposits,
            &self.mud_liquid,
            &self.contact_trail_water,
        ]
        .into_iter()
        .flatten()
        {
            mud.draw(&mut pass);
        }
        if let Some(truck) = &self.mud_vehicle {
            truck.glass.draw(&mut pass);
        }
        if let Some(spray) = &self.mud_spray
            && spray.count > 0
        {
            spray.draw(&mut pass);
        }
        drop(pass);
        self.falls.encode_pass(
            &self.device,
            &self.queue,
            encoder,
            &FluidWaterfallStreaksCamera {
                view_proj: view_projection.to_cols_array_2d(),
                inv_view_proj: view_projection.inverse().to_cols_array_2d(),
                camera_pos: view.eye.to_array(),
                sun_dir: sun.to_array(),
                viewport_w: self.size.0,
                viewport_h: self.size.1,
                time_s: time,
                water_level_y: super::river_surface(-19.5),
                exposure: 0.62,
                near_plane: camera.near,
                far_plane: camera.far,
            },
            &self.targets.opaque,
            &self.targets.sampled_depth,
            target,
            None,
        );
        if self.previous_time != Some(time) {
            let dt = self.previous_time.map_or(1.0 / 60.0, |last| {
                (time - last).clamp(1.0 / 240.0, 1.0 / 24.0)
            });
            self.previous_time = Some(time);
            self.particles.upload_uniforms(&self.queue, dt);
            self.particles.encode_step(encoder);
        }
        self.spray.set_time_s(time);
        self.spray
            .update_shadow_matrix(sun_projection.to_cols_array_2d());
        let forward = (view.target - view.eye).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        let pool = Vec3::new(super::river_x(-20.0), 2.4, -19.7);
        let mut mist_light = PerspectiveCamera3D::new(pool + sun * 24.0, 90., 1.);
        mist_light.look_at(pool, Vec3::Y);
        let mist_view_projection =
            proj::orthographic(-10.0, 10.0, -10.0, 10.0, 2.0, 46.0) * mist_light.view_matrix();
        self.spray.encode(
            &self.queue,
            encoder,
            self.particles.indirect_args_buffer(),
            &FluidSprayVolumeFrame {
                view_proj: view_projection.to_cols_array_2d(),
                inv_view_proj: view_projection.inverse().to_cols_array_2d(),
                sun_view_proj: mist_view_projection.to_cols_array_2d(),
                sun_depth_range_m: 44.0,
                cam_pos: view.eye.to_array(),
                cam_right: right.to_array(),
                cam_up: up.to_array(),
                cam_forward: forward.to_array(),
                sun_dir: sun.to_array(),
                near: camera.near,
                far: camera.far,
            },
            target,
        );
        if self.precipitation_lens.enabled && self.precipitation_lens.strength > 0.0 {
            // First lens slice: sample the already-resolved opaque scene and
            // its depth, then overlay the near-drop lens after water/falls.
            // No copy is needed because `targets.opaque` is a separate
            // texture from the final target we are writing.
            let mut lens_depth = attachment(&self.targets.main_depth);
            lens_depth.depth_ops.as_mut().expect("depth ops").load = wgpu::LoadOp::Load;
            let mut lens_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline near-drop liquid lens"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(lens_depth),
                ..Default::default()
            });
            self.precipitation_lens_pass.draw(
                &self.device,
                &self.queue,
                &mut lens_pass,
                &precipitation_frame,
                &self.precipitation_weather,
                &self.precipitation_lens,
                &self.targets.opaque,
                &self.targets.sampled_depth,
            );
        }
        if self.rain_world_settings.enabled {
            let mut rain_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline raindrops"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            let mut settings = self.rain_world_settings.clone();
            settings.debug |= 16; // wetness already went into the opaque layer
            self.rain_world.draw(
                &self.device,
                &self.queue,
                &mut rain_pass,
                &rain_camera,
                &settings,
                &self.targets.opaque,
                &self.targets.sampled_depth,
                Some(&self.targets.receiver),
            );
        }
        if let Some(lens) = self.lens.as_ref().filter(|_| through.is_some()) {
            let mut lens_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Rainline macro lens"),
                color_attachments: &[Some(color(seen))],
                ..Default::default()
            });
            lens.pass.draw(
                &self.device,
                &self.queue,
                &mut lens_pass,
                &foreplay_raindrops::lens::LensCamera {
                    inv_view_proj: rain_camera.inv_view_proj,
                    eye: rain_camera.eye,
                    forward: (view.target - view.eye).normalize_or(Vec3::NEG_Z).to_array(),
                    fov_y: view.fov.to_radians(),
                    height_px: self.size.1,
                },
                &lens.set,
                &lens.picture,
                &self.targets.sampled_depth,
            );
        }
    }

    pub fn capture(&mut self, view: View, time: f32) -> Result<RgbaImage, String> {
        self.capture_hero(view, time, false)
    }

    pub fn capture_hero(
        &mut self,
        view: View,
        time: f32,
        scan_control: bool,
    ) -> Result<RgbaImage, String> {
        self.capture_frame(view, time, scan_control, FrameLayers::Full)
    }

    pub(super) fn capture_opaque(&mut self, view: View, time: f32) -> Result<RgbaImage, String> {
        self.capture_frame(view, time, false, FrameLayers::Opaque)
    }

    pub fn hero_foliage_pixels(
        &mut self,
        view: View,
        time: f32,
        scan_control: bool,
    ) -> Result<usize, String> {
        let image = self.capture_frame(view, time, scan_control, FrameLayers::FoliageMask)?;
        Ok(image.pixels().filter(|p| p[0] == 255).count())
    }

    fn capture_frame(
        &mut self,
        view: View,
        time: f32,
        scan_control: bool,
        layers: FrameLayers,
    ) -> Result<RgbaImage, String> {
        let (width, height) = self.size;
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Rainline capture"),
            size: extent(width, height, 1),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let stride = (width * 4).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Rainline capture bytes"),
            size: u64::from(stride) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.draw(
            &mut encoder,
            &target.create_view(&Default::default()),
            view,
            time,
            scan_control,
            layers,
        );
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            extent(width, height, 1),
        );
        self.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|error| error.to_string())?;
        receiver
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let padded = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let mut bytes = Vec::with_capacity((width * height * 4) as usize);
        for line in padded.chunks_exact(stride as usize) {
            bytes.extend_from_slice(&line[..width as usize * 4]);
        }
        if matches!(
            self.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for pixel in bytes.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        RgbaImage::from_raw(width, height, bytes)
            .ok_or_else(|| "capture did not produce an RGBA image".into())
    }
}

struct ContactPlay {
    save: PlayerSave,
    session: DriveSession,
    projection: LiveProjection,
    car_mesh: Option<Mesh>,
    fixed_time: f32,
    walking: Walking,
    projected_surface: Option<(Option<Season>, u64, Option<SnowContactWindow>)>,
    projected_water: Option<u64>,
    projection_age: f32,
    river: Option<RiverFloes>,
    season_projection: Option<(Season, u64)>,
    detail_projection: Option<(Vec2, u64)>,
    snow_contact_window: Option<SnowContactWindow>,
    snow_refinement: Option<RefinementReceipt>,
    snow_projection_cpu_us: u64,
    snow_clump_projection: Option<u64>,
    snow_ledge_projection: Option<u64>,
    snow_ledge_upload_us: Option<u64>,
    snow_caps: Caps,
    snow_caps_projection: Option<usize>,
    last_snow_shed_s: f32,
    season_time: f32,
    survey_age: f32,
    floe_age: f32,
    detail_age: f32,
    review: Option<Review>,
    review_resumed: bool,
}

impl ContactPlay {
    fn prepare(
        world: &mut World,
        directory: Option<&Path>,
        review: Option<Review>,
        foot_review: bool,
    ) -> Result<(Self, Option<PlayerState>), String> {
        let (save, mut previous) =
            PlayerSave::open(directory).map_err(|error| error.to_string())?;
        let trail = match previous
            .as_mut()
            .and_then(|state| state.contact_trail.take())
        {
            Some(checkpoint) => {
                ContactTrail::restore(checkpoint).map_err(|error| error.to_string())?
            }
            None => DriveSession::fresh_trail()?,
        };
        let drainage = previous.as_mut().and_then(|state| state.neptune.take());
        let feet = previous.as_mut().and_then(|state| state.foot_trail.take());
        let mut session = DriveSession::new(
            trail,
            drainage,
            previous.as_ref().map(|state| &state.vehicle),
        )?;
        session.restore_foot_trail(feet)?;
        if review.is_none() && !foot_review {
            let saved = previous.as_mut().and_then(|state| state.seasons.take());
            session.season = Some(RainlineSeason::new(world, saved)?);
        }
        session.set_occupied(
            previous
                .as_ref()
                .map_or(review.is_some(), |state| state.in_vehicle),
        );
        if review.is_some() || foot_review {
            session.use_review_rain_intensity();
        }
        if let Some(state) = &previous {
            session.restore_weather(state.rain_enabled, state.weather_tick);
        }
        let projection = LiveProjection::new()?;
        let snow_caps = if session.season.is_some() {
            Caps::cook(&world.solid, &world.hero.flora, world.hero.root)
        } else {
            Caps::default()
        };
        projection.clip_world(world);
        let car_mesh = match interchange::vehicle() {
            Ok((mesh, _)) => Some(mesh),
            Err(error) if review.is_some() || session.occupied() => return Err(error),
            Err(error) => {
                eprintln!("Rainline 601 unavailable: {error}");
                None
            }
        };
        Ok((
            Self {
                save,
                session,
                projection,
                car_mesh,
                fixed_time: 0.0,
                walking: Walking::default(),
                projected_surface: None,
                projected_water: None,
                projection_age: 0.0,
                river: world.river_floes.take(),
                season_projection: None,
                detail_projection: None,
                snow_contact_window: None,
                snow_refinement: None,
                snow_projection_cpu_us: 0,
                snow_clump_projection: None,
                snow_ledge_projection: None,
                snow_ledge_upload_us: None,
                snow_caps,
                snow_caps_projection: None,
                last_snow_shed_s: -4.0,
                season_time: 0.0,
                survey_age: 0.0,
                floe_age: 0.0,
                detail_age: 0.0,
                review,
                review_resumed: false,
            },
            previous,
        ))
    }

    fn project(&mut self, graphics: &mut Graphics, dt: f32, force: bool) -> Result<(), String> {
        self.projection_age += dt;
        let (surface, water) = self.session.revisions();
        let season = self.session.season.as_ref().map(RainlineSeason::season);
        let winter = season == Some(Season::Winter);
        // The atlas displaces the refined snow mesh. Only a new window or a
        // change to the underlying soil needs new geometry.
        let key = (season, surface, self.snow_contact_window.filter(|_| winter));
        let new_surface = self.projected_surface != Some(key);
        let new_water = self.projected_water != Some(water);
        if (new_surface || new_water) && (force || self.projection_age >= 0.18) {
            if new_surface {
                let (ground, marks_water) = match season {
                    None => self
                        .projection
                        .meshes_with_feet(self.session.trail(), self.session.foot_trail()),
                    Some(Season::Winter) => {
                        let started = Instant::now();
                        let (ground, marks_water, receipt) = self
                            .projection
                            .winter_meshes(self.session.trail(), self.snow_contact_window);
                        self.snow_refinement = receipt;
                        self.snow_projection_cpu_us = started.elapsed().as_micros() as u64;
                        (ground, marks_water)
                    }
                    Some(_) => self.projection.meshes_with_foot_patches(
                        self.session.trail(),
                        self.session.foot_trail(),
                        false,
                        true,
                    ),
                };
                graphics.set_contact_trail(&ground, &marks_water);
                self.projected_surface = Some(key);
            }
            if new_water {
                graphics.set_neptune_mud(&self.session.drainage().water_mesh()?);
                self.projected_water = Some(water);
            }
            self.projection_age = 0.0;
        }
        Ok(())
    }

    fn project_season(&mut self, graphics: &mut Graphics, focus: Vec2, dt: f32) -> bool {
        self.snow_ledge_upload_us = None;
        self.project_snow_ledge(graphics);
        let Some(season) = &self.session.season else {
            return false;
        };
        let clumps = season.clumps();
        let clump_revision = clumps.revision();
        if self.snow_clump_projection != Some(clump_revision) {
            graphics.set_snow_impact(&clumps.mesh());
            self.snow_clump_projection = Some(clump_revision);
        }
        self.season_time += dt;
        self.survey_age += dt;
        self.floe_age += dt;
        self.detail_age += dt;
        let climate = season.season();
        let changed = self
            .season_projection
            .is_none_or(|(previous, _)| previous != climate);
        let omitted = self.session.shed_snow_cap_ids();
        let cap_state = (climate == Season::Winter).then_some(omitted.len());
        if self.snow_caps_projection != cap_state {
            if cap_state.is_some() {
                graphics.set_snow_caps(&self.snow_caps.mesh(omitted));
            } else {
                graphics.snow_caps = None;
            }
            self.snow_caps_projection = cap_state;
        }
        let state = (climate, season.revision());
        if changed || self.season_projection != Some(state) && self.survey_age >= 0.85 {
            graphics.set_season(&season.atlas(), climate);
            graphics.set_seasonal_ice(&self.session.drainage().ice_mesh());
            self.season_projection = Some(state);
            self.survey_age = 0.0;
        }
        if let Some(river) = &self.river
            && (changed || season.temperature_c() < 0.0 && self.floe_age >= 0.083)
        {
            graphics.set_river_floes(&river.mesh(season.temperature_c(), self.season_time));
            self.floe_age = 0.0;
        }
        let center = focus.round();
        let key = (center, self.session.snow_contact_revision());
        if changed || self.detail_projection != Some(key) && self.detail_age >= 0.16 {
            let detail = seasonal_play::detail_atlas(self.session.foot_trail(), center);
            graphics.set_season_detail(
                detail
                    .as_ref()
                    .map(|atlas| (atlas.coordinates, atlas.texels.as_slice())),
            );
            self.snow_contact_window = detail.map(|atlas| atlas.contact_window);
            self.detail_projection = Some(key);
            self.detail_age = 0.0;
        }
        changed
    }

    fn release_snow_cap(
        &mut self,
        rig: &HornbeamWindRig,
        cap: CapAnchor,
        time: f32,
        additional: Vec3,
    ) -> f64 {
        let (position, velocity) = snow_anchor_motion(rig, cap, time);
        self.session
            .shed_snow_cap(cap.id, position, velocity + additional, cap.mass_kg)
    }

    fn check_wind_shedding(&mut self, rig: &HornbeamWindRig, at: Vec2, time: f32) {
        if time - self.last_snow_shed_s < 3.5
            || self
                .session
                .season
                .as_ref()
                .is_none_or(|season| season.season() != Season::Winter)
        {
            return;
        }
        let candidates: Vec<_> = self
            .snow_caps
            .patches
            .iter()
            .copied()
            .filter(|cap| {
                cap.branch
                    && (0.12..7.5).contains(&cap.mass_kg)
                    && cap.center.xz().distance_squared(at) < 36.0
                    && !self.session.shed_snow_cap_ids().contains(&cap.id)
            })
            .collect();
        if candidates.is_empty() {
            return;
        }
        let mut previous = Vec::new();
        let mut current = Vec::new();
        rig.sample(time - SNOW_WIND_SAMPLE_S, &mut previous);
        rig.sample(time, &mut current);
        for cap in candidates {
            let position = cap.posed(&current);
            let velocity = (position - cap.posed(&previous)) / SNOW_WIND_SAMPLE_S;
            if velocity.length() > 0.26
                && self
                    .session
                    .shed_snow_cap(cap.id, position, velocity, cap.mass_kg)
                    > 0.0
            {
                self.last_snow_shed_s = time;
                break;
            }
        }
    }

    fn project_snow_ledge(&mut self, graphics: &mut Graphics) {
        let ledge = self.session.snow_ledge();
        let revision = ledge.map(crate::snow_ledge::SnowLedge::revision);
        if revision == self.snow_ledge_projection {
            return;
        }
        let started = Instant::now();
        if let Some(ledge) = ledge {
            graphics.set_snow_ledge(&ledge.mesh(), ledge.topology_revision());
        } else {
            graphics.snow_ledge = None;
        }
        self.snow_ledge_projection = revision;
        self.snow_ledge_upload_us = Some(started.elapsed().as_micros() as u64);
    }

    fn pose(&self, graphics: &mut Graphics) {
        if let Some(mesh) = &self.car_mesh {
            graphics.set_player_601(&interchange::model_at(mesh, self.session.model()));
        }
    }

    fn save(&mut self, position: Vec3, yaw: f32, pitch: f32, fov: f32) -> Result<(), String> {
        let state = PlayerState {
            player_xyz_m: position.to_array(),
            view_yaw_rad: yaw,
            view_pitch_rad: pitch,
            view_fov_deg: fov,
            in_vehicle: self.session.occupied(),
            rain_enabled: self.session.is_raining(),
            weather_tick: self.session.weather_tick(),
            vehicle: VehicleState::capture(self.session.vehicle()),
            contact_trail: Some(self.session.trail().checkpoint()),
            foot_trail: Some(self.session.foot_trail().checkpoint()),
            neptune: Some(self.session.drainage().checkpoint()),
            seasons: self.session.season.as_ref().map(RainlineSeason::checkpoint),
        };
        let revision = self.save.save(&state).map_err(|error| {
            if error.kind() == std::io::ErrorKind::InvalidData {
                format!(
                    "{error} (view yaw={yaw:?}, pitch={pitch:?}, fov={fov:?}, weather tick={})",
                    state.weather_tick,
                )
            } else {
                error.to_string()
            }
        })?;
        eprintln!("Rainline player saved revision {revision}");
        Ok(())
    }

    fn player_step(
        &mut self,
        dt: f32,
        forward: f32,
        sideways: f32,
        keys: &HashSet<KeyCode>,
    ) -> Result<bool, String> {
        self.fixed_time += dt;
        let mut stepped = false;
        while self.fixed_time >= SIM_DT {
            self.fixed_time -= SIM_DT;
            let handbrake = keys.contains(&KeyCode::Space);
            let throttle = if handbrake {
                forward.max(0.0) * 0.4 + 0.06
            } else {
                forward.max(0.0)
            };
            let input = VehicleInput {
                throttle,
                brake: (-forward).max(0.0),
                steer: sideways,
                handbrake,
                ..Default::default()
            };
            self.session.step_120hz(&input)?;
            stepped = true;
        }
        Ok(stepped)
    }

    fn foot_tick(&mut self, eye: &mut Vec3, input: WalkInput) -> Result<WalkEvents, String> {
        self.walking.player_tick(eye, input, &mut self.session)
    }

    fn foot_frame(&mut self, eye: &mut Vec3, input: WalkInput, dt: f32) -> Result<(), String> {
        self.fixed_time += dt;
        while self.fixed_time >= SIM_DT {
            self.fixed_time -= SIM_DT;
            self.foot_tick(eye, input)?;
        }
        Ok(())
    }
}

const SNOW_WIND_SAMPLE_S: f32 = 0.025;

fn snow_anchor_motion(rig: &HornbeamWindRig, cap: CapAnchor, time: f32) -> (Vec3, Vec3) {
    if cap.skin[0] == 0 {
        return (cap.center, Vec3::ZERO);
    }
    let mut palette = Vec::new();
    rig.sample(time - SNOW_WIND_SAMPLE_S, &mut palette);
    let previous = cap.posed(&palette);
    rig.sample(time, &mut palette);
    let now = cap.posed(&palette);
    (now, (now - previous) / SNOW_WIND_SAMPLE_S)
}

fn snow_rake_view(mark: Vec2, forward: Vec2, mark_y: f32) -> View {
    let across = forward.perp() * 0.48;
    let eye = mark - forward * 0.99 + across * 0.68;
    let target = mark + forward * 0.83;
    View {
        eye: Vec3::new(eye.x, mark_y + 0.25, eye.y),
        target: Vec3::new(target.x, mark_y - 0.03, target.y),
        fov: 53.0,
    }
}

pub(super) fn capture_seasons(
    mut world: World,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let journal = out.join("player-journal");
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let resolution = [1440, 900];
    let mut graphics = Graphics::offscreen(&world, resolution[0], resolution[1])?;
    let camera = view(1);
    let time = 5.25;
    let mut climates = Vec::new();
    for season in [
        Season::Summer,
        Season::Autumn,
        Season::Winter,
        Season::Spring,
    ] {
        play.session.select_season(season);
        if season == Season::Spring
            && play
                .session
                .season
                .as_ref()
                .is_none_or(|climate| climate.last_weather().runoff_kg <= 0.0)
        {
            return Err("the spring preview did not transfer any meltwater to Neptune".into());
        }
        play.project_season(&mut graphics, camera.eye.xz(), 0.0);
        play.project(&mut graphics, 0.0, true)?;
        let filename = format!("ravine-{}.png", season.name().to_lowercase());
        graphics.capture(camera, time)?.save(out.join(&filename))?;
        let climate = play.session.season.as_ref().ok_or("missing climate")?;
        climates.push(serde_json::json!({
            "season": season,
            "frame": filename,
            "pack_kg": climate.mass_kg(),
            "weather": climate.last_weather(),
            "weather_residual_kg": climate.last_weather().residual_kg(),
            "snow": climate.atlas().receipt,
            "neptune": play.session.drainage().seasonal_water_inventory(),
            "melt_delivered_to_neptune_kg": climate.melt_delivered_kg(),
        }));
    }

    play.session.select_season(Season::Winter);
    let bog = play
        .session
        .drainage()
        .bog_ice_probe()
        .ok_or("winter did not freeze the bog")?;
    let ice = play
        .session
        .drainage()
        .ice_support_at(bog, 755.0, 0.034)
        .ok_or("missing ice support")?;
    let river_probe = Vec2::new(super::ground::river_x(3.0), 3.0);
    if !ice.carries_load
        || play
            .session
            .drainage()
            .ice_support_at(river_probe, 755.0, 0.034)
            .is_some()
    {
        return Err(
            "winter support must carry a walker on the bog and leave the river open".into(),
        );
    }
    let ice_view = View {
        eye: Vec3::new(bog.x - 4.4, ice.height_m + 2.05, bog.y - 4.6),
        target: Vec3::new(bog.x + 0.4, ice.height_m - 0.12, bog.y + 1.9),
        fov: 54.0,
    };
    play.project_season(&mut graphics, ice_view.eye.xz(), 0.0);
    play.project(&mut graphics, 0.0, true)?;
    graphics
        .capture(ice_view, time)?
        .save(out.join("standing-ice.png"))?;
    graphics
        .capture(view(5), time)?
        .save(out.join("open-winter-creek.png"))?;

    let trailheads = super::foot_surface::zones()?;
    let approach = &trailheads[0];
    let start = approach.point(0.4, 0.0);
    let forward = approach.forward;
    let mut eye = Vec3::new(
        start.x,
        base_height(start) + super::walk::STANDING_EYE_M,
        start.y,
    );
    let mut steps = 0_u32;
    let mut slides = 0_u32;
    let mut first = None;
    let mut first_slide = None;
    for tick in 0..310 {
        let events = play.foot_tick(
            &mut eye,
            WalkInput {
                direction: forward,
                sprint: true,
                slide: (112..).contains(&tick),
            },
        )?;
        steps += u32::from(events.steps);
        slides += u32::from(events.slide_stamps);
        first = first.or(events.step_at);
        first_slide = first_slide.or(events.slide_at);
    }
    let mark = first.ok_or("the winter walk left no boot prints")?;
    if slides == 0 {
        return Err(format!(
            "the winter sprint left no slide stamps (steps {steps}, point {})",
            eye.xz()
        )
        .into());
    }
    let (before_cell, before_height) = {
        let sample = play
            .session
            .foot_trail()
            .sample(seasonal_play::SUPPORT_ID, mark.to_array());
        let height = play
            .session
            .seasonal_contact(mark, seasonal_play::SeasonalContactKind::Boot, 1.0)
            .ok_or("missing snow support after planting")?;
        (sample, height)
    };
    let mark_y = base_height(mark) + before_height.surface_height_m - before_height.bed_height_m;
    let across = forward.perp() * 0.48;
    let close = View {
        eye: Vec3::new(
            mark.x - forward.x * 0.88 + across.x,
            mark_y + 0.67,
            mark.y - forward.y * 0.88 + across.y,
        ),
        target: Vec3::new(mark.x + forward.x * 0.35, mark_y, mark.y + forward.y * 0.35),
        fov: 53.0,
    };
    play.project_season(&mut graphics, mark, 0.9);
    let detail_window = play.snow_contact_window.take();
    play.project(&mut graphics, 0.0, true)?;
    let coarse_cpu_us = play.snow_projection_cpu_us;
    graphics
        .capture(close, time)?
        .save(out.join("packed-print-coarse.png"))?;
    play.snow_contact_window = detail_window;
    play.project(&mut graphics, 0.0, true)?;
    let refinement = play
        .snow_refinement
        .ok_or("winter contact patch was not refined")?;
    let refined_cpu_us = play.snow_projection_cpu_us;
    graphics
        .capture(close, time)?
        .save(out.join("packed-print.png"))?;
    let rake = snow_rake_view(mark, forward, mark_y);
    graphics
        .capture(rake, time)?
        .save(out.join("snow-rake.png"))?;
    let mut contact_profile = String::from("across_m,along_m,cut_m,rim_m,compaction,liquid_m\n");
    use std::fmt::Write as _;
    for j in -26..=26 {
        for i in -22..=22 {
            let (x, z) = (i as f32 * 0.01, j as f32 * 0.01);
            let point = mark + forward.perp() * x + forward * z;
            let sample = play
                .session
                .foot_trail()
                .sample(seasonal_play::SUPPORT_ID, point.to_array());
            writeln!(
                contact_profile,
                "{x:.3},{z:.3},{:.6},{:.6},{:.6},{:.6}",
                sample.depth_m, sample.rim_m, sample.compaction, sample.water_depth_m
            )?;
        }
    }
    std::fs::write(out.join("contact-profile.csv"), contact_profile)?;
    if let Some(slide) = first_slide {
        let y = base_height(slide);
        let view = View {
            eye: Vec3::new(
                slide.x - forward.x * 2.0,
                y + 1.8,
                slide.y - forward.y * 2.0,
            ),
            target: Vec3::new(
                slide.x + forward.x * 0.7,
                y + 0.12,
                slide.y + forward.y * 0.7,
            ),
            fov: 54.0,
        };
        play.project_season(&mut graphics, slide, 0.2);
        play.project(&mut graphics, 0.0, true)?;
        graphics
            .capture(view, time)?
            .save(out.join("snow-slide.png"))?;
    }
    let saved_mass = play
        .session
        .season
        .as_ref()
        .ok_or("missing winter pack")?
        .mass_kg();
    let saved_ice = play.session.drainage().ice_support_at(bog, 755.0, 0.034);
    play.save(eye, forward.x.atan2(-forward.y), -0.40, 53.0)?;
    world.river_floes = play.river.take();
    drop(play);
    let (mut reopened, saved) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let saved = saved.ok_or("winter journal did not reopen")?;
    let after = reopened
        .session
        .foot_trail()
        .sample(seasonal_play::SUPPORT_ID, mark.to_array());
    let restored = reopened
        .session
        .season
        .as_ref()
        .ok_or("winter state did not reopen")?;
    if saved.player_xyz_m != eye.to_array()
        || after != before_cell
        || restored.season() != Season::Winter
        || restored.mass_kg() != saved_mass
        || reopened
            .session
            .drainage()
            .ice_support_at(bog, 755.0, 0.034)
            != saved_ice
    {
        return Err(
            "winter journal reopened with a different player, snowpack, contact or ice surface"
                .into(),
        );
    }
    reopened.project_season(&mut graphics, mark, 0.9);
    reopened.project(&mut graphics, 0.0, true)?;
    graphics
        .capture(close, time)?
        .save(out.join("packed-print-reopened.png"))?;
    let restored = reopened
        .session
        .season
        .as_ref()
        .ok_or("missing winter impact surface")?;
    let impact = super::snow_impact::capture(&mut graphics, restored, out, time)?;
    let receipt = serde_json::json!({
        "adapter": graphics.adapter().name,
        "backend": format!("{:?}", graphics.adapter().backend),
        "resolution_px": resolution,
        "climates": climates,
        "bog_xz_m": bog.to_array(),
        "ice_support": ice,
        "river_ice_support": false,
        "winter_steps": steps,
        "winter_slide_stamps": slides,
        "boot_cut_m": before_cell.depth_m,
        "boot_penetration_m": before_height.penetration_m,
        "contact_refinement": refinement,
        "contact_projection_cpu_us": { "coarse": coarse_cpu_us, "refined": refined_cpu_us },
        "contact_field_spacing_m": seasonal_play::DETAIL_SIDE_M / seasonal_play::DETAIL_SIDE as f32,
        "snow_impact": impact,
        "snow_peak_tread_rim_m": reopened.session.foot_trail().cells(seasonal_play::SUPPORT_ID)
            .map(|(_, sample)| sample.rim_m).fold(0.0_f32, f32::max),
        "save_reopened_exact": true,
    });
    std::fs::write(
        out.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    println!("{receipt:#}");
    Ok(())
}

fn precipitation_probe_frame(camera: View, resolution: [u32; 2], time: f32) -> PrecipitationFrame {
    let mut probe = PerspectiveCamera3D::new(
        camera.eye,
        camera.fov,
        resolution[0] as f32 / resolution[1] as f32,
    );
    probe.look_at(camera.target, Vec3::Y);
    probe.near = 0.12;
    probe.far = 280.0;
    let sun = SUN.normalize();
    PrecipitationFrame::from_perspective_camera(
        &probe,
        resolution,
        time,
        [0.95, 0.97, 1.0],
        [0.30, 0.34, 0.40],
        sun,
    )
}

fn image_fingerprint(image: &RgbaImage) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in image.as_raw() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

pub(super) fn capture_precipitation(
    mut world: World,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let journal = out.join("player-journal");
    if journal.exists() {
        return Err("--capture-precipitation needs a fresh output directory".into());
    }
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let resolution = [1440_u32, 900_u32];
    let mut graphics = Graphics::offscreen(&world, resolution[0], resolution[1])?;
    let time = 5.25_f32;
    let vista = view(1);
    let creek = view(5);
    // Aim the existing creek camera into the dark waterfall rock.  The
    // narrower lens makes the same millimetre-scale flakes read as 3–10 px
    // silhouettes; the near-shell bias below is presentation-only density.
    let flake_detail = View {
        eye: Vec3::new(2.8, 2.84, -7.9),
        target: Vec3::new(-4.3, 4.4, -14.8),
        fov: 34.0,
    };
    let shots = [
        (
            Season::Winter,
            vista,
            "winter-snow-control.png",
            PrecipitationWeather::default(),
            "vista",
            None,
        ),
        (
            Season::Winter,
            vista,
            "winter-snow.png",
            PrecipitationWeather {
                snow_intensity: 0.95,
                wind_mps: [4.2, 0.0, 2.05],
                ..PrecipitationWeather::default()
            },
            "vista",
            Some("winter-snow-control.png"),
        ),
        (
            Season::Winter,
            creek,
            "winter-snow-close-control.png",
            PrecipitationWeather::default(),
            "creek",
            None,
        ),
        (
            Season::Winter,
            creek,
            "winter-snow-close.png",
            PrecipitationWeather {
                snow_intensity: 0.95,
                wind_mps: [4.2, 0.0, 2.05],
                ..PrecipitationWeather::default()
            },
            "creek",
            Some("winter-snow-close-control.png"),
        ),
        (
            Season::Winter,
            flake_detail,
            "winter-snow-flakes-control.png",
            PrecipitationWeather::default(),
            "flake-detail",
            None,
        ),
        (
            Season::Winter,
            flake_detail,
            "winter-snow-flakes.png",
            PrecipitationWeather {
                snow_intensity: 0.95,
                wind_mps: [4.2, 0.0, 2.05],
                // This is a deterministic presentation-only near-shell
                // partition of the same 68,400 ids. Every flake keeps its
                // physical 0.6–12 mm diameter and terminal-speed sample.
                snow_near_fraction: 0.16,
                snow_near_extent_m: 3.2,
                ..PrecipitationWeather::default()
            },
            "flake-detail",
            Some("winter-snow-flakes-control.png"),
        ),
        (
            Season::Winter,
            creek,
            "winter-sleet.png",
            PrecipitationWeather {
                snow_intensity: 0.78,
                rain_intensity: 0.22,
                wind_mps: [4.2, 0.0, 2.05],
                ..PrecipitationWeather::default()
            },
            "creek",
            Some("winter-snow-close-control.png"),
        ),
        (
            Season::Summer,
            vista,
            "summer-rain-control.png",
            PrecipitationWeather::default(),
            "vista",
            None,
        ),
        (
            Season::Summer,
            vista,
            "summer-rain.png",
            PrecipitationWeather {
                rain_intensity: 0.95,
                wind_mps: [3.8, 0.0, 1.75],
                ..PrecipitationWeather::default()
            },
            "vista",
            Some("summer-rain-control.png"),
        ),
    ];
    let mut receipts = Vec::new();
    for (season, camera, filename, weather, view_name, control) in shots {
        play.session.select_season(season);
        play.project_season(&mut graphics, camera.eye.xz(), 0.0);
        play.project(&mut graphics, 0.0, true)?;
        graphics.set_precipitation_weather(weather);
        let started = Instant::now();
        let image = graphics.capture(camera, time)?;
        let capture_wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        image.save(out.join(filename))?;
        let counts = weather.active_counts();
        let frame = precipitation_probe_frame(camera, resolution, time);
        let [splat, star, branch, hero] = snow_lod_counts(&frame, &weather, counts);
        receipts.push(serde_json::json!({
            "role": if control.is_some() { "live" } else { "control" },
            "control": control,
            "view": view_name,
            "season": season.name().to_lowercase(),
            "frame": filename,
            "camera": {
                "eye_m": camera.eye.to_array(),
                "target_m": camera.target.to_array(),
                "vertical_fov_deg": camera.fov,
                "near_m": 0.12,
                "far_m": 280.0,
            },
            "time_s": time,
            "weather": weather,
            "active_counts": {
                "snow": counts.snow,
                "snow_near_shell": counts.snow_near,
                "rain": counts.rain,
            },
            "draw_calls": counts.draw_calls(),
            "snow_lod_counts_before_viewport_cull": {
                "splat": splat,
                "star": star,
                "branch": branch,
                "hero": hero,
            },
            "capture_wall_ms": capture_wall_ms,
            "pixel_fingerprint_fnv1a64": image_fingerprint(&image),
        }));
    }
    let receipt = serde_json::json!({
        "adapter": graphics.adapter().name,
        "backend": format!("{:?}", graphics.adapter().backend),
        "device_type": format!("{:?}", graphics.adapter().device_type),
        "driver": graphics.adapter().driver_info,
        "resolution_px": resolution,
        "fixed_time_s": time,
        "pass": "foreplay_render::precipitation::PrecipitationPass",
        "render_order": "after opaque composite, before transparent water; depth-tested against main_depth with no depth write",
        "capture_wall_ms_scope": "complete offscreen frame including CPU readback; not a GPU pass timing",
        "control_method": "every live shot names a same-camera, same-time zero-intensity control in 'control'",
        "near_shell_note": "snow_near_fraction/extent bias the near presentation of the same deterministic snow ids; physical diameter and speed samples are unchanged",
        "shutter_s": PrecipitationWeather::default().shutter_s,
        "shots": receipts,
    });
    std::fs::write(
        out.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    println!("{receipt:#}");
    Ok(())
}

fn rgba_diff_stats(live: &RgbaImage, control: &RgbaImage) -> (usize, Option<[u32; 4]>, u32) {
    if live.dimensions() != control.dimensions() {
        return (usize::MAX, None, u32::MAX);
    }
    let (width, height) = live.dimensions();
    let mut changed = 0_usize;
    let mut max_delta = 0_u32;
    let mut bounds = [width, height, 0, 0];
    let mut any = false;
    for y in 0..height {
        for x in 0..width {
            let index = ((y * width + x) * 4) as usize;
            let a = &live.as_raw()[index..index + 4];
            let b = &control.as_raw()[index..index + 4];
            let delta = (0..3)
                .map(|channel| u32::from(a[channel].abs_diff(b[channel])))
                .sum::<u32>();
            max_delta = max_delta.max(delta);
            if delta > 20 {
                changed += 1;
                any = true;
                bounds[0] = bounds[0].min(x);
                bounds[1] = bounds[1].min(y);
                bounds[2] = bounds[2].max(x);
                bounds[3] = bounds[3].max(y);
            }
        }
    }
    (changed, any.then_some(bounds), max_delta)
}

/// Preview-only first proof of the near-drop liquid-lens tier. It uses the
/// same deterministic rain ids/size/speed samples as the live rain field in a
/// screen-space near-lens partition, a high-shutter weather snapshot, and a
/// matched no-lens control. It does not modify weather/wetness/collision state.
pub(super) fn capture_rain_lens(
    mut world: World,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let journal = out.join("player-journal");
    if journal.exists() {
        return Err("--capture-rain-lens needs a fresh output directory".into());
    }
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let resolution = [1440_u32, 900_u32];
    let mut graphics = Graphics::offscreen(&world, resolution[0], resolution[1])?;
    let time = 5.25_f32;
    // Candidate 563's fixed screen position is (0.764, 0.374). Aim the creek
    // eye slightly up/right so that position falls across a leaf/sky edge
    // instead of blurred rock or open sky. Candidate positions are generated
    // in camera space, so the same view is used for every control/live pair.
    let base_view = view(5);
    let base_forward = (base_view.target - base_view.eye).normalize();
    let base_right = base_forward.cross(Vec3::Y).normalize();
    let base_up = base_right.cross(base_forward).normalize();
    let focus = (base_forward + base_right * (32.0 / 965.0) + base_up * (60.0 / 965.0)).normalize();
    let lens_view = View {
        eye: base_view.eye,
        target: base_view.eye + focus * (base_view.target - base_view.eye).length(),
        fov: base_view.fov,
    };
    play.session.select_season(Season::Summer);
    play.project_season(&mut graphics, lens_view.eye.xz(), 0.0);
    play.project(&mut graphics, 0.0, true)?;
    graphics.set_precipitation_lens(PrecipitationLensSettings::default());
    let base_weather = PrecipitationWeather {
        rain_intensity: 0.95,
        ..Default::default()
    };
    let shutter_control = base_weather;
    let shutter_gate_closed = base_weather;
    let hero_weather = PrecipitationWeather {
        shutter_s: 1.0 / 2000.0,
        ..base_weather
    };
    let field_weather = PrecipitationWeather {
        shutter_s: 1.0 / 4000.0,
        ..base_weather
    };
    let lens_off = PrecipitationLensSettings::default();
    let lens_hero = PrecipitationLensSettings {
        enabled: true,
        candidate_count: 1024,
        strength: 1.0,
        near_min_m: 0.3,
        near_max_m: 2.0,
        only_id: None,
    };
    let lens_field = lens_hero;
    let lens_zoom = PrecipitationLensSettings {
        only_id: Some(563),
        ..lens_hero
    };
    // Preview framing only: narrow the same creek camera from 50° to 18°.
    // The same candidate id 563 (same 4.03 mm sample, distance and time) then
    // projects to about 31 px. Re-aim so the leaf/sky edge that sat at the
    // candidate's fixed UV in the wide shot remains behind it after zoom.
    let zoom_fov = 18.0_f32;
    let hero_probe = precipitation_probe_frame(lens_view, resolution, time);
    let hero_sample = rain_lens_candidate(563, &hero_probe, &hero_weather, &lens_hero)
        .ok_or("rain-lens hero candidate 563 is not in the active partition")?;
    let nx = hero_sample.screen_uv[0] * 2.0 - 1.0;
    let ny = 1.0 - hero_sample.screen_uv[1] * 2.0;
    let aspect = resolution[0] as f32 / resolution[1] as f32;
    let tan_y_old = (lens_view.fov.to_radians() * 0.5).tan();
    let tan_x_old = tan_y_old * aspect;
    let old_forward = (lens_view.target - lens_view.eye).normalize();
    let old_right = old_forward.cross(Vec3::Y).normalize();
    let old_up = old_right.cross(old_forward).normalize();
    let look_dir =
        (old_forward + old_right * (nx * tan_x_old) + old_up * (ny * tan_y_old)).normalize();
    let tan_y_new = (zoom_fov.to_radians() * 0.5).tan();
    let tan_x_new = tan_y_new * aspect;
    let mut zoom_forward = look_dir;
    for _ in 0..4 {
        let right = zoom_forward.cross(Vec3::Y).normalize();
        let up = right.cross(zoom_forward).normalize();
        zoom_forward = (look_dir - right * (nx * tan_x_new) - up * (ny * tan_y_new)).normalize();
    }
    let zoom_view = View {
        eye: lens_view.eye,
        target: lens_view.eye + zoom_forward * (lens_view.target - lens_view.eye).length(),
        fov: zoom_fov,
    };
    let shots = [
        (
            "shutter-control.png",
            lens_view,
            shutter_control,
            lens_off,
            "control",
        ),
        (
            "shutter-gate-closed.png",
            lens_view,
            shutter_gate_closed,
            lens_hero,
            "gate-closed-control",
        ),
        (
            "hero-control.png",
            lens_view,
            hero_weather,
            lens_off,
            "control",
        ),
        ("hero.png", lens_view, hero_weather, lens_hero, "lens"),
        (
            "field-control.png",
            lens_view,
            field_weather,
            lens_off,
            "control",
        ),
        (
            "field.png",
            lens_view,
            field_weather,
            lens_field,
            "lens-field",
        ),
        (
            "zoom-control.png",
            zoom_view,
            field_weather,
            lens_off,
            "control",
        ),
        ("zoom.png", zoom_view, field_weather, lens_zoom, "lens-zoom"),
    ];
    let mut receipts = Vec::new();
    for (filename, camera, weather, lens, role) in shots {
        graphics.set_precipitation_weather(weather);
        graphics.set_precipitation_lens(lens);
        let started = Instant::now();
        let image = graphics.capture(camera, time)?;
        let capture_wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        image.save(out.join(filename))?;
        let counts = weather.active_counts();
        let frame = precipitation_probe_frame(camera, resolution, time);
        let submitted = lens.submitted_count(counts);
        let candidates = if submitted == 0 {
            Vec::new()
        } else {
            rain_lens_candidates(&frame, &weather, &lens)
        };
        let mut top = candidates.clone();
        top.sort_by(|a, b| b.diameter_px.total_cmp(&a.diameter_px));
        top.truncate(12);
        let top_candidates = top
            .iter()
            .map(|candidate| {
                serde_json::json!({
                    "id": candidate.id,
                    "screen_uv": candidate.screen_uv,
                    "distance_m": candidate.distance_m,
                    "diameter_mm": candidate.diameter_mm,
                    "diameter_px": candidate.diameter_px,
                    "smear_px": candidate.smear_px,
                    "smear_diameters": candidate.smear_diameters,
                    "size_gate": candidate.size_gate,
                    "motion_gate": candidate.motion_gate,
                    "gate": candidate.gate,
                })
            })
            .collect::<Vec<_>>();
        receipts.push(serde_json::json!({
            "frame": filename,
            "role": role,
            "view": if (camera.fov - zoom_fov).abs() < 0.01 { "zoom-preview" } else { "creek-wide" },
            "season": "summer",
            "camera": {
                "eye_m": camera.eye.to_array(),
                "target_m": camera.target.to_array(),
                "vertical_fov_deg": camera.fov,
                "near_m": 0.12,
                "far_m": 280.0,
            },
            "time_s": time,
            "weather": weather,
            "shutter_s": weather.sanitized().shutter_s,
            "active_counts": {
                "snow": counts.snow,
                "rain": counts.rain,
            },
            "lens": lens,
            "lens_instances_submitted": submitted,
            "lens_candidates_before_scene_depth": candidates.len(),
            "lens_candidate_max_diameter_px": candidates.iter().map(|c| c.diameter_px).fold(0.0_f32, f32::max),
            "lens_candidate_max_smear_diameters": candidates.iter().map(|c| c.smear_diameters).fold(0.0_f32, f32::max),
            "lens_candidates_top_by_diameter": top_candidates,
            "capture_wall_ms": capture_wall_ms,
            "capture_wall_ms_scope": "complete offscreen frame including CPU readback; not a GPU pass timing",
            "pixel_fingerprint_fnv1a64": image_fingerprint(&image),
        }));
    }
    let control_pairs = [
        (
            "shutter-gate-closed-control",
            "shutter-control.png",
            "shutter-gate-closed.png",
        ),
        ("hero-lens", "hero-control.png", "hero.png"),
        ("field-lens", "field-control.png", "field.png"),
        ("zoom-lens", "zoom-control.png", "zoom.png"),
    ];
    let mut comparisons = Vec::new();
    for (name, control, live) in control_pairs {
        let control_image = image::open(out.join(control))?.to_rgba8();
        let live_image = image::open(out.join(live))?.to_rgba8();
        let (changed, bounds, max_delta) = rgba_diff_stats(&live_image, &control_image);
        comparisons.push(serde_json::json!({
            "pair": name,
            "control": control,
            "live": live,
            "changed_pixels_rgb_sum_gt_20": changed,
            "changed_bbox_px": bounds,
            "max_rgb_sum_delta": max_delta,
        }));
    }
    let receipt = serde_json::json!({
        "adapter": graphics.adapter().name,
        "backend": format!("{:?}", graphics.adapter().backend),
        "device_type": format!("{:?}", graphics.adapter().device_type),
        "driver": graphics.adapter().driver_info,
        "command": "target/debug/rainline --capture-rain-lens OUTPUT_DIR",
        "resolution_px": resolution,
        "fixed_time_s": time,
        "pass": "foreplay_render::precipitation::PrecipitationLensPass",
        "seam": "after water/falls/spray; colour target Load + main_depth Load; depth-tested LessEqual, no depth write; samples resolved FrameTargets.opaque + sampled_depth (opaque only, no transparent water/falls, no TAA)",
        "gate": {
            "diameter_min_px": RAIN_LENS_MIN_DIAMETER_PX,
            "diameter_full_px": RAIN_LENS_FULL_DIAMETER_PX,
            "max_smear_diameters": RAIN_LENS_MAX_SMEAR_DIAMETERS,
            "default_shutter_s": PrecipitationWeather::default().shutter_s,
        },
        "near_lens_partition": "presentation-only screen-space near part of the same deterministic 0.5–5 mm rain ids; the normal streak draw skips only ids that pass the lens gate; no weather/wetness/collision change",
        "zoom_preview_note": "zoom.png and zoom-control.png use a preview-only 18° FOV on the same creek camera and the same candidate 563; the drop diameter/speed sample, weather intensity and time are unchanged. It is not a new physical drop or density.",
        "control_diff_method": "same-camera, same-time, same-intensity pairs; RGB-sum absolute threshold 20/765",
        "comparisons": comparisons,
        "shots": receipts,
    });
    std::fs::write(
        out.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    println!("{receipt:#}");
    Ok(())
}

/// Live native cinematic macro pullback: 72 fixed-step 1440×900 captures at
/// 24 fps. It starts on hero candidate 563 at the 18° preview framing and
/// pulls the camera/FOV back to the vista while the same screen-space hero
/// anchor shrinks from about 31 px to about 10 px. The near-lens candidate is
/// a camera-locked presentation anchor (no world parallax claimed); the
/// surrounding world, waterfall and rain are real Rainline frames.
pub(super) fn capture_rain_lens_cinematic(
    mut world: World,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let journal = out.join("player-journal");
    if journal.exists() {
        return Err("--capture-rain-lens-cinematic needs a fresh output directory".into());
    }
    let frames_dir = out.join("frames");
    std::fs::create_dir_all(&frames_dir)?;
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let resolution = [1440_u32, 900_u32];
    let mut graphics = Graphics::offscreen(&world, resolution[0], resolution[1])?;
    let time0 = 5.25_f32;
    let fps = 24_u32;
    let frame_count = 72_u32;
    let duration_s = (frame_count - 1) as f32 / fps as f32;
    play.session.select_season(Season::Summer);
    play.project_season(&mut graphics, view(1).eye.xz(), 0.0);
    play.project(&mut graphics, 0.0, true)?;
    graphics.set_precipitation_lens(PrecipitationLensSettings::default());

    // The same wide creek-eye shot used by the still lens proof.
    let base_view = view(5);
    let base_forward = (base_view.target - base_view.eye).normalize();
    let base_right = base_forward.cross(Vec3::Y).normalize();
    let base_up = base_right.cross(base_forward).normalize();
    let focus = (base_forward + base_right * (32.0 / 965.0) + base_up * (60.0 / 965.0)).normalize();
    let lens_view = View {
        eye: base_view.eye,
        target: base_view.eye + focus * (base_view.target - base_view.eye).length(),
        fov: base_view.fov,
    };
    let weather = PrecipitationWeather {
        rain_intensity: 0.95,
        shutter_s: 1.0 / 4000.0,
        ..Default::default()
    };
    let lens_base = PrecipitationLensSettings {
        enabled: true,
        candidate_count: 1024,
        strength: 1.0,
        near_min_m: 0.3,
        near_max_m: 2.0,
        only_id: None,
    };
    let hero_probe = precipitation_probe_frame(lens_view, resolution, time0);
    let hero_sample = rain_lens_candidate(563, &hero_probe, &weather, &lens_base)
        .ok_or("rain-lens cinematic hero candidate 563 is not in the active partition")?;
    let hero_id = hero_sample.id;
    let lens = PrecipitationLensSettings {
        only_id: Some(hero_id),
        ..lens_base
    };

    // Re-aim the 18° opening so the same leaf/sky edge sits behind candidate
    // 563's fixed screen UV, exactly as in --capture-rain-lens zoom.png.
    let zoom_fov = 18.0_f32;
    let nx = hero_sample.screen_uv[0] * 2.0 - 1.0;
    let ny = 1.0 - hero_sample.screen_uv[1] * 2.0;
    let aspect = resolution[0] as f32 / resolution[1] as f32;
    let tan_y_old = (lens_view.fov.to_radians() * 0.5).tan();
    let tan_x_old = tan_y_old * aspect;
    let old_forward = (lens_view.target - lens_view.eye).normalize();
    let old_right = old_forward.cross(Vec3::Y).normalize();
    let old_up = old_right.cross(old_forward).normalize();
    let look_dir =
        (old_forward + old_right * (nx * tan_x_old) + old_up * (ny * tan_y_old)).normalize();
    let tan_y_new = (zoom_fov.to_radians() * 0.5).tan();
    let tan_x_new = tan_y_new * aspect;
    let mut zoom_forward = look_dir;
    for _ in 0..4 {
        let right = zoom_forward.cross(Vec3::Y).normalize();
        let up = right.cross(zoom_forward).normalize();
        zoom_forward = (look_dir - right * (nx * tan_x_new) - up * (ny * tan_y_new)).normalize();
    }
    let zoom_view = View {
        eye: lens_view.eye,
        target: lens_view.eye + zoom_forward * (lens_view.target - lens_view.eye).length(),
        fov: zoom_fov,
    };
    let end_view = view(1);
    let mut keyframes = Vec::new();
    for frame in 0..frame_count {
        let t = frame as f32 / (frame_count - 1) as f32;
        let s = t * t * (3.0 - 2.0 * t);
        let fov = zoom_view.fov * (end_view.fov / zoom_view.fov).powf(s);
        let camera = View {
            eye: zoom_view.eye.lerp(end_view.eye, s),
            target: zoom_view.target.lerp(end_view.target, s),
            fov,
        };
        let time = time0 + frame as f32 / fps as f32;
        graphics.set_precipitation_weather(weather);
        graphics.set_precipitation_lens(lens);
        let image = graphics.capture(camera, time)?;
        image.save(frames_dir.join(format!("frame-{frame:03}.png")))?;
        if frame % 8 == 0 || frame + 1 == frame_count {
            let probe = precipitation_probe_frame(camera, resolution, time);
            let candidate = rain_lens_candidate(hero_id, &probe, &weather, &lens);
            keyframes.push(serde_json::json!({
                "frame": frame,
                "time_s": time,
                "eye_m": camera.eye.to_array(),
                "target_m": camera.target.to_array(),
                "vertical_fov_deg": camera.fov,
                "candidate_id": hero_id,
                "diameter_mm": candidate.as_ref().map(|c| c.diameter_mm),
                "diameter_px": candidate.as_ref().map(|c| c.diameter_px),
                "smear_px": candidate.as_ref().map(|c| c.smear_px),
                "smear_diameters": candidate.as_ref().map(|c| c.smear_diameters),
                "size_gate": candidate.as_ref().map(|c| c.size_gate),
                "motion_gate": candidate.as_ref().map(|c| c.motion_gate),
                "gate": candidate.as_ref().map(|c| c.gate),
                "screen_uv": candidate.as_ref().map(|c| c.screen_uv),
            }));
        }
        if frame % 12 == 0 || frame + 1 == frame_count {
            eprintln!(
                "rain-lens cinematic {}/{} frames (fov {:.1}°, {:.1} px)",
                frame + 1,
                frame_count,
                camera.fov,
                rain_lens_candidate(
                    hero_id,
                    &precipitation_probe_frame(camera, resolution, time),
                    &weather,
                    &lens
                )
                .map_or(0.0, |c| c.diameter_px)
            );
        }
    }
    let receipt = serde_json::json!({
        "source": "LIVE — Rainline 1440×900 Metal capture, not reference footage",
        "live_renderer": "foreplay-render::precipitation::PrecipitationPass + PrecipitationLensPass",
        "command": "target/debug/rainline --capture-rain-lens-cinematic OUTPUT_DIR",
        "adapter": graphics.adapter().name,
        "backend": format!("{:?}", graphics.adapter().backend),
        "device_type": format!("{:?}", graphics.adapter().device_type),
        "resolution_px": resolution,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "time_start_s": time0,
        "time_end_s": time0 + (frame_count - 1) as f32 / fps as f32,
        "fixed_step": "time_s = 5.25 + frame / 24; camera is a pure eased path, no wall-clock input",
        "easing": "s = smoothstep(t); fov = start_fov * (end_fov/start_fov)^s; eye and target lerp(start,end,s)",
        "camera_path": {
            "start": {"eye_m": zoom_view.eye.to_array(), "target_m": zoom_view.target.to_array(), "vertical_fov_deg": zoom_view.fov},
            "end": {"eye_m": end_view.eye.to_array(), "target_m": end_view.target.to_array(), "vertical_fov_deg": end_view.fov},
            "hero_anchor": "camera-locked screen-space near-lens partition: candidate 563 stays at its fixed screen UV; it is a preview anchor, not a world-parallax drop",
        },
        "shutter_s": weather.sanitized().shutter_s,
        "weather": weather,
        "lens": lens,
        "gate": {
            "diameter_min_px": RAIN_LENS_MIN_DIAMETER_PX,
            "diameter_full_px": RAIN_LENS_FULL_DIAMETER_PX,
            "max_smear_diameters": RAIN_LENS_MAX_SMEAR_DIAMETERS,
        },
        "hero_candidate": {
            "id": hero_id,
            "diameter_mm": hero_sample.diameter_mm,
            "distance_m": hero_sample.distance_m,
            "screen_uv": hero_sample.screen_uv,
        },
        "keyframes": keyframes,
        "frames_pattern": "frames/frame-%03d.png",
        "outputs": {
            "mp4": "macro-pullback.mp4",
            "poster": "poster.png",
            "contact_sheet": "contact-sheet.jpg",
        },
        "note": "The FOV and eye/target path are a deliberate cinematic preview framing, not a new physical drop, density or gameplay camera. The 45,600-drop field and hero diameter/speed sample are unchanged; the hero lens is presentation-only and camera-locked.",
    });
    std::fs::write(
        out.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    std::fs::copy(frames_dir.join("frame-000.png"), out.join("poster.png"))?;
    let mp4 = out.join("macro-pullback.mp4");
    let encode = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            "24",
            "-i",
        ])
        .arg(frames_dir.join("frame-%03d.png"))
        .args([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
        ])
        .arg(&mp4)
        .status()?;
    if !encode.success() {
        return Err("ffmpeg failed to encode macro-pullback.mp4".into());
    }
    let contact = std::process::Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&mp4)
        .args([
            "-vf",
            "select='eq(n,0)+eq(n,12)+eq(n,24)+eq(n,36)+eq(n,48)+eq(n,71)',scale=480:-1,tile=3x2",
            "-frames:v",
            "1",
            "-q:v",
            "2",
        ])
        .arg(out.join("contact-sheet.jpg"))
        .status()?;
    if !contact.success() {
        return Err("ffmpeg failed to render the contact sheet".into());
    }
    println!("rain-lens cinematic: {}", receipt["source"]);
    println!(
        "{}{}",
        out.join("macro-pullback.mp4").display(),
        " · 72 frames @24 fps"
    );
    Ok(())
}

struct Live {
    window: Arc<Window>,
    viewport: SurfaceSwapchainPresenter<'static>,
    graphics: Graphics,
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    keys: HashSet<KeyCode>,
    look: bool,
    fov: f32,
    hornbeam_views: [View; 2],
    hornbeam_shoot: View,
    scan_control: bool,
    last: Instant,
    start: Instant,
    audio: Option<ambient::LiveAudio>,
    frames: u32,
    authoring: Option<Authoring>,
    authoring_target: Option<wgpu::Texture>,
    mud_drive: Option<super::mud_drive::Drive>,
    mud_driver_eye: bool,
    deep_snow: Option<super::deep_snow::DeepPlay>,
    snow_journal: Option<super::deep_snow::SharedSnowJournal>,
    contact_play: Option<ContactPlay>,
    foot_review: Option<FootReview>,
    foot_review_resumed: bool,
    wildlife: Option<super::wildlife::Wildlife>,
    /// Their bodies, while they grow.
    bodies: Option<std::thread::JoinHandle<Result<Vec<foreplay_fauna::Body>, String>>>,
}

pub(super) fn reach_view() -> View {
    let origin = super::ground::RiverBoulder::original_xz();
    View {
        eye: Vec3::new(origin.x + 5.0, 4.25, origin.y + 4.6),
        target: Vec3::new(origin.x + 0.8, 1.35, origin.y),
        fov: 49.0,
    }
}

pub(super) fn ditch_view() -> View {
    View {
        eye: Vec3::new(-7.3, 5.7, 27.1),
        target: Vec3::new(-2.0, 1.25, 22.7),
        fov: 50.0,
    }
}

pub(super) fn cave_view() -> View {
    View {
        eye: Vec3::new(2.8, 1.95, 43.55),
        target: Vec3::new(8.0, 1.35, 43.5),
        fov: 47.0,
    }
}

pub(super) fn cave_portal_view(cave: &LiveCave) -> View {
    if !cave.is_scene() {
        return cave_view();
    }
    let route = cave.route();
    let portal = cave.portal();
    let forward = (route[route.len() - 2] - portal)
        .with_y(0.0)
        .normalize_or(Vec3::X);
    View {
        eye: portal - forward * 2.5 + Vec3::Y * 1.85,
        target: portal + forward * 2.0 + Vec3::Y * 0.85,
        fov: 47.0,
    }
}

fn upload_cave(device: &wgpu::Device, cave: &CaveAssets) -> (Uploaded, Option<Uploaded>) {
    let terrain = cave.terrain.mesh();
    let cover = cave.cover.mesh();
    (
        Uploaded::new(
            device,
            terrain,
            &terrain.indices,
            "live RockForge cave tiles",
        ),
        (!cover.indices.is_empty())
            .then(|| Uploaded::new(device, cover, &cover.indices, "live cave portal Flora")),
    )
}

impl Live {
    fn submit_frame(&mut self, target: &wgpu::TextureView, view: View, time: f32) {
        let mut encoder = self
            .graphics
            .device
            .create_command_encoder(&Default::default());
        self.graphics.draw(
            &mut encoder,
            target,
            view,
            time,
            self.scan_control,
            FrameLayers::Full,
        );
        self.graphics.queue.submit([encoder.finish()]);
        self.frames += 1;
    }

    fn set_view(&mut self, camera: View) {
        let offset = camera.target - camera.eye;
        let d = if offset.is_finite() && offset.length_squared() > 1e-10 {
            offset
        } else {
            Vec3::NEG_Z
        };
        self.eye = camera.eye;
        let horizontal = d.x.hypot(d.z);
        if horizontal > 1e-5 {
            self.yaw = d.x.atan2(-d.z);
        }
        self.pitch = d.y.atan2(horizontal);
        self.fov = camera.fov;
    }

    fn live_precipitation_weather(&self) -> PrecipitationWeather {
        let (season, raining) = self.contact_play.as_ref().map_or((None, false), |play| {
            (
                play.session.season.as_ref().map(RainlineSeason::season),
                play.session.is_raining(),
            )
        });
        let mut weather = PrecipitationWeather::default();
        if season == Some(Season::Winter) {
            weather.snow_intensity = if raining { 0.78 } else { 0.92 };
            weather.rain_intensity = if raining { 0.16 } else { 0.0 };
        } else if raining {
            weather.rain_intensity = 0.92;
        } else if self.deep_snow.is_some() {
            weather.snow_intensity = 0.86;
        }
        let speed = (self.graphics.wind_rig.strength() * 4.8).clamp(0.0, 9.0);
        weather.wind_mps = [speed * 0.899, 0.0, speed * 0.438];
        weather
    }

    fn leave_mud_drive(&mut self) {
        if self.mud_drive.take().is_some() {
            self.graphics.set_mud_vehicle(None);
            self.graphics
                .set_mud_motion(&Mesh::default(), [[0.0; 4]; 24]);
        }
    }

    fn leave_601(&mut self) {
        let Some(play) = &mut self.contact_play else {
            return;
        };
        if !play.session.occupied() {
            return;
        }
        play.session.set_occupied(false);
        let car = play.session.vehicle();
        let forward = car.forward();
        let step_out = car.pos + forward.cross(Vec3::Y) * 1.35;
        let eye = step_out.with_y(base_height(step_out.xz()) + 1.68);
        self.set_view(View {
            eye,
            target: eye + forward,
            fov: 58.0,
        });
        self.update_drive_title();
    }

    fn toggle_601(&mut self) {
        self.leave_mud_drive();
        if self
            .contact_play
            .as_ref()
            .is_some_and(|play| play.session.occupied())
        {
            self.leave_601();
        } else if let Some(play) = &mut self.contact_play
            && play.car_mesh.is_some()
        {
            play.session.set_occupied(true);
            let camera = play.session.camera();
            self.set_view(camera);
            self.update_drive_title();
        }
    }

    fn update_drive_title(&self) {
        if let Some(snow) = &self.deep_snow {
            if snow.in_truck() {
                self.window.set_title(
                    "Rainline Deep Snow · K10 · WASD Drive · Space Brake · V Walk · F5 Save",
                );
            } else {
                self.window.set_title(&format!(
                    "Rainline Snow · F5 Save · V K10 · C Camera · G Dig · P Pack · R Throw · Q Wall · {} · {}",
                    snow.snowman_prompt(),
                    snow.tool_status(),
                ));
            }
            return;
        }
        let Some(play) = &self.contact_play else {
            return;
        };
        let season = play
            .session
            .season
            .as_ref()
            .map_or_else(String::new, |season| {
                let automatic = if season.automatically_cycles() {
                    "Auto on"
                } else {
                    "Auto off"
                };
                format!(
                    " · {} · F7 Season · F8 {automatic} · F9 Winter/Summer",
                    season.season().name()
                )
            });
        if play.session.occupied() {
            let rain = if play.session.is_raining() {
                "Rain on"
            } else {
                "Rain off"
            };
            self.window.set_title(&format!(
                "Rainline Ravine · RainGame 601 · WASD Drive · Space Brake · P {rain} · T Exit · F5 Save{season}"
            ));
        } else if play.car_mesh.is_some() {
            self.window.set_title(&format!(
                "Rainline Ravine · F6 Foot Trails · Shift Sprint · Ctrl Slide · T Drive 601 · V Drive K10 · P Rain · F5 Save{season}",
            ));
        } else {
            self.window.set_title(&format!(
                "Rainline Ravine · F6 Foot Trails · Shift Sprint · Ctrl Slide · V Drive K10 · P Rain · F5 Save{season}",
            ));
        }
    }

    fn visit_foot_trails(&mut self) {
        let Ok(zones) = super::foot_surface::zones() else {
            return;
        };
        self.leave_mud_drive();
        self.leave_601();
        let Some(play) = &mut self.contact_play else {
            return;
        };
        play.walking = Walking::default();
        play.fixed_time = 0.0;
        let zone = &zones[0];
        let p = zone.point(0.22, 0.0);
        let soil = zone.height(p)
            + play
                .session
                .trail()
                .sample(SUPPORT_ID, p.to_array())
                .height_delta_m()
            + play
                .session
                .foot_trail()
                .sample(zone.support_id, p.to_array())
                .height_delta_m()
                * zone.edge_weight(p);
        let target = zone.point(3.25, 0.0);
        self.set_view(View {
            eye: Vec3::new(p.x, soil + super::walk::STANDING_EYE_M, p.y),
            target: Vec3::new(target.x, zone.height(target) + 0.45, target.y),
            fov: 58.0,
        });
        self.update_drive_title();
    }

    fn save_player(&mut self) -> Result<(), String> {
        if let (Some(snow), Some(journal)) = (&self.deep_snow, &mut self.snow_journal) {
            let state = snow.checkpoint(self.eye, self.yaw, self.pitch, self.fov);
            let payload = journal.save(&state)?;
            println!(
                "Rainline shared snow saved at revision {} ({} bytes, fingerprint {})",
                journal.revision(),
                payload.len(),
                super::deep_snow::snapshot_fingerprint(&payload)
            );
        }
        if let Some(play) = &mut self.contact_play {
            play.save(self.eye, self.yaw, self.pitch, self.fov)?;
        }
        Ok(())
    }

    fn review_frame(&mut self) -> Result<bool, String> {
        let Some(play) = &mut self.contact_play else {
            return Ok(false);
        };
        let Some(review) = &mut play.review else {
            return Ok(false);
        };
        // Scripted controls enter the same 120 Hz game tick as keyboard controls.
        // Run several ticks per event when a review does not request a capture.
        let mut action = ReviewAction::Continue;
        if !play.review_resumed {
            play.review_resumed = true;
            if let Some(resume_action) = review.on_resume(&play.session)? {
                action = resume_action;
            }
        }
        for _ in 0..12 {
            if !matches!(action, ReviewAction::Continue) {
                break;
            }
            let input = review.input(&play.session);
            play.session.step_120hz(&input)?;
            action = review.after_tick(&mut play.session)?;
        }
        let output = review.output().to_owned();
        let camera = play.session.camera();
        let quit = matches!(action, ReviewAction::CaptureAndQuit { .. });
        match action {
            ReviewAction::Capture { name, view } | ReviewAction::CaptureAndQuit { name, view } => {
                play.project(&mut self.graphics, 0.0, true)?;
                play.pose(&mut self.graphics);
                self.graphics
                    .capture(view, 3.2)?
                    .save(output.join(format!("{name}.png")))
                    .map_err(|error| error.to_string())?;
                if let Ok(frame) = self.viewport.acquire_frame(&self.graphics.device) {
                    let target = frame.texture.create_view(&Default::default());
                    self.submit_frame(&target, view, 3.2);
                    self.viewport.present(&self.graphics.queue, frame);
                }
            }
            ReviewAction::Continue => {}
        }
        self.set_view(camera);
        self.window.request_redraw();
        Ok(quit)
    }

    fn foot_review_frame(&mut self) -> Result<bool, String> {
        let (Some(play), Some(review)) = (&mut self.contact_play, &mut self.foot_review) else {
            return Ok(false);
        };
        let mut action = FootReviewAction::Continue;
        if !self.foot_review_resumed {
            self.foot_review_resumed = true;
            if let Some(resume_action) = review.on_resume(self.eye, &play.session)? {
                action = resume_action;
            }
        }
        if matches!(action, FootReviewAction::Continue)
            && let Some(queued) = review.queued_action()
        {
            action = queued;
        }
        for _ in 0..12 {
            if !matches!(action, FootReviewAction::Continue) {
                break;
            }
            let input = review.input(self.eye, &play.session);
            let events = play.foot_tick(&mut self.eye, input)?;
            action = review.after_tick(self.eye, &mut play.session, events)?;
            if matches!(action, FootReviewAction::Continue)
                && let Some(queued) = review.queued_action()
            {
                action = queued;
            }
        }
        let output = review.output().to_owned();
        let quit = matches!(action, FootReviewAction::Quit);
        if let FootReviewAction::Capture { name, view } = action {
            play.project(&mut self.graphics, 0.0, true)?;
            play.pose(&mut self.graphics);
            self.graphics
                .capture(view, 3.2)?
                .save(output.join(format!("{name}.png")))
                .map_err(|error| error.to_string())?;
            if let Ok(frame) = self.viewport.acquire_frame(&self.graphics.device) {
                let target = frame.texture.create_view(&Default::default());
                self.submit_frame(&target, view, 3.2);
                self.viewport.present(&self.graphics.queue, frame);
            }
        }
        self.window.request_redraw();
        Ok(quit)
    }

    fn toggle_mud_drive(&mut self) {
        self.leave_601();
        if self.mud_drive.is_some() {
            self.leave_mud_drive();
            self.set_view(super::mud_trail::views()[0]);
        } else {
            match super::mud_drive::Drive::spawn()
                .and_then(|drive| Model::load().map(|model| (drive, model)))
            {
                Ok((drive, model)) => {
                    self.set_view(drive.view());
                    self.graphics.set_mud_vehicle(Some(&model));
                    self.graphics
                        .set_mud_coating(drive.body_coating(), drive.mud_film());
                    self.graphics.update_mud_pose(
                        drive.pose(),
                        drive.wetness(),
                        drive.tread_cake_m(),
                        drive.contact_shadows(),
                        drive.wiper_angle(),
                    );
                    self.graphics.set_mud_deposits(&Mesh::default());
                    self.mud_drive = Some(drive);
                }
                Err(error) => eprintln!("Rainline mud driving: {error}"),
            }
        }
    }

    fn toggle_hornbeam(&mut self) {
        self.scan_control = !self.scan_control;
        let version = if self.scan_control {
            "Scan control"
        } else {
            "Flora hornbeam"
        };
        self.window.set_title(&format!(
            "Rainline Ravine · {version} · 5 Trunk · 6 Crown · 7 Shoot · B Compare"
        ));
    }

    fn draw(&mut self) -> Result<bool, String> {
        if self.foot_review.is_some() {
            return self.foot_review_frame();
        }
        if self
            .contact_play
            .as_ref()
            .is_some_and(|play| play.review.is_some())
        {
            return self.review_frame();
        }
        let dt = self.last.elapsed().as_secs_f32().min(0.06);
        self.last = Instant::now();
        let time = self.start.elapsed().as_secs_f32();
        let frame = self.viewport.acquire_frame(&self.graphics.device).ok();
        let mut authoring_commit = false;
        if let Some(link) = &mut self.authoring {
            // An occluded window can still render a revision to a private target.
            if let Some(edit) = link.next(self.eye) {
                self.graphics.publish_reach(&edit);
                authoring_commit = true;
                let target = if frame.is_some() {
                    "surface"
                } else {
                    "offscreen"
                };
                match &edit.change {
                    ReachChange::Rock(rock) => eprintln!(
                        "Rainline revision {} staged on frame {} at Neptune tick {}: {} cells, {} flow faces, {} Flora plants ({target})",
                        edit.revision,
                        self.frames,
                        rock.creek.tick,
                        rock.creek.changed_cells,
                        rock.creek.flow_changed_faces,
                        rock.changed_plants,
                    ),
                    ReachChange::Ditch(ditch) => eprintln!(
                        "Rainline ditch revision {} staged on frame {} at Neptune tick {}: {:?} → {:?}, {} flow faces, {} Flora plants ({target})",
                        edit.revision,
                        self.frames,
                        ditch.creek.tick,
                        ditch.creek.old_cell,
                        ditch.creek.new_cell,
                        ditch.creek.flow_changed_faces,
                        ditch.changed_plants,
                    ),
                    ReachChange::CavePortal(cave) => {
                        let receivers = match &cave.water.receipts {
                            CaveWaterReceipts::Single {
                                original,
                                redirected,
                            } => {
                                format!("{:?} → {:?}", original.outlet_cell, redirected.outlet_cell)
                            }
                            CaveWaterReceipts::Stacked {
                                original,
                                redirected,
                                ..
                            } => {
                                let outlets = |step: &super::water::StackedCaveStep| {
                                    step.routes
                                        .iter()
                                        .filter_map(|route| route.surface_cell)
                                        .collect::<Vec<_>>()
                                };
                                format!("{:?} → {:?}", outlets(original), outlets(redirected))
                            }
                        };
                        eprintln!(
                            "Rainline cave revision {} staged on frame {} at Neptune tick {} ({target}), {receivers}, {} underground flow faces, {} Flora plants",
                            edit.revision,
                            self.frames,
                            cave.water.tick,
                            cave.water.changed_cave_faces,
                            cave.changed_plants,
                        );
                    }
                    ReachChange::CaveSelected(cave) => eprintln!(
                        "Rainline portal selection {:?} staged in revision {} on frame {} ({target})",
                        cave.terrain.selected_endpoint(),
                        edit.revision,
                        self.frames,
                    ),
                    ReachChange::Reload(_) => eprintln!(
                        "Rainline project revision {} staged on frame {} ({target})",
                        edit.revision, self.frames,
                    ),
                }
            } else if frame.is_some()
                && let Some(water) = link.refreshed_water()
            {
                self.graphics
                    .publish_water(&water.mesh, &water.lips, &water.bank_film);
            }
        }
        let look = |k| self.keys.contains(&k);
        self.yaw += (i32::from(look(KeyCode::ArrowRight)) - i32::from(look(KeyCode::ArrowLeft)))
            as f32
            * dt
            * 1.6;
        self.pitch += (i32::from(look(KeyCode::ArrowUp)) - i32::from(look(KeyCode::ArrowDown)))
            as f32
            * dt
            * 1.4;
        self.pitch = self.pitch.clamp(-1.25, 1.25);
        let heading = Vec3::new(self.yaw.sin(), 0., -self.yaw.cos());
        let right = heading.cross(Vec3::Y);
        let forward = (i32::from(look(KeyCode::KeyW)) - i32::from(look(KeyCode::KeyS))) as f32;
        let sideways = (i32::from(look(KeyCode::KeyD)) - i32::from(look(KeyCode::KeyA))) as f32;
        let speed = if look(KeyCode::ShiftLeft) { 5.2 } else { 2.75 };
        let intent = (heading * forward + right * sideways).normalize_or_zero();
        let step = intent * dt * speed;
        let candidate = self.eye + step;
        let cave = self.authoring.as_ref().map(|link| &link.cave().terrain);
        let mut contact_camera = None;
        let mut walking_player = false;
        let mut season_changed = false;
        if let Some(snow) = &mut self.deep_snow {
            contact_camera = snow.frame(
                &mut self.graphics,
                &mut self.eye,
                WalkInput {
                    direction: intent.xz(),
                    sprint: look(KeyCode::ShiftLeft) || look(KeyCode::ShiftRight),
                    slide: false,
                },
                foreplay_physics::vehicle::VehicleInput {
                    throttle: forward * if forward >= 0.0 { 0.88 } else { 0.38 },
                    brake: f32::from(look(KeyCode::Space)),
                    steer: -sideways,
                    ..Default::default()
                },
                dt,
            )?;
            walking_player = true;
        }
        if let Some(play) = &mut self.contact_play {
            if play.session.occupied() {
                let stepped = play.player_step(dt, forward, sideways, &self.keys)?;
                contact_camera = Some(play.session.camera());
                if stepped {
                    play.pose(&mut self.graphics);
                }
            } else if self.mud_drive.is_some() {
                play.player_step(dt, forward, sideways, &self.keys)?;
            } else {
                let input = WalkInput {
                    direction: intent.xz(),
                    sprint: look(KeyCode::ShiftLeft) || look(KeyCode::ShiftRight),
                    slide: look(KeyCode::ControlLeft) || look(KeyCode::ControlRight),
                };
                play.foot_frame(&mut self.eye, input, dt)?;
                walking_player = true;
            }
            let snow_focus = if play.session.occupied() {
                let car = play.session.vehicle();
                (car.pos - car.forward() * 0.65).xz()
            } else {
                self.eye.xz()
            };
            play.check_wind_shedding(&self.graphics.wind_rig, snow_focus, time);
            season_changed = play.project_season(&mut self.graphics, snow_focus, dt);
            play.project(&mut self.graphics, dt, season_changed)?;
            if season_changed {
                play.walking.settle_after_weather_change();
            }
        }
        if season_changed {
            self.update_drive_title();
        }
        if let Some(camera) = contact_camera {
            self.set_view(camera);
        } else if let Some(drive) = &mut self.mud_drive {
            let deposit_revision = drive.deposit_revision();
            let reverse = forward < 0.0 && drive.speed_mps() <= 0.45;
            drive.step(
                dt,
                foreplay_physics::vehicle::VehicleInput {
                    throttle: if reverse {
                        -0.38
                    } else if look(KeyCode::ShiftLeft) {
                        forward.max(0.0)
                    } else {
                        forward.max(0.0) * 0.55
                    },
                    brake: if reverse { 0.0 } else { (-forward).max(0.0) },
                    steer: -sideways,
                    ..Default::default()
                },
            );
            let camera = if self.mud_driver_eye {
                super::mud_wiper::cabin(drive.pose().body)
            } else {
                drive.view()
            };
            self.graphics.update_mud_pose(
                drive.pose(),
                drive.wetness(),
                drive.tread_cake_m(),
                drive.contact_shadows(),
                drive.wiper_angle(),
            );
            self.graphics
                .set_mud_motion(&drive.spray_mesh(camera), drive.wakes());
            self.graphics
                .set_mud_coating(drive.body_coating(), drive.mud_film());
            if drive.deposit_revision() != deposit_revision {
                self.graphics.set_mud_deposits(&drive.deposit_mesh());
            }
            self.set_view(camera);
        } else if let Some(cave) = cave
            && (cave.contains_point(self.eye.xz()) || cave.contains_point(candidate.xz()))
        {
            self.eye = cave.step_player(self.eye, step, dt);
        } else if !walking_player && step != Vec3::ZERO {
            let x = candidate.x.clamp(-46., 46.);
            let z = candidate.z.clamp(-63., 62.);
            let boulder = self.authoring.as_ref().map(Authoring::boulder);
            let ditch = self.authoring.as_ref().map(Authoring::ditch);
            let support = |x, z| {
                let point = Vec2::new(x, z);
                super::mud_trail::support_height(point)
                    .map(|height| {
                        self.contact_play.as_ref().map_or(height, |play| {
                            base_height(point)
                                + play
                                    .session
                                    .trail()
                                    .sample(SUPPORT_ID, point.to_array())
                                    .height_delta_m()
                        })
                    })
                    .unwrap_or_else(|| walking_support(boulder, ditch, x, z, self.eye.y))
            };
            let before = support(self.eye.x, self.eye.z);
            let after = support(x, z);
            if after - before < 0.34 {
                self.eye.x = x;
                self.eye.z = z;
                let rate = 1. - (-14. * dt).exp();
                self.eye.y += (after + 1.68 - self.eye.y) * rate;
            }
        }
        let heading = Vec3::new(self.yaw.sin(), 0., -self.yaw.cos());
        let orientation = heading * self.pitch.cos() + Vec3::Y * self.pitch.sin();
        let first_person = View {
            eye: self.eye,
            target: self.eye + orientation,
            fov: self.fov,
        };
        let camera = self
            .deep_snow
            .as_ref()
            .map_or(first_person, |snow| snow.render_camera(first_person));
        if self.bodies.as_ref().is_some_and(|b| b.is_finished())
            && let Some(bodies) = self.bodies.take()
            && let Some(wild) = &mut self.wildlife
        {
            match bodies.join() {
                Ok(Ok(bodies)) => {
                    wild.arrive(&bodies);
                    self.graphics.set_wildlife(&wild.meshes, wild.bones(), wild.herd().count());
                }
                _ => eprintln!("Rainline: the animals did not grow"),
            }
        }
        if let Some(wild) = &mut self.wildlife {
            wild.blossoms.winter = self
                .contact_play
                .as_ref()
                .and_then(|play| play.session.season.as_ref())
                .is_some_and(|season| season.season() == Season::Winter);
            wild.frame(dt, Some(camera.eye));
            self.graphics.pose_wildlife(&wild.poses());
            self.graphics.press_plants(&wild.bodies(camera.eye));
            self.graphics.sore_wildlife(&mut wild.sores);
        }
        let precipitation_weather = self.live_precipitation_weather();
        self.graphics
            .set_precipitation_weather(precipitation_weather);
        if let Some(frame) = frame {
            let target = frame.texture.create_view(&Default::default());
            self.submit_frame(&target, camera, time);
            self.viewport.present(&self.graphics.queue, frame);
        } else if authoring_commit {
            let texture = self.authoring_target.get_or_insert_with(|| {
                self.graphics
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("Rainline authoring commit"),
                        size: extent(self.graphics.size.0, self.graphics.size.1, 1),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: self.graphics.format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
            });
            let target = texture.create_view(&Default::default());
            self.submit_frame(&target, camera, time);
        }
        if authoring_commit {
            if let Some(link) = &mut self.authoring {
                link.presented();
            }
        }
        if let Some(audio) = &mut self.audio {
            audio.push(
                self.eye,
                heading.cross(Vec3::Y),
                time,
                self.mud_drive.is_none()
                    && contact_camera.is_none()
                    && (forward != 0. || sideways != 0.),
                self.graphics.fall_acoustics,
                self.mud_drive
                    .as_ref()
                    .map(|drive| (drive, self.mud_driver_eye, dt)),
            );
        }
        self.window.request_redraw();
        Ok(false)
    }
}

struct App {
    world: World,
    live: Option<Live>,
    error: Option<String>,
    frame_limit: Option<u32>,
    mute: bool,
    authoring_address: Option<SocketAddr>,
    player_directory: Option<PathBuf>,
    contact_review: Option<Review>,
    foot_review: Option<FootReview>,
    deep_snow: bool,
    shutdown_save_attempted: bool,
}

impl App {
    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<Live, String> {
        let (mut contact_play, previous) = if self.authoring_address.is_none() && !self.deep_snow {
            let (play, previous) = ContactPlay::prepare(
                &mut self.world,
                self.player_directory.as_deref(),
                self.contact_review.take(),
                self.foot_review.is_some(),
            )?;
            (Some(play), previous)
        } else {
            (None, None)
        };
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(
                            "Rainline Ravine · M Mud Trail · V Drive · 5 Trunk · 6 Crown · B Compare",
                        )
                        .with_inner_size(winit::dpi::LogicalSize::new(1280., 800.)),
                )
                .map_err(|e| e.to_string())?,
        );
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let (adapter, device, queue) = device(&instance, Some(&surface))?;
        let size = window.inner_size();
        let viewport = SurfaceSwapchainPresenter::new(
            surface,
            &adapter,
            &device,
            size.width,
            size.height,
            true,
        );
        let mut graphics = Graphics::new(
            adapter.get_info(),
            device,
            queue,
            (size.width.max(1), size.height.max(1)),
            viewport.format(),
            &self.world,
            None,
        )?;
        let (deep_snow, snow_journal, snow_view) = if self.deep_snow {
            use super::deep_snow::{DeepPlay, SharedSnowJournal};
            let (journal, saved) = SharedSnowJournal::open(self.player_directory.as_deref())?;
            let mut play = DeepPlay::new(&mut graphics)?;
            let view = if let Some(saved) = saved {
                let payload_bytes = saved.payload.len();
                let pose = play.restore(saved.state)?;
                play.project(&mut graphics, true);
                println!(
                    "Rainline reopened shared snow at revision {} ({} bytes)",
                    journal.revision(),
                    payload_bytes
                );
                Some(pose.view())
            } else {
                None
            };
            (Some(play), Some(journal), view)
        } else {
            (None, None, None)
        };
        if let Some(play) = &mut contact_play {
            play.project(&mut graphics, 0.0, true)?;
            play.pose(&mut graphics);
        }
        let authoring = if let Some(address) = self.authoring_address {
            let reach = self
                .world
                .reach
                .take()
                .ok_or("authoring needs a live Rainline reach")?;
            let link = Authoring::start(address, reach).map_err(|error| error.to_string())?;
            let address = link.address().map_err(|error| error.to_string())?;
            eprintln!("Rainline Polymour authoring at {address} · 8 RockForge reach");
            Some(link)
        } else {
            None
        };
        // The animals stay out of reviews, which compare pictures.
        let quiet = self.foot_review.is_none()
            && contact_play.as_ref().is_none_or(|play| play.review.is_none());
        let wildlife = quiet
            .then(|| super::wildlife::Wildlife::new(&self.world))
            .and_then(|wild| wild.map_err(|error| eprintln!("Rainline: {error}")).ok());
        // They walk in once their bodies have grown.
        let bodies = wildlife
            .is_some()
            .then(|| std::thread::spawn(super::wildlife::Wildlife::grow));
        let now = Instant::now();
        let mut live = Live {
            window,
            viewport,
            graphics,
            eye: Vec3::ZERO,
            yaw: 0.,
            pitch: 0.,
            keys: HashSet::new(),
            look: false,
            fov: 53.,
            hornbeam_views: self.world.hero.views(),
            hornbeam_shoot: self.world.hero.shoot_view,
            scan_control: false,
            last: now,
            start: now,
            audio: (!self.mute).then(ambient::LiveAudio::new),
            frames: 0,
            authoring,
            authoring_target: None,
            mud_drive: None,
            mud_driver_eye: false,
            deep_snow,
            snow_journal,
            contact_play,
            foot_review: self.foot_review.take(),
            foot_review_resumed: false,
            wildlife,
            bodies,
        };
        let first = road::route()?.first().copied().ok_or("empty road route")?;
        live.set_view(View {
            eye: first + Vec3::Y * 1.68,
            target: view(0).target,
            fov: 58.,
        });
        if let Some((eye, yaw, pitch, fov)) = snow_view {
            live.eye = eye;
            live.yaw = yaw;
            live.pitch = pitch;
            live.fov = fov;
        } else if let Some(snow) = &live.deep_snow {
            live.set_view(snow.entry_view());
        } else if let Some(play) = &live.contact_play
            && play.session.occupied()
        {
            live.set_view(play.session.camera());
        } else if let Some(state) = previous {
            live.eye = Vec3::from_array(state.player_xyz_m);
            live.yaw = state.view_yaw_rad;
            live.pitch = state.view_pitch_rad;
            live.fov = state.view_fov_deg;
        } else if let Some(eye) = live.foot_review.as_ref().and_then(FootReview::initial_eye) {
            let forward =
                super::foot_surface::support_at(eye.xz()).map_or(Vec2::Y, |zone| zone.forward);
            live.set_view(View {
                eye,
                target: eye + Vec3::new(forward.x, 0.0, forward.y),
                fov: 58.0,
            });
        }
        live.update_drive_title();
        live.window.request_redraw();
        Ok(live)
    }

    fn save_on_shutdown(&mut self) {
        if self.shutdown_save_attempted || self.error.is_some() {
            return;
        }
        self.shutdown_save_attempted = true;
        if let Some(live) = &mut self.live
            && let Err(error) = live.save_player()
        {
            self.error = Some(error);
        }
    }

    fn save_and_exit(&mut self, event_loop: &ActiveEventLoop) {
        self.save_on_shutdown();
        event_loop.exit();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.live.is_none() {
            match self.open(event_loop) {
                Ok(live) => self.live = Some(live),
                Err(error) => {
                    self.error = Some(error);
                    event_loop.exit();
                }
            }
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.save_on_shutdown();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => self.save_and_exit(event_loop),
            WindowEvent::RedrawRequested => match live.draw() {
                Ok(quit) if quit || self.frame_limit.is_some_and(|limit| live.frames >= limit) => {
                    self.save_and_exit(event_loop);
                }
                Ok(_) => {}
                Err(error) => {
                    self.error = Some(error);
                    event_loop.exit();
                }
            },
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                live.authoring_target = None;
                live.viewport
                    .resize(&live.graphics.device, size.width, size.height);
                live.graphics.size = (size.width, size.height);
                live.graphics.targets = FrameTargets::new(
                    &live.graphics.device,
                    live.graphics.size,
                    live.graphics.format,
                    &live.graphics.depth_layout,
                    &live.graphics.opaque_layout,
                    ShadowInputs {
                        broad: &live.graphics.shadow_view,
                        snow: &live.graphics.snow_shadow_view,
                        compare: &live.graphics.shadow_sampler,
                    },
                );
                live.graphics.spray.resize(
                    &live.graphics.device,
                    size.width,
                    size.height,
                    &live.graphics.targets.sampled_depth,
                );
            }
            WindowEvent::Focused(false) => live.keys.clear(),
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                live.look = live
                    .window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| live.window.set_cursor_grab(CursorGrabMode::Confined))
                    .is_ok();
                live.window.set_cursor_visible(!live.look);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state.is_pressed() {
                        live.keys.insert(code);
                        if !event.repeat {
                            if matches!(
                                code,
                                KeyCode::Digit1
                                    | KeyCode::Digit2
                                    | KeyCode::Digit3
                                    | KeyCode::Digit4
                                    | KeyCode::Digit5
                                    | KeyCode::Digit6
                                    | KeyCode::Digit7
                                    | KeyCode::Digit8
                                    | KeyCode::Digit9
                                    | KeyCode::Digit0
                                    | KeyCode::KeyM
                            ) {
                                live.leave_mud_drive();
                                live.leave_601();
                            }
                            match code {
                                KeyCode::Escape if live.look => {
                                    let _ = live.window.set_cursor_grab(CursorGrabMode::None);
                                    live.window.set_cursor_visible(true);
                                    live.look = false;
                                }
                                KeyCode::Escape => self.save_and_exit(event_loop),
                                KeyCode::Digit1 => live.set_view(view(0)),
                                KeyCode::Digit2 => live.set_view(view(1)),
                                KeyCode::Digit3 => live.set_view(view(2)),
                                KeyCode::Digit4 => live.set_view(view(5)),
                                KeyCode::Digit5 => live.set_view(live.hornbeam_views[0]),
                                KeyCode::Digit6 => live.set_view(live.hornbeam_views[1]),
                                KeyCode::Digit7 => {
                                    if live.scan_control {
                                        live.toggle_hornbeam();
                                    }
                                    live.set_view(live.hornbeam_shoot);
                                }
                                KeyCode::Digit8 if live.authoring.is_some() => {
                                    live.set_view(reach_view())
                                }
                                KeyCode::Digit9 if live.authoring.is_some() => {
                                    live.set_view(ditch_view())
                                }
                                KeyCode::Digit0 if live.authoring.is_some() => {
                                    let view = live
                                        .authoring
                                        .as_ref()
                                        .map(|link| cave_portal_view(&link.cave().terrain))
                                        .unwrap_or_else(cave_view);
                                    live.set_view(view);
                                }
                                KeyCode::KeyB => live.toggle_hornbeam(),
                                KeyCode::KeyM => live.set_view(super::mud_trail::views()[0]),
                                KeyCode::KeyE if live.deep_snow.is_some() => {
                                    if let Some(snow) = &mut live.deep_snow {
                                        let heading = Vec2::new(live.yaw.sin(), -live.yaw.cos());
                                        snow.snowman_action(live.eye, heading);
                                    }
                                    live.update_drive_title();
                                }
                                KeyCode::KeyF if live.deep_snow.is_some() => {
                                    if let Some(snow) = &mut live.deep_snow {
                                        let heading = Vec2::new(live.yaw.sin(), -live.yaw.cos());
                                        snow.stack_snowball(live.eye, heading);
                                    }
                                    live.update_drive_title();
                                }
                                KeyCode::KeyC if live.deep_snow.is_some() => {
                                    if let Some(snow) = &mut live.deep_snow {
                                        snow.toggle_camera();
                                    }
                                }
                                KeyCode::KeyG | KeyCode::KeyP | KeyCode::KeyR | KeyCode::KeyQ
                                    if live.deep_snow.is_some() =>
                                {
                                    use super::snow_tools::SnowAction;
                                    let action = match code {
                                        KeyCode::KeyG => SnowAction::Dig,
                                        KeyCode::KeyP => SnowAction::Pack,
                                        KeyCode::KeyR => SnowAction::Throw,
                                        _ => SnowAction::Wall,
                                    };
                                    let heading = Vec3::new(live.yaw.sin(), 0.0, -live.yaw.cos());
                                    let direction =
                                        heading * live.pitch.cos() + Vec3::Y * live.pitch.sin();
                                    if let Some(snow) = &mut live.deep_snow {
                                        snow.snow_action(action, live.eye, direction);
                                    }
                                    live.update_drive_title();
                                }
                                KeyCode::KeyV => {
                                    if let Some(snow) = &mut live.deep_snow {
                                        let camera = snow.toggle_truck();
                                        live.set_view(camera);
                                        live.update_drive_title();
                                    } else {
                                        live.toggle_mud_drive();
                                    }
                                }
                                KeyCode::KeyT => live.toggle_601(),
                                KeyCode::F6 if live.contact_play.is_some() => {
                                    live.visit_foot_trails()
                                }
                                KeyCode::F7 | KeyCode::F9 => {
                                    if let Some(play) = &mut live.contact_play
                                        && let Some(season) = &play.session.season
                                    {
                                        let target = match (code, season.season()) {
                                            (KeyCode::F9, Season::Winter) => Season::Summer,
                                            (KeyCode::F9, _) => Season::Winter,
                                            (_, current) => current.next(),
                                        };
                                        play.session.select_season(target);
                                        play.walking.settle_after_weather_change();
                                    }
                                }
                                KeyCode::F8 => {
                                    if let Some(season) = live
                                        .contact_play
                                        .as_mut()
                                        .and_then(|play| play.session.season.as_mut())
                                    {
                                        season.toggle_automatic();
                                        live.update_drive_title();
                                    }
                                }
                                KeyCode::KeyP => {
                                    if let Some(play) = &mut live.contact_play {
                                        play.session.set_raining(!play.session.is_raining());
                                        live.update_drive_title();
                                    }
                                }
                                KeyCode::F5 => {
                                    if let Err(error) = live.save_player() {
                                        eprintln!("Rainline player save: {error}");
                                    }
                                }
                                KeyCode::KeyC if live.mud_drive.is_some() => {
                                    live.mud_driver_eye = !live.mud_driver_eye;
                                }
                                KeyCode::KeyR => {
                                    if let Some(drive) = &mut live.mud_drive {
                                        drive.wipe_windshield();
                                    }
                                }
                                KeyCode::KeyH | KeyCode::KeyL if live.mud_drive.is_some() => {
                                    use super::mud_k10::Range;
                                    let range = if code == KeyCode::KeyH {
                                        Range::FourHigh
                                    } else {
                                        Range::FourLow
                                    };
                                    if let Some(drive) = &mut live.mud_drive {
                                        if drive.set_range(range) {
                                            live.window.set_title(&format!(
                                                "Rainline Ravine · Chevrolet K10 · {}",
                                                range.label(),
                                            ));
                                        } else {
                                            eprintln!(
                                                "Release the throttle and stop to shift the K10 range"
                                            );
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else {
                        live.keys.remove(&code);
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let (Some(live), DeviceEvent::MouseMotion { delta }) = (self.live.as_mut(), event) {
            if live.look {
                live.yaw += delta.0 as f32 * 0.0024;
                live.pitch -= delta.1 as f32 * 0.0024;
            }
        }
    }
}

pub fn windowed(
    world: World,
    mute: bool,
    authoring_address: Option<SocketAddr>,
) -> Result<(), Box<dyn std::error::Error>> {
    start_window(world, mute, authoring_address, None, None, None, false)
}

pub(super) fn windowed_player(
    world: World,
    mute: bool,
    directory: Option<&Path>,
    review: Option<Review>,
) -> Result<(), Box<dyn std::error::Error>> {
    start_window(world, mute, None, directory, review, None, false)
}

pub(super) fn windowed_foot_review(
    world: World,
    directory: &Path,
    review: FootReview,
) -> Result<(), Box<dyn std::error::Error>> {
    start_window(
        world,
        true,
        None,
        Some(directory),
        None,
        Some(review),
        false,
    )
}

pub(super) fn windowed_deep_snow(
    world: World,
    directory: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    start_window(world, false, None, directory, None, None, true)
}

fn start_window(
    world: World,
    mute: bool,
    authoring_address: Option<SocketAddr>,
    player_directory: Option<&Path>,
    contact_review: Option<Review>,
    foot_review: Option<FootReview>,
    deep_snow: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        world,
        live: None,
        error: None,
        mute,
        authoring_address,
        player_directory: player_directory.map(Path::to_owned),
        contact_review,
        foot_review,
        deep_snow,
        shutdown_save_attempted: false,
        frame_limit: std::env::var("RAINLINE_FRAME_LIMIT")
            .ok()
            .and_then(|s| s.parse().ok()),
    };
    event_loop.run_app(&mut app)?;
    if let Some(error) = app.error {
        return Err(error.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::environment_shader;

    #[test]
    fn rainline_environment_shader_is_valid() {
        let source = environment_shader();
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
    }
}

/// One camera key of the rain cinematic: wall time (s), eye, target, vertical
/// fov (deg) and slow-motion factor (1 = realtime).
struct RainKey {
    wall: f32,
    eye: Vec3,
    target: Vec3,
    fov: f32,
    slowmo: f32,
}

/// Rain cinematic: a slow-motion close-up of drops landing on the creek, a
/// ramp back to realtime as the camera cranes up the ravine, through the
/// hornbeam's rain-hit leaves and out to the far woods.
///
/// `RAIN_CINEMA_SIZE=WxH` (default 1280x720), `RAIN_CINEMA_FPS` (24),
/// `RAIN_CINEMA_FRAMES=a,b,c` renders only those frames (look checks).
pub(super) fn capture_rain_cinema(mut world: World, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use foreplay_raindrops::world::RainWorldSettings;
    std::fs::create_dir_all(out)?;
    let journal = out.join("player-journal");
    if journal.exists() {
        return Err("--capture-rain-cinema needs a fresh output directory".into());
    }
    let frames_dir = out.join("frames");
    std::fs::create_dir_all(&frames_dir)?;
    let size = std::env::var("RAIN_CINEMA_SIZE").unwrap_or_else(|_| "1280x720".into());
    let (w, h) = size
        .split_once('x')
        .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
        .unwrap_or((1280, 720));
    let fps: f32 = std::env::var("RAIN_CINEMA_FPS").ok().and_then(|s| s.parse().ok()).unwrap_or(24.0);
    let only: Option<Vec<u32>> = std::env::var("RAIN_CINEMA_FRAMES")
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect());

    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let root = world.hero.root;
    let mut graphics = Graphics::offscreen(&world, w, h)?;
    play.session.select_season(Season::Summer);
    play.project_season(&mut graphics, view(1).eye.xz(), 0.0);
    play.project(&mut graphics, 0.0, true)?;

    // A calm reach of the creek downstream of the hornbeam.
    let wz = 8.6_f32;
    let water = Vec3::new(super::river_x(wz), super::river_surface(wz), wz);
    let leaves = super::flora::REFERENCE_SHOOT;
    let keys = [
        // Macro on the water: the lens 0.4 m off the surface, looking down.
        RainKey { wall: 0.0, eye: water + Vec3::new(0.10, 0.30, 0.42), target: water, fov: 24.0, slowmo: 160.0 },
        RainKey { wall: 5.0, eye: water + Vec3::new(0.02, 0.26, 0.36), target: water + Vec3::new(-0.04, 0.0, -0.02), fov: 22.0, slowmo: 160.0 },
        // Back to realtime while lifting off the water, looking up the creek.
        RainKey { wall: 7.5, eye: water + Vec3::new(0.4, 0.9, 1.6), target: water + Vec3::new(-1.2, 0.6, -4.0), fov: 40.0, slowmo: 1.0 },
        // Crane up toward the hornbeam.
        RainKey { wall: 10.5, eye: root + Vec3::new(3.2, 4.5, 3.8), target: root + Vec3::new(0.0, 6.5, 0.0), fov: 46.0, slowmo: 1.0 },
        // Into the leaves the rain is hitting (the reference leaf shot).
        RainKey { wall: 13.5, eye: leaves.eye + (leaves.eye - leaves.target).normalize() * 0.6, target: leaves.target, fov: leaves.fov, slowmo: 1.0 },
        RainKey { wall: 15.5, eye: leaves.eye, target: leaves.target, fov: leaves.fov, slowmo: 4.0 },
        // Out over the ravine: rain on near and far trees.
        RainKey { wall: 19.0, eye: view(0).eye, target: view(0).target, fov: view(0).fov, slowmo: 1.0 },
    ];
    let duration = keys.last().map_or(1.0, |k| k.wall);
    let frame_count = (duration * fps).round() as u32 + 1;
    let smooth = |x: f32| x * x * (3.0 - 2.0 * x);
    let sample = |wall: f32| -> (View, f32) {
        let i = keys.iter().rposition(|k| k.wall <= wall).unwrap_or(0).min(keys.len() - 2);
        let (a, b) = (&keys[i], &keys[i + 1]);
        let s = smooth(((wall - a.wall) / (b.wall - a.wall)).clamp(0.0, 1.0));
        let slow = (a.slowmo.ln() + (b.slowmo.ln() - a.slowmo.ln()) * s).exp();
        let fov = a.fov * (b.fov / a.fov).powf(s);
        (View { eye: a.eye.lerp(b.eye, s), target: a.target.lerp(b.target, s), fov }, slow)
    };
    // It has been raining for half an hour: soil soaked, puddles in the hollows.
    graphics.advance_wetness(1800.0, 22.0);
    // Level time is the integral of 1/slowmo over wall time.
    let time0 = 5.0_f32;
    let mut level_time = time0;
    let mut last_wall = 0.0_f32;
    let mut bead_time = time0;
    let mut receipt = Vec::new();
    let started = Instant::now();
    for frame in 0..frame_count {
        let wall = frame as f32 / fps;
        let steps = 16;
        for k in 0..steps {
            let a = last_wall + (wall - last_wall) * (k as f32 + 0.5) / steps as f32;
            level_time += (wall - last_wall) / steps as f32 / sample(a).1;
        }
        let level_dt = level_time - graphics.rain_wet.clock_s.min(level_time) - 1800.0;
        if level_dt > 0.0 {
            graphics.advance_wetness(level_dt, 22.0);
        }
        last_wall = wall;
        if let Some(list) = &only
            && !list.contains(&frame)
        {
            continue;
        }
        let (camera, slowmo) = sample(wall);
        // 180-degree shutter of the display frame, in level seconds.
        let shutter = 0.5 / fps / slowmo;
        graphics.set_precipitation_weather(PrecipitationWeather {
            rain_intensity: 0.5,
            shutter_s: shutter,
            ..Default::default()
        });
        graphics.set_rain_world(
            RainWorldSettings { rain_mm_h: 22.0, ..Default::default() },
            slowmo,
            shutter,
        );
        graphics.advance_beads(camera, level_time - bead_time, 22.0);
        bead_time = level_time;
        let image = graphics.capture(camera, level_time)?;
        image.save(frames_dir.join(format!("frame-{frame:04}.png")))?;
        receipt.push(serde_json::json!({
            "frame": frame, "wall_s": wall, "level_s": level_time, "slowmo": slowmo,
            "shutter_s": shutter, "eye": camera.eye.to_array(), "target": camera.target.to_array(), "fov": camera.fov,
        }));
        if frame % 12 == 0 {
            eprintln!("rain cinema {frame}/{frame_count} x{slowmo:.0} {:.1}s", started.elapsed().as_secs_f32());
        }
    }
    std::fs::write(
        out.join("receipt.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "size": [w, h], "fps": fps, "frames": receipt,
            "rain_mm_h": 22.0, "seconds": started.elapsed().as_secs_f32(),
        }))?,
    )?;
    Ok(())
}

/// Wetting time-lapse: one hour of Rainline weather in a few seconds. Dry ground, then 35
/// minutes of rain (soil darkens, rock and bark soak, leaves bead, puddles fill the
/// hollows), then the rain stops and it all dries back. The camera drifts along the path
/// below the hornbeam. `RAIN_WET_SIZE=WxH` (1280x720), `RAIN_WET_FRAMES=a,b` (look checks).
pub(super) fn capture_rain_wetting(mut world: World, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use foreplay_raindrops::world::RainWorldSettings;
    std::fs::create_dir_all(out)?;
    let journal = out.join("player-journal");
    if journal.exists() {
        return Err("--capture-rain-wetting needs a fresh output directory".into());
    }
    let frames_dir = out.join("frames");
    std::fs::create_dir_all(&frames_dir)?;
    let size = std::env::var("RAIN_WET_SIZE").unwrap_or_else(|_| "1280x720".into());
    let (w, h) = size
        .split_once('x')
        .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
        .unwrap_or((1280, 720));
    let only: Option<Vec<u32>> = std::env::var("RAIN_WET_FRAMES")
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect());
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    let mut graphics = Graphics::offscreen(&world, w, h)?;
    play.session.select_season(Season::Summer);
    play.project_season(&mut graphics, view(1).eye.xz(), 0.0);
    play.project(&mut graphics, 0.0, true)?;

    let fps = 24.0_f32;
    let wall_len = 14.0_f32;
    let sim_len = 3600.0_f32;
    let rain_until = 35.0 * 60.0;
    let frame_count = (wall_len * fps) as u32;
    let a = view(1);
    let b = View { eye: a.eye + Vec3::new(-1.6, -0.45, -2.2), target: a.target + Vec3::new(-1.0, -0.8, 0.0), fov: a.fov * 0.9 };
    let mut receipt = Vec::new();
    let started = Instant::now();
    let mut sim = 0.0_f32;
    for frame in 0..frame_count {
        let u = frame as f32 / (frame_count - 1) as f32;
        let target_sim = u * sim_len;
        // Weather between frames: rain while sim < rain_until, then dry air.
        while sim < target_sim - 1e-3 {
            let edge = if sim < rain_until { rain_until.min(target_sim) } else { target_sim };
            let rain = if sim < rain_until { 25.0 } else { 0.0 };
            graphics.advance_wetness(edge - sim, rain);
            sim = edge;
        }
        if let Some(list) = &only
            && !list.contains(&frame)
        {
            continue;
        }
        let raining = sim < rain_until;
        let s = u * u * (3.0 - 2.0 * u);
        let mut camera = View { eye: a.eye.lerp(b.eye, s), target: a.target.lerp(b.target, s), fov: a.fov + (b.fov - a.fov) * s };
        // RAIN_WET_LOOK=ex,ey,ez,tx,ty,tz,fov[;...] holds the camera (look checks); more than
        // one gives a picture each, `frame-NNNN-1.png` and so on.
        let looks: Vec<View> = std::env::var("RAIN_WET_LOOK")
            .unwrap_or_default()
            .split(';')
            .filter_map(|look| {
                let f: Vec<f32> = look.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (f.len() == 7).then(|| View { eye: Vec3::new(f[0], f[1], f[2]), target: Vec3::new(f[3], f[4], f[5]), fov: f[6] })
            })
            .collect();
        // RAIN_WET_LENS=focus m,aperture mm looks through a macro lens.
        let lens: Vec<f32> = std::env::var("RAIN_WET_LENS").unwrap_or_default().split(',').filter_map(|x| x.trim().parse().ok()).collect();
        graphics.set_macro_lens((lens.len() == 2).then(|| foreplay_raindrops::lens::LensSettings { focus_m: lens[0], aperture_m: lens[1] * 0.001 }));
        if let Some(first) = looks.first() {
            camera = *first;
        }
        // RAIN_WET_TIP=x,y,z,seconds,mm[;...] hangs a dripping leaf tip over a spot on the rocks.
        graphics.rain_wet.tips = std::env::var("RAIN_WET_TIP")
            .unwrap_or_default()
            .split(';')
            .filter_map(|tip| {
                let f: Vec<f32> = tip.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (f.len() == 5).then(|| super::rain_wet::LeafTip::new(Vec3::new(f[0], f[1], f[2]), f[3], f[4] * 0.001))
            })
            .collect();
        let shutter = 1.0 / 100.0;
        graphics.set_precipitation_weather(PrecipitationWeather {
            rain_intensity: if raining { 0.45 } else { 0.0 },
            shutter_s: shutter,
            ..Default::default()
        });
        // RAIN_WET_DEBUG: rain pass debug bits (16 = no wetness, 2|4|8 = no splashes/drops);
        // RAIN_WET_OFF=1 turns the whole rain pass off (the level as it was).
        let debug = std::env::var("RAIN_WET_DEBUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let off = std::env::var("RAIN_WET_OFF").is_ok_and(|v| v == "1");
        graphics.set_rain_world(
            RainWorldSettings { enabled: !off, rain_mm_h: if raining { 25.0 } else { 0.0 }, debug, ..Default::default() },
            1.0,
            shutter,
        );
        if !off {
            graphics.advance_beads(camera, 1.0 / fps, if raining { 25.0 } else { 0.0 });
        }
        let image = graphics.capture(camera, 5.0 + frame as f32 / fps)?;
        image.save(frames_dir.join(format!("frame-{frame:04}.png")))?;
        for (k, look) in looks.iter().enumerate().skip(1) {
            if !off {
                graphics.advance_beads(*look, 1.0 / fps, if raining { 25.0 } else { 0.0 });
            }
            graphics.capture(*look, 5.0 + frame as f32 / fps)?.save(frames_dir.join(format!("frame-{frame:04}-{k}.png")))?;
        }
        // RAIN_WET_CLIP=frames[,slowmo] then films the last look at 30 frames a second.
        let clip: Vec<f32> = std::env::var("RAIN_WET_CLIP").unwrap_or_default().split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if let (Some(&count), Some(look)) = (clip.first(), looks.last()) {
            let slowmo = clip.get(1).copied().unwrap_or(1.0).max(1.0);
            let step = 1.0 / 30.0 / slowmo;
            for k in 0..count as u32 {
                graphics.advance_beads(*look, step, if raining { 25.0 } else { 0.0 });
                graphics.set_rain_world(
                    RainWorldSettings { rain_mm_h: if raining { 25.0 } else { 0.0 }, debug, ..Default::default() },
                    slowmo,
                    0.5 * step,
                );
                graphics.capture(*look, 6.0 + k as f32 * step)?.save(out.join(format!("clip-{k:04}.png")))?;
            }
        }
        let m = &graphics.rain_wet.map;
        let wet_cells = m.wet.iter().filter(|c| c.sat > 0.3).count() as f32 / m.wet.len() as f32;
        let puddle_cells = m.wet.iter().filter(|c| c.film > 0.001).count() as f32 / m.wet.len() as f32;
        receipt.push(serde_json::json!({
            "frame": frame, "sim_min": sim / 60.0, "raining": raining,
            "damp_fraction": wet_cells, "puddle_fraction": puddle_cells,
            "leaf_film_mm": graphics.rain_wet.leaf_film() * 1000.0, "bark_sat": graphics.rain_wet.bark.sat,
            "water_m3": m.water_m3(), "rain_in_m3": m.booked_in,
            "deepest_puddle_near_path": deepest_puddle(m, a.eye),
        }));
        if frame % 24 == 0 {
            eprintln!("rain wetting {frame}/{frame_count} {:.0} min damp {:.2} puddles {:.3} {:.1}s", sim / 60.0, wet_cells, puddle_cells, started.elapsed().as_secs_f32());
        }
    }
    std::fs::write(
        out.join("receipt.json"),
        serde_json::to_string_pretty(&serde_json::json!({ "size": [w, h], "fps": fps, "frames": receipt }))?,
    )?;
    Ok(())
}

/// The deepest puddle within 15 m of `near`: [x, ground y, z, film mm].
fn deepest_puddle(m: &foreplay_wetness::WetMap, near: Vec3) -> [f32; 4] {
    let mut best = [0.0; 4];
    for j in 0..m.nz {
        for i in 0..m.nx {
            let k = j * m.nx + i;
            let (x, z) = m.centre(i, j);
            if (Vec2::new(x, z) - near.xz()).length() < 15.0 && m.wet[k].film * 1000.0 > best[3] {
                best = [x, m.ground[k], z, m.wet[k].film * 1000.0];
            }
        }
    }
    best
}
