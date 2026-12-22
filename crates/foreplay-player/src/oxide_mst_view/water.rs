// SPDX-License-Identifier: MPL-2.0
//! Bounded Neptune surfaces for Oxide. Mirrors the post-opaque refraction pass
//! in mst_pro.rs. Depth is sampled directly once the opaque pass has ended.
use super::{HDR_FORMAT, MstMapJson, OxideCollisionWorld};
use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use neptune::surface::{
    CoastalWaterSample, FluidDomain, FluidSurfaceSample, SampleFluidSurface, sample_water_over_bed,
};
use neptune::water::{GpuOceanUniforms, GpuWaterOpticsUniforms, JerlovWaterOptics, OceanWaveField};

#[path = "waterfall.rs"]
mod waterfall;

pub(super) use waterfall::{
    BANK_FILM_SIDE, BankFilmTile, FALL_CAPTURE, FALL_LOOKOUT, FALL_POOL, FALL_YAW, FallFrame,
    FallShadow, WaterfallWetting, near_waterfall, sandbox_cascade_support,
};

const ISLAND_BASIN: [f32; 4] = [2.0, -2.0, 340.0, 340.0];

/// Stable authored basin and gentle horizontal current. Fine optical waves
/// stay in the renderer, independent of the simulation clock.
#[derive(Debug)]
struct InletSurface(f32);

impl SampleFluidSurface for InletSurface {
    fn sample_fluid_surface(&self, [x, _, z]: [f32; 3], _: f32) -> FluidSurfaceSample {
        let xz = Vec2::new(x, z);
        let flow = waterfall::pool_flow(xz);
        FluidSurfaceSample {
            height: self.0
                + (waterfall::apron_level(self.0) - self.0) * waterfall::apron_weight(xz),
            flow_velocity: flow.to_array(),
            foam_density: (flow.length() * 0.6).clamp(0.0, 1.0),
            domain: FluidDomain::LocalFluxPool,
            ..FluidSurfaceSample::default()
        }
    }
}

pub(super) fn locomotion_water(
    collider: &OxideCollisionWorld,
    position: Vec3,
) -> Option<CoastalWaterSample> {
    let [center_x, center_z, half_x, half_z] = ISLAND_BASIN;
    if !position.is_finite()
        || (position.x - center_x).abs() > half_x
        || (position.z - center_z).abs() > half_z
    {
        return None;
    }
    let bed = collider
        .heightfield
        .sample_height(position.x, position.z)
        .unwrap_or(collider.water_level_y - 6.0);
    sample_water_over_bed(
        &InletSurface(collider.water_level_y),
        position.x,
        position.z,
        0.0,
        bed,
    )
}

/// Look for deep water on resolved terrain samples within the playable basin.
pub(super) fn sandbox_has_deep_water(collider: &OxideCollisionWorld) -> bool {
    let heightfield = &collider.heightfield;
    let minimum = super::impact_spray::MIN_WATER_DEPTH_M;
    if !collider.water_level_y.is_finite() || heightfield.width < 2 || heightfield.height < 2 {
        return false;
    }
    let highest_bed = waterfall::apron_level(collider.water_level_y) - minimum;
    heightfield.heights.iter().enumerate().any(|(index, &y)| {
        if !y.is_finite() || y > highest_bed {
            return false;
        }
        let x = heightfield.origin.x + (index % heightfield.width) as f32 * heightfield.step_x;
        let z = heightfield.origin.z + (index / heightfield.width) as f32 * heightfield.step_z;
        locomotion_water(collider, Vec3::new(x, y, z)).is_some_and(|sample| sample.depth >= minimum)
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Basin {
    waves: GpuOceanUniforms,
    optics: GpuWaterOpticsUniforms,
    // Center XZ, half extent XZ
    bounds: [f32; 4],
}

impl Basin {
    fn new(bounds: [f32; 4], level: f32, sheltered: bool, time: f32) -> Self {
        let mut field = OceanWaveField {
            base_level: level,
            wind_speed: if sheltered { 0.6 } else { 4.8 },
            swell_scale: if sheltered { 0.42 } else { 1.0 },
            ..OceanWaveField::calm_lagoon()
        };
        for (wave, (length, amplitude)) in
            field
                .cascades
                .iter_mut()
                .zip([(2.17, 0.020), (0.73, 0.012), (0.21, 0.0035)])
        {
            wave.wavelength = length;
            wave.amplitude = amplitude;
        }
        Self {
            bounds,
            waves: field.to_gpu_uniforms(time),
            optics: JerlovWaterOptics::from_turbidity(if sheltered { 0.28 } else { 0.39 })
                .to_gpu_uniforms(),
        }
    }
}

fn basins(map: &MstMapJson, time: f32) -> [Basin; 3] {
    // The grotto uses its own decorative water level. Swimming uses the map
    // level and the cascade's shallow impact apron where their bounds overlap.
    let mut bodies = [Basin::zeroed(); 3];
    bodies[0] = Basin::new(ISLAND_BASIN, map.water_level_y, false, time);
    if let Some(w) = map.instances.iter().find(|i| i.role == "water") {
        let [x, y, z] = w.world_pos;
        bodies[1] = Basin::new([x, z, 16., 12.], y, true, time);
    }
    bodies[2] = Basin::new(
        waterfall::APRON_BOUNDS,
        waterfall::apron_level(map.water_level_y),
        true,
        time,
    );
    bodies
}

pub(super) struct WaterPass {
    pipeline: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    opaque: wgpu::Texture,
    opaque_view: wgpu::TextureView,
    bindings: wgpu::BindGroup,
    waterfall: std::cell::OnceCell<Option<waterfall::WaterfallPass>>,
}

impl WaterPass {
    pub(super) fn new(
        device: &wgpu::Device,
        frame: &wgpu::Buffer,
        hdr: &wgpu::Texture,
        depth: &wgpu::TextureView,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Oxide Neptune optics"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Oxide Neptune basins"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Oxide water bodies"),
            size: size_of::<[Basin; 3]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (opaque, opaque_view, bindings) =
            Self::snapshot(device, &pipeline, &params, frame, hdr, depth);
        Self {
            pipeline,
            params,
            opaque,
            opaque_view,
            bindings,
            waterfall: std::cell::OnceCell::new(),
        }
    }

    fn snapshot(
        device: &wgpu::Device,
        pipeline: &wgpu::RenderPipeline,
        params: &wgpu::Buffer,
        frame: &wgpu::Buffer,
        hdr: &wgpu::Texture,
        depth: &wgpu::TextureView,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
        let opaque = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Oxide opaque HDR"),
            size: hdr.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let opaque_view = opaque.create_view(&Default::default());
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Oxide refraction"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&opaque_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&device.create_sampler(
                        &wgpu::SamplerDescriptor {
                            label: Some("Oxide water color filter"),
                            mag_filter: wgpu::FilterMode::Linear,
                            min_filter: wgpu::FilterMode::Linear,
                            ..Default::default()
                        },
                    )),
                },
            ],
        });
        (opaque, opaque_view, bindings)
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        frame: &wgpu::Buffer,
        hdr: &wgpu::Texture,
        depth: &wgpu::TextureView,
    ) {
        (self.opaque, self.opaque_view, self.bindings) =
            Self::snapshot(device, &self.pipeline, &self.params, frame, hdr, depth);
    }

    pub(super) fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        renderer: &super::OxideMstRenderer,
        map: &MstMapJson,
        time: f32,
    ) {
        let bodies = basins(map, time);
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&bodies));
        encoder.copy_texture_to_texture(
            renderer._hdr_tex.as_image_copy(),
            self.opaque.as_image_copy(),
            self.opaque.size(),
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Oxide Neptune"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &renderer.hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.draw(0..6, 0..3);
        #[cfg(test)]
        eprintln!(
            "Neptune basin draw at island y={} and grotto y={}",
            bodies[0].waves.params[1], bodies[1].waves.params[1]
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_waterfall(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::Texture,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        collider: &OxideCollisionWorld,
        frame: FallFrame<'_>,
    ) {
        if !near_waterfall(frame.eye) {
            return;
        }
        let Some(pass) = self.waterfall.get_or_init(|| {
            waterfall::WaterfallPass::new(device, queue, collider)
                .inspect_err(|error| eprintln!("Oxide: Neptune waterfall unavailable: {error}"))
                .ok()
        }) else {
            return;
        };
        // Refraction may sample both the already-composited pool and the cliff.
        // Draw target and scene color are separate resources for wgpu validation.
        encoder.copy_texture_to_texture(
            hdr.as_image_copy(),
            self.opaque.as_image_copy(),
            hdr.size(),
        );
        pass.draw(
            device,
            queue,
            encoder,
            &self.opaque_view,
            target,
            depth,
            hdr.size(),
            frame,
        );
    }
}

const SHADER: &str = r#"
struct Frame {
    vp: mat4x4f, inverse_vp: mat4x4f, light_vp: mat4x4f,
    eye: vec4f, sun: vec4f, light: vec4f, sky: vec4f,
}
struct Cascade { direction: vec4f, amplitude: vec4f }
struct Basin {
    params: vec4f, waves: array<Cascade, 3>,
    absorption: vec4f, scattering: vec4f, deep: vec4f, bounds: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> bodies: array<Basin, 3>;
@group(0) @binding(2) var opaque: texture_2d<f32>;
@group(0) @binding(3) var depth: texture_depth_2d;
@group(0) @binding(4) var color_filter: sampler;

struct Surface {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) @interpolate(flat) id: u32,
}

@vertex fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) id: u32) -> Surface {
    let corners = array(vec2f(-1,-1),vec2f(-1,1),vec2f(1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(1,1));
    let b = bodies[id];
    let xz = b.bounds.xy + corners[vertex] * b.bounds.zw;
    let p = vec3f(xz.x, b.params.y, xz.y);
    return Surface(frame.vp * vec4f(p, 1), p, id);
}

fn reconstruct(pixel: vec2i, z: f32) -> vec3f {
    let uv = (vec2f(pixel) + 0.5) / vec2f(textureDimensions(depth));
    let h = frame.inverse_vp * vec4f(uv * vec2f(2,-2) + vec2f(-1,1), z, 1);
    return h.xyz / h.w;
}

struct ReflectionSample {
    color: vec3f,
    weight: f32,
}

fn opaque_color(uv: vec2f) -> vec3f {
    return textureSampleLevel(opaque, color_filter, uv, 0.0).rgb;
}

fn reflection_color(uv: vec2f, size: vec2i, travel: f32, roughness: f32) -> vec3f {
    // A finite cone softens distant reflected geometry and suppresses pixel snapping.
    let radius = clamp(1.5 + travel * (0.08 + roughness * 0.6), 1.5, 11.0);
    let d = vec2f(radius) / vec2f(size);
    let offsets = array(vec2f(d.x, 0), vec2f(0, d.y), vec2f(-d.x, 0), vec2f(0, -d.y));
    var color = opaque_color(uv) * 0.40;
    for (var i = 0u; i < 4u; i++) {
        color += opaque_color(uv + offsets[i]) * 0.15;
    }
    return color;
}

fn project_uv(ndc: vec3f) -> vec2f {
    return ndc.xy * vec2f(0.5, -0.5) + vec2f(0.5);
}

fn reflect_bank(p: vec3f, ray: vec3f, size: vec2i, roughness: f32) -> ReflectionSample {
    var travel = 0.78;
    var previous = 0.4;
    for (var i = 0u; i < 15u; i++) {
        let h = frame.vp * vec4f(p + ray * travel, 1.0);
        if h.w <= 0.0 { break; }
        let ndc = h.xyz / h.w;
        let uv = project_uv(ndc);
        if any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0)) { break; }
        let pixel = vec2i(uv * vec2f(size));
        let z = textureLoad(depth, pixel, 0);
        if z < 1.0 && z < ndc.z {
            // Refine inside the coarse depth crossing. Giving each coarse step its
            // own reflection tap would paint the opposite bank in visible strips.
            var lo = previous;
            var hi = travel;
            var hit_uv = uv;
            var hit_pixel = pixel;
            var hit_depth = z;
            for (var j = 0u; j < 4u; j++) {
                let mid = (lo + hi) * 0.5;
                let hmid = frame.vp * vec4f(p + ray * mid, 1.0);
                let ndc_mid = hmid.xyz / hmid.w;
                let uv_mid = project_uv(ndc_mid);
                let pixel_mid = clamp(vec2i(uv_mid * vec2f(size)), vec2i(0), size - 1);
                let z_mid = textureLoad(depth, pixel_mid, 0);
                if z_mid < 1.0 && z_mid < ndc_mid.z && all(uv_mid >= vec2f(0.0)) && all(uv_mid < vec2f(1.0)) {
                    hi = mid;
                    hit_uv = uv_mid;
                    hit_pixel = pixel_mid;
                    hit_depth = z_mid;
                } else {
                    lo = mid;
                }
            }
            let hit = reconstruct(hit_pixel, hit_depth);
            let height = hit.y - p.y;
            let along = dot(hit - p, ray);
            let lateral = length(hit - (p + ray * along));
            let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
            let tolerance = 0.40 + hi * 0.035;
            let valid = height > 0.14 && along > 0.65 && abs(along - hi) < 1.0 + hi * 0.14;
            if valid && lateral < tolerance {
                let weight = smoothstep(0.0, 0.16, edge)
                    * smoothstep(0.14, 0.85, height)
                    * (1.0 - smoothstep(tolerance * 0.25, tolerance, lateral))
                    * (1.0 - smoothstep(36.0, 104.0, hi));
                return ReflectionSample(reflection_color(hit_uv, size, hi, roughness), weight);
            }
        }
        previous = travel;
        travel = travel * 1.36 + 0.34;
    }
    return ReflectionSample(vec3f(0.0), 0.0);
}

fn dielectric_fresnel(cos_i: f32, eta: f32) -> f32 {
    // Poseidon's exact dielectric interface. The water-side case also has
    // total internal reflection outside the transmitted cone.
    let cos_t = sqrt(max(0.0, 1.0 - eta * eta * (1.0 - cos_i * cos_i)));
    let rs = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1e-5);
    let rp = (eta * cos_t - cos_i) / max(eta * cos_t + cos_i, 1e-5);
    return 0.5 * (rs * rs + rp * rp);
}

fn value_hash(p: vec2f) -> f32 {
    var q = fract(vec3f(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn water_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(value_hash(i), value_hash(i + vec2f(1.0, 0.0)), u.x),
        mix(value_hash(i + vec2f(0.0, 1.0)), value_hash(i + vec2f(1.0, 1.0)), u.x),
        u.y,
    );
}

fn ripple_gradient(p: vec2f) -> vec2f {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f - 1.0) * (f - 1.0);
    let a = value_hash(i);
    let b = value_hash(i + vec2f(1.0, 0.0));
    let c = value_hash(i + vec2f(0.0, 1.0));
    let d = value_hash(i + vec2f(1.0, 1.0));
    return du * vec2f(mix(b - a, d - c, u.y), mix(c - a, d - b, u.x));
}

@fragment fn fs(s: Surface) -> @location(0) vec4f {
    // The interpolant derivatives measure the true world footprint, including
    // the foreshortening of shallow rays. Evaluate before edge discards.
    let footprint = max(length(dpdx(s.world.xz)), length(dpdy(s.world.xz)));
    let pixel = vec2i(s.clip.xy);
    let z = textureLoad(depth, pixel, 0);
    if z <= s.clip.z { discard; }
    let pool = bodies[1].bounds;
    let local = (s.world.xz - pool.xy) / max(pool.zw, vec2f(0.001));
    let inside = pool.z > 0.0 && dot(local, local) < 1.0;
    if (s.id == 1u) != inside { discard; }

    let b = bodies[s.id];
    let spillway = s.id == 2u;
    let apron_uv = (s.world.xz - b.bounds.xy) / max(b.bounds.zw, vec2f(0.001));
    let apron_mask = 1.0 - smoothstep(0.72, 1.0, dot(apron_uv, apron_uv));
    if spillway && apron_mask <= 0.0 { discard; }
    let bed = reconstruct(pixel, min(z, 0.999999));
    let gap = max(0., s.world.y - bed.y);
    let bank = smoothstep(0., 0.45, gap);
    let eye = normalize(frame.eye.xyz - s.world);
    let t = b.params.x;
    // Long Neptune waves carry the surface direction. Blend the short ripples
    // from decorrelated, rotated fields so crossed sine waves cannot form a grid.
    let xz = s.world.xz;
    let fall_zone = (1.0 - smoothstep(23.0, 54.0, length(xz - vec2f(-62.0, 47.5))))
        * select(1.0, 0.0, s.id == 1u);
    let envelope = mix(0.65, 1.30, water_noise(xz * 0.19 - vec2f(t * 0.06, t * 0.028)));
    let warp = water_noise(xz * 0.34 + vec2f(t * 0.036, -t * 0.029)) - 0.5;
    let drift = vec2f(t * 0.14, -t * 0.085);
    let rotation = mat2x2f(vec2f(0.819, 0.574), vec2f(-0.574, 0.819));
    let domain = xz * 2.4 + drift + vec2f(warp, -warp) * 0.65;
    let ripples = (
        ripple_gradient(domain) * 0.045 * (1.0 - smoothstep(0.09, 0.31, footprint))
        + transpose(rotation) * ripple_gradient(rotation * (domain * 1.69) + vec2f(23.7, -11.2))
            * 0.023 * (1.0 - smoothstep(0.045, 0.19, footprint))
    );
    var slope = ripples;
    var unresolved_energy = 0.0;
    for (var i = 0u; i < 3u; i++) {
        let w = b.waves[i];
        let d = w.direction;
        let phase = d.z * dot(d.xy, xz) - t * d.w + w.amplitude.z + warp * (1.8 + f32(i) * 0.6);
        let amplitude = w.amplitude.x * d.z * envelope * exp(-1.34 * f32(i)) * 0.56;
        let keep = 1.0 - smoothstep(0.37, 1.72, d.z * footprint);
        slope += amplitude * keep * cos(phase) * d.xy;
        unresolved_energy += amplitude * amplitude * (1.0 - keep * keep);
    }
    let impact_offset = (xz - (b.bounds.xy - vec2f(5.7, 0.0))) / vec2f(8.2, 8.0);
    let impact = select(0.0, (1.0 - smoothstep(0.12, 1.0, length(impact_offset))) * apron_mask, spillway);
    if spillway {
        let detail_keep = 1.0 - smoothstep(0.10, 0.55, footprint);
        let surge = sin(xz.x * 5.0 - t * 7.5 + warp * 4.3) * 0.052;
        let crossflow = sin(xz.x * 2.8 + xz.y * 5.7 - t * 6.2) * 0.034;
        slope += vec2f(surge, crossflow) * impact * detail_keep;
    }
    slope *= 0.3 + 0.7 * bank;
    let from_below = eye.y < 0.0;
    let upward = normalize(vec3f(-slope.x, 1.0, -slope.y));
    let n = select(upward, -upward, from_below);
    let eta = select(1.0 / 1.333, 1.333, from_below);
    let roughness = clamp(sqrt(0.10 * 0.10 + 1.55 * unresolved_energy + footprint * 0.025 + fall_zone * 0.013), 0.10, 0.31);
    let size = vec2i(textureDimensions(depth));
    let limit = mix(7.0, 3.0, fall_zone);
    let offset = clamp(slope * f32(size.y) * 0.07 * bank, vec2f(-limit), vec2f(limit));
    let sample_center = clamp(vec2f(pixel) + 0.5 + offset, vec2f(0.5), vec2f(size) - 0.5);
    let sample_xy = vec2i(sample_center);
    let rz = textureLoad(depth, sample_xy, 0);
    let candidate = reconstruct(sample_xy, min(rz, 0.999999));
    // Reject foreground, shoreline and sky depth discontinuities before
    // filtering the displaced color. Retain the undistorted bank contact.
    let depth_difference = abs(candidate.y - bed.y);
    let valid = rz < 1.0 && rz > s.clip.z && candidate.y < s.world.y && gap > 0.025;
    let bend_weight = select(0.0, 1.0 - smoothstep(0.16, 0.65, depth_difference), valid);
    let bottom = mix(bed, candidate, bend_weight);
    let refracted_uv = mix(vec2f(pixel) + 0.5, sample_center, bend_weight) / vec2f(size);
    let floor_rgb = opaque_color(refracted_uv);
    let transmission = refract(-eye, n, eta);
    let path = select(max(0.0, s.world.y - bottom.y) / max(abs(transmission.y), 0.53), 36.0, z >= 1.0);
    let trans = exp(-(b.absorption.rgb + b.scattering.rgb + fall_zone * vec3f(0.112, 0.036, 0.015)) * path);
    let detail = 1.0 - smoothstep(0.07, 0.35, footprint);
    let bend = ripple_gradient(rotation * bottom.xz * 1.9 + drift);
    let caustic = water_noise(bottom.xz * 3.8 + bend * 0.63 - drift * 0.73);
    let glow = smoothstep(0.74, 0.96, caustic) * bank * exp(-gap * 1.15) * 0.17 * detail;
    let ambient = select(frame.sky.rgb * 0.76, vec3f(0.12, 0.18, 0.25), s.id == 1u);
    let scatter = mix(ambient * b.deep.rgb, vec3f(0.023, 0.090, 0.128), fall_zone * 0.57);
    let water = mix(scatter, floor_rgb * (1.0 + glow), trans);
    let fresnel = dielectric_fresnel(saturate(dot(n, eye)), eta);
    let ray = reflect(-eye, n);
    let sky = ambient * mix(vec3f(0.79, 0.84, 0.90), vec3f(0.26, 0.48, 0.74), smoothstep(0.0, 0.73, ray.y));
    let alignment = saturate(dot(ray, frame.sun.xyz));
    let sparkle = pow(alignment, mix(280.0, 95.0, roughness * 3.0)) * (0.58 + 0.64 * detail);
    let sheen = pow(alignment, 32.0) * 0.16;
    let shine = select(frame.light.rgb * (sparkle + sheen) * bank * mix(1.0, 0.35, fall_zone), vec3f(0.0), s.id == 1u || from_below);
    var reflected = select(sky, ambient * 0.50, s.id == 1u);
    if s.id != 1u && fresnel > 0.055 && bank > 0.35 && !from_below {
        let quiet = normalize(vec3f(-slope.x * 0.56, 1.0, -slope.y * 0.56));
        let bank_hit = reflect_bank(s.world, reflect(-eye, quiet), size, roughness);
        reflected = mix(reflected, bank_hit.color, bank_hit.weight * 0.72);
    }
    var color = mix(water, reflected, fresnel * (0.29 + 0.71 * bank)) + shine;

    // Fernbank-style layered foam, driven by the real surface-to-bed gap.
    // Retain small breaks rather than drawing a continuous white perimeter.
    if s.id != 1u && gap < 0.44 && detail > 0.0 && !from_below {
        let runup = water_noise(xz * 1.35 + vec2f(t * 0.13, -t * 0.19));
        let lace = water_noise(xz * 6.8 - vec2f(t * 0.28, -t * 0.23) + runup * vec2f(1.8, -2.3));
        let foamy_gap = gap + (runup - 0.5) * 0.085;
        let margin = smoothstep(0.015, 0.075, foamy_gap) * (1.0 - smoothstep(0.10, 0.37, foamy_gap));
        let coverage = margin * smoothstep(0.56, 0.85, runup * 0.53 + lace * 0.55 + length(slope) * 0.24) * detail;
        let foam_rgb = frame.sky.rgb * vec3f(0.88, 0.94, 0.91) * b.deep.w;
        color = mix(color, foam_rgb, coverage * 0.68);
    }
    if spillway && !from_below {
        let froth = water_noise(xz * vec2f(1.6, 2.7) - vec2f(t * 1.0, t * 0.16));
        let tracer = water_noise(xz * vec2f(4.6, 6.9) - vec2f(t * 1.65, -t * 0.18));
        let coverage = smoothstep(0.49, 0.84, froth * 0.62 + tracer * 0.38) * impact * detail;
        color = mix(color, frame.sky.rgb * vec3f(0.80, 0.91, 0.89), coverage * 0.78);
    }
    return vec4f(color, select(1.0, apron_mask, spillway));
}
"#;
