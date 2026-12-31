// SPDX-License-Identifier: MPL-2.0
//! Depth reconstruction in camera space keeps sub-centimetre detail at
//! stations hundreds of metres from the origin. The shadow projection snaps
//! to world-space texels to prevent crawling under a moving camera.
use bevy_math::{Mat4, Vec3, proj};
use wgpu::*;

const LIGHTS: usize = 16;
use crate::hyper_draw::climate::{Sky, WORDS};
const LAMP_END: usize = 44 + 8 * LIGHTS;
const FLOATS: usize = LAMP_END + WORDS + 4;
const EDGE: u32 = 2048;
const RADIUS: f32 = 49.;

pub(crate) fn sunlight(eye: Vec3, look: Vec3, direction: Vec3) -> Mat4 {
    let up = if direction.y.abs() > 0.9999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = up.cross(direction).normalize();
    let light = Mat4::from_cols(
        right.extend(0.),
        direction.cross(right).extend(0.),
        direction.extend(0.),
        (direction * 160.).extend(1.),
    )
    .inverse();
    let focus = look + (look - eye).normalize_or_zero() * 12.;
    let step = RADIUS * 2. / EDGE as f32;
    let c = (light.transform_point3(focus) / step).round() * step;
    proj::orthographic(
        c.x - RADIUS,
        c.x + RADIUS,
        c.y - RADIUS,
        c.y + RADIUS,
        -c.z - 2.5 * RADIUS,
        -c.z + 2.5 * RADIUS,
    ) * light
}
fn attachment(
    d: &Device,
    name: &str,
    width: u32,
    height: u32,
    format: TextureFormat,
) -> TextureView {
    d.create_texture(&TextureDescriptor {
        label: Some(name),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        dimension: TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
    .create_view(&Default::default())
}
pub(crate) struct Targets {
    pub color: TextureView,
    pub depth: TextureView,
    size: [u32; 2],
    binding: BindGroup,
}
pub(crate) struct Optics {
    format: TextureFormat,
    composite: RenderPipeline,
    uniform: Buffer,
    filter: Sampler,
    pub shadow: TextureView,
    targets: Option<Targets>,
    pub shadows: bool,
    pub post: bool,
    pub brightness: f32,
    fernbank_hdr: bool,
    water_depth: f32,
    lights: Vec<(f32, [f32; 8])>,
}
impl Optics {
    pub(crate) fn new(d: &Device, format: TextureFormat) -> Result<Self, String> {
        let guard = d.push_error_scope(ErrorFilter::Validation);
        let module = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("World lighting"),
            source: ShaderSource::Wgsl(include_str!("hyper_shade.wgsl").into()),
        });
        let composite = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Sky and sun"),
            layout: None,
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        if let Some(e) = pollster::block_on(guard.pop()) {
            return Err(e.to_string());
        }
        let uniform = d.create_buffer(&BufferDescriptor {
            label: Some("Frame, sun, settings"),
            size: (FLOATS * 4) as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let filter = d.create_sampler(&SamplerDescriptor {
            label: Some("Solar penumbra"),
            compare: Some(CompareFunction::LessEqual),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let shadow = attachment(d, "Solar depth", EDGE, EDGE, TextureFormat::Depth32Float);
        Ok(Self {
            format,
            composite,
            uniform,
            filter,
            shadow,
            targets: None,
            shadows: true,
            post: true,
            brightness: 1.,
            fernbank_hdr: false,
            water_depth: 0.,
            lights: Vec::with_capacity(32),
        })
    }

    /// Enable or disable Fernbank's richer HDR directional sun + cool sky hemisphere bounce.
    /// Must stay `false` for Track H (`--hyper`) so parity lighting is untouched.
    pub(crate) fn set_fernbank_hdr(&mut self, enabled: bool) {
        self.fernbank_hdr = enabled;
    }
    /// Linear color, switch intensity and timeline phase are authored. The
    /// falloff limits and bloom response map them onto our low-cost LDR pass.
    pub(crate) fn emitters(
        &mut self,
        game: &foreplay_player::hyper::session::Campaign,
        eye: Vec3,
        clip: Mat4,
    ) {
        use foreplay_player::hyper_play::FixtureRole;
        self.water_depth = game
            .water_surface_at(eye)
            .map_or(0., |y| (y - eye.y).clamp(0., 120.));
        self.lights.clear();
        for f in game.play.fixtures() {
            if f.phase <= 0. || f.level <= 0. {
                continue;
            }
            let fire = f.role == FixtureRole::Fire;
            if !fire && f.role != FixtureRole::Light {
                continue;
            }
            let node = &game.world.scene.nodes[&f.node];
            // Mirrors BP_Light_Bulb_Base::Light, its Interfaced overrides
            // and the small LED pivot, measured in metres.
            let small = node.class_name.contains("SmallLed");
            let height = if fire {
                0.52
            } else if small {
                0.05
            } else {
                0.512347
            };
            let pos = f.pos + Vec3::Y * height;
            let rel = pos - eye;
            let d2 = rel.length_squared();
            if d2 > 55. * 55. {
                continue;
            }
            let p = clip * pos.extend(1.);
            if p.w < -2. || p.x.abs() > p.w + 3. || p.y.abs() > p.w + 3. {
                continue;
            }
            let phase = game.tick as f32 / 120.;
            let flicker = if fire {
                0.90 + 0.09 * (phase * 14.).sin() + 0.06 * (phase * 21.4).sin()
            } else {
                1.
            };
            let intensity = (f.level / 2600.).clamp(0., 6.) * f.phase * flicker;
            let color = Vec3::from_array(f.color) * intensity;
            let glow = if fire {
                -0.18
            } else if small {
                0.045
            } else {
                0.17
            };
            self.lights.push((
                d2,
                [
                    rel.x,
                    rel.y,
                    rel.z,
                    if fire { 3.5 } else { 1.5 },
                    color.x,
                    color.y,
                    color.z,
                    glow,
                ],
            ));
        }
        // Only a running AC_Crafting fuel timer makes light. No new particles
        // or simulation clocks are needed when the player leaves the area.
        for pos in game.hearths() {
            let rel = pos - eye;
            let d2 = rel.length_squared();
            if d2 > 55. * 55. {
                continue;
            }
            let p = clip * pos.extend(1.);
            if p.w < -2. || p.x.abs() > p.w + 3. || p.y.abs() > p.w + 3. {
                continue;
            }
            let t = game.tick as f32 / 120. + pos.x * 0.173 + pos.z * 0.425;
            let glow =
                1.19 + 0.13 * (t * 14.6).sin() + 0.075 * (t * 25.3).sin() + 0.06 * (t * 39.1).sin();
            self.lights.push((
                d2,
                [
                    rel.x,
                    rel.y,
                    rel.z,
                    3.1,
                    glow,
                    glow * 0.37,
                    glow * 0.064,
                    -0.19,
                ],
            ));
        }
        for (pos, front) in game.hot_ceramics() {
            let rel = pos - eye;
            let d2 = rel.length_squared();
            if d2 < 30. * 30. {
                // Negative reach identifies an oriented ceramic emitter.
                self.lights
                    .push((d2, [rel.x, rel.y, rel.z, -1.5, front.x, front.z, 0., 0.]));
            }
        }
        self.lights.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        self.lights.truncate(LIGHTS);
    }

    pub(crate) fn prepare(
        &mut self,
        d: &Device,
        q: &Queue,
        size: [u32; 2],
        inv: Mat4,
        light: Mat4,
        (sky, eye, time): (Sky, Vec3, f32),
    ) -> &Targets {
        let [w, h] = size;
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            let depth = attachment(d, "Distance", w, h, TextureFormat::Depth32Float);
            let color = attachment(d, "Surface radiance", w, h, self.format);
            let binding = d.create_bind_group(&BindGroupDescriptor {
                label: Some("Surface inputs"),
                layout: &self.composite.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(&color),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(&depth),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::TextureView(&self.shadow),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Sampler(&self.filter),
                    },
                ],
            });
            self.targets = Some(Targets {
                depth,
                color,
                size,
                binding,
            });
        }
        let mut frame = [0.; FLOATS];
        frame[..16].copy_from_slice(&inv.to_cols_array());
        frame[16..32].copy_from_slice(&light.to_cols_array());
        frame[32..40].copy_from_slice(&[
            w as f32,
            h as f32,
            1. / w as f32,
            1. / h as f32,
            f32::from(self.format.is_srgb()),
            1. / EDGE as f32,
            f32::from(self.shadows),
            f32::from(self.post),
        ]);
        frame[40] = self.brightness;
        frame[41] = self.lights.len() as f32;
        frame[42] = self.water_depth;
        frame[43] = f32::from(self.fernbank_hdr);
        frame[LAMP_END..LAMP_END + 4].copy_from_slice(&eye.extend(time).to_array());
        sky.write(&mut frame[LAMP_END + 4..]);
        if self.fernbank_hdr {
            apply_fernbank_hdr_lighting(&mut frame[LAMP_END + 4..]);
        }
        for (chunk, (_, light)) in frame[44..LAMP_END].chunks_exact_mut(8).zip(&self.lights) {
            chunk.copy_from_slice(light)
        }
        q.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&frame));
        self.targets.as_ref().unwrap()
    }
    pub(crate) fn finish(&self, encoder: &mut CommandEncoder, screen: &TextureView, preview: bool) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Contact, light and lens"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: screen,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.targets.as_ref().unwrap().binding, &[]);
        let instance = u32::from(preview);
        pass.draw(0..3, instance..instance + 1);
    }
}
/// Fernbank HDR lighting lift applied to the 24-float `Sky` uniform block:
/// - Warmer, punchier directional sun key (`key.rgb`) for crisp light/shadow & rim contrast.
/// - Slightly cleaner atmospheric fog (`key.w`) to prevent grey mid-distance washout.
/// - Deeper cool-blue sky hemisphere ambient bounce (`ambient.rgb`) to eliminate flat grey shadows.
/// - Slightly cooler, clearer coastal horizon haze (`haze.rgb`).
pub(crate) fn apply_fernbank_hdr_lighting(sky_words: &mut [f32]) {
    if sky_words.len() < WORDS {
        return;
    }
    // key: [r, g, b, fog]
    sky_words[4] *= 1.18;
    sky_words[5] *= 1.11;
    sky_words[6] *= 0.99;
    sky_words[7] *= 0.82;
    // ambient: [r, g, b, cloud]
    sky_words[8] *= 0.78;
    sky_words[9] *= 0.86;
    sky_words[10] *= 1.04;
    // haze: [r, g, b, aurora]
    sky_words[20] *= 0.92;
    sky_words[21] *= 0.96;
    sky_words[22] *= 1.04;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fernbank_hdr_lighting_warms_sun_and_deepens_cool_sky_bounce() {
        let mut sky = [0.0f32; WORDS];
        // key rgb + fog
        sky[4] = 1.0;
        sky[5] = 1.0;
        sky[6] = 1.0;
        sky[7] = 0.002;
        // ambient rgb
        sky[8] = 0.5;
        sky[9] = 0.5;
        sky[10] = 0.5;
        // haze rgb
        sky[20] = 0.6;
        sky[21] = 0.6;
        sky[22] = 0.6;

        apply_fernbank_hdr_lighting(&mut sky);

        // Directional sun is warmer and stronger than before.
        assert!(sky[4] > 1.15 && sky[4] > sky[6]);
        // Fog is cleaner.
        assert!(sky[7] < 0.002);
        // Ambient sky bounce is cooler and deeper (kills flat grey shadows).
        assert!(sky[10] > sky[8] && sky[8] < 0.45);
        // Key-to-ambient contrast ratio increased.
        assert!(sky[4] / sky[8] > 2.5);
    }

    #[test]
    fn sunlight_includes_nearby_scenery_and_projects_back_into_camera_space() {
        for cam in [Vec3::ZERO, Vec3::new(-210., 25., 783.)] {
            let look = cam + Vec3::new(0., -1., -3.);
            let p = sunlight(cam, look, Vec3::new(0.332, 0.707, 0.624).normalize());
            let reference = p.project_point3(look);
            assert!(
                reference.x.abs() < 0.5
                    && reference.y.abs() < 0.5
                    && (0.1..0.9).contains(&reference.z)
            );
            let relative = p * Mat4::from_translation(cam);
            assert!((relative.project_point3(look - cam) - reference).length() < 1.0e-5);
            assert!(p.project_point3(look + Vec3::Y).z < reference.z);
        }
    }
}

#[cfg(test)]
#[path = "fernbank_bounce_gpu.rs"]
mod fernbank_bounce_gpu;
