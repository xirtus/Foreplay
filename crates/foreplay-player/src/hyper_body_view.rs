// SPDX-License-Identifier: MPL-2.0
//! Mirrors UHyperFPSComponent::UpdateFirstPersonRendering and
//! RestoreFirstPersonRendering (HyperFPSComponentRendering.cpp). Opt only the
//! local outfit into camera-relative scaling while using the walking lens.
//! The shadow pass keeps its original world transform, full body and head.
use super::*;
use foreplay_player::hyper::session::Campaign;

const DEFAULT_SCALE: f32 = 0.1;

fn depth_scale(clip: Mat4, eye: Vec3, scale: f32) -> Mat4 {
    let s = if scale.is_finite() {
        scale.clamp(0.001, 1.)
    } else {
        DEFAULT_SCALE
    };
    // T(eye) S T(-eye) moves each point along its camera ray. Keep the
    // projection's actual near plane so the collar cannot cover the lens.
    clip * Mat4::from_scale_rotation_translation(Vec3::splat(s), Quat::IDENTITY, eye * (1. - s))
}

impl HyperActor {
    /// No retained camera state. Switching modes, looking back or starting
    /// a camera cut restores the normal projection on the very next frame.
    pub(crate) fn body_clip(&self, game: &Campaign, world: Mat4, eye: Vec3) -> Option<Mat4> {
        (game.player.first_person
            && !game.rear
            && !game.player.mounted
            && !game.riding()
            && game.player.mode == foreplay_physics::expedition::Mode::Grounded
            && self.wardrobe.is_some())
        .then(|| {
            // The world avatar follows movement, but the view garment turns
            // with the eyes. Lean over the boots when looking down, keeping
            // the neck behind the near plane rather than showing an open seam.
            let feet = game.player.position;
            let forward = game.player.forward().with_y(0.).normalize_or_zero();
            let pitch = (-game.player.pitch).clamp(0., std::f32::consts::FRAC_PI_2);
            let lean = forward * (0.32 * pitch.sin());
            let facing = Quat::from_rotation_y(game.yaw - game.player.yaw);
            let fit = Mat4::from_rotation_translation(facing, feet - lean - facing * feet);
            // The 65 mm world near plane needs an effective 260 mm body
            // clearance. The component default would slice off both sleeves.
            depth_scale(world, eye, 0.25) * fit
        })
    }

    pub(crate) fn draw_body(&self, pass: &mut RenderPass<'_>) {
        let Some(wardrobe) = self.wardrobe.as_ref().filter(|_| self.ready) else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.frame, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        // Outfit0 maps one section to the head, Outfit1 maps two. Never
        // include non-clothing sections just because their indices follow it.
        for i in wardrobe.body_sections() {
            let (id, range) = &self.parts[i];
            pass.set_bind_group(1, self.surface.get(*id), &[]);
            pass.draw_indexed(range.clone(), 0, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::showcase_draw::look_at;
    use bevy_math::proj;
    use foreplay_player::hyper::{
        Project,
        session::{CAMERA, Command},
    };
    #[test]
    fn body_view_preserves_world_rays_and_limits_depth() {
        let eye = Vec3::new(19., 1.66, -1.);
        for hfov in [65f32, 93., 113.] {
            let world = proj::perspective(hfov.to_radians(), 1., 0.065, 2250.)
                * look_at(eye, eye - Vec3::Z);
            let p = eye + Vec3::new(0.3, -0.2, -1.3);
            let ordinary = world.project_point3(p);
            let local = depth_scale(world, eye, DEFAULT_SCALE);
            let front = local.project_point3(p);
            assert!(front.truncate().distance(ordinary.truncate()) < 1e-4);
            assert!(front.z > 0. && front.z < world.project_point3(eye - Vec3::Z * 0.45).z);
            assert!(local.project_point3(eye - Vec3::Z * 0.3).z < 0.);
            assert_eq!(depth_scale(world, eye, f32::NAN), local);
            assert_eq!(depth_scale(world, eye, 2.), world);
            assert_eq!(depth_scale(world, eye, -1.), depth_scale(world, eye, 0.001));
        }
    }
    fn render(actor: &HyperActor, d: &Device, q: &Queue, shadow: bool) -> Result<Vec<u8>, String> {
        let surface = crate::hyper_draw::target(d, 512, 384);
        let depth = d.create_texture(&TextureDescriptor {
            label: None,
            size: surface.size(),
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            sample_count: 1,
            mip_level_count: 1,
            view_formats: &[],
        });
        let color = surface.create_view(&Default::default());
        let z = depth.create_view(&Default::default());
        let colors = [Some(RenderPassColorAttachment {
            view: &color,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            },
        })];
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: if shadow { &[] } else { &colors },
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &z,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if shadow {
                actor.draw_shadow(&mut pass)
            } else {
                actor.draw_body(&mut pass)
            }
        }
        q.submit([encoder.finish()]);
        crate::hyper_draw::pixels(d, q, if shadow { &depth } else { &surface })
    }
    #[test]
    #[ignore = "requires mounted Hyper and GPU"]
    fn mounted_body_view_both_profiles() -> Result<(), String> {
        let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite")
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let root = std::env::var_os("FOREPLAY_HYPER_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| archive.join("motion/native"));
        let p = Project::mount(&archive)?;
        let mut game = Campaign::open(&archive, &p, 1683, None)?;
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let d = gpu.device().ok_or("GPU")?;
        let q = gpu.queue().ok_or("GPU queue")?;
        let mut actor = HyperActor::new(d, q, TextureFormat::Rgba8Unorm, 1, &archive, &root)?;
        game.step(Command {
            buttons: CAMERA,
            ..Default::default()
        })?;
        for _ in 0..64 {
            game.step(Command {
                look: [0., -0.025],
                ..Default::default()
            })?;
        }
        let (eye, look) = game.camera(2.5);
        let feet = game.player.position;
        let world = proj::perspective(
            2. * ((game.tuning.first_fov.to_radians() * 0.5).tan() * 0.75).atan(),
            4. / 3.,
            0.065,
            2250.,
        ) * look_at(eye, look);
        let sun = proj::perspective(0.8, 4. / 3., 0.1, 10.)
            * look_at(feet + Vec3::new(1., 1.4, 3.), feet + Vec3::Y);
        let mut frames = Vec::new();
        for second in [false, true] {
            actor.set_body(second);
            actor.outfit(d, q, game.play.hero().equipped())?;
            let visible = actor
                .wardrobe
                .as_ref()
                .unwrap()
                .body_sections()
                .collect::<Vec<_>>();
            assert_eq!(
                visible,
                if second {
                    vec![0, 1, 2, 3, 6]
                } else {
                    vec![0, 1, 2, 3, 5]
                }
            );
            let clip = actor
                .body_clip(&game, world, eye)
                .ok_or("missing scaled projection")?;
            actor.prepare_player(q, clip, eye, &game, 0., 1.);
            actor.prepare_shadow(q, sun);
            let color = render(&actor, d, q, false)?;
            let occupied = color.chunks_exact(4).filter(|p| p[..3] != [0; 3]).count();
            assert!(
                occupied > 500 && occupied < 512 * 384 * 2 / 3,
                "body pixels {occupied}"
            );
            // Looking down must show an attached body, never isolated floating
            // limbs. The silhouette must meet the lower edge of the image.
            let attached = color
                .chunks_exact(4)
                .rev()
                .take(512)
                .filter(|p| p[..3] != [0; 3])
                .count();
            assert!(attached > 8, "body silhouette detached: {attached}");
            let shadow = render(&actor, d, q, true)?;
            let covered = shadow
                .chunks_exact(4)
                .filter(|p| f32::from_le_bytes((*p).try_into().unwrap()) < 1.)
                .count();
            assert!(covered > 1500);
            actor.prepare_player(q, world, eye, &game, 0., 1.);
            assert!(render(&actor, d, q, true)? == shadow);
            eprintln!(
                "profile {second}: {occupied} visible body pixels ({attached} attached), {covered} stable shadow pixels"
            );
            frames.push(color);
        }
        assert!(frames[0] != frames[1]);
        assert_eq!(game.camera(2.5), (eye, look));
        game.step(Command {
            buttons: CAMERA,
            ..Default::default()
        })?;
        assert!(actor.body_clip(&game, world, eye).is_none());
        Ok(())
    }
}
