//! Collision-tested motion, footstep synthesis and visibility for the island benchmark.
use super::{
    FIXED_DT_120HZ, fnv1a_f32, fnv1a_u64, fnv1a_vec3, has_group, prop_f32, prop_vec3,
    prop_vec3_array,
};
use bevy_math::{Vec2, Vec3};
use foreplay_audio::physical_metasound::{ModalResonatorBank, SurfaceMaterialModalPreset};
use foreplay_ir::{IrScene, NodeId};
use foreplay_physics::PhysicsWorldState;

#[derive(Clone, Debug)]
struct Torch {
    origin: Vec3,
    energy: f32,
    range: f32,
}

/// An opt-in looping route attached to a hero with a `temple_route` property.
#[derive(Clone, Debug)]
pub struct TempleWalk {
    pub hero: NodeId,
    pub position: Vec3,
    pub illumination: f32,
    pub wood_steps: u64,
    pub stone_steps: u64,
    pub audio_block: [f32; 400],
    route: Vec<Vec3>,
    next: usize,
    speed: f32,
    torches: Vec<Torch>,
    timber: Vec<(Vec3, Vec3)>,
    stride: f32,
    input: Option<Vec2>,
    drive: f32,
    impact: f32,
    audio: ModalResonatorBank,
}

impl TempleWalk {
    pub(super) fn hydrate(scene: &IrScene) -> Option<Self> {
        let (&hero, node) = scene
            .nodes
            .iter()
            .find(|(_, n)| has_group(n, "hero") && n.properties.contains_key("temple_route"))?;
        let route = prop_vec3_array(node, "temple_route");
        if route.is_empty() {
            return None;
        }
        let mut timber = Vec::new();
        let mut torches = Vec::new();
        for n in scene.nodes.values() {
            let Some(origin) = prop_vec3(n, "position") else {
                continue;
            };
            if has_group(n, "torch") {
                torches.push(Torch {
                    origin,
                    energy: prop_f32(n, "light_energy").unwrap_or(1.0).max(0.0),
                    range: prop_f32(n, "omni_range").unwrap_or(10.0).max(0.1),
                });
            }
            if has_group(n, "timber")
                && let Some(size) = prop_vec3(n, "size")
            {
                let half = (size * prop_vec3(n, "scale").unwrap_or(Vec3::ONE)).abs() * 0.5;
                timber.push((origin - half, origin + half));
            }
        }
        Some(Self {
            hero,
            position: prop_vec3(node, "position")?,
            illumination: 0.0,
            wood_steps: 0,
            stone_steps: 0,
            audio_block: [0.0; 400],
            route,
            next: 0,
            speed: prop_f32(node, "walk_speed_mps")
                .unwrap_or(2.0)
                .clamp(0.1, 6.0),
            torches,
            timber,
            stride: 0.0,
            input: None,
            drive: 0.0,
            impact: 0.0,
            audio: ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::HollowWood),
        })
    }

    /// Override the route with a world-space X/Z stick, or resume with None.
    /// A released stick leaves the hero standing. Both modes use the same
    /// collision, surface selection and acoustic model.
    pub fn set_input(&mut self, stick: Option<Vec2>) {
        self.input = stick.map(|v| {
            if v.is_finite() {
                v.clamp_length_max(1.0)
            } else {
                Vec2::ZERO
            }
        });
    }

    pub(super) fn step(&mut self, physics: &PhysicsWorldState, tick: u64) -> Vec3 {
        let prev = self.position;
        let delta = match self.input {
            Some(v) => Vec3::new(v.x, 0.0, v.y) * self.speed * FIXED_DT_120HZ,
            None => (self.route[self.next] - prev) * Vec3::new(1.0, 0.0, 1.0),
        };
        let candidate = prev + delta.clamp_length_max(self.speed * FIXED_DT_120HZ);
        let eye = prev + Vec3::Y;
        if physics.ray_cast_3d(eye, candidate + Vec3::Y, 1).is_none()
            && let Some(ground) =
                physics.ray_cast_3d(candidate + Vec3::Y * 0.4, candidate - Vec3::Y * 0.4, 1)
        {
            self.position = ground.point;
            self.stride += prev.distance(self.position);
            if self.input.is_none() && delta.length() <= self.speed * FIXED_DT_120HZ {
                self.next = (self.next + 1) % self.route.len();
            }
        }
        self.drive = (prev.distance(self.position) / (self.speed * FIXED_DT_120HZ)).min(1.0);
        self.impact *= 0.90;
        if self.stride >= 0.85 {
            self.stride -= 0.85;
            self.impact = 1.0;
            let wood = self.timber.iter().any(|(min, max)| {
                self.position.cmpge(*min).all()
                    && self.position.cmple(*max + Vec3::splat(0.001)).all()
            });
            let preset = if wood {
                self.wood_steps += 1;
                SurfaceMaterialModalPreset::HollowWood
            } else {
                self.stone_steps += 1;
                SurfaceMaterialModalPreset::WetConcrete
            };
            if self.audio.preset() != preset {
                self.audio.set_preset(preset);
            }
            self.audio.trigger_impact(0.7, 1.0);
        }
        self.audio.process_block(&mut self.audio_block);
        let probe = self.position + Vec3::Y * 1.4;
        self.illumination = 0.0;
        for (i, torch) in self.torches.iter().enumerate() {
            let d = probe.distance(torch.origin);
            if d >= torch.range || physics.ray_cast_3d(probe, torch.origin, 1).is_some() {
                continue;
            }
            let flicker = 1.0 + 0.14 * (tick as f32 * 0.17 + i as f32 * 2.4).sin();
            self.illumination +=
                torch.energy * flicker * (1.0 - d / torch.range).powi(2) / (1.0 + d * d);
        }
        (self.position - prev) / FIXED_DT_120HZ
    }

    pub(super) fn hash_into(&self, hash: &mut u64) {
        fnv1a_vec3(hash, self.position);
        fnv1a_f32(hash, self.illumination);
        fnv1a_u64(hash, self.wood_steps);
        fnv1a_u64(hash, self.stone_steps);
        fnv1a_u64(hash, self.next as u64);
        for sample in self.audio_block {
            fnv1a_f32(hash, sample);
        }
    }
}

impl super::HydratedGameSession {
    /// Exact 32-byte GPU control block for the current simulation tick.
    /// The camera has a fixed orbit radius about the hero's position.
    pub fn temple_frame(
        &self,
        width: u32,
        height: u32,
        yaw: f32,
    ) -> Option<foreplay_render::temple_gpu::TempleFrame> {
        let walk = self.temple_walk.as_ref()?;
        Some(foreplay_render::temple_gpu::TempleFrame {
            width,
            height,
            time: self.frame_count as f32 / 120.0,
            yaw: yaw.clamp(-0.45, 0.45),
            hero_x: walk.position.x,
            hero_z: walk.position.z - 24.0,
            drive: walk.drive,
            impact: walk.impact,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::hydration::HydratedGameSession;
    const SCENE: &str =
        include_str!("../../../../templates/coastal-temple-island/coastal_temple_island.fscn");

    #[test]
    fn manual_input_stops_at_the_pier_edge_and_rejoins_route() {
        use bevy_math::Vec2;
        let mut session = HydratedGameSession::from_fscn_str(SCENE).unwrap();
        session
            .temple_walk
            .as_mut()
            .unwrap()
            .set_input(Some(Vec2::X));
        session.run_headless_ticks(120);
        let edge = session.temple_frame(17, 19, 1.0).unwrap();
        assert!((1.97..=2.0).contains(&edge.hero_x));
        assert_eq!((edge.hero_z, edge.drive, edge.yaw), (0.0, 0.0, 0.45));
        session
            .temple_walk
            .as_mut()
            .unwrap()
            .set_input(Some(Vec2::ZERO));
        session.run_headless_ticks(10);
        assert_eq!(
            session.temple_frame(17, 19, 0.0).unwrap().hero_x,
            edge.hero_x
        );
        session.temple_walk.as_mut().unwrap().set_input(None);
        session.run_headless_ticks(120);
        let back = session.temple_frame(17, 19, 0.0).unwrap();
        assert!(back.hero_z < -2.9 && back.drive > 0.99 && back.impact > 0.0);
    }
    #[test]
    fn coastal_temple_obstruction_stops_walker() {
        use bevy_math::Vec3;
        let mut session = HydratedGameSession::from_fscn_str(SCENE).unwrap();
        session
            .physics_world
            .add_static_aabb(Vec3::new(-1.0, 2.0, 22.0), Vec3::new(1.0, 4.0, 23.0));
        session.run_headless_ticks(120);
        let walk = session.temple_walk.as_ref().unwrap();
        assert!((23.0..23.03).contains(&walk.position.z));
        assert_eq!(walk.wood_steps, 1);
    }

    #[test]
    fn coastal_temple_route() {
        let mut session = HydratedGameSession::from_fscn_str(SCENE).unwrap();
        let mut replay = session.clone();
        let mut peak = 0.0_f32;
        let mut high = 0.0_f32;
        let mut low = f32::MAX;
        for _ in 0..1440 {
            session.step_120hz();
            let walk = session.temple_walk.as_ref().unwrap();
            assert_eq!(walk.torches.len(), 16);
            assert!((walk.position.y - 2.0).abs() < 0.001);
            assert_eq!(
                walk.position.to_array(),
                session.combatants[&walk.hero].position
            );
            for sample in walk.audio_block {
                assert!(sample.is_finite());
                peak = peak.max(sample.abs());
            }
            high = high.max(walk.illumination);
            low = low.min(walk.illumination);
        }
        let walk = session.temple_walk.as_ref().unwrap();
        println!(
            "position={:?}, wood={}, stone={}, audio peak={peak}, light={low}..{high}",
            walk.position, walk.wood_steps, walk.stone_steps
        );
        assert!(walk.position.z < -10.9 && walk.position.x > 0.8);
        assert!(walk.wood_steps > 0 && walk.stone_steps > 0 && peak > 0.0 && high > low);
        assert_eq!(session.telemetry_receipt(), replay.run_headless_ticks(1440));
    }
}
