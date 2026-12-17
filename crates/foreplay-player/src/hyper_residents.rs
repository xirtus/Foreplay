// SPDX-License-Identifier: MPL-2.0
//! Source-backed resident renderer. The local correspondence table identifies
//! the component and its parent-relative transform. Only the IR positions it.
//! Mesh data, material resources and sampled clips are shared by body type.
use super::*;
#[cfg(test)]
use foreplay_ir::IrValue;
use foreplay_ir::{IrScene, NodeId};
use foreplay_player::hyper::session::{
    Campaign,
    roam::{Steering, placements},
};
use std::collections::BTreeMap;

struct Individual {
    single: Option<String>,
    node: NodeId,
    steering: Option<Steering>,
    speech: Option<(Option<u32>, f64)>,
    weight: f32,
    body: usize,
    display: bool,
    actor: Mat4,
    phase: f64,
    palette: Buffer,
    color: BindGroup,
    depth: BindGroup,
    visible: bool,
    casts: bool,
    completed: bool,
    affinity: bool,
    turn: f32,
    last: f64,
}

pub(crate) struct Residents {
    bodies: Vec<HyperActor>,
    doe: Option<HyperActor<deer::Doe>>,
    device: Device,
    hart: Option<trail_ride::Hart>,
    treasure: Option<HyperActor<treasure::Treasure>>,
    people: Vec<Individual>,
    clock: Option<u32>,
}

fn visible(clip: Mat4, center: Vec3, radius: f32) -> bool {
    let q = clip * center.extend(1.);
    let m = radius * clip.row(0).truncate().length();
    let n = radius * clip.row(1).truncate().length();
    q.w + radius > 0.
        && q.x.abs() <= q.w + m + radius
        && q.y.abs() <= q.w + n + radius
        && q.z >= -radius
        && q.z <= q.w + radius
}

impl Residents {
    pub(crate) fn treasure_preview(&mut self, seconds: Option<f32>) {
        if let Some(chest) = &mut self.treasure {
            chest.rig.preview = seconds.filter(|t| t.is_finite());
        }
    }
    pub(crate) fn showing_treasure(&self) -> bool {
        self.treasure
            .as_ref()
            .is_some_and(|x| x.rig.preview.is_some())
    }
    pub(crate) fn treasure_transform(&self) -> Option<Mat4> {
        self.treasure.as_ref().map(|t| t.rig.model)
    }
    pub(crate) fn sun(&mut self, direction: Vec3) {
        if let Some(chest) = &mut self.treasure {
            chest.sun = direction;
        }
        if let Some(d) = &mut self.doe {
            d.sun = direction;
        }
        for body in &mut self.bodies {
            body.sun(direction)
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source_root: &Path,
        scene: &IrScene,
        overrides: &foreplay_player::asset_profile::AssetResolver,
    ) -> Result<Self, String> {
        let mut bodies = vec![];
        let mut lookup = BTreeMap::new();
        let mut people = vec![];
        for entry in placements(archive, scene)? {
            let actor = entry.actor;
            let id = entry.id;
            let body = if let Some(&i) = lookup.get(&entry.body) {
                i
            } else {
                let i = bodies.len();
                bodies.push(HyperActor::body_with_overrides(
                    d,
                    q,
                    format,
                    samples,
                    archive,
                    source_root,
                    &entry.body.to_string(),
                    overrides,
                )?);
                lookup.insert(entry.body, i);
                i
            };
            let model = &bodies[body];
            let palette = d.create_buffer(&BufferDescriptor {
                label: Some("resident palette"),
                size: (MAX * 64) as u64,
                usage: BufferUsages::COPY_DST | BufferUsages::UNIFORM,
                mapped_at_creation: false,
            });
            let bind = |camera: &Buffer| {
                d.create_bind_group(&BindGroupDescriptor {
                    label: None,
                    layout: &model.globals,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: camera.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: palette.as_entire_binding(),
                        },
                    ],
                })
            };
            let single = entry.single.map(|s| format!("single_{s}"));
            if single
                .as_ref()
                .is_some_and(|s| !entry.display || !model.rig.extra.contains_key(s))
            {
                return Err("Missing authored display motion".into());
            }
            people.push(Individual {
                single,
                node: id,
                steering: entry.steering,
                speech: None,
                weight: 0.,
                body,
                display: entry.display,
                actor,
                phase: entry.phase,
                color: bind(&model.camera),
                depth: bind(&model.shadow_camera),
                palette,
                visible: false,
                casts: false,
                completed: false,
                affinity: false,
                turn: 0.,
                last: -1.,
            });
        }
        Ok(Self {
            bodies,
            treasure: HyperActor::guide(d, q, format, samples, archive, source_root, scene)?,
            device: d.clone(),
            hart: None,
            doe: HyperActor::exhibit(d, q, format, samples, archive, source_root, scene)?,
            people,
            clock: None,
        })
    }
    /// Reset blended pose and dialogue clocks. Steering is owned by Campaign.
    pub(crate) fn reset(&mut self) {
        self.treasure_preview(None);
        self.clock = None;
        if let Some(d) = &mut self.doe {
            d.rig.age = None;
        }
        for p in &mut self.people {
            p.affinity = false;
            p.completed = false;
            p.speech = None;
            p.turn = 0.;
            p.weight = 0.;
            p.last = -1.;
        }
    }
    pub(crate) fn behavior(&mut self, game: &Campaign) {
        if self.clock.is_some_and(|t| game.tick < t) {
            self.reset()
        }
        self.clock = Some(game.tick);
        if let Some(d) = &mut self.doe {
            d.rig.age = game.play.ragdoll_age();
            if game.trail_steed().is_some() {
                self.hart.get_or_insert_with(|| trail_ride::Hart::new(&self.device, d)).sync(game);
            } else {
                self.hart = None;
            }
        }
        // A restored or peer-granted completion can change without advancing
        // the local tick. Hide both passes before frustum and palette work.
        for p in &mut self.people {
            p.completed = game.play.practice_completed(p.node);
            p.affinity = game.play.resident_affinity(p.node) == Some(true);
            if p.steering.is_some() {
                p.steering = game.resident(p.node);
            }
        }
    }
    pub(crate) fn conversation(&mut self, node: Option<NodeId>, montage: Option<u32>) {
        let time = f64::from(self.clock.unwrap_or(0)) / 120.;
        for p in &mut self.people {
            if Some(p.node) != node {
                p.speech = None;
            } else if p.speech.is_none_or(|(m, _)| m != montage) {
                p.speech = Some((montage, time));
            }
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.people.len()
    }
    pub(crate) fn visible(&self) -> usize {
        self.people.iter().filter(|p| p.visible).count()
    }
    pub(crate) fn prepare(&mut self, q: &Queue, clip: Mat4, eye: Vec3, player: Vec3, seconds: f64) {
        if let Some(d) = &mut self.doe {
            d.exhibit_frame(q, clip, eye);
            if let Some(h) = &mut self.hart { h.prepare(d, q, clip, eye); }
        }
        if let Some(chest) = &mut self.treasure {
            chest.guide_frame(q, clip, eye)
        }
        for body in &self.bodies {
            let view = view_uniform(clip, eye, body.sun);
            q.write_buffer(&body.camera, 0, bytemuck::cast_slice(&view));
        }
        let mut palette = [0.; 16 * MAX];
        for p in &mut self.people {
            if p.completed {
                p.visible = false;
                p.casts = false;
                continue;
            }
            let mut actor = p.steering.as_ref().map_or(p.actor, |a| a.matrix(p.actor));
            let feet = actor.w_axis.truncate();
            let center = feet + Vec3::Y * 0.95;
            let distance = eye.distance(center);
            p.visible = distance < 120. && visible(clip, center, 1.4);
            p.casts = distance < 34.;
            if !p.visible && !p.casts {
                continue;
            }
            let rig = &mut self.bodies[p.body].rig;
            let clip = &mut rig.clips[0];
            let time = seconds + p.phase * clip.duration;
            let Ok(local) = clip.sample_local(time, true) else {
                p.visible = false;
                p.casts = false;
                continue;
            };
            let dt = (seconds - p.last).clamp(0., 0.25) as f32;
            p.last = seconds;
            // Only an explicit montage changes the conversational pose.
            // Otherwise preserve the body-specific idle and face the speaker.
            let mut sample = None;
            let mut desired = 0.;
            if let Some(key) = &p.single {
                // SingleNode component placements play on the unshifted scene clock.
                if let Some(m) = rig.extra.get_mut(key) {
                    desired = 1.;
                    p.weight = 1.;
                    sample = m.sample_local(seconds, true).ok();
                }
            } else if let Some((montage, start)) = p.speech {
                if let Some(id) = montage
                    && let Some(m) = rig.extra.iter_mut().find_map(|(k, v)| {
                        (k.strip_prefix("montage_")?.parse::<u32>().ok()? == id).then_some(v)
                    })
                {
                    desired = 1.;
                    sample = m.sample_local((seconds - start).max(0.), true).ok();
                }
            } else if let Some(a) = &p.steering
                && (a.speed > 0. || p.weight > 0.01)
            {
                let fast = a.speed > 3.2;
                if let Some(m) = rig.extra.get_mut(if fast { "run" } else { "walk" }) {
                    desired = (a.speed * 1.5).clamp(0., 1.);
                    let t = a.travel / if fast { 5. } else { 2. };
                    sample = m.sample_local(t, true).ok();
                }
            } else if !p.display && p.steering.is_none() && (4.0..32.0).contains(&distance) {
                // Occasional weight shifts and glances, phased by instance.
                let cycle = seconds / 28. + p.phase;
                let t = cycle.fract() * 28.;
                let role = if cycle.floor() as u64 % 2 == 1 && rig.extra.contains_key("break_1") {
                    "break_1"
                } else {
                    "break_0"
                };
                if let Some(m) = rig.extra.get_mut(role)
                    && t < m.duration
                {
                    desired = (t.min(m.duration - t) * 2.5).clamp(0., 1.) as f32;
                    sample = m.sample_local(t, true).ok();
                }
            }
            p.weight += (desired - p.weight) * (dt * 8.).min(1.);
            if !p.display && p.steering.is_none() {
                // Proximity-facing is a presentation response. Preserve the
                // original translation and return to the placed yaw at distance.
                let to = (player - feet).with_y(0.);
                let forward = p.actor.x_axis.truncate().with_y(0.).normalize_or_zero();
                let limit = if p.speech.is_some() {
                    1.57
                } else if p.affinity {
                    1.15
                } else {
                    0.72
                };
                let target = if (0.1..4.).contains(&to.length()) {
                    forward
                        .cross(to)
                        .y
                        .atan2(forward.dot(to))
                        .clamp(-limit, limit)
                } else {
                    0.
                };

                p.turn += (target - p.turn) * (1. - (-dt * 8.).exp());

                actor = Mat4::from_rotation_y(p.turn) * actor;
                actor.w_axis = p.actor.w_axis;
            }
            for (i, j) in local.joints.iter().enumerate() {
                let frame = if i == 0 {
                    actor
                } else {
                    rig.world[rig.parents[i] as usize]
                };
                let pose = sample
                    .as_ref()
                    .map_or(*j, |a| blend(*j, a.joints[i], p.weight));
                rig.world[i] = frame * trs(pose);
            }
            for (dst, (id, inverse)) in palette.chunks_exact_mut(16).zip(&rig.bindings) {
                dst.copy_from_slice(&(rig.world[*id] * *inverse).to_cols_array())
            }
            q.write_buffer(
                &p.palette,
                0,
                bytemuck::cast_slice(&palette[..16 * rig.bindings.len()]),
            );
        }
    }
    pub(crate) fn prepare_shadow(&self, q: &Queue, clip: Mat4) {
        if let Some(d) = &self.doe {
            d.prepare_shadow(q, clip)
        }
        if let Some(chest) = &self.treasure {
            chest.prepare_shadow(q, clip)
        }
        for body in &self.bodies {
            body.prepare_shadow(q, clip);
        }
    }
    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>) {
        if let Some(d) = &self.doe {
            d.exhibit_draw(pass, false);
            if let Some(h) = &self.hart { h.draw(d, pass, false); }
        }
        if let Some(chest) = &self.treasure {
            chest.guide_draw(pass, false)
        }
        for p in self.people.iter().filter(|p| p.visible) {
            self.bodies[p.body].draw_with(pass, &p.color, false);
        }
    }
    pub(crate) fn draw_shadow(&self, pass: &mut RenderPass<'_>) {
        if let Some(d) = &self.doe {
            d.exhibit_draw(pass, true);
            if let Some(h) = &self.hart { h.draw(d, pass, true); }
        }
        if let Some(chest) = &self.treasure {
            chest.guide_draw(pass, true)
        }
        for p in self.people.iter().filter(|p| p.casts) {
            self.bodies[p.body].draw_with(pass, &p.depth, true);
        }
    }
}

#[test]
fn nested_capsule_transform_and_visibility() {
    assert!(visible(Mat4::IDENTITY, Vec3::Z * 0.5, 0.1));
    assert!(!visible(Mat4::IDENTITY, Vec3::X * 4., 0.1));
}

#[test]
#[ignore = "requires private Hyper mount, FOREPLAY_HYPER_ROOT and hardware GPU"]
fn mounted_roam_and_rewind() -> Result<(), String> {
    use foreplay_player::hyper::{Project, session::Command};
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let project = Project::mount(&archive)?;
    let mut game = Campaign::open(&archive, &project, project.showcase, None)?;
    let root = std::path::PathBuf::from(
        std::env::var_os("FOREPLAY_HYPER_ROOT").ok_or("set FOREPLAY_HYPER_ROOT")?,
    );
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let mut crowd = Residents::new(
        &d,
        &q,
        TextureFormat::Rgba8UnormSrgb,
        1,
        &archive,
        &root,
        &game.world.scene,
        &foreplay_player::asset_profile::AssetResolver::hyper(),
    )?;
    assert_eq!(
        crowd
            .people
            .iter()
            .filter(|p| p.display && p.phase == 0.)
            .count(),
        27
    );
    let mut singles = 0;
    for i in 0..crowd.people.len() {
        let Some(key) = crowd.people[i].single.clone() else {
            continue;
        };
        let p = &crowd.people[i];
        let pos = p.actor.w_axis.truncate();
        let body = p.body;
        let actor = p.actor;
        // Shared rig scratch retains the last prepared instance. Isolate
        // one assignment to compare actual FK against independent sampling.
        for (n, other) in crowd.people.iter_mut().enumerate() {
            other.completed = i != n
        }
        crowd.prepare(&q, Mat4::from_translation(-pos), pos, pos, 0.31);
        assert!(crowd.people[i].visible);
        let rig = &mut crowd.bodies[body].rig;
        let mut target = vec![Mat4::IDENTITY; rig.parents.len()];
        rig.extra
            .get_mut(&key)
            .unwrap()
            .sample_world(0.31, true, &mut target)
            .unwrap();
        for (a, b) in rig.world.iter().zip(&target) {
            assert!(
                a.abs_diff_eq(actor * *b, 0.0005),
                "single-node {key} differs from source"
            );
        }
        assert_eq!(crowd.people[i].weight, 1.);
        singles += 1;
    }
    eprintln!("authored display overrides {singles}");
    assert_eq!(singles, 12);
    for p in &mut crowd.people {
        p.completed = false
    }
    let moving = crowd
        .people
        .iter()
        .filter_map(|p| p.steering.as_ref().map(|a| a.position))
        .collect::<Vec<_>>();
    eprintln!(
        "showcase: {} residents, {} enabled",
        crowd.people.len(),
        moving.len()
    );
    assert!(!moving.is_empty());
    assert!(moving.iter().any(|&p| game.join_near(p, 0.).is_ok()));
    let initial_game = Campaign::open(&archive, &project, project.showcase, None)?;
    let positions = |crowd: &Residents| {
        crowd
            .people
            .iter()
            .map(|p| p.steering.map_or(p.actor.w_axis.truncate(), |s| s.position))
            .collect::<Vec<_>>()
    };
    let start = positions(&crowd);
    for _ in 0..480 {
        game.step(Command::default())?;
        if game.tick % 30 == 0 {
            crowd.behavior(&game);
            crowd.prepare(
                &q,
                Mat4::IDENTITY,
                game.player.position,
                game.player.position,
                game.tick as f64 / 120.,
            );
        }
    }
    let travelled = crowd
        .people
        .iter()
        .filter_map(|p| p.steering.as_ref())
        .map(|a| a.travel)
        .sum::<f64>();
    eprintln!("travelled {travelled:.3} m");
    assert!(travelled > 0.2);
    for (p, &initial) in crowd.people.iter().zip(&start) {
        if p.steering.is_none() {
            assert_eq!(p.actor.w_axis.truncate(), initial)
        }
    }
    crowd.behavior(&initial_game);
    assert_eq!(positions(&crowd), start);
    for body in &crowd.bodies {
        assert!(body.rig.extra.contains_key("montage_1017"));
        assert!(body.rig.extra.contains_key("walk"));
        assert!(body.rig.extra.contains_key("run"));
    }
    let practice: Vec<_> = crowd
        .people
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let meta = &game.world.scene.nodes[&p.node].properties;
            matches!(meta.get("package_id"), Some(IrValue::I64(1921))).then_some(i)
        })
        .collect();
    assert_eq!(practice.len(), 6);
    for i in practice {
        let p = &crowd.people[i];
        let pos = p.actor.w_axis.truncate();
        let node = p.node;
        let clip = Mat4::from_translation(-pos);
        crowd.prepare(&q, clip, pos, pos, 0.);
        assert!(crowd.people[i].visible && crowd.people[i].casts);
        game.shared_pickup(node, true)?;
        crowd.behavior(&game);
        crowd.prepare(&q, clip, pos, pos, 0.);
        assert!(game.play.practice_completed(node));
        assert!(!crowd.people[i].visible && !crowd.people[i].casts);
    }
    Ok(())
}
