// SPDX-License-Identifier: MPL-2.0
//! Local feedback. Mirrors BP_Outliner_HandleOverlap, BP_Example_Trigger's
//! FlipFlop, BP_Example_Scene_Depth and BP_Symbol's local Z and yaw tracks.
use super::*;
use crate::hyper::{basis, bounded, read_matrix};
use bevy_math::Mat4;
use serde::Deserialize;

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Control {
    handle: i64,
    target: i64,
    color: Option<[f32; 3]>,
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Symbol {
    actor: i64,
    height: f32,
    rise: f32,
    turn: f32,
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Sprite {
    actor: i64,
    offset: [f32; 3],
    color: [f32; 3],
}
type Key = [f32; 5];
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Data {
    controls: [Control; 4],
    sprites: [Sprite; 3],
    animated: [Symbol; 10],
    width: f32,
    rise: [Key; 3],
    turn: [Key; 2],
}
fn sample(curve: &[Key], seconds: f64) -> f32 {
    let t = seconds.rem_euclid(curve.last().unwrap()[1] as f64) as f32;
    let i = curve
        .partition_point(|k| k[1] < t)
        .clamp(1, curve.len() - 1);
    let [mode, from, v, _, leave] = curve[i - 1];
    let [_, to, w, arrive, _] = curve[i];
    let dt = to - from;
    let u = ((t - from) / dt).clamp(0., 1.);
    if mode == 0. {
        v + u * (w - v)
    } else {
        v + (w - v) * (u * u * (3. - 2. * u))
            + dt * (leave * u * (1. - u) * (1. - u) - arrive * u * u * (1. - u))
    }
}
#[derive(Debug)]
struct Stand {
    center: Vec3,
    radius: f32,
    target: Vec3,
    asset: Option<(usize, [f32; 3])>,
}
#[derive(Debug)]
pub(super) struct Outliner {
    data: Data,
    stands: Vec<Stand>,
    cards: Vec<(Mat4, [f32; 3])>,
    symbols: Vec<(usize, usize, Mat4)>,
    pub(super) state: u8,
}
impl Outliner {
    pub(super) fn load(
        dir: &Path,
        world: &World,
        parts: &[Placement],
    ) -> Result<Option<Self>, String> {
        let f = dir.join("motion/outliner.json");
        if !f.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        if f.is_symlink() {
            return Err("Invalid outliner mount".into());
        }
        let data: Data =
            serde_json::from_slice(&bounded(&f, 32 << 10)?).map_err(|e| e.to_string())?;
        let find = |i| {
            world.scene.nodes.iter().find(|(_, n)| {
                matches!(n.properties.get("package_id"), Some(IrValue::I64(5634)))
                    && matches!(n.properties.get("export_id"),Some(IrValue::I64(id)) if *id==i)
            })
        };
        if find(51).is_none() {
            return Ok(None);
        }
        let actor = |i| {
            let (&id, n) = find(i).ok_or("Missing outliner actor")?;
            let model =
                basis() * read_matrix(n.properties.get("world_cm").ok_or("Bad outliner actor")?)?;
            Ok::<_, String>((id, model))
        };
        if !(0.1..=4.).contains(&data.width)
            || [&data.rise[..], &data.turn[..]].iter().any(|keys| {
                keys.iter()
                    .flatten()
                    .any(|x| !x.is_finite() || x.abs() > 720.)
                    || keys[0][1] < 0.
                    || keys
                        .windows(2)
                        .any(|k| k[0][1] >= k[1][1] || !matches!(k[0][0], 0. | 2.))
            })
        {
            return Err("Invalid symbol channel".into());
        }
        let mut stands = Vec::new();
        for (i, row) in data.controls.iter().enumerate() {
            if row.handle != 51 + i as i64
                || row.target != [39, 40, 41, 38][i]
                || row.color.is_some() != (i < 3)
            {
                return Err("Invalid color binding".into());
            }
            let (_, handle) = actor(row.handle)?;
            let (id, model) = actor(row.target)?;
            let asset = if let Some(rgb) = row.color {
                if rgb.iter().any(|x| !(0.0..=20.).contains(x)) {
                    return Err("Invalid outline tint".into());
                }
                Some((
                    parts
                        .iter()
                        .position(|p| p.owner == id)
                        .ok_or("Missing outline mesh")?,
                    rgb,
                ))
            } else {
                None
            };
            // TriggerSphere has no serialized radius override. Apply the
            // local 40 cm default with the full child attachment scale.
            let radius = 40. * handle.x_axis.truncate().length();
            if !(0.01..=1.).contains(&radius) {
                return Err("Invalid overlap size".into());
            }
            stands.push(Stand {
                center: handle.w_axis.truncate(),
                radius,
                asset,
                target: model.w_axis.truncate(),
            });
        }
        let mut cards = vec![];
        for (i, s) in data.sprites.iter().enumerate() {
            if s.actor != [43, 43, 44][i]
                || s.offset.iter().any(|v| !v.is_finite() || v.abs() > 1000.)
                || s.color.iter().any(|v| !(0.0..=20.).contains(v))
            {
                return Err("Invalid sprite".into());
            }
            let (_, m) = actor(s.actor)?;
            cards.push((m * Mat4::from_translation(s.offset.into()), s.color));
        }
        let mut symbols = vec![];
        for (i, s) in data.animated.iter().enumerate() {
            if s.actor != 60 + i as i64
                || !(0.0..=200.).contains(&s.height)
                || !(0.0..=10.).contains(&s.turn)
                || !(0.0..=10.).contains(&s.rise)
            {
                return Err("Invalid gallery binding".into());
            }
            let (id, _) = actor(s.actor)?;
            if let Some((idx, p)) = parts.iter().enumerate().find(|(_, p)| p.owner == id)
                && !p.collision
                && dir
                    .join("scene/meshes")
                    .join(format!("{}.fpm", p.mesh))
                    .is_file()
            {
                symbols.push((i, idx, p.matrix));
            }
        }
        Ok(Some(Self {
            data,
            stands,
            cards,
            symbols,
            state: 0,
        }))
    }
    pub(super) fn tick(&mut self, feet: Vec3, crouch: bool) {
        let mut near = 0u8;
        for (i, s) in self.stands.iter().enumerate() {
            let top = if crouch { 1.10 } else { 1.80 };
            let axis = feet + Vec3::Y * (s.center.y - feet.y).clamp(RADIUS, top - RADIUS);
            if axis.distance_squared(s.center) <= (RADIUS + s.radius).powi(2) {
                near |= 1 << i
            }
        }
        let rising = near & !(self.state >> 4);
        self.state = ((self.state ^ rising) & 15) | (near << 4);
    }
}
impl Campaign {
    /// Static and attached paper sprites including local XZ plane and stencil tint.
    pub fn outline_sprites(&self) -> impl Iterator<Item = (Mat4, [f32; 3])> + '_ {
        self.outliner.iter().flat_map(|o| o.cards.iter().copied())
    }
    /// Physical handle center, linked exhibit center, toggle state.
    pub fn outline_controls(&self) -> impl Iterator<Item = (Vec3, Vec3, bool)> + '_ {
        self.outliner.iter().flat_map(|o| {
            o.stands
                .iter()
                .enumerate()
                .map(|(i, s)| (s.center, s.target, o.state & (1 << i) != 0))
        })
    }
    /// Active placement indices and linear tints in authored stencil order.
    pub fn outlines(&self) -> impl Iterator<Item = (usize, [f32; 3])> + '_ {
        self.outliner.iter().flat_map(|o| {
            o.stands
                .iter()
                .enumerate()
                .rev()
                .filter_map(|(i, s)| s.asset.filter(|_| o.state & (1 << i) != 0))
        })
    }
    /// Depth testing and pixel width of the outline pass.
    pub fn outline_style(&self) -> (bool, f32) {
        self.outliner
            .as_ref()
            .map_or((true, 0.), |o| (o.state & 8 == 0, o.data.width))
    }
    /// Placement updates for the gallery's supported, non-colliding symbols.
    pub fn symbol_motion(&self) -> impl Iterator<Item = (usize, Mat4)> + '_ {
        let t = self.tick as f64 / 120.;
        self.outliner.iter().flat_map(move |o| {
            o.symbols.iter().map(move |&(row, i, m)| {
                let cfg = &o.data.animated[row];
                let z = cfg.height * sample(&o.data.rise, t * cfg.rise as f64);
                let yaw = sample(&o.data.turn, t * cfg.turn as f64).to_radians();
                (
                    i,
                    m * Mat4::from_translation(Vec3::Z * z) * Mat4::from_rotation_z(yaw),
                )
            })
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "needs local project"]
    fn mounted_outline_switches() -> Result<(), String> {
        let root =
            PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing project")?);
        let project = Project::mount(&root)?;
        let mut game = Campaign::open(&root, &project, project.showcase, Some("5634"))?;
        let controls: Vec<_> = game.outline_controls().collect();
        assert_eq!(controls.len(), 4);
        let cards = game.outline_sprites().collect::<Vec<_>>();
        assert_eq!(cards.len(), 3);
        assert!((cards[0].0.w_axis.distance(cards[1].0.w_axis) - 2.5).abs() < 0.001);
        let start = game.symbol_motion().collect::<Vec<_>>();
        for (idx, (p, target, _)) in controls.into_iter().enumerate() {
            let mut walk = vec![];
            for j in 0..72 {
                let (s, d) = (j as f32 * std::f32::consts::TAU / 72.).sin_cos();
                let dest = p + Vec3::new(s, 0., d) * 0.5;
                let h = game.floor.floor(dest.x, dest.z, p.y - 0.7);
                let feet = dest.with_y(h);
                if (h - p.y).abs() < 1.7 && !game.floor.blocked(feet, RADIUS) {
                    walk.push(feet)
                }
            }
            eprintln!(
                "{idx} handle {p:?} target {target:?} clear {}/{}, first {:?}",
                walk.len(),
                72,
                walk.first()
            );
            let feet = walk[0];
            let gallery = game.outliner.as_mut().unwrap();
            for _ in 0..120 {
                gallery.tick(feet, false)
            }
            assert_eq!(gallery.state & 15, (1 << (idx + 1)) - 1);
            gallery.tick(feet + Vec3::X * 5., false);
        }
        assert_eq!(game.outlines().count(), 3);
        assert_eq!(game.outline_style(), (false, 0.75));
        for _ in 0..120 {
            game.step(Command::default())?
        }
        let changed = game
            .symbol_motion()
            .zip(&start)
            .filter(|(a, b)| a != *b)
            .count();
        eprintln!("symbol placements {} moving {changed}", start.len());
        assert_eq!(changed + 1, start.len());
        let slot = foreplay_platform::save_slot::SaveSlot::in_directory(
            std::env::temp_dir().join(format!("fp-switch-{}", std::process::id())),
            "outlines",
        )
        .unwrap();
        game.save_to(&slot, None)?;
        let (restored, backup) = game.load(&slot)?;
        assert!(!backup);
        assert_eq!(
            restored.outlines().collect::<Vec<_>>(),
            game.outlines().collect::<Vec<_>>()
        );
        assert_eq!(restored.outline_style(), game.outline_style());
        assert_eq!(
            restored.symbol_motion().collect::<Vec<_>>(),
            game.symbol_motion().collect::<Vec<_>>()
        );
        Ok(())
    }
}
