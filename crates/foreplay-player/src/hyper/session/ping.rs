// SPDX-License-Identifier: MPL-2.0
//! LI_Ping. Mirrors BP_FollowSpline's USplineComponent and the open-curve
//! GetLocationAtDistanceAlongSpline branch inherited by BP_Moving_Target_Ping.
//! Both the world origin and the moving component's offset come from live IR.
use super::*;
use crate::hyper::{basis, bounded, read_matrix};
use bevy_math::Mat4;
use serde::Deserialize;
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Data {
    marker: i64,
    spline: i64,
    keys: Vec<[[f32; 3]; 2]>,
    rate: f64,
    radius: f32,
    ttl: u32,
    start: f32,
    reach: f32,
    hold: u32,
    labels: [String; 5],
}
#[derive(Debug)]
pub(super) struct Survey {
    data: Data,
    path: Option<PathData>,
}
#[derive(Debug)]
struct PathData {
    index: usize,
    model: Mat4,
    source: Vec3,
    root: Mat4,
    arc: Vec<f32>,
    offset: Vec3,
}
const SAMPLES: usize = 32;
fn curve(keys: &[[[f32; 3]; 2]], t: f32) -> Vec3 {
    let i = (t as usize).min(keys.len() - 2);
    let u = (t - i as f32).clamp(0., 1.);
    let [a, m] = keys[i].map(Vec3::from_array);
    let [b, n] = keys[i + 1].map(Vec3::from_array);
    a + (b - a) * (u * u * (3. - 2. * u)) + m * (u * (1. - u) * (1. - u)) - n * (u * u * (1. - u))
}
impl Survey {
    pub fn load(dir: &Path, world: &World, parts: &[Placement]) -> Result<Option<Self>, String> {
        let f = dir.join("motion/ping.json");
        if !f.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        if f.is_symlink() {
            return Err("Invalid survey mount".into());
        }
        let data: Data =
            serde_json::from_slice(&bounded(&f, 32 << 10)?).map_err(|e| e.to_string())?;
        if data.marker != 36
            || data.spline != 29
            || !(2..=96).contains(&data.keys.len())
            || data
                .keys
                .iter()
                .flatten()
                .flatten()
                .any(|v| !v.is_finite() || v.abs() > 50000.)
            || !(0.001..=1.).contains(&data.rate)
            || !(0.1..=3.).contains(&data.radius)
            || data.ttl != 600
            || data.hold != 24
            || data.start != 1.
            || data.reach != 1000.
            || data
                .labels
                .iter()
                .any(|s| s.is_empty() || s.len() > 48 || s.chars().any(char::is_control))
        {
            return Err("Invalid survey data".into());
        }
        let find = |i| {
            world.scene.nodes.iter().find(|(_, n)| {
                matches!(n.properties.get("package_id"), Some(IrValue::I64(5650)))
                    && matches!(n.properties.get("export_id"),Some(IrValue::I64(id)) if *id==i)
            })
        };
        let path = if let Some((&id, node)) = find(data.marker) {
            let (_, route) = find(data.spline).ok_or("Missing survey spline")?;
            let root =
                basis() * read_matrix(route.properties.get("world_cm").ok_or("Bad survey path")?)?;
            let source = (basis()
                * read_matrix(node.properties.get("world_cm").ok_or("Bad survey actor")?)?)
            .w_axis
            .truncate();
            let (index, p) = parts
                .iter()
                .enumerate()
                .find(|(_, p)| p.owner == id)
                .ok_or("Missing survey component")?;
            let mut arc = vec![0.];
            let mut prev = curve(&data.keys, 0.);
            for j in 1..=(data.keys.len() - 1) * SAMPLES {
                let cur = curve(&data.keys, j as f32 / SAMPLES as f32);
                let len = arc[j - 1] + prev.distance(cur);
                if !len.is_finite()
                    || len <= arc[j - 1]
                    || root.transform_point3(cur).distance(source) > 50.
                {
                    return Err("Invalid survey path".into());
                }
                arc.push(len);
                prev = cur;
            }
            Some(PathData {
                index,
                root,
                source,
                arc,
                model: p.matrix,
                offset: Vec3::ZERO,
            })
        } else {
            None
        };
        Ok(Some(Self { data, path }))
    }
    pub fn part(&self) -> Option<usize> {
        Some(self.path.as_ref()?.index)
    }
    pub fn sync(&mut self, tick: u32, floor: &mut Ground) {
        let Some(p) = &mut self.path else { return };
        // UE's spline distance is measured in local component space, then
        // the complete component transform supplies non-uniform actor scale.
        let s = (tick as f64 / 120. * self.data.rate).sin();
        let goal = (0.5 + 0.5 * s) as f32 * p.arc.last().unwrap();
        let hi = p
            .arc
            .partition_point(|&x| x < goal)
            .clamp(1, p.arc.len() - 1);
        let frac = (goal - p.arc[hi - 1]) / (p.arc[hi] - p.arc[hi - 1]);
        let t = ((hi - 1) as f32 + frac) / SAMPLES as f32;
        p.offset = p.root.transform_point3(curve(&self.data.keys, t)) - p.source;
        floor.shift_marker(p.offset);
    }
}
impl Campaign {
    /// Current campaign-time matrix of the LI_Ping moving exhibit.
    pub fn ping_target(&self) -> Option<(usize, Mat4)> {
        let p = self.survey.as_ref()?.path.as_ref()?;
        Some((p.index, Mat4::from_translation(p.offset) * p.model))
    }
    /// Stationary survey wall, authored arrival 5650. Intended for gallery cameras.
    pub fn ping_wall(&self) -> Option<Vec3> {
        let n = self.world.scene.nodes.values().find(|n| {
            matches!(n.properties.get("package_id"), Some(IrValue::I64(5650)))
                && matches!(n.properties.get("export_id"), Some(IrValue::I64(195)))
        })?;
        Some(
            (basis() * read_matrix(n.properties.get("world_cm")?).ok()?)
                .w_axis
                .truncate(),
        )
    }
    /// Position of the survey marker's attachment root in world metres.
    pub fn ping_focus(&self) -> Option<Vec3> {
        let p = self.survey.as_ref()?.path.as_ref()?;
        Some(p.source + p.offset)
    }
    /// Menu categories validated against the installed local table.
    pub fn ping_labels(&self) -> Option<&[String; 5]> {
        Some(&self.survey.as_ref()?.data.labels)
    }
    /// Query the active camera ray. Return the first occupied point, and
    /// whether it belongs to the moving exhibit. No hit means no ping.
    pub fn ping_trace(&self, eye: Vec3, look: Vec3) -> Option<(Vec3, bool)> {
        let cfg = &self.survey.as_ref()?.data;
        let dir = (look - eye).try_normalize()?;
        if !eye.is_finite() || !dir.is_finite() || eye.abs().max_element() > 100000. {
            return None;
        }
        let mobile = self.ping_focus().and_then(|p| {
            let delta = p - eye;
            let along = delta.dot(dir);
            let d = cfg.radius.powi(2) - (delta - dir * along).length_squared();
            (d >= 0. && along >= cfg.start && along <= cfg.reach).then(|| (along - d.sqrt(), p))
        });
        let mut distance = cfg.start;
        let mut prev = distance;
        while distance <= cfg.reach {
            let p = eye + dir * distance;
            if let Some((t, center)) = mobile
                && t <= distance
            {
                return Some((center, true));
            }
            if self.floor.obstructed(p) {
                if let Some(center) = self.ping_focus()
                    && center.distance(p) <= cfg.radius + 0.25
                {
                    return Some((center, true));
                }
                for _ in 0..6 {
                    let mid = (distance + prev) * 0.5;
                    if self.floor.obstructed(eye + dir * mid) {
                        distance = mid
                    } else {
                        prev = mid
                    }
                }
                return Some((eye + dir * distance, false));
            }
            prev = distance;
            distance += 0.10;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "needs local Hyper mount"]
    fn mounted_survey_curve_and_trace() -> Result<(), String> {
        let root =
            PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let project = Project::mount(&root)?;
        let mut c = Campaign::open(&root, &project, project.showcase, Some("5650"))?;
        let origin = c.ping_focus().ok_or("No survey target")?;
        let start = c.ping_target().unwrap();
        let eye = c.player.position + Vec3::Y * 1.55;
        assert_eq!(c.ping_trace(eye, origin), Some((origin, true)));
        let wall = c.ping_wall().unwrap();
        let fixed = c.ping_trace(eye, wall).unwrap();
        eprintln!("marker {origin:?} wall {wall:?} fixed hit {fixed:?}");
        assert!(!fixed.1 && fixed.0.distance(wall) < 1.);
        assert_eq!(c.ping_labels().unwrap().len(), 5);
        assert!(c.ping_trace(eye, eye).is_none());
        let mut hits = 0;
        for i in 0..16 {
            let (s, d) = (i as f32 * std::f32::consts::FRAC_PI_8).sin_cos();
            if c.ping_trace(origin + Vec3::new(s, 0., d) * 4., origin) == Some((origin, true)) {
                hits += 1
            }
        }
        assert!(hits > 0);
        for _ in 0..600 {
            c.step(Default::default())?
        }
        let shift = c.ping_focus().unwrap() - origin;
        assert!(shift.length() > 1.);
        assert!(
            (c.ping_target().unwrap().1.w_axis.truncate() - start.1.w_axis.truncate() - shift)
                .length()
                < 0.0001
        );
        let slot = foreplay_platform::save_slot::SaveSlot::in_directory(
            std::env::temp_dir().join(format!("fp-ping-{}", std::process::id())),
            "mark",
        )
        .unwrap();
        c.save_to(&slot, None)?;
        let (restored, backup) = c.load(&slot)?;
        assert!(!backup);
        assert_eq!(c.ping_target(), restored.ping_target());
        assert_eq!(
            c.ping_trace(eye, c.ping_focus().unwrap()),
            restored.ping_trace(eye, c.ping_focus().unwrap())
        );
        let replay = c.verify_replay(&c.export_replay()?)?;
        assert_eq!(replay.ping_target(), c.ping_target());
        Ok(())
    }
}
