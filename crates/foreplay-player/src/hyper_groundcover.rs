// SPDX-License-Identifier: MPL-2.0
//! Mirrors PCG_GDS_IslandGroundcover (PCG_GDS_IslandGroundcover.uasset):
//! exhibit difference, altitude filters and weighted mesh selector. The
//! original sparse ISMs remain intact. Only Golden's supplemental close
//! sprays use the soft-species subset. Fine meadow blades remain substrate.
use super::{CELL, Cell, Vec2, Vec3, fraction, scramble};
use std::{io::Read, path::Path};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    version: u32,
    seed: u32,
    minimum: f32,
    inland: f32,
    margin: f32,
    scale_min: f32,
    bands: [Vec<[u32; 2]>; 2],
    boxes: Vec<[f32; 5]>,
}

#[derive(Clone, Copy)]
struct Plot {
    center: Vec2,
    axis: Vec2,
    radius: Vec2,
}
impl Plot {
    fn contains(self, p: Vec2) -> bool {
        let d = p - self.center;
        d.dot(self.axis).abs() <= self.radius.x && d.perp_dot(self.axis).abs() <= self.radius.y
    }
    fn near(self, p: Vec2) -> bool {
        // Conservative square, circumscribing our tile under every rotation.
        let extra = CELL * std::f32::consts::FRAC_1_SQRT_2;
        Self {
            radius: self.radius + Vec2::splat(extra),
            ..self
        }
        .contains(p)
    }
}

pub(super) struct Profile {
    recipe: Recipe,
    lots: Vec<Plot>,
    totals: [u32; 2],
}
pub(super) struct Tile<'a> {
    profile: &'a Profile,
    lots: Vec<Plot>,
}
impl Profile {
    pub(super) fn load(dir: &Path, map: u32) -> Result<Option<Self>, String> {
        if map != 9446 {
            return Ok(None);
        }
        let path = dir.join("groundcover.json");
        let file = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("Island PCG: {e}")),
        };
        let mut bytes = vec![];
        file.take(16385)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > 16384 {
            return Err("Oversized island PCG recipe".into());
        }
        let r: Recipe = serde_json::from_slice(&bytes).map_err(|e| format!("Island PCG: {e}"))?;
        Self::new(r).map(Some)
    }
    fn new(r: Recipe) -> Result<Self, String> {
        if r.version != 1
            || !(0.0..12.).contains(&r.minimum)
            || r.inland <= r.minimum
            || r.inland > 50.
            || !(0.1..=1.).contains(&r.scale_min)
            || !(0.0..=20.).contains(&r.margin)
            || r.boxes.len() != 55
        {
            return Err("Invalid PCG branch or footprint count".into());
        }
        let mut totals = [0; 2];
        for (i, choices) in r.bands.iter().enumerate() {
            let allowed: &[u32] = if i == 0 {
                &[7209, 7202, 7201]
            } else {
                &[7208, 7196, 7203, 7202]
            };
            if choices.len() != allowed.len()
                || choices
                    .iter()
                    .zip(allowed)
                    .any(|([mesh, w], id)| mesh != id || !(1..=100).contains(w))
            {
                return Err("Invalid PCG species or weight".into());
            }
            totals[i] = choices.iter().map(|e| e[1]).sum();
        }
        let mut lots = Vec::with_capacity(r.boxes.len());
        for &[x, z, yaw, u, v] in &r.boxes {
            if x.abs() > 2000.
                || z.abs() > 2000.
                || yaw.abs() > 7.
                || !(0.1..=200.).contains(&u)
                || !(0.1..=200.).contains(&v)
            {
                return Err("Invalid PCG exhibit footprint".into());
            }
            let (sin, cos) = yaw.sin_cos();
            lots.push(Plot {
                center: Vec2::new(x, z),
                axis: Vec2::new(sin, -cos),
                radius: Vec2::new(u, v) + Vec2::splat(r.margin),
            });
        }
        Ok(Self {
            recipe: r,
            lots,
            totals,
        })
    }
    pub(super) fn tile(&self, (x, z): Cell) -> Tile<'_> {
        let middle = Vec2::new(x as f32 + 0.5, z as f32 + 0.5) * CELL;
        Tile {
            profile: self,
            lots: self
                .lots
                .iter()
                .copied()
                .filter(|lot| lot.near(middle))
                .collect(),
        }
    }
}
impl Tile<'_> {
    pub(super) fn spray(&self, p: Vec3, seed: u32) -> Option<(usize, f32)> {
        let r = &self.profile.recipe;
        if p.y < r.minimum || self.lots.iter().any(|b| b.contains(Vec2::new(p.x, p.z))) {
            return None;
        }
        let i = usize::from(p.y >= r.inland);
        let mut ticket = scramble(seed ^ r.seed) % self.profile.totals[i];
        for &[mesh, w] in &r.bands[i] {
            if ticket < w {
                let (form, height) = match mesh {
                    7202 => (3, 0.8),
                    7196 => (4, 0.72),
                    7203 => (5, 0.94),
                    7208 | 7209 => (6, 0.95),
                    7201 => (7, 0.86),
                    _ => unreachable!("validated species"),
                };
                return Some((
                    form,
                    height * (r.scale_min + (1. - r.scale_min) * fraction(seed ^ r.seed ^ 0x5631)),
                ));
            }
            ticket -= w;
        }
        unreachable!("bounded ticket")
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Campaign, Cover, blades, cell, patch};
    use super::*;
    use foreplay_player::hyper::Project;
    #[test]
    fn rotated_plots_are_kept_in_neighboring_tiles() {
        let p = Plot {
            center: Vec2::new(11.8, 0.),
            axis: Vec2::from_angle(0.6),
            radius: Vec2::new(1., 6.),
        };
        assert!(p.contains(p.center + p.axis.perp() * 5.9));
        assert!(!p.contains(p.center + p.axis * 1.1));
        assert!(p.near(Vec2::new(18., 6.)));
        assert!(!p.near(Vec2::new(60., 60.)));
    }
    #[test]
    #[ignore = "requires the local GDS PCG contract and island"]
    fn mounted_island_pcg() -> Result<(), String> {
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = Project::mount(&d)?;
        let g = Campaign::open(&d, &project, project.showcase, None)?;
        let cover = Cover::mount(&g, &d)?;
        let p = cover.profile.as_ref().ok_or("missing groundcover recipe")?;
        assert!(Profile::load(&d, 8875)?.is_none());
        assert!(Profile::load(&d.join("scene"), 9446)?.is_none());
        assert_eq!(p.totals, [66, 68]);
        let t = p.tile((120, 120));
        assert!(t.lots.is_empty());
        assert!(t.spray(Vec3::Y * 0.84, 0).is_none());
        let mut histogram = [[0usize; 8]; 2];
        for (i, h) in [0.85, 3.6].into_iter().enumerate() {
            for s in 0..10000 {
                let (form, height) = t.spray(Vec3::Y * h, s).unwrap();
                assert!((0.4..1.).contains(&height));
                histogram[i][form] += 1;
            }
        }
        for (observed, weights) in histogram
            .iter()
            .zip([[14, 0, 0, 40, 12], [12, 17, 12, 27, 0]])
        {
            for (&count, w) in observed[3..].iter().zip(weights) {
                assert!(
                    (count as f32 * 0.0001 - w as f32 / weights.iter().sum::<u32>() as f32).abs()
                        < 0.02
                );
            }
        }
        let mut land = vec![];
        for lot in &p.lots {
            let center = Vec3::new(lot.center.x, 8., lot.center.y);
            land.push(cell(center));
            assert!(p.tile(cell(center)).spray(center, 12).is_none());
        }
        let mut tested = 0;
        let mut max_boxes = 0;
        for x in -80..80 {
            for z in -80..80 {
                let tile = p.tile((x, z));
                max_boxes = max_boxes.max(tile.lots.len());
                for (u, v) in [(0., 0.), (0.5, 0.5), (0.999, 0.999)] {
                    let q = Vec3::new((x as f32 + u) * CELL, 8., (z as f32 + v) * CELL);
                    assert_eq!(
                        tile.spray(q, 777).is_none(),
                        p.lots.iter().any(|b| b.contains(Vec2::new(q.x, q.z)))
                    );
                    tested += 1;
                }
            }
        }
        assert!(max_boxes < 10);
        let water = g.water.unwrap().1;
        // A cell can become either side of the cache boundary on consecutive
        // frames. A persistent spray must retain its full packed transform.
        let mut carried = 0;
        for &c in &land {
            let mut full = vec![];
            let mut sparse = vec![];
            blades(&g.floor, water, c, true, false, &mut full);
            blades(&g.floor, water, c, true, true, &mut sparse);
            full.retain(|(_, p)| p[7] >= 26.);
            assert_eq!(full, sparse);
            assert!(full.len() <= 144 && full.iter().all(|(_, p)| p[7] < 48.));
            carried += full.len();
        }
        assert!(carried > 100);
        let sample = |recipe| -> Result<(usize, std::time::Duration), String> {
            let start = std::time::Instant::now();
            let mut total = 0;
            for &c in &land {
                total += patch(&g.floor, water, c, recipe)?.len();
            }
            Ok((total, start.elapsed()))
        };
        let a = sample(None)?;
        let b = sample(Some(p))?;
        assert!(a.0 > b.0 && b.0 > 100);
        eprintln!(
            "{tested} mask checks, max {max_boxes}/55 plots, {carried} continuous roots, soft mixes {histogram:?}, unmasked {a:?}, masked {b:?}"
        );
        let mut invalid: Recipe =
            serde_json::from_slice(&std::fs::read(d.join("groundcover.json")).unwrap()).unwrap();
        invalid.bands[0][1][1] = 0;
        assert!(Profile::new(invalid).is_err());
        Ok(())
    }
}
