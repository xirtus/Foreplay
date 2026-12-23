// SPDX-License-Identifier: MPL-2.0
//! Spatial visibility keeps the original mesh, material and instance order.
//! The camera and sun independently fill a shared scratch mask. Tags, hidden
//! states and actor identities remain per instance, even for coincident faces.
use super::visibility::Coverage;
use super::{BTreeMap, Bounds, Cell, Frustum, HyperGeometry, InstanceRow, Range, RefCell};
use bevy_math::Vec3;
use foreplay_core::scene_residency::planner::Plan;
use foreplay_player::hyper::session::Campaign;
use std::cell::RefMut;

struct Page {
    span: Range<usize>,
    lo: Vec3,
    hi: Vec3,
    bound: Bounds,
}
impl Page {
    fn add(&mut self, b: Bounds) {
        let (l, h) = b.interval();
        self.lo = self.lo.min(l);
        self.hi = self.hi.max(h);
        self.bound = Bounds::from_limits(self.lo, self.hi);
    }
}
#[derive(Default)]
pub(super) struct Index {
    // Compact storage for boundary tests. Do not touch any 112-byte matrix
    // until both visibility and the current hidden bit have been checked.
    pages: Vec<Page>,
    leaves: Vec<(u32, Bounds)>,
    link: Vec<(u32, u32)>,
    scratch: RefCell<Vec<u64>>,
}
pub(super) struct Mask<'a> {
    bits: RefMut<'a, Vec<u64>>,
    active: u32,
    view: &'a Frustum,
}
impl HyperGeometry {
    pub(crate) fn index_world(&mut self, game: &Campaign) -> Result<(), String> {
        let mounted = game.placements.len();
        if mounted + 2 * game.gates().count() != self.by_index.len() {
            return Err("Scene origin count mismatch".into());
        }
        let mut plan = game
            .world
            .batching(&game.placements, |i| self.by_index[i].is_some())?;
        // Retain each optional training prop outside the authored actor plan.
        plan.retained
            .extend(mounted as u32..self.by_index.len() as u32);
        self.cells = Index::build(&self.placements, &self.by_index, &plan)?;
        println!(
            "Instance plan  {} source components, {} actors batched, {} components saved in dry run, {} visibility pages",
            plan.input_components,
            plan.merged_actors,
            plan.saved_components,
            self.cells.pages.len()
        );
        Ok(())
    }
}
impl Index {
    fn build(
        rows: &[InstanceRow],
        lookup: &[Option<(usize, usize)>],
        plan: &Plan,
    ) -> Result<Self, String> {
        let mut cells = Vec::new();
        for output in &plan.outputs {
            let mut group = Vec::with_capacity(output.instances as usize);
            for batch in &output.batches {
                for &slot in &batch.slots {
                    group.push(
                        lookup[slot as usize]
                            .ok_or("Merged instance has no mesh")?
                            .0,
                    );
                }
            }
            cells.push(group);
        }
        // Unmerged components can still share a conservative broad-phase
        // test. This does not change their draw, material or event ownership.
        let mut broad = BTreeMap::<[i32; 3], Vec<usize>>::new();
        for &slot in &plan.retained {
            if let Some((i, _)) = lookup[slot as usize] {
                let row = &rows[i].0;
                let cell = [row[12], row[13], row[14]].map(|v| (v / 48.).floor() as i32);
                broad.entry(cell).or_default().push(i);
            }
        }
        cells.extend(broad.into_values());
        Self::from_cells(rows, cells)
    }
    fn from_cells(rows: &[InstanceRow], cells: Vec<Vec<usize>>) -> Result<Self, String> {
        let mut index = Self {
            leaves: Vec::with_capacity(rows.len()),
            link: vec![(u32::MAX, 0); rows.len()],
            scratch: RefCell::new(vec![0; rows.len().div_ceil(64)]),
            ..Self::default()
        };
        for cell in cells {
            for part in cell.chunks(128) {
                let first = index.leaves.len();
                let mut page = Page {
                    span: first..first + part.len(),
                    lo: Vec3::splat(f32::INFINITY),
                    hi: Vec3::splat(f32::NEG_INFINITY),
                    bound: rows[part[0]].1,
                };
                for &i in part {
                    let loc = &mut index.link[i];
                    if loc.0 != u32::MAX {
                        return Err("Repeated visibility slot".into());
                    }
                    *loc = (index.pages.len() as u32, index.leaves.len() as u32);
                    let b = rows[i].1;
                    page.add(b);
                    index.leaves.push((i as u32, b));
                }
                index.pages.push(page);
            }
        }
        if index.leaves.len() != rows.len() {
            return Err("Missing visibility slot".into());
        }
        Ok(index)
    }
    pub(super) fn update(&mut self, at: usize, b: Bounds) {
        if let Some(&(page, leaf)) = self.link.get(at) {
            self.leaves[leaf as usize].1 = b;
            // Refit if the actor has left its old page. A loose parent only
            // introduces extra leaf checks, never an incorrectly culled draw.
            self.pages[page as usize].add(b);
        }
    }
    pub(super) fn test<'a>(&'a self, view: &'a Frustum) -> Mask<'a> {
        let mut bits = self.scratch.borrow_mut();
        bits.fill(0);
        for page in &self.pages {
            let class = view.classify(page.bound);
            if class == Coverage::Outside {
                continue;
            }
            for &(index, leaf) in &self.leaves[page.span.clone()] {
                if class == Coverage::Inside || view.contains(leaf) {
                    bits[(index >> 6) as usize] |= 1u64 << (index & 63);
                }
            }
        }
        Mask {
            bits,
            active: self.link.len() as u32,
            view,
        }
    }
}
impl Mask<'_> {
    pub(super) fn copy(
        &self,
        span: Range<u32>,
        rows: &[InstanceRow],
        hidden: &[Cell<bool>],
        out: &mut Vec<[f32; 28]>,
    ) {
        if span.start < self.active {
            let end = span.end.min(self.active);
            let mut w = span.start >> 6;
            let mut allow = u64::MAX << (span.start & 63);
            while w << 6 < end {
                let mut live = self.bits[w as usize] & allow;
                if end - (w << 6) < 64 {
                    live &= (1u64 << (end & 63)) - 1;
                }
                while live != 0 {
                    let slot = (w << 6) + live.trailing_zeros();
                    let row = &rows[slot as usize];
                    if !hidden[row.2].get() {
                        out.push(row.0);
                    }
                    live &= live - 1;
                }
                w += 1;
                allow = u64::MAX;
            }
        }
        for j in span.start.max(self.active)..span.end {
            let row = &rows[j as usize];
            if !hidden[row.2].get() && self.view.contains(row.1) {
                out.push(row.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Mat4, Vec3, proj};
    use std::{hint::black_box, path::PathBuf, time::Instant};
    type Rows = Vec<[f32; 28]>;
    #[test]
    fn boundary_masks_cross_words_dynamic_tail_and_moved_geometry() {
        let mut rows = vec![];
        let mut cells = vec![vec![]; 7];
        let mut hidden = vec![];
        for i in 0..520 {
            let center = Vec3::new((i % 31) as f32 * 0.5 - 5., i as f32 * 0.01, 0.5);
            let e = Vec3::new(if i % 9 == 0 { 22. } else { 0.15 }, 0., 0.75);
            let b = Bounds::from_limits(center - e, center + e);
            let mut m = [0.; 28];
            m[0] = i as f32;
            rows.push((m, b, 519 - i));
            hidden.push(Cell::new(i % 13 == 0));
            if i < 413 {
                cells[i % 7].push(i);
            }
        }
        let mut plan = Index::from_cells(&rows[..413], cells).unwrap();
        for i in (0..413).step_by(9) {
            let b = Bounds::from_limits(Vec3::ZERO, Vec3::splat(0.15));
            plan.update(i, b);
            rows[i].1 = b;
        }
        for view in [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::splat(500.)),
            Mat4::from_scale(Vec3::new(-1., 0.1, 1.)),
            Mat4::from_scale(Vec3::splat(0.001)),
        ] {
            let f = Frustum::new(view);
            let mask = plan.test(&f);
            for start in [0, 1, 63, 64, 65, 128, 351, 410, 413, 414, 456, 519] {
                for n in [0, 1, 3, 63, 64, 65, 127, 128, 413, 520] {
                    let end = 520.min(start + n);
                    let mut fast = vec![];
                    mask.copy(start..end, &rows, &hidden, &mut fast);
                    let brute: Rows = rows[start as usize..end as usize]
                        .iter()
                        .filter(|(_, b, k)| !hidden[*k].get() && f.contains(*b))
                        .map(|r| r.0)
                        .collect();
                    assert_eq!(fast, brute);
                }
            }
        }
        assert!(Index::from_cells(&rows, vec![vec![0, 0]]).is_err());
        assert!(Index::from_cells(&rows, vec![vec![0]]).is_err());
    }
    #[test]
    #[ignore = "requires local Hyper world and GPU"]
    fn mounted_instance_plan_matches_scalar_camera_and_sun() -> Result<(), String> {
        let dir =
            PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing archive")?);
        let project = foreplay_player::hyper::Project::mount(&dir)?;
        let gfx = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let (device, queue) = (gfx.device().ok_or("Device")?, gfx.queue().ok_or("Queue")?);
        for map in [project.showcase, 8873] {
            let game = Campaign::open(&dir, &project, map, None)?;
            let draws = game.placements.iter().map(|r| r.draw()).collect::<Vec<_>>();
            let mut scene = HyperGeometry::new(
                device,
                queue,
                wgpu::TextureFormat::Rgba8Unorm,
                1,
                &dir.join("scene/meshes"),
                &draws,
            )?;
            scene.index_world(&game)?;
            let plan = game
                .world
                .batching(&game.placements, |i| scene.by_index[i].is_some())?;
            if map == project.showcase {
                assert!(plan.saved_components > 0 && plan.merged_actors > 0);
                assert!(plan.retained.len() < draws.len());
            } else {
                // Every box in the partition is a live color switch.
                assert_eq!(plan.retained.len(), draws.len());
            }
            let mut clips = vec![];
            for i in 0..32 {
                let at = &game.arrivals[i % game.arrivals.len()];
                let pt = at.position;
                let t = i as f32 * 0.719;
                let eye = pt + Vec3::new(t.cos() * 5., 2.5, t.sin() * 5.);
                let look = pt + Vec3::Y;
                let clip = proj::perspective(0.854, 1.778, 0.065, 2250.)
                    * crate::showcase_draw::look_at(eye, look);
                clips.push(Frustum::new(clip));
                clips.push(Frustum::new(crate::hyper_light::sunlight(
                    eye,
                    look,
                    Vec3::new(-0.48, 0.76, 0.43).normalize(),
                )));
            }
            for i in (0..draws.len()).step_by(197) {
                scene.set_hidden(i, true);
            }
            for i in (4..draws.len()).step_by(467) {
                if scene.by_index[i].is_some() {
                    scene.place(
                        i,
                        Mat4::from_translation(game.player.position)
                            * Mat4::from_scale(Vec3::splat(0.01)),
                    )?;
                }
            }
            let baseline = Index::default();
            let evaluate = |index: &Index, frustum: &Frustum, out: &mut Rows| {
                out.clear();
                let mask = index.test(frustum);
                for b in &scene.batches {
                    mask.copy(b.transforms.clone(), &scene.placements, &scene.hidden, out);
                }
            };
            let mut reference = Rows::new();
            let mut compact = Rows::new();
            let mut total = 0usize;
            for f in &clips {
                evaluate(&baseline, f, &mut reference);
                evaluate(&scene.cells, f, &mut compact);
                assert!(
                    reference == compact,
                    "different visibility, order or instance bytes"
                );
                total += compact.len();
            }
            let mut samples = [Vec::new(), Vec::new()];
            for i in 0..12 {
                let which = (i + i / 2) % 2;
                let index = if which == 0 { &baseline } else { &scene.cells };
                let start = Instant::now();
                for f in &clips {
                    evaluate(index, black_box(f), &mut compact);
                    black_box(&compact);
                }
                samples[which].push(start.elapsed().as_micros() as f64 / clips.len() as f64);
            }
            let timing = samples.map(|mut w| {
                w.sort_by(f64::total_cmp);
                (w[2] + w[3]) * 0.5
            });
            println!(
                "Map {map}    {} frusta    {total} rows    CPU median scalar/grid {:.1}/{:.1} us",
                clips.len(),
                timing[0],
                timing[1]
            );
            assert!(total > 0);
        }
        Ok(())
    }
}
