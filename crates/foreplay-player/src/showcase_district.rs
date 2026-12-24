// SPDX-License-Identifier: MPL-2.0
//! Static, instanced waterfront. A tile has one contiguous draw range.
//! Shadow and camera culling use the same extent, including any overhang.
use bevy_math::{Mat4, Vec3, Vec4};
use foreplay_core::city_blocks::{District, Finish, Frontage};
use foreplay_core::city_rules::{Bounds, Instance, Tile};
use foreplay_core::scene_residency::{CookedScene, Handling, Policy, Variant};
use foreplay_ir::IrScene;
use foreplay_player::showcase::Game;
use std::ops::Range;
use wgpu::{Buffer, BufferUsages, Device, RenderPass, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BoxDraw {
    center: [f32; 3],
    size: [f32; 3],
    turn: [i16; 2],
    color: u32,
}

fn material(m: u32) -> u32 {
    use Finish::*;
    match m {
        n if n == Limewash as u32 => 24,
        n if n == Brick as u32 => 25,
        n if n == CurtainWall as u32 => 28,
        n if n == Glass as u32 => 26,
        n if n == LitGlass as u32 => 27,
        n if n == Metal as u32 => 5,
        n if n == Awning as u32 => 29,
        n if n == Wood as u32 => 2,
        n if n == Stone as u32 => 7,
        n if n == Sign as u32 => 30,
        n if n == Roof as u32 => 31,
        _ => unreachable!("unregistered architectural finish"),
    }
}

impl BoxDraw {
    fn new(p: &Instance) -> Self {
        let front = p.rotation * Vec3::Z;
        let turn = [front.x, front.z].map(|v| (v * 32767.).round() as i16);
        let ink = (p.color & 0xffffff) | (material(p.prototype.material) << 24);
        Self {
            center: p.center.to_array(),
            size: p.size.to_array(),
            turn,
            color: ink,
        }
    }
}

struct Slice {
    tile: Tile,
    bounds: Bounds,
    range: Range<u32>,
    groups: Vec<(Bounds, Range<u32>)>,
}

impl Slice {
    fn visible(&self, matrix: Mat4) -> bool {
        Self::intersects(self.bounds, matrix)
    }

    fn intersects(bounds: Bounds, matrix: Mat4) -> bool {
        let half = (bounds.max - bounds.min) * 0.5;
        let p = matrix * ((bounds.min + half).extend(1.));
        let e: Vec4 = matrix.x_axis.abs() * half.x
            + matrix.y_axis.abs() * half.y
            + matrix.z_axis.abs() * half.z;
        let edge = p.w + e.w;
        p.x.abs() <= edge + e.x && p.y.abs() <= edge + e.y && p.z + e.z >= 0. && p.z - e.z <= edge
    }

    // Keep one contiguous draw per tile. Drop only the entirely invisible
    // prefix and suffix, preserving draw order and interior batches.
    fn clipped(&self, matrix: Mat4) -> Option<Range<u32>> {
        if !self.visible(matrix) {
            return None;
        }
        let mut live = self
            .groups
            .iter()
            .filter(|(b, _)| Self::intersects(*b, matrix));
        let first = live.next()?.1.clone();
        Some(first.start..live.next_back().map_or(first.end, |(_, r)| r.end))
    }
}

pub(crate) struct Waterfront {
    buffer: Buffer,
    slices: Vec<Slice>,
    pub(crate) triangles: u32,
}

fn read(game: Game) -> Result<Option<(District, Vec<Frontage>)>, String> {
    let data = match game {
        Game::Driving => include_str!("../../../templates/windward-circuit/windward_circuit.fscn"),
        Game::Flying => include_str!("../../../templates/windward-circuit/sky_gates.fscn"),
        _ => return Ok(None),
    };
    let scene = IrScene::from_fscn_str(data).map_err(|e| e.to_string())?;
    let strips = scene
        .nodes
        .values()
        .filter(|n| n.groups.iter().any(|s| s == "frontage"))
        .map(Frontage::read)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some((District::compile(&strips, &[])?, strips)))
}

fn pack(city: &District) -> Result<(Vec<BoxDraw>, Vec<Slice>), String> {
    // Every parcel part is a static yaw-only cube. The vertex record carries
    // its finish, so adjacent compatible groups share a draw across materials.
    let plan = CookedScene::build_with(
        &city.pages,
        Policy {
            min_count: 2,
            max_count: 256,
            protected: 0,
        },
        |_| {
            (
                Variant {
                    pipeline: 0,
                    mirrored: false,
                },
                Handling::Static,
            )
        },
        |p, _| BoxDraw::new(p),
    )?;
    let mut slices = Vec::<Slice>::new();
    for draw in plan.draws {
        let tile = draw.page.tile;
        let mut bounds = draw.bounds;
        // A snorm16 yaw component changes by at most half a quantization step.
        // The diagonal bounds the sum of horizontal half sizes for any part.
        let pad = Vec3::splat((bounds.max - bounds.min).length() / 65534. + 0.001);
        bounds.min -= pad;
        bounds.max += pad;
        if let Some(last) = slices.last_mut().filter(|s| s.tile == tile) {
            last.bounds.min = last.bounds.min.min(bounds.min);
            last.bounds.max = last.bounds.max.max(bounds.max);
            last.range.end = draw.instances.end;
            last.groups.push((bounds, draw.instances));
        } else {
            slices.push(Slice {
                tile,
                range: draw.instances.clone(),
                bounds,
                groups: vec![(bounds, draw.instances)],
            });
        }
    }
    Ok((plan.records, slices))
}

impl Waterfront {
    pub(crate) fn new(
        device: &Device,
        game: Game,
        mut face: impl FnMut([Vec3; 3], u32),
    ) -> Result<Option<Self>, String> {
        let Some((district, strips)) = read(game)? else {
            return Ok(None);
        };
        let (items, slices) = pack(&district)?;
        if items.is_empty() {
            return Ok(None);
        }
        for row in &strips {
            quay(row, &mut face);
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Quayside building instances"),
            contents: bytemuck::cast_slice(&items),
            usage: BufferUsages::VERTEX,
        });
        println!(
            "{} • {} lots / {} parts / {} tiles / {} KiB instanced",
            game.title(),
            district.parcels.len(),
            items.len(),
            slices.len(),
            buffer.size() / 1024
        );
        Ok(Some(Self {
            buffer,
            slices,
            triangles: items.len() as u32 * 12,
        }))
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.buffer.size()
    }
    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>, clip: [[f32; 4]; 4]) {
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        let matrix = Mat4::from_cols_array_2d(&clip);
        for s in &self.slices {
            if let Some(range) = s.clipped(matrix) {
                pass.draw(0..36, range);
            }
        }
    }
}

// Wide, uneven stone shelves join the buildings and descend into the sea.
// Shared edge samples keep each strip watertight, even on a steep grade.
fn quay(s: &Frontage, face: &mut impl FnMut([Vec3; 3], u32)) {
    let travel = s.end - s.start;
    let inland = Vec3::new(-travel.z, 0., travel.x).normalize();
    let cols = (travel.length() / 2.25).ceil() as usize;
    let bands = [
        (-2.6, -3.6),
        (-1.3, -1.45),
        (0., -0.22),
        (0.4, -0.1),
        (s.depth * 0.5, -0.12),
        (s.depth - 0.4, -0.28),
        (s.depth + 0.81, -1.37),
        (s.depth + 2.4, -3.7),
    ];
    let column = |i: usize| {
        std::array::from_fn::<_, 8, _>(|j| {
            let (across, y) = bands[j];
            let random = |k: usize| {
                let a = (s.seed as u32)
                    ^ (i as u32).wrapping_mul(0xbda6b21d)
                    ^ (k as u32).wrapping_mul(0x1337eb87);
                let h = (a ^ (a >> 16)).wrapping_mul(0x85ebca77);
                ((h ^ (h >> 15)) >> 8) as f32 * (1. / 8388608.) - 1.
            };
            let edge = j < 2 || j > 5;
            let jitter = if i == 0 || i == cols {
                0.
            } else {
                0.18 * random(j + 11)
            };
            s.start
                + travel * ((i as f32 + jitter) / cols as f32)
                + inland * (across + random(j) * if edge { 0.45 } else { 0.07 })
                + Vec3::Y * (y + random(j + 51) * if edge { 0.37 } else { 0.04 })
        })
    };
    let mut prev = column(0);
    for i in 1..=cols {
        let curr = column(i);
        for j in 0..7 {
            let ink = if (2..5).contains(&j) {
                0x07b9b19f
            } else {
                0x03776f62
            };
            face([prev[j], prev[j + 1], curr[j]], ink);
            face([curr[j], prev[j + 1], curr[j + 1]], ink);
        }
        for side in [0, 1] {
            if (side == 0 && i != 1) || (side == 1 && i != cols) {
                continue;
            }
            let col = if side == 0 { prev } else { curr };
            for j in 0..7 {
                let a = col[j];
                let b = col[j + 1];
                let c = Vec3::new(a.x, -4., a.z);
                let d = Vec3::new(b.x, -4., b.z);
                face([a, b, c], 0x03635850);
                face([b, d, c], 0x03635850);
            }
        }
        prev = curr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn street_tiles_cover_the_view_without_intruding_on_the_course() {
        assert_eq!(size_of::<BoxDraw>(), 32);
        for game in [Game::Driving, Game::Flying] {
            let (district, streets) = read(game).unwrap().unwrap();
            assert!(district.parcels.len() >= 30);
            let (draws, slices) = pack(&district).unwrap();
            assert!(draws.len() < 100_000 && draws.len() > 1_000);
            assert_eq!(
                slices.iter().map(|s| s.range.len()).sum::<usize>(),
                draws.len()
            );
            assert!(
                slices
                    .windows(2)
                    .all(|pair| pair[0].range.end == pair[1].range.start)
            );
            let clear = |p: Vec3| match game {
                Game::Driving => p.x.abs() >= 12.5 || p.z < -158.,
                Game::Flying => p.x.abs() >= 59. || p.z < -535.,
                _ => false,
            };
            for d in draws {
                let p = Vec3::from_array(d.center);
                let s = Vec3::from_array(d.size) * 0.5;
                let (u, v) = (d.turn[0] as f32 / 32767., d.turn[1] as f32 / 32767.);
                for a in [-s.x, s.x] {
                    for b in [-s.z, s.z] {
                        let c = p + Vec3::new(a * v + b * u, 0., -a * u + b * v);
                        assert!(clear(c), "{game:?} {c:?}");
                    }
                }
            }
            for street in &streets {
                quay(street, &mut |points, _| {
                    assert!(points.into_iter().all(clear))
                });
            }
        }
    }
    #[test]
    fn frustum_rejects_only_entirely_outside_pages() {
        let page = |x| Slice {
            tile: Tile(0, 0),
            range: 0..1,
            groups: vec![],
            bounds: Bounds {
                min: Vec3::new(x, -0.2, 0.2),
                max: Vec3::new(x + 0.5, 0.2, 0.6),
            },
        };
        assert!(page(-1.25).visible(Mat4::IDENTITY));
        assert!(!page(1.1).visible(Mat4::IDENTITY));
        assert!(!page(-2.).visible(Mat4::IDENTITY));
    }

    fn view(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
        let back = (eye - target).normalize();
        let right = up.cross(back).normalize();
        let vertical = back.cross(right);
        Mat4::from_cols(
            right.extend(0.),
            vertical.extend(0.),
            back.extend(0.),
            eye.extend(1.),
        )
        .inverse()
    }

    // Independent clip test of all eight reconstructed GPU corners. A box
    // may straddle every plane even if none of its corners is in the viewport.
    fn outside(p: &BoxDraw, clip: Mat4) -> bool {
        let (u, v) = (p.turn[0] as f32 / 32767., p.turn[1] as f32 / 32767.);
        let mut rejected = [true; 6];
        for i in 0..8 {
            let axis = |mask| if i & mask == 0 { -0.5 } else { 0.5 };
            let q = Vec3::from_array(p.size) * Vec3::new(axis(1), axis(2), axis(4));
            let w =
                Vec3::from_array(p.center) + Vec3::new(q.x * v + q.z * u, q.y, -q.x * u + q.z * v);
            let c = clip * w.extend(1.);
            for (r, d) in rejected.iter_mut().zip([
                c.w + c.x,
                c.w - c.x,
                c.w + c.y,
                c.w - c.y,
                c.z,
                c.w - c.z,
            ]) {
                *r &= d < 0.;
            }
        }
        rejected.into_iter().any(|r| r)
    }

    #[test]
    fn district_packed_bytes_and_camera_shadow_reflection_coverage() {
        for game in [Game::Driving, Game::Flying] {
            let (district, _) = read(game).unwrap().unwrap();
            let (records, slices) = pack(&district).unwrap();
            let direct: Vec<_> = district
                .pages
                .batches()
                .values()
                .flat_map(|b| b.instances.iter().map(BoxDraw::new))
                .collect();
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&records),
                bytemuck::cast_slice::<_, u8>(&direct)
            );
            let mut saved = 0;
            let mut kept = 0;
            for t in [0.04, 0.21, 0.46, 0.78, 0.98] {
                let span = if game == Game::Driving { 145. } else { 510. };
                let p = Vec3::new(0., 3., -span * t);
                let camera = bevy_math::proj::perspective(1.1, 1.6, 0.1, 210.)
                    * view(p, p + Vec3::new(t - 0.5, 0.08, -1.), Vec3::Y);
                let reflected = camera * Mat4::from_scale(Vec3::new(1., -1., 1.));
                let shadow = bevy_math::proj::orthographic(-48., 48., -48., 48., 0.1, 260.)
                    * view(p + Vec3::new(63., 92., -15.), p, Vec3::Y);
                for clip in [camera, reflected, shadow] {
                    for s in &slices {
                        let drawn = s.clipped(clip).unwrap_or(0..0);
                        kept += drawn.len();
                        if s.visible(clip) {
                            saved += s.range.len() - drawn.len();
                        }
                        for i in s.range.clone() {
                            if !drawn.contains(&i) {
                                assert!(
                                    outside(&records[i as usize], clip),
                                    "{game:?} at {t}, instance {i}"
                                );
                            }
                        }
                    }
                }
            }
            assert!(kept > 0 && saved > 0);
            println!(
                "{game:?}: {} unchanged records, {kept} submitted, {saved} trimmed over 15 matrices",
                records.len()
            );
        }
    }
}
