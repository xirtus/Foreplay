//! Tiered boulder cascade under the triple falls.
//!
//! The 42 m escarpment drop at the lake outlet is broken into a crest and
//! three ledges (`TIERS`), each ~10.5 m lower and ~5.5 m further south, then
//! the plunge pool. The heightfield is carved to the stepped profile
//! (`Layout::carve_cascade`), and huge fractured boulders (the `vegetation`
//! boulder generator, photoscan `mat::ROCK`) are piled on every brink, on the
//! faces between the chutes, on the ledges, at the foot and up both flanks.
//!
//! Water is then laid out the way Gemini's FluidFlux waterfall does it
//! (`fluid_flux_v2.rs` `build_preset_init_cells` + `WaterfallMultiphaseRig`):
//! a 0.5 m shallow-water cell field over the cascade (bed = carved terrain
//! with the boulder meshes rasterised on top; water depth flowing from the
//! lake over the crest and redistributed tier by tier between the boulders)
//! goes through `foreplay_render::fluid_lip_extractor::extract_lip_segments_cpu`
//! and the ported `filter_waterfall_crest_lips`, which fuses neighbouring
//! lip cells into variable-width chutes (wide torrents, ledge cascades and
//! side trickles).

use crate::layout::{LAKE_LEVEL, POOL_LEVEL};
use crate::mesh::{mat, Mesh, Rng};
use crate::noise::{fbm, lerp, smoothstep};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_render::fluid_flux_gpu::GpuFluxCell;
use foreplay_render::fluid_lip_extractor::{extract_lip_segments_cpu, FluidLipExtractorConfig, GpuLipSegment};

/// Crest + three ledges.
pub const TIERS: usize = 4;
/// Water-field cell size (Gemini's lip cells are 0.5 m).
pub const CELL: f32 = 0.5;
/// Horizontal run of the face between two tiers.
const FACE: f32 = 1.4;
/// Crest channel water surface (lake outlet lip).
pub const CREST_SURFACE: f32 = LAKE_LEVEL - 0.3;
/// Crest channel bed.
const CREST_BED: f32 = LAKE_LEVEL - 1.5;
/// Brink offsets south of the old cliff edge, and ledge heights.
const BRINK_DZ: [f32; TIERS] = [0.0, 5.5, 11.0, 16.5];
const BRINK_AMP: [f32; TIERS] = [0.8, 2.2, 2.2, 1.8];
const TIER_Y: [f32; TIERS] = [CREST_BED, 37.8, 27.2, 16.8];
/// Outflow speed over each brink (m/s; Gemini seeds its crest with 3.2).
const TIER_V: [f32; TIERS] = [2.6, 1.9, 1.9, 2.1];

/// One placed boulder.
#[derive(Clone, Copy, Debug)]
pub struct Rock {
    pub pos: Vec3,
    pub scale: Vec3,
    pub yaw: f32,
    pub tilt: Vec2,
    pub proto: usize,
    /// Wet bias 0..1 (rocks in the chutes / at the foot).
    pub wet: f32,
}

impl Rock {
    pub fn matrix(&self) -> Mat4 {
        let rot = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.tilt.x) * Quat::from_rotation_z(self.tilt.y);
        Mat4::from_scale_rotation_translation(self.scale, rot, self.pos)
    }
}

/// The 0.5 m shallow-water field over the cascade.
#[derive(Clone, Debug, Default)]
pub struct WaterField {
    pub x0: f32,
    pub z0: f32,
    pub w: u32,
    pub h: u32,
    pub cells: Vec<GpuFluxCell>,
    /// Tier of each cell (255 = face / outside).
    pub tier: Vec<u8>,
    /// Water surface height of wet cells.
    pub surf: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct Cascade {
    pub chan_x: f32,
    pub edge_z: f32,
    /// Full-carve span along X (the profile blends out over 6 m beyond).
    pub x_lo: f32,
    pub x_hi: f32,
    pub rocks: Vec<Rock>,
    /// Fused crest / ledge lips (Gemini's filtered extractor output).
    pub lips: Vec<GpuLipSegment>,
    /// Raw extractor output count (for the log / tests).
    pub raw_lips: usize,
    pub field: WaterField,
    /// Boulder mesh (mat ROCK, colour alpha = dryness).
    pub mesh: Mesh,
}

fn n1(x: f32, k: usize, s: u32) -> f32 {
    fbm(Vec2::new(x * 0.09, k as f32 * 3.7 + 0.5), 3, 4100 + s)
}

impl Cascade {
    pub fn design(chan_x: f32, edge_z: f32) -> Self {
        let mut c = Cascade { chan_x, edge_z, x_lo: chan_x - 23.0, x_hi: chan_x + 23.0, ..Default::default() };
        c.place_rocks();
        c
    }

    pub fn brink_z(&self, k: usize, x: f32) -> f32 {
        self.edge_z + BRINK_DZ[k] + BRINK_AMP[k] * n1(x, k, 0)
    }

    pub fn tier_y(&self, k: usize, x: f32) -> f32 {
        if k == 0 {
            CREST_BED
        } else {
            TIER_Y[k] + 3.2 * fbm(Vec2::new(x * 0.055, k as f32 * 5.1 + 2.0), 2, 4177)
        }
    }

    /// Blend weight of the carved profile across X (1 inside the cascade).
    pub fn wx(&self, x: f32) -> f32 {
        smoothstep(self.x_lo - 6.0, self.x_lo, x) * (1.0 - smoothstep(self.x_hi, self.x_hi + 6.0, x))
    }

    /// Stepped profile height at (x, z); `None` north of the crest brink.
    pub fn profile(&self, x: f32, z: f32) -> Option<f32> {
        let zb0 = self.brink_z(0, x);
        if z < zb0 - 3.0 {
            return None;
        }
        if z < zb0 {
            return Some(CREST_BED);
        }
        for k in 1..TIERS {
            let zp = self.brink_z(k - 1, x);
            let zb = self.brink_z(k, x);
            if z < zb {
                let t = ((z - zp) / (zb - zp)).clamp(0.0, 1.0);
                // ledges tilt gently toward their brink, with a little relief
                let ledge = self.tier_y(k, x) + 0.45 * (1.0 - t) + 0.25 * fbm(Vec2::new(x * 0.35, z * 0.35), 2, 4200 + k as u32);
                return Some(lerp(self.tier_y(k - 1, x), ledge, smoothstep(zp, zp + FACE, z)));
            }
        }
        let zl = self.brink_z(TIERS - 1, x);
        Some(lerp(self.tier_y(TIERS - 1, x), POOL_LEVEL - 3.0, smoothstep(zl, zl + FACE, z)))
    }

    /// Which tier a point stands on (None on a face / outside).
    pub fn tier_at(&self, x: f32, z: f32) -> Option<usize> {
        if z < self.brink_z(0, x) {
            return Some(0);
        }
        for k in 1..TIERS {
            if z >= self.brink_z(k - 1, x) + FACE && z < self.brink_z(k, x) {
                return Some(k);
            }
        }
        None
    }

    fn place_rocks(&mut self) {
        let mut rng = Rng::new(0xCA5C_ADE);
        let (x_lo, x_hi) = (self.x_lo, self.x_hi);
        let proto = |rng: &mut Rng| (rng.f() * 7.0) as usize % 7;
        // 1. brink boulders: split every brink into chutes of varying width
        for k in 0..TIERS {
            let mut x = x_lo - 1.0 + rng.range(0.0, 2.0);
            loop {
                let gap = rng.range(0.8, 3.4) * [1.0, 1.1, 1.2, 1.3][k];
                x += gap;
                let r = rng.range(2.8, 4.8) * [1.0, 1.05, 1.1, 1.1][k];
                let cx = x + r * 0.8;
                if cx > x_hi + 1.0 {
                    break;
                }
                let zb = self.brink_z(k, cx);
                let y = self.tier_y(k, cx);
                self.rocks.push(Rock {
                    pos: Vec3::new(cx, y + r * 0.05, zb - r * 0.3),
                    scale: Vec3::new(r * rng.range(0.95, 1.25), r * rng.range(0.8, 1.1), r * rng.range(0.8, 1.05)),
                    yaw: rng.range(0.0, std::f32::consts::TAU),
                    tilt: Vec2::new(rng.range(-0.15, 0.15), rng.range(-0.15, 0.15)),
                    proto: proto(&mut rng),
                    wet: 0.55,
                });
                x = cx + r * 0.8;
            }
        }
        // 2. rocks strewn over the ledges (some break the sheet flow)
        for k in 1..TIERS {
            for _ in 0..14 {
                let x = rng.range(x_lo, x_hi);
                let z0 = self.brink_z(k - 1, x) + FACE + 1.2;
                let z1 = self.brink_z(k, x) - 1.6;
                if z1 <= z0 {
                    continue;
                }
                let r = rng.range(1.2, 2.6);
                self.rocks.push(Rock {
                    pos: Vec3::new(x, self.tier_y(k, x) - 0.15 * r, rng.range(z0, z1)),
                    scale: Vec3::new(r * rng.range(0.9, 1.3), r * rng.range(0.6, 0.95), r * rng.range(0.9, 1.2)),
                    yaw: rng.range(0.0, std::f32::consts::TAU),
                    tilt: Vec2::ZERO,
                    proto: proto(&mut rng),
                    wet: 0.6,
                });
            }
        }
        // 3. the foot: big blocks standing in the pool beyond the impact line
        for _ in 0..16 {
            let x = rng.range(x_lo - 5.0, x_hi + 5.0);
            let r = rng.range(1.6, 3.8);
            let z = self.brink_z(TIERS - 1, x) + rng.range(5.5, 16.0);
            self.rocks.push(Rock {
                pos: Vec3::new(x, POOL_LEVEL - 1.3, z),
                scale: Vec3::new(r * rng.range(0.9, 1.3), r * rng.range(0.7, 1.0), r * rng.range(0.9, 1.2)),
                yaw: rng.range(0.0, std::f32::consts::TAU),
                tilt: Vec2::new(rng.range(-0.15, 0.15), rng.range(-0.15, 0.15)),
                proto: proto(&mut rng),
                wet: 0.35,
            });
        }
        // 4. flanks: piles of huge blocks from the pool up to the crest on both
        // sides, hiding the seam to the escarpment
        for side in [-1.0f32, 1.0] {
            let x_edge = if side < 0.0 { x_lo - 1.5 } else { x_hi + 1.5 };
            for j in 0..10 {
                let y = POOL_LEVEL + 0.5 + j as f32 * 4.6;
                let zz = self.edge_z + (LAKE_LEVEL - y) / (LAKE_LEVEL - POOL_LEVEL) * BRINK_DZ[TIERS - 1] + 1.5;
                for m in 0..2 {
                    let r = rng.range(3.8, 6.5);
                    let cx = x_edge + side * (r * 0.75 + m as f32 * 4.5 + rng.range(0.0, 2.5));
                    let cx = if side < 0.0 { cx.max(x_lo - 15.5) } else { cx.min(x_hi + 8.5) };
                    self.rocks.push(Rock {
                        pos: Vec3::new(cx, y - r * 0.25, zz + rng.range(-1.5, 2.5) + m as f32 * 1.5),
                        scale: Vec3::new(r * rng.range(0.85, 1.15), r * rng.range(0.75, 1.05), r * rng.range(0.85, 1.15)),
                        yaw: rng.range(0.0, std::f32::consts::TAU),
                        tilt: Vec2::new(rng.range(-0.2, 0.2), rng.range(-0.2, 0.2)),
                        proto: proto(&mut rng),
                        wet: 0.15,
                    });
                }
            }
            // skyline blocks on the crest beside the channel
            for _ in 0..3 {
                let r = rng.range(2.2, 3.6);
                let cx = x_edge + side * rng.range(0.5, 6.0);
                self.rocks.push(Rock {
                    pos: Vec3::new(cx, LAKE_LEVEL - 0.5, self.edge_z - rng.range(0.5, 6.0)),
                    scale: Vec3::new(r * rng.range(0.9, 1.2), r * rng.range(0.7, 1.0), r * rng.range(0.9, 1.2)),
                    yaw: rng.range(0.0, std::f32::consts::TAU),
                    tilt: Vec2::ZERO,
                    proto: proto(&mut rng),
                    wet: 0.1,
                });
            }
        }
    }

    /// Settle the rocks on the final terrain, build the boulder mesh, the
    /// shallow-water field and the fused lips.
    pub fn finish(&mut self, h: &dyn Fn(f32, f32) -> f32) {
        // settle: never float above the ground
        for r in &mut self.rocks {
            let mut g = h(r.pos.x, r.pos.z);
            for k in 0..6 {
                let a = k as f32 * std::f32::consts::TAU / 6.0;
                g = g.min(h(r.pos.x + a.cos() * r.scale.x * 0.6, r.pos.z + a.sin() * r.scale.z * 0.6));
            }
            let bottom = r.pos.y - 0.5 * r.scale.y;
            if bottom > g + 0.1 {
                r.pos.y = g + 0.4 * r.scale.y;
            }
        }
        // boulder mesh
        let protos: Vec<Mesh> = (0..7).map(|i| crate::vegetation::boulder_proto(i, 5)).collect();
        let protos_hi: Vec<Mesh> = (0..7).map(|i| crate::vegetation::boulder_proto(i, 7)).collect();
        let mut mesh = Mesh::new();
        for r in &self.rocks {
            let src = if r.scale.max_element() > 3.4 { &protos_hi[r.proto] } else { &protos[r.proto] };
            mesh.append(src, r.matrix());
        }

        // ---- 0.5 m water field (bed = terrain + rasterised boulders)
        let x0 = self.x_lo - 14.0;
        let z0 = self.edge_z - 8.0;
        let w = ((self.x_hi - self.x_lo + 28.0) / CELL) as u32;
        let hh = ((BRINK_DZ[TIERS - 1] + 14.0 + 8.0) / CELL) as u32;
        let mut bed: Vec<f32> = Vec::with_capacity((w * hh) as usize);
        for j in 0..hh {
            for i in 0..w {
                let x = x0 + (i as f32 + 0.5) * CELL;
                let z = z0 + (j as f32 + 0.5) * CELL;
                bed.push(h(x, z));
            }
        }
        raster_max(&mesh, x0, z0, w, hh, &mut bed);
        let bed_rocks = bed.clone();

        // column flows tier by tier: out of the crest everywhere in the channel,
        // then blocked by brink boulders, landing and spreading on the next ledge
        let nx = w as usize;
        let col_x = |i: usize| x0 + (i as f32 + 0.5) * CELL;
        let bed_at = |x: f32, z: f32| -> f32 {
            let i = (((x - x0) / CELL).floor() as i32).clamp(0, w as i32 - 1) as usize;
            let j = (((z - z0) / CELL).floor() as i32).clamp(0, hh as i32 - 1) as usize;
            bed_rocks[j * nx + i]
        };
        let mut depth: Vec<Vec<f32>> = vec![vec![0.0; nx]; TIERS];
        for i in 0..nx {
            let x = col_x(i);
            depth[0][i] = (CREST_SURFACE - CREST_BED) * (1.0 - smoothstep(21.0, 24.0, (x - self.chan_x).abs()));
        }
        let mut outs: Vec<Vec<f32>> = vec![vec![0.0f32; nx]; TIERS];
        for k in 0..TIERS {
            let mut out = vec![0.0f32; nx];
            for i in 0..nx {
                let x = col_x(i);
                let surf = self.water_surface(k, x, depth[k][i]);
                let zb = self.brink_z(k, x);
                let blocked = bed_at(x, zb - 0.75) > surf - 0.02 || bed_at(x, zb - 0.25) > surf - 0.02;
                out[i] = if blocked { 0.0 } else { depth[k][i] };
            }
            outs[k] = out.clone();
            if k + 1 == TIERS {
                break;
            }
            // land and spread on the ledge below (sigma ~1.8 m), concentrated by
            // the ledge relief; thin seeps survive at the ends as trickles
            let sig = 1.8 / CELL;
            let rad = (sig * 3.0) as i32;
            for i in 0..nx {
                let mut s = 0.0;
                let mut ws = 0.0;
                for d in -rad..=rad {
                    let ii = i as i32 + d;
                    if ii < 0 || ii >= nx as i32 {
                        continue;
                    }
                    let wgt = (-(d as f32 * d as f32) / (2.0 * sig * sig)).exp();
                    s += out[ii as usize] * wgt;
                    ws += wgt;
                }
                let x = col_x(i);
                let v = s / ws * 1.25 * (0.55 + 0.55 * (0.5 + 0.5 * n1(x * 2.0, k + 1, 31)));
                let seep = if (0.5 + 0.5 * n1(x * 3.0, k + 1, 47)) > 0.82 && self.wx(x) > 0.5 { 0.07 } else { 0.0 };
                let v = if v < 0.16 { seep } else { v.min(1.15) };
                depth[k + 1][i] = v * smoothstep(-0.5, 0.5, self.wx(x) - 0.3);
            }
        }

        // the faces: walls of fractured blocks under every brink, placed now
        // that we know where the chutes pour
        let face = self.face_rocks(&outs, x0, nx);
        let first_face = self.rocks.len();
        let mut face_mesh = Mesh::new();
        for r in &face {
            let src = if r.scale.max_element() > 3.4 { &protos_hi[r.proto] } else { &protos[r.proto] };
            face_mesh.append(src, r.matrix());
        }
        raster_max(&face_mesh, x0, z0, w, hh, &mut bed);
        let _ = first_face;
        self.rocks.extend(face);
        let mut mesh = mesh;
        mesh.append(&face_mesh, Mat4::IDENTITY);

        let mut cells = Vec::with_capacity((w * hh) as usize);
        let mut tiers = Vec::with_capacity((w * hh) as usize);
        let mut surfs = Vec::with_capacity((w * hh) as usize);
        for j in 0..hh {
            for i in 0..nx {
                let x = col_x(i);
                let z = z0 + (j as f32 + 0.5) * CELL;
                let b = bed[j as usize * nx + i];
                let (wd, vz, t, sf) = match self.tier_at(x, z) {
                    Some(k) if depth[k][i] > 0.0 && z > self.edge_z - 7.5 => {
                        let surf = self.water_surface(k, x, depth[k][i]);
                        ((surf - b).clamp(0.0, 1.5), TIER_V[k], k as u8, surf)
                    }
                    Some(k) => (0.0, 0.0, k as u8, 0.0),
                    None => (0.0, 0.0, 255, 0.0),
                };
                surfs.push(sf);
                // Gemini: foam 0.28 in the chute, wetness where water stands
                cells.push(GpuFluxCell {
                    terrain_height: b,
                    water_depth: wd,
                    vel_x: 0.0,
                    vel_z: if wd > 0.04 { vz } else { 0.0 },
                    foam_density: if wd > 0.04 { 0.28 } else { 0.0 },
                    wetness_mask: if wd > 0.01 { 1.0 } else { 0.0 },
                    obstacle_mask: 0.0,
                    breaking_crest: 0.0,
                });
                tiers.push(t);
            }
        }
        let cfg = FluidLipExtractorConfig {
            grid_w: w,
            grid_h: hh,
            domain_origin_xz: [x0, z0],
            cell_size_m: CELL,
            water_level_y: POOL_LEVEL,
            // Gemini uses 18-20 m for its single 25 m drop; our tiers drop ~10.5 m
            min_drop_m: 3.0,
            ..FluidLipExtractorConfig::default()
        };
        let raw = extract_lip_segments_cpu(&cells, &cfg);
        let site = Vec3::new(self.chan_x, CREST_SURFACE, self.edge_z);
        let fused = filter_waterfall_crest_lips(&raw, site, POOL_LEVEL);
        self.raw_lips = raw.len();
        self.lips = if fused.len() >= 8 { fused } else { raw };
        let flux_sum: f32 = self.lips.iter().map(|s| s.pos_q[3]).sum();
        let mean_tau = self.lips.iter().map(|s| s.vel_tau[3]).sum::<f32>() / self.lips.len().max(1) as f32;
        eprintln!(
            "[cascade] {} rocks, {} lips fused from {} raw cells (flux_sum={flux_sum:.2} m^2/s, mean_tau={mean_tau:.3} s)",
            self.rocks.len(),
            self.lips.len(),
            self.raw_lips
        );
        for k in 0..TIERS {
            let ty = if k == 0 { CREST_SURFACE } else { TIER_Y[k] };
            let ws: Vec<f32> = self.lips.iter().filter(|l| (l.pos_q[1] - ty).abs() < 3.5).map(|l| l.outward_meta[2]).collect();
            eprintln!("[cascade] tier {k}: {} chutes, widths {:.1?}", ws.len(), ws);
        }
        self.field = WaterField { x0, z0, w, h: hh, cells, tier: tiers, surf: surfs };

        // dryness: wet along every chute's fall path, at the foot and in the spray
        let paths: Vec<(Vec3, Vec3, f32, f32)> = self.lips.iter().map(|s| (Vec3::new(s.pos_q[0], s.pos_q[1], s.pos_q[2]), Vec3::new(s.vel_tau[0], s.vel_tau[1], s.vel_tau[2]), s.vel_tau[3], s.outward_meta[2])).collect();
        let mut rock_of_vertex = Vec::with_capacity(mesh.vertices.len());
        for (ri, r) in self.rocks.iter().enumerate() {
            let src = if r.scale.max_element() > 3.4 { &protos_hi[r.proto] } else { &protos[r.proto] };
            rock_of_vertex.extend(std::iter::repeat_n(ri, src.vertices.len()));
        }
        for (v, ri) in mesh.vertices.iter_mut().zip(rock_of_vertex) {
            let p = Vec3::from(v.pos);
            let mut wet: f32 = self.rocks[ri].wet * 0.25;
            for (p0, v0, tau, wdt) in &paths {
                if (p.x - p0.x).abs() > wdt * 0.5 + 2.5 || p.y > p0.y + 1.0 || p.z < p0.z - 3.0 {
                    continue;
                }
                // sample the parabola every 0.1 s
                let mut t = 0.0;
                while t <= *tau {
                    let q = *p0 + *v0 * t + Vec3::new(0.0, -4.905 * t * t, 0.0);
                    let d = Vec2::new(((p.x - q.x).abs() - wdt * 0.5).max(0.0), Vec2::new(p.y - q.y, p.z - q.z).length()).length();
                    wet = wet.max((1.0 - smoothstep(0.4, 2.2, d)) * 0.85);
                    t += 0.1;
                }
            }
            wet = wet.max(1.0 - smoothstep(POOL_LEVEL + 0.4, POOL_LEVEL + 2.5, p.y));
            // a touch lighter than the escarpment granite: the blocks are
            // fresher fractures, and wet rock darkens them again
            let tone = 1.25;
            v.color = [crate::cliff::GRANITE[0] * tone, crate::cliff::GRANITE[1] * tone, crate::cliff::GRANITE[2] * tone, 1.0 - wet.clamp(0.0, 0.6)];
            v.mat = mat::ROCK;
            // escarpment kind: moss and lichen mats creep over the steep sides too
            v.aux = 1.0;
        }
        self.mesh = mesh;
    }

    /// Blocks on the face under each brink. Under a chute their fronts stay
    /// just behind the free-fall parabola of the sheet (`out(d) = v sqrt(2 d / g)`)
    /// so the clear water pours over wet rock; between the chutes they stand
    /// proud of the face as huge mossy blocks.
    fn face_rocks(&self, outs: &[Vec<f32>], x0: f32, nx: usize) -> Vec<Rock> {
        let mut rng = Rng::new(0xFACE_B10C);
        let proto = |rng: &mut Rng| (rng.f() * 7.0) as usize % 7;
        let mut rocks = Vec::new();
        for k in 0..TIERS {
            let v = TIER_V[k];
            let out = |d: f32| v * (2.0 * d.max(0.0) / 9.81).sqrt();
            let mut x = self.x_lo - 3.0;
            while x < self.x_hi + 3.0 {
                let r = rng.range(2.6, 4.6);
                let cx = x + r;
                // is any water pouring over this stretch of brink?
                let ia = (((cx - r * 1.1 - x0) / CELL) as i32).clamp(0, nx as i32 - 1) as usize;
                let ib = (((cx + r * 1.1 - x0) / CELL) as i32).clamp(0, nx as i32 - 1) as usize;
                let wet = outs[k][ia..=ib].iter().any(|d| *d > 0.05);
                let zb = self.brink_z(k, cx);
                let y_top = self.tier_y(k, cx);
                let y_low = if k + 1 < TIERS { self.tier_y(k + 1, cx) } else { POOL_LEVEL - 2.5 };
                let mut y = y_low + r * rng.range(0.0, 0.4);
                while y + r * 0.4 < y_top - 0.6 {
                    let rr = r * rng.range(0.85, 1.2);
                    let sy = rr * rng.range(0.75, 1.0);
                    let sz = rr * rng.range(0.8, 1.0);
                    let cz = if wet {
                        // drop at the block's upper shoulder
                        let d = y_top - (y + sy * 0.55);
                        // a big block mostly buried in the tier behind: only
                        // its broad front bulges out under the sheet
                        (zb + out(d) - 0.3) - sz * 0.85
                    } else {
                        zb + FACE * 0.4 + rng.range(-0.3, 1.2)
                    };
                    rocks.push(Rock {
                        pos: Vec3::new(cx + rng.range(-0.5, 0.5), y, cz),
                        scale: Vec3::new(rr * rng.range(0.95, 1.25), sy, sz),
                        yaw: rng.range(-0.4, 0.4),
                        tilt: Vec2::new(rng.range(-0.12, 0.12), rng.range(-0.15, 0.15)),
                        proto: proto(&mut rng),
                        wet: if wet { 0.9 } else { 0.25 },
                    });
                    y += sy * rng.range(0.85, 1.1);
                }
                x = cx - r * rng.range(0.35, 0.55);
            }
        }
        rocks
    }

    fn water_surface(&self, k: usize, x: f32, d: f32) -> f32 {
        if k == 0 {
            CREST_SURFACE
        } else {
            self.tier_y(k, x) + 0.2 + d
        }
    }
}

/// Rasterise the top surface of `mesh` onto the grid (max).
fn raster_max(mesh: &Mesh, x0: f32, z0: f32, w: u32, h: u32, bed: &mut [f32]) {
    for t in mesh.indices.chunks_exact(3) {
        let a = Vec3::from(mesh.vertices[t[0] as usize].pos);
        let b = Vec3::from(mesh.vertices[t[1] as usize].pos);
        let c = Vec3::from(mesh.vertices[t[2] as usize].pos);
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let i0 = (((lo.x - x0) / CELL - 0.5).floor().max(0.0)) as i32;
        let i1 = (((hi.x - x0) / CELL - 0.5).ceil() as i32).min(w as i32 - 1);
        let j0 = (((lo.z - z0) / CELL - 0.5).floor().max(0.0)) as i32;
        let j1 = (((hi.z - z0) / CELL - 0.5).ceil() as i32).min(h as i32 - 1);
        let d = (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let px = x0 + (i as f32 + 0.5) * CELL;
                let pz = z0 + (j as f32 + 0.5) * CELL;
                let y = if d.abs() < 1e-6 {
                    // vertical triangle: count it if the cell centre is near its footprint
                    if px < lo.x - 0.25 || px > hi.x + 0.25 || pz < lo.z - 0.25 || pz > hi.z + 0.25 {
                        continue;
                    }
                    hi.y
                } else {
                    let l1 = ((b.x - px) * (c.z - pz) - (c.x - px) * (b.z - pz)) / d;
                    let l2 = ((c.x - px) * (a.z - pz) - (a.x - px) * (c.z - pz)) / d;
                    let l3 = 1.0 - l1 - l2;
                    if l1 < -1e-4 || l2 < -1e-4 || l3 < -1e-4 {
                        continue;
                    }
                    a.y * l1 + b.y * l2 + c.y * l3
                };
                let k = j as usize * w as usize + i as usize;
                bed[k] = bed[k].max(y);
            }
        }
    }
}

/// Gemini's `filter_waterfall_crest_lips` (fluid_flux_v2.rs, fused variable-width
/// lips from d02880b), verbatim apart from the site type: keep forward-spilling
/// crest / ledge channels around `site` (lip centre), then cluster and fuse
/// nearby lip cells on the same tier into broad organic pouring curtains (wide
/// 2.5-5.8 m torrents on high-flux chutes, 1.4-2.6 m ledge cascades and
/// 0.6-1.2 m side trickles).
pub fn filter_waterfall_crest_lips(segs: &[GpuLipSegment], site: Vec3, water_y: f32) -> Vec<GpuLipSegment> {
    let lip = site.to_array();
    let mut candidates: Vec<GpuLipSegment> = segs
        .iter()
        .copied()
        .filter(|s| {
            let [lx, ly, lz, q] = s.pos_q;
            let tau = s.vel_tau[3];
            let [ox, oz, _, depth] = s.outward_meta;
            lx >= lip[0] - 33.0 && lx <= lip[0] + 33.0 && lz >= lip[2] - 7.5 && lz <= lip[2] + 25.0 && ly >= water_y + 4.0 && oz > 0.08 && tau >= 0.35 && q >= 0.015 && depth >= 0.015 && ox.is_finite()
        })
        .collect();
    candidates.sort_by(|a, b| b.pos_q[3].total_cmp(&a.pos_q[3]).then_with(|| a.pos_q[0].total_cmp(&b.pos_q[0])));
    let mut out: Vec<GpuLipSegment> = Vec::with_capacity(candidates.len().min(128));
    for cand in candidates {
        let cx = cand.pos_q[0];
        let cy = cand.pos_q[1];
        let cz = cand.pos_q[2];
        if let Some(kept) = out.iter_mut().find(|kept| (kept.pos_q[0] - cx).abs() < 2.2 && (kept.pos_q[1] - cy).abs() < 3.6 && (kept.pos_q[2] - cz).abs() < 3.2) {
            // merge sibling cell width so contiguous chutes fuse into one wide curtain
            let added_w = cand.outward_meta[2].max(0.35) * 0.85;
            kept.outward_meta[2] = (kept.outward_meta[2] + added_w).min(6.2);
            kept.pos_q[3] = kept.pos_q[3].max(cand.pos_q[3]) + cand.pos_q[3] * 0.15;
            kept.vel_tau[3] = kept.vel_tau[3].max(cand.vel_tau[3]);
            continue;
        }
        let mut wide = cand;
        // organic flux-driven width variance
        let h_hash = ((cx * 12.9898 + cy * 78.233 + cz * 37.719).sin() * 43758.5453).fract().abs();
        let flux_w = (cand.pos_q[3] * 0.52).clamp(0.45, 2.2);
        let var_scale = 0.72 + 1.45 * h_hash * h_hash;
        wide.outward_meta[2] = (cand.outward_meta[2].max(0.45) * (1.35 + flux_w) * var_scale).clamp(0.65, 5.8);
        out.push(wide);
        if out.len() >= 1024 {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::layout::Layout;
    use bevy_math::Vec2;

    #[test]
    fn cascade_chutes_and_clearances() {
        let lay = Layout::new();
        let c = &lay.cascade;
        assert!(c.rocks.len() > 200, "too few blocks: {}", c.rocks.len());
        // the fused chutes vary like Gemini's: wide torrents, ledge cascades, trickles
        let w: Vec<f32> = c.lips.iter().map(|l| l.outward_meta[2]).collect();
        assert!(w.len() >= 30, "only {} chutes", w.len());
        assert!(w.iter().any(|x| *x >= 5.0) && w.iter().any(|x| *x <= 2.0), "no width variety: {w:?}");
        // every tier pours
        for k in 1..super::TIERS {
            let y = c.tier_y(k, c.chan_x);
            assert!(c.lips.iter().any(|l| (l.pos_q[1] - y).abs() < 4.0), "tier {k} is dry");
        }
        // the blast door, its forecourt and the roads stay clear of the blocks
        let bd = Vec2::new(lay.bunker_door.x, lay.bunker_door.z);
        for r in &c.rocks {
            let p = Vec2::new(r.pos.x, r.pos.z);
            let rad = r.scale.x.max(r.scale.z) * 1.1;
            // the forecourt in front of the door is flattened 20 m either side
            assert!(p.distance(bd) > 18.0 + rad, "block at {p:?} by the blast door");
            for road in &lay.roads {
                for s in road.pts.windows(2) {
                    let (a, b) = (Vec2::new(s[0].x, s[0].z), Vec2::new(s[1].x, s[1].z));
                    let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-6)).clamp(0.0, 1.0);
                    let d = p.distance(a + (b - a) * t);
                    assert!(d > rad + road.width * 0.5, "block at {p:?} on a road {:?} near {:?}", road.kind, s[0]);
                }
            }
        }
    }
}
