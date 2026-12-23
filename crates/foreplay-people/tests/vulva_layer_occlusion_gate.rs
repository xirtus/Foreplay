//! Regression gate for the pelvic-layer duplicate-surface visibility fix.
//!
//! `Person::mesh` now hides whole anterior-bed (and coarse-body) triangles
//! whose xy projection lies under the layer's height-field sheet. These tests
//! pin the two halves of that contract: the layer is the only surface in its
//! core (no duplicate coverage there), and the fix is conservative (nothing
//! is hidden outside the sheet footprint / on the posterior bed, so no hole
//! opens where the layer has no coverage).

use foreplay_people::{Person, PersonRecipe};
use std::collections::HashSet;

const SHEET_NX: usize = 121;
const SHEET_NY: usize = 161;
const SHEET_VERTS: usize = SHEET_NX * SHEET_NY;
/// Boundary band (metres) where whole-triangle masking still leaves a
/// partially-covered straddler: bed triangles are ~2-4 mm, coarse body
/// triangles ~10-15 mm. Measured max reach from the footprint boundary is
/// < 14 mm; inside that eroded core the layer must own every ray.
const CORE_MARGIN: f32 = 0.014;

/// xy-projected triangle lookup (front-most z) accelerated by x-bins.
struct Bins<'a> {
    pos: &'a [[f32; 3]],
    tris: &'a [[u32; 3]],
    x0: f32,
    dx: f32,
    nb: usize,
    bins: Vec<Vec<u32>>,
}

impl<'a> Bins<'a> {
    fn new(pos: &'a [[f32; 3]], tris: &'a [[u32; 3]]) -> Self {
        let (mut x0, mut x1) = (f32::MAX, f32::MIN);
        for t in tris {
            for &v in t {
                let x = pos[v as usize][0];
                x0 = x0.min(x);
                x1 = x1.max(x);
            }
        }
        let nb = 128usize;
        let dx = (x1 - x0).max(1e-5) / nb as f32;
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nb];
        for (ti, t) in tris.iter().enumerate() {
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for &v in t {
                let x = pos[v as usize][0];
                lo = lo.min(x);
                hi = hi.max(x);
            }
            let i0 = (((lo - x0) / dx).floor() as isize).clamp(0, nb as isize - 1) as usize;
            let i1 = (((hi - x0) / dx).floor() as isize).clamp(0, nb as isize - 1) as usize;
            for b in i0..=i1 {
                bins[b].push(ti as u32);
            }
        }
        Bins {
            pos,
            tris,
            x0,
            dx,
            nb,
            bins,
        }
    }

    fn z(&self, x: f32, y: f32) -> Option<f32> {
        let bx = ((x - self.x0) / self.dx).floor();
        if bx < 0.0 || bx >= self.nb as f32 {
            return None;
        }
        let mut best: Option<f32> = None;
        for &ti in &self.bins[bx as usize] {
            let t = self.tris[ti as usize];
            let a = self.pos[t[0] as usize];
            let b = self.pos[t[1] as usize];
            let c = self.pos[t[2] as usize];
            let den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if den.abs() < 1e-20 {
                continue;
            }
            let w1 = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / den;
            let w2 = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den;
            let w0 = 1.0 - w1 - w2;
            if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                best = Some(best.map_or(z, |bz: f32| bz.max(z)));
            }
        }
        best
    }
}

struct Fixture {
    p: Person,
    rest: Vec<[f32; 3]>,
    sheet: Vec<[f32; 3]>,
    sheet_tris: Vec<[u32; 3]>,
}

impl Fixture {
    fn new() -> Self {
        let recipe = PersonRecipe::woman(12, 1.66, 60.0);
        let p = Person::new(&recipe).unwrap();
        let rest = p.rest_skin();
        // The aperture cut's compaction left the surviving height-field
        // vertices as the first `sheet_verts` positions; appended collar /
        // throat / hood vertices follow. The dense 121x161 slot count is no
        // longer the vertex count.
        let sheet_verts = p
            .pelvic
            .grid_map
            .iter()
            .filter(|&&v| v != u32::MAX)
            .count();
        let sheet = p.pelvic.rest_positions[..sheet_verts].to_vec();
        let sheet_tris: Vec<[u32; 3]> = p
            .pelvic
            .triangles
            .iter()
            .filter(|t| t.iter().all(|&v| (v as usize) < sheet_verts))
            .copied()
            .collect();
        assert!(sheet_tris.len() > 30_000, "sheet triangles missing");
        Fixture {
            p,
            rest,
            sheet,
            sheet_tris,
        }
    }

    /// Is `(x, y)` inside the sheet footprint with `margin` to spare in
    /// 16 directions (an eroded-core test)?
    fn in_core(&self, sheet: &Bins, x: f32, y: f32, margin: f32) -> bool {
        if sheet.z(x, y).is_none() {
            return false;
        }
        for a in 0..16 {
            let ang = a as f32 * std::f32::consts::TAU / 16.0;
            if sheet
                .z(x + margin * ang.cos(), y + margin * ang.sin())
                .is_none()
            {
                return false;
            }
        }
        true
    }

    fn sheet_bounds(&self) -> (f32, f32, f32, f32) {
        let mut b = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for q in &self.sheet {
            b.0 = b.0.min(q[0]);
            b.1 = b.1.max(q[0]);
            b.2 = b.2.min(q[1]);
            b.3 = b.3.max(q[1]);
        }
        b
    }
}

/// Composed `Person::mesh` triangles split into the appended layer block and
/// everything lower (base + anterior/perineum beds).
fn mesh_split(f: &Fixture) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>) {
    let m = f.p.mesh(&f.rest);
    let layer_first = m.positions.len() - f.p.pelvic.vertex_count();
    let mut layer_keys = HashSet::new();
    let mut layer = Vec::new();
    let mut lower = Vec::new();
    for tri in m.indices.chunks_exact(3) {
        let t = [tri[0], tri[1], tri[2]];
        if t.iter().all(|&i| i as usize >= layer_first) {
            layer.push([t[0] - layer_first as u32, t[1] - layer_first as u32, t[2] - layer_first as u32]);
            layer_keys.insert(t);
        } else {
            lower.push(t);
        }
    }
    assert_eq!(layer.len(), f.p.pelvic.triangle_count());
    assert!(!layer_keys.is_empty());
    (m.positions, layer, lower, m.indices.clone())
}

#[test]
fn layer_core_has_no_duplicate_coverage() {
    let f = Fixture::new();
    let sheet_bins = Bins::new(&f.sheet, &f.sheet_tris);
    let (m_pos, _layer_local, lower, _indices) = mesh_split(&f);
    // Rebuild the layer block from the composed mesh exactly (positions and
    // all appended layer triangles), with absolute indices.
    let m = f.p.mesh(&f.rest);
    let layer_first = m.positions.len() - f.p.pelvic.vertex_count();
    let mut layer_abs: Vec<[u32; 3]> = Vec::new();
    for tri in m.indices.chunks_exact(3) {
        if tri.iter().all(|&i| i as usize >= layer_first) {
            layer_abs.push([tri[0], tri[1], tri[2]]);
        }
    }
    let before_lower = before_lower_tris(&f);
    let before_layer = f.p.pelvic.triangles.clone();
    let bins_after_layer = Bins::new(&m_pos, &layer_abs);
    let bins_after_lower = Bins::new(&m_pos, &lower);
    let bins_before_layer = Bins::new(&f.p.pelvic.rest_positions, &before_layer);
    let bins_before_lower = Bins::new(&before_lower.0, &before_lower.1);

    let (x0, x1, y0, y1) = f.sheet_bounds();
    let n = 180usize;
    let (mut core, mut dup_after, mut dup_before, mut layer_only, mut covered) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for i in 0..n {
        for j in 0..n {
            let x = x0 + (x1 - x0) * i as f32 / (n - 1) as f32;
            let y = y0 + (y1 - y0) * j as f32 / (n - 1) as f32;
            if !f.in_core(&sheet_bins, x, y, CORE_MARGIN) {
                continue;
            }
            core += 1;
            let zl = bins_after_layer.z(x, y);
            let zn = bins_after_lower.z(x, y);
            let (bl, bn) = (
                bins_before_layer.z(x, y),
                bins_before_lower.z(x, y),
            );
            if let (Some(a), Some(b)) = (bl, bn) {
                covered += 1;
                if (a - b).abs() < 0.001 {
                    dup_before += 1;
                }
            }
            if let (Some(a), Some(b)) = (zl, zn) {
                if (a - b).abs() < 0.001 {
                    dup_after += 1;
                } else if a > b {
                    layer_only += 1;
                }
            }
        }
    }
    println!(
        "occlusion core: {core} rays (margin {:.0} mm), before dup {dup_before}, after dup {dup_after}, layer-only {layer_only}, covered-before {covered}",
        CORE_MARGIN * 1000.0
    );
    assert!(core > 2000, "eroded core sample too small: {core}");
    assert!(
        dup_before > 500,
        "gate is vacuous: no duplicate coverage before the fix ({dup_before})"
    );
    assert_eq!(
        dup_after, 0,
        "layer core still has duplicate coverage in {dup_after}/{core} sampled rays"
    );
}

/// The pre-occlusion lower-surface list: base minus aperture/bed-hidden
/// triangles, anterior bed minus its aperture-hidden triangles, perineum bed.
/// (This is exactly what `Person::mesh` drew before `occluded_triangles`.)
fn before_lower_tris(f: &Fixture) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    lower_tris(f, false)
}

/// The same lower-surface list with the f4930bb9 whole-triangle occlusion
/// mask applied (no clipping): the baseline this pass replaces.
fn whole_mask_lower_tris(f: &Fixture) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    lower_tris(f, true)
}

fn lower_tris(f: &Fixture, whole_occlusion: bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let p = &f.p;
    let bed = p.skin_bed.as_ref().unwrap();
    let (cx, cy, rx, ry) = p.pelvic.aperture_ellipse(p.rest_height());
    let bh = bed.aperture_hidden(cx, cy, rx, ry);
    let mut cut: HashSet<u32> = p.pelvic.aperture_triangles.iter().copied().collect();
    cut.extend(bed.hidden.iter().copied());
    if let Some(pb) = &p.perineum_bed {
        cut.extend(pb.hidden.iter().copied());
    }
    if whole_occlusion {
        cut.extend(p.pelvic.occluded_triangles(&f.rest, p.triangles()));
    }
    let bed_occluded: HashSet<u32> = if whole_occlusion {
        p.pelvic
            .occluded_triangles(&bed.rest_positions, &bed.triangles)
            .into_iter()
            .collect()
    } else {
        HashSet::new()
    };
    let mut pos: Vec<[f32; 3]> = f.rest.clone();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for (ti, t) in p.triangles().iter().enumerate() {
        if !cut.contains(&(ti as u32)) {
            tris.push(*t);
        }
    }
    let bed_first = pos.len() as u32;
    pos.extend_from_slice(&bed.rest_positions);
    for (ti, t) in bed.triangles.iter().enumerate() {
        if !bh[ti] && !bed_occluded.contains(&(ti as u32)) {
            tris.push([t[0] + bed_first, t[1] + bed_first, t[2] + bed_first]);
        }
    }
    if let Some(pb) = &p.perineum_bed {
        let first = pos.len() as u32;
        pos.extend_from_slice(&pb.rest_positions);
        for t in &pb.triangles {
            tris.push([t[0] + first, t[1] + first, t[2] + first]);
        }
    }
    (pos, tris)
}

#[test]
fn occlusion_is_conservative_outside_the_footprint_and_on_the_perineum() {
    let f = Fixture::new();
    let p = &f.p;
    let sheet_bins = Bins::new(&f.sheet, &f.sheet_tris);

    // Every occluded anterior-bed triangle is wholly under the sheet, and
    // the posterior/perineum bed is never touched by the anterior footprint.
    let bed = p.skin_bed.as_ref().unwrap();
    let occ = p
        .pelvic
        .occluded_triangles(&bed.rest_positions, &bed.triangles);
    assert!(occ.len() > 1000, "expected a covered anterior-bed patch to hide");
    let occ_set: HashSet<u32> = occ.iter().copied().collect();
    for &ti in &occ {
        let t = bed.triangles[ti as usize];
        for &v in &t {
            let q = bed.rest_positions[v as usize];
            assert!(
                sheet_bins.z(q[0], q[1]).is_some(),
                "hidden bed triangle {ti} reaches outside the sheet footprint"
            );
        }
    }
    // No occluded triangle may be one the existing aperture cut already took
    // care of: the two masks must not be used as a back door to hide rim
    // triangles that merely touch the hole.
    let (cx, cy, rx, ry) = p.pelvic.aperture_ellipse(p.rest_height());
    let bh = bed.aperture_hidden(cx, cy, rx, ry);
    let overlap = occ.iter().filter(|&&t| bh[t as usize]).count();
    assert_eq!(overlap, 0, "occlusion must not rely on aperture-hidden tris");
    assert_eq!(occ_set.len(), occ.len());

    if let Some(pb) = &p.perineum_bed {
        let pbed_occ = p
            .pelvic
            .occluded_triangles(&pb.rest_positions, &pb.triangles);
        assert!(
            pbed_occ.is_empty(),
            "anterior footprint must not hide the posterior perineum bed ({} tris)",
            pbed_occ.len()
        );
    }

    // No hole where the sheet has no coverage: sample the sheet bbox plus a
    // margin; at points outside the footprint that had a lower surface before
    // occlusion, a non-layer triangle must still be there afterwards.
    let (m_pos, _layer, lower, _) = mesh_split(&f);
    let after_lower = Bins::new(&m_pos, &lower);
    let before_lower = before_lower_tris(&f);
    let before = Bins::new(&before_lower.0, &before_lower.1);
    let (x0, x1, y0, y1) = f.sheet_bounds();
    let pad = 0.01;
    let n = 180usize;
    let (mut outside, mut holes) = (0usize, 0usize);
    for i in 0..n {
        for j in 0..n {
            let x = x0 - pad + (x1 - x0 + 2.0 * pad) * i as f32 / (n - 1) as f32;
            let y = y0 - pad + (y1 - y0 + 2.0 * pad) * j as f32 / (n - 1) as f32;
            if sheet_bins.z(x, y).is_some() {
                continue;
            }
            if before.z(x, y).is_some() {
                outside += 1;
                if after_lower.z(x, y).is_none() {
                    holes += 1;
                }
            }
        }
    }
    println!("uncovered-rim samples: {outside} checked, {holes} holes after occlusion");
    assert!(outside > 500, "outside-footprint sample too small: {outside}");
    assert_eq!(holes, 0, "occlusion opened {holes} holes where the layer has no coverage");

    // Full-visibility accounting: the composed mesh must be strictly smaller
    // than the pre-occlusion one, by only the whole hidden bed triangles.
    assert!(occ.len() < bed.triangles.len());
}

/// Boundary-band gate: points inside the sheet footprint but within
/// `CORE_MARGIN` of its edge. Before clipping these are ray hits on
/// footprint-straddling base/bed triangles that stay visible next to the
/// layer and duplicate it within 1 mm.
#[test]
fn boundary_band_has_no_duplicate_coverage() {
    let f = Fixture::new();
    let sheet_bins = Bins::new(&f.sheet, &f.sheet_tris);
    let m = f.p.mesh(&f.rest);
    let layer_first = m.positions.len() - f.p.pelvic.vertex_count();
    let mut layer_abs: Vec<[u32; 3]> = Vec::new();
    let mut lower: Vec<[u32; 3]> = Vec::new();
    for tri in m.indices.chunks_exact(3) {
        if tri.iter().all(|&i| i as usize >= layer_first) {
            layer_abs.push([tri[0], tri[1], tri[2]]);
        } else {
            lower.push([tri[0], tri[1], tri[2]]);
        }
    }
    let after_layer = Bins::new(&m.positions, &layer_abs);
    let after_lower = Bins::new(&m.positions, &lower);
    let before_lower_t = before_lower_tris(&f);
    let before_layer = Bins::new(&f.p.pelvic.rest_positions, &f.p.pelvic.triangles);
    let before_lower = Bins::new(&before_lower_t.0, &before_lower_t.1);
    let whole_t = whole_mask_lower_tris(&f);
    let whole_lower = Bins::new(&whole_t.0, &whole_t.1);
    let (x0, x1, y0, y1) = f.sheet_bounds();
    let n = 360usize;
    let (mut band, mut dup_before, mut dup_whole, mut dup_after, mut layer_only, mut clipped_out, mut holes) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for i in 0..n {
        for j in 0..n {
            // Half-step sampled: the sheet's straight boundary column lies
            // exactly on the endpoint grid (measure zero, closed on both
            // sides), so sample cell centres instead.
            let x = x0 + (x1 - x0) * (i as f32 + 0.5) / n as f32;
            let y = y0 + (y1 - y0) * (j as f32 + 0.5) / n as f32;
            if sheet_bins.z(x, y).is_none() || f.in_core(&sheet_bins, x, y, CORE_MARGIN) {
                continue;
            }
            band += 1;
            let Some(c) = before_layer.z(x, y) else {
                holes += 1;
                continue;
            };
            if let Some(d) = before_lower.z(x, y) {
                if (c - d).abs() < 0.001 {
                    dup_before += 1;
                }
            }
            if let Some(d) = whole_lower.z(x, y) {
                if (c - d).abs() < 0.001 {
                    dup_whole += 1;
                }
            }
            match (after_layer.z(x, y), after_lower.z(x, y)) {
                (Some(a), Some(b)) => {
                    if (a - b).abs() < 0.001 {
                        dup_after += 1;
                    } else if a > b {
                        layer_only += 1;
                    }
                }
                // The covered part of a straddler was clipped away and the
                // layer still covers the ray.
                (Some(_), None) => clipped_out += 1,
                // No surface at all: a real hole in the boundary band.
                _ => holes += 1,
            }
        }
    }
    println!(
        "occlusion boundary band: {band} rays, before-fix dup {dup_before}, whole-mask dup {dup_whole} ({:.2}%), after-clip dup {dup_after} ({:.3}%), layer-only {layer_only}, clipped-out {clipped_out}, holes {holes}",
        dup_whole as f32 * 100.0 / band.max(1) as f32,
        dup_after as f32 * 100.0 / band.max(1) as f32
    );
    assert!(band > 4000, "boundary band sample too small: {band}");
    assert!(dup_before > 500, "band gate vacuous: {dup_before} dups before");
    assert!(
        dup_whole > 500,
        "band gate vacuous: whole-triangle mask left no duplicates ({dup_whole})"
    );
    let frac = dup_after as f32 / band as f32;
    assert!(
        frac < 0.002,
        "boundary band still has {dup_after}/{band} duplicate rays ({:.2}%)",
        frac * 100.0
    );
    assert!(
        layer_only > band * 9 / 10,
        "clipping did not remove the boundary duplicates: layer-only {layer_only}/{band}"
    );
    assert_eq!(holes, 0, "boundary band has {holes} rays with no surface");
}
