// SPDX-License-Identifier: MPL-2.0
//! Finds the places of a patch.
//!
//! Every pick has its own endless pattern over the whole world, fixed by the seed. A drawing
//! never makes places, it only uncovers them. That is why ground can be stretched, a patch
//! thickened or a stroke added while everything already standing stays where it is, and why a
//! small window can be filled by itself and still agree with its surroundings.
//!
//! The first comers are the largest, and a later one gives way, also to those of other picks. Only
//! a pick of higher rank, or one of much larger things, goes before all others. So a thicker
//! patch gets new things between the old ones and loses none, except where a boulder comes down
//! among pebbles.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::rc::Rc;
use std::sync::OnceLock;

use bevy_math::{Mat3, Quat, Vec2, Vec3};

use crate::plan::smooth_line;
use crate::formula::Read;
use crate::{
    Edit, Follow, FollowWhat, Formula, Ground, Habits, Matter, OnLine, Own, Patch, Shape, SlotKey,
    Turn,
};

/// Everything a patch stands among.
#[derive(Clone, Copy)]
pub struct Around<'a> {
    pub ground: &'a dyn Ground,
    /// Metres to the nearest thing that is in the way, such as what an earlier patch put down,
    /// below zero inside it.
    pub clear: &'a (dyn Fn(Vec2) -> f32 + Sync),
    /// The patches a formula may ask about by name.
    pub others: &'a [Patch],
}

impl std::fmt::Debug for Around<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Around").field("others", &self.others.len()).finish_non_exhaustive()
    }
}

/// A box seen from above. A place on its lower side is in, on its upper side out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub min: Vec2,
    pub max: Vec2,
}

impl Window {
    pub const EVERYWHERE: Self = Self { min: Vec2::splat(-1.0e9), max: Vec2::splat(1.0e9) };

    #[must_use]
    pub fn holds(&self, p: Vec2) -> bool {
        p.cmpge(self.min).all() && p.cmplt(self.max).all()
    }
}

/// One thing that stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// The same whatever happens to the rest of the patch.
    pub key: SlotKey,
    /// Which pick of the mix, counted from 0.
    pub pick: usize,
    /// Which of the [`Habits::variants`].
    pub variant: u32,
    /// Its foot on the ground.
    pub at: Vec3,
    pub turn: Quat,
    pub size: f32,
    /// How late it came: 0 the first, 1 the last.
    pub late: f32,
    /// Metres of water over its foot, negative above the water.
    pub depth: f32,
}

/// Why a thing stands at a place or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// There is room for it.
    Fits,
    /// Not on the drawn ground, or a rule leaves it bare here.
    Outside,
    OffTheMap,
    /// Not the ground it grows on.
    WrongGround,
    TooSteep,
    TooLevel,
    /// Too little water, or none.
    TooShallow,
    TooDeep,
    /// A road or something that was there before is in the way.
    Blocked,
    /// A thing of this patch stands there: which pick.
    Taken(usize),
}

impl Why {
    /// In words for a person.
    #[must_use]
    pub const fn words(self) -> &'static str {
        match self {
            Self::Fits => "There is room here",
            Self::Outside => "Nothing is painted here",
            Self::OffTheMap => "The map ends here",
            Self::WrongGround => "It does not grow on this ground",
            Self::TooSteep => "Too steep here",
            Self::TooLevel => "Too level here",
            Self::TooShallow => "Not enough water here",
            Self::TooDeep => "The water is too deep here",
            Self::Blocked => "Something is in the way",
            Self::Taken(_) => "Something else has this place",
        }
    }
}

/// Find the places of a patch, before the changes by hand: see [`apply_edits`].
///
/// `habits` are those of the mix, in its order, each through [`crate::Pick::placed_by`]. With a
/// `window`, only the places in it, and just the same ones. Picks that follow a line themselves
/// ([`OnLine::Along`]) get no places on a line.
#[must_use]
pub fn fill(
    patch: &Patch,
    habits: &[Habits],
    ground: &dyn Ground,
    clear: &(dyn Fn(Vec2) -> f32 + Sync),
    window: Option<Window>,
) -> Vec<Place> {
    let windows = vec![vec![window.unwrap_or(Window::EVERYWHERE)]; habits.len()];
    fill_in(patch, habits, Around { ground, clear, others: &[] }, &windows)
}

/// The same as [`fill`], for a patch among others, and with windows for each pick of the mix that
/// do not overlap: grass is only needed near by, and oaks as far as one can see.
#[must_use]
pub fn fill_in(patch: &Patch, habits: &[Habits], around: Around<'_>, windows: &[Vec<Window>]) -> Vec<Place> {
    let work = Work::new(patch, habits, around);
    let inside = |pick: usize, p: Vec2| windows.get(pick).is_some_and(|w| w.iter().any(|w| w.holds(p)));
    if let Shape::Spots(spots) = &patch.shape {
        return (0..spots.len())
            .filter_map(|i| work.spot(i))
            .filter(|p| inside(p.pick, Vec2::new(p.at.x, p.at.z)))
            .collect();
    }
    let mut out: Vec<Place> = work
        .rows
        .iter()
        .filter(|p| inside(p.pick, p.spot))
        .filter_map(|p| p.place)
        .collect();
    let Some((lo, hi)) = work.drawn.bounds else {
        return out;
    };
    for &s in &work.order {
        for w in windows.get(s).into_iter().flatten() {
            let (lo, hi) = (lo.max(w.min), hi.min(w.max));
            if !lo.cmple(hi).all() {
                continue;
            }
            let (a, b) = (work.cell_of(s, lo), work.cell_of(s, hi));
            for z in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    let stand = work.standing(s, [x, z]);
                    let seen = stand.iter().filter(|p| w.holds(p.spot));
                    out.extend(seen.filter_map(|p| p.place));
                }
            }
        }
    }
    out
}

/// Whether a thing of this pick, of middle size, could stand here, and what is in its way if not.
#[must_use]
pub fn why(
    patch: &Patch,
    habits: &[Habits],
    around: Around<'_>,
    pick: usize,
    at: Vec2,
) -> Why {
    let work = Work::new(patch, habits, around);
    let Some(sort) = work.sorts.get(pick) else {
        return Why::Outside;
    };
    let foot = sort.foot * 0.5 * (sort.size[0] + sort.size[1]) * work.scale(at);
    if let Err(why) = work.stands(pick, at, foot) {
        return why;
    }
    if work.thick(pick, at) <= 0.0 {
        return Why::Outside;
    }
    match work.in_the_way(work.order.len(), at, foot) {
        Some(other) => Why::Taken(other),
        None => Why::Fits,
    }
}

/// Lay the changes by hand over the places that [`fill`] found with the same arguments.
///
/// What was taken away is gone and leaves its hole. What was moved stays where it was put, also
/// when the patch no longer reaches it. [`Edit::seed`] and [`Edit::pick`] change what grows and
/// not where, so they are left to whoever grows it.
pub fn apply_edits(
    patch: &Patch,
    habits: &[Habits],
    ground: &dyn Ground,
    window: Option<Window>,
    places: &mut Vec<Place>,
) {
    if patch.edits.is_empty() {
        return;
    }
    let clear = |_| f32::INFINITY;
    let work = Work::new(patch, habits, Around { ground, clear: &clear, others: &[] });
    let inside = |p: Vec2| window.is_none_or(|w| w.holds(p));
    places.retain_mut(|p| match patch.edits.get(&p.key) {
        Some(e) if e.gone => false,
        // those of the pattern are found again below
        Some(e) if e.at.is_some() && work.seat(p.key).is_some() => false,
        Some(e) => {
            work.touch(p, e);
            true
        }
        None => true,
    });
    for (key, e) in &patch.edits {
        let Some(at) = e.at.filter(|_| !e.gone) else { continue };
        let Some((s, seat)) = work.seat(*key).filter(|_| inside(at)) else {
            continue;
        };
        if let Some(grown) = work.growth(seat.late) {
            let mut p = work.place(s, &seat, grown, None);
            work.touch(&mut p, e);
            places.push(p);
        }
    }
}

type CellId = [i32; 2];

/// Tries on ground that is as full as it gets, as the sum of their feet over the ground.
const FULL: f32 = 6.0;
/// Half the least distance, as a share of the usual one: so there is room for more.
const FOOT: f32 = 0.36;
const MOST_TRIES: f32 = 1000.0;

/// A pick, with what its habits and the rules of the patch make of it.
struct Sort<'a> {
    habits: &'a Habits,
    tag: u64,
    share: f32,
    cell: f32,
    cell_inv: f32,
    /// Half the room it needs at size 1, metres.
    foot: f32,
    size: [f32; 2],
    clump: f32,
    /// Those of a higher one find their places first, and those of the same one share the ground.
    class: (i32, i32),
    /// Scattered over the ground, and not set in a row or along the line.
    strewn: bool,
    tries: f32,
    widest: f32,
    thick_max: f32,
    first_in_class: usize,
    peers: Vec<usize>,
}

/// Fast non-cryptographic hasher for internal cell-id lookup tables (zero external deps).
#[derive(Clone, Copy, Default)]
struct BuildFx;

struct FxHasher(u64);

impl BuildHasher for BuildFx {
    type Hasher = FxHasher;
    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.write_u32(i as u32);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

/// One place of the endless pattern.
#[derive(Clone, Copy)]
struct Seat {
    key: SlotKey,
    at: Vec2,
    late: f32,
    /// How thick the patch must be before it comes up.
    need: f32,
    size: f32,
    /// Half the room it takes, metres.
    foot: f32,
}

/// A seat that is taken. It may be too young to be seen.
#[derive(Clone, Copy)]
struct Stand {
    pick: usize,
    spot: Vec2,
    foot: f32,
    place: Option<Place>,
}

struct Cell {
    seats: Vec<Seat>,
    /// Whether each seat holds its own against the others of its class.
    holds: RefCell<Vec<Option<bool>>>,
}

/// Per-pick cell cache: flat 2D dense table inside the patch window with an FxHashMap fallback.
struct PickCache<T> {
    x0: i32,
    z0: i32,
    w: usize,
    h: usize,
    grid: Vec<u32>,
    overflow: HashMap<CellId, u32, BuildFx>,
    pool: Vec<Rc<T>>,
}

impl<T> PickCache<T> {
    const EMPTY: u32 = u32::MAX;
    const MAX_DENSE_CELLS: usize = 262_144;

    fn new(bounds: Option<(Vec2, Vec2)>, cell_inv: f32, pad_cells: i32) -> Self {
        if let Some((lo, hi)) = bounds {
            let x0 = (lo.x * cell_inv).floor() as i32 - pad_cells;
            let z0 = (lo.y * cell_inv).floor() as i32 - pad_cells;
            let x1 = (hi.x * cell_inv).floor() as i32 + pad_cells;
            let z1 = (hi.y * cell_inv).floor() as i32 + pad_cells;
            if x1 >= x0 && z1 >= z0 {
                let w = (x1 as i64 - x0 as i64 + 1) as usize;
                let h = (z1 as i64 - z0 as i64 + 1) as usize;
                if let Some(len) = w.checked_mul(h)
                    && len <= Self::MAX_DENSE_CELLS
                {
                    return Self {
                        x0,
                        z0,
                        w,
                        h,
                        grid: vec![Self::EMPTY; len],
                        overflow: HashMap::with_hasher(BuildFx),
                        pool: Vec::new(),
                    };
                }
            }
        }
        Self {
            x0: 0,
            z0: 0,
            w: 0,
            h: 0,
            grid: Vec::new(),
            overflow: HashMap::with_hasher(BuildFx),
            pool: Vec::new(),
        }
    }

    #[inline]
    fn dense_idx(&self, id: CellId) -> Option<usize> {
        let dx = id[0].wrapping_sub(self.x0) as usize;
        let dz = id[1].wrapping_sub(self.z0) as usize;
        if dx < self.w && dz < self.h {
            Some(dz * self.w + dx)
        } else {
            None
        }
    }

    #[inline]
    fn get(&self, id: CellId) -> Option<Rc<T>> {
        let slot = if let Some(idx) = self.dense_idx(id) {
            self.grid[idx]
        } else {
            *self.overflow.get(&id)?
        };
        if slot == Self::EMPTY {
            None
        } else {
            Some(Rc::clone(&self.pool[slot as usize]))
        }
    }

    #[inline]
    fn insert(&mut self, id: CellId, val: Rc<T>) {
        let slot = self.pool.len() as u32;
        self.pool.push(val);
        if let Some(idx) = self.dense_idx(id) {
            self.grid[idx] = slot;
        } else {
            self.overflow.insert(id, slot);
        }
    }
}

/// Uniform CSR spatial index over line rows for O(1) collision queries.
struct RowGrid {
    inv_cell: f32,
    max_foot: f32,
    x0: i32,
    z0: i32,
    w: usize,
    h: usize,
    offsets: Vec<u32>,
    items: Vec<u32>,
    overflow: HashMap<CellId, Vec<u32>, BuildFx>,
}

impl RowGrid {
    const MAX_CELLS: usize = 65_536;

    fn build(rows: &[Stand]) -> Option<Self> {
        if rows.len() < 8 {
            return None;
        }
        let max_foot = rows.iter().map(|r| r.foot).fold(0.0_f32, f32::max);
        let cell = (max_foot * 2.0).max(2.0);
        let inv_cell = 1.0 / cell;
        let lo = rows.iter().fold(Vec2::INFINITY, |m, r| m.min(r.spot));
        let hi = rows.iter().fold(Vec2::NEG_INFINITY, |m, r| m.max(r.spot));
        let x0 = (lo.x * inv_cell).floor() as i32;
        let z0 = (lo.y * inv_cell).floor() as i32;
        let x1 = (hi.x * inv_cell).floor() as i32;
        let z1 = (hi.y * inv_cell).floor() as i32;
        let w = (x1 as i64 - x0 as i64 + 1).max(1) as usize;
        let h = (z1 as i64 - z0 as i64 + 1).max(1) as usize;
        if w.checked_mul(h).is_some_and(|n| n <= Self::MAX_CELLS) {
            let len = w * h;
            let mut counts = vec![0u32; len];
            for r in rows {
                let cx = ((r.spot.x * inv_cell).floor() as i32 - x0) as usize;
                let cz = ((r.spot.y * inv_cell).floor() as i32 - z0) as usize;
                counts[cz * w + cx] += 1;
            }
            let mut offsets = vec![0u32; len + 1];
            for i in 0..len {
                offsets[i + 1] = offsets[i] + counts[i];
            }
            let mut cursor = offsets[..len].to_vec();
            let mut items = vec![0u32; rows.len()];
            for (idx, r) in rows.iter().enumerate() {
                let cx = ((r.spot.x * inv_cell).floor() as i32 - x0) as usize;
                let cz = ((r.spot.y * inv_cell).floor() as i32 - z0) as usize;
                let bucket = cz * w + cx;
                items[cursor[bucket] as usize] = idx as u32;
                cursor[bucket] += 1;
            }
            Some(Self {
                inv_cell,
                max_foot,
                x0,
                z0,
                w,
                h,
                offsets,
                items,
                overflow: HashMap::with_hasher(BuildFx),
            })
        } else {
            let mut overflow: HashMap<CellId, Vec<u32>, BuildFx> = HashMap::with_hasher(BuildFx);
            for (idx, r) in rows.iter().enumerate() {
                let id = [
                    (r.spot.x * inv_cell).floor() as i32,
                    (r.spot.y * inv_cell).floor() as i32,
                ];
                overflow.entry(id).or_default().push(idx as u32);
            }
            Some(Self {
                inv_cell,
                max_foot,
                x0: 0,
                z0: 0,
                w: 0,
                h: 0,
                offsets: Vec::new(),
                items: Vec::new(),
                overflow,
            })
        }
    }

    #[inline]
    fn find_near(&self, rows: &[Stand], at: Vec2, foot: f32) -> Option<usize> {
        let reach = foot + self.max_foot;
        let ax = ((at.x - reach) * self.inv_cell).floor() as i32;
        let az = ((at.y - reach) * self.inv_cell).floor() as i32;
        let bx = ((at.x + reach) * self.inv_cell).floor() as i32;
        let bz = ((at.y + reach) * self.inv_cell).floor() as i32;
        let mut best_idx = usize::MAX;
        if self.w > 0 {
            let x_lo = (ax - self.x0).max(0) as usize;
            let z_lo = (az - self.z0).max(0) as usize;
            let x_hi = (bx - self.x0).min(self.w as i32 - 1);
            let z_hi = (bz - self.z0).min(self.h as i32 - 1);
            if x_hi < x_lo as i32 || z_hi < z_lo as i32 {
                return None;
            }
            for cz in z_lo..=z_hi as usize {
                let row = cz * self.w;
                for cx in x_lo..=x_hi as usize {
                    let b = row + cx;
                    let s = self.offsets[b] as usize;
                    let e = self.offsets[b + 1] as usize;
                    for &ri in &self.items[s..e] {
                        let i = ri as usize;
                        if i < best_idx {
                            let p = &rows[i];
                            let rad = p.foot + foot;
                            if p.spot.distance_squared(at) < rad * rad {
                                best_idx = i;
                            }
                        }
                    }
                }
            }
        } else {
            for cz in az..=bz {
                for cx in ax..=bx {
                    if let Some(bucket) = self.overflow.get(&[cx, cz]) {
                        for &ri in bucket {
                            let i = ri as usize;
                            if i < best_idx {
                                let p = &rows[i];
                                let rad = p.foot + foot;
                                if p.spot.distance_squared(at) < rad * rad {
                                    best_idx = i;
                                }
                            }
                        }
                    }
                }
            }
        }
        (best_idx != usize::MAX).then(|| rows[best_idx].pick)
    }
}

/// A map from a pick and a cell to what was worked out there.
type Kept<T> = Vec<RefCell<PickCache<T>>>;

/// The drawing, made ready to be asked often. Agrees with [`Shape::edge`].
#[derive(Clone, Debug)]
pub(crate) struct Drawn {
    outline: Vec<Vec2>,
    strokes: Vec<Pull>,
    stroke_grid: Option<StrokeGrid>,
    max_amount: f32,
    /// The line of a line.
    curve: Vec<Vec2>,
    spots: Vec<Vec2>,
    bounds: Option<(Vec2, Vec2)>,
}

/// Uniform grid indexing strokes overlapping each cell in original order (exact semantics when `d <= query_pad`).
#[derive(Clone, Debug)]
struct StrokeGrid {
    lo: Vec2,
    inv_cell: Vec2,
    w: usize,
    h: usize,
    query_pad: f32,
    offsets: Vec<u32>,
    indices: Vec<u16>,
}

impl StrokeGrid {
    const DIM: usize = 24;

    fn build(strokes: &[Pull], bounds: Option<(Vec2, Vec2)>, query_pad: f32) -> Option<Self> {
        if strokes.len() < 6 || strokes.len() > usize::from(u16::MAX) {
            return None;
        }
        let (lo, hi) = bounds?;
        let span = (hi - lo).max(Vec2::splat(1.0));
        let (w, h) = (Self::DIM, Self::DIM);
        let inv_cell = Vec2::new(w as f32 / span.x, h as f32 / span.y);
        let max_add_r = strokes
            .iter()
            .filter(|s| !s.erase)
            .map(|s| s.radius)
            .fold(0.0_f32, f32::max);
        let erase_pad = max_add_r + 1.0e-3;
        let add_pad = query_pad + 1.0e-3;
        let len = w * h;
        let mut counts = vec![0u32; len];
        let mut boxes = Vec::with_capacity(strokes.len());
        for s in strokes {
            let pad = s.radius + if s.erase { erase_pad } else { add_pad };
            let slo = ((s.lo - Vec2::splat(pad) - lo) * inv_cell).floor();
            let shi = ((s.hi + Vec2::splat(pad) - lo) * inv_cell).floor();
            let x0 = (slo.x as i32).clamp(0, w as i32 - 1) as usize;
            let z0 = (slo.y as i32).clamp(0, h as i32 - 1) as usize;
            let x1 = (shi.x as i32).clamp(0, w as i32 - 1) as usize;
            let z1 = (shi.y as i32).clamp(0, h as i32 - 1) as usize;
            boxes.push((x0, z0, x1, z1));
            for z in z0..=z1 {
                let row = z * w;
                for x in x0..=x1 {
                    counts[row + x] += 1;
                }
            }
        }
        let mut offsets = vec![0u32; len + 1];
        for i in 0..len {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut cursor = offsets[..len].to_vec();
        let mut indices = vec![0u16; offsets[len] as usize];
        for (si, &(x0, z0, x1, z1)) in boxes.iter().enumerate() {
            let idx = si as u16;
            for z in z0..=z1 {
                let row = z * w;
                for x in x0..=x1 {
                    let b = row + x;
                    indices[cursor[b] as usize] = idx;
                    cursor[b] += 1;
                }
            }
        }
        Some(Self {
            lo,
            inv_cell,
            w,
            h,
            query_pad,
            offsets,
            indices,
        })
    }

    #[inline]
    fn bucket(&self, p: Vec2) -> Option<&[u16]> {
        let q = (p - self.lo) * self.inv_cell;
        let x = q.x.floor() as i32;
        let z = q.y.floor() as i32;
        if x >= 0 && z >= 0 && (x as usize) < self.w && (z as usize) < self.h {
            let b = (z as usize) * self.w + (x as usize);
            Some(&self.indices[self.offsets[b] as usize..self.offsets[b + 1] as usize])
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CurveSeg {
    a: Vec2,
    ab: Vec2,
    inv_len_sq: f32,
}

#[derive(Clone, Copy, Debug)]
struct CurveChunk {
    lo: Vec2,
    hi: Vec2,
    start: usize,
    end: usize,
}

#[derive(Clone, Debug)]
struct Pull {
    points: Vec<Vec2>,
    segs: Vec<CurveSeg>,
    chunks: Vec<CurveChunk>,
    lo: Vec2,
    hi: Vec2,
    radius: f32,
    amount: f32,
    erase: bool,
}

impl Pull {
    const CHUNK_SEGS: usize = 8;

    fn new(points: Vec<Vec2>, radius: f32, amount: f32, erase: bool) -> Self {
        let lo = points.iter().copied().fold(Vec2::INFINITY, Vec2::min);
        let hi = points.iter().copied().fold(Vec2::NEG_INFINITY, Vec2::max);
        let mut segs = Vec::with_capacity(points.len().saturating_sub(1));
        for w in points.windows(2) {
            let ab = w[1] - w[0];
            segs.push(CurveSeg {
                a: w[0],
                ab,
                inv_len_sq: 1.0 / ab.length_squared().max(1.0e-12),
            });
        }
        let mut chunks = Vec::new();
        if segs.len() > Self::CHUNK_SEGS {
            let mut start = 0;
            while start < segs.len() {
                let end = (start + Self::CHUNK_SEGS).min(segs.len());
                let mut clo = Vec2::INFINITY;
                let mut chi = Vec2::NEG_INFINITY;
                for seg in &segs[start..end] {
                    let b = seg.a + seg.ab;
                    clo = clo.min(seg.a).min(b);
                    chi = chi.max(seg.a).max(b);
                }
                chunks.push(CurveChunk {
                    lo: clo,
                    hi: chi,
                    start,
                    end,
                });
                start = end;
            }
        }
        Self {
            points,
            segs,
            chunks,
            lo,
            hi,
            radius,
            amount,
            erase,
        }
    }

    #[inline]
    fn edge(&self, p: Vec2) -> f32 {
        self.dist(p) - self.radius
    }

    #[inline]
    fn dist(&self, p: Vec2) -> f32 {
        if self.segs.is_empty() {
            return self.points.first().map_or(f32::INFINITY, |a| p.distance(*a));
        }
        let mut best_sq = f32::INFINITY;
        if self.chunks.is_empty() {
            for seg in &self.segs {
                let t = ((p - seg.a).dot(seg.ab) * seg.inv_len_sq).clamp(0.0, 1.0);
                let q = seg.a + seg.ab * t;
                best_sq = best_sq.min(p.distance_squared(q));
            }
        } else {
            for ch in &self.chunks {
                let c = p.clamp(ch.lo, ch.hi);
                if p.distance_squared(c) >= best_sq {
                    continue;
                }
                for seg in &self.segs[ch.start..ch.end] {
                    let t = ((p - seg.a).dot(seg.ab) * seg.inv_len_sq).clamp(0.0, 1.0);
                    let q = seg.a + seg.ab * t;
                    best_sq = best_sq.min(p.distance_squared(q));
                }
            }
        }
        best_sq.sqrt()
    }

    /// Never more than [`Self::edge`], and quickly found.
    #[inline]
    fn at_least(&self, p: Vec2) -> f32 {
        let clamped = p.clamp(self.lo, self.hi);
        p.distance(clamped) - self.radius
    }

    #[inline]
    fn could_beat(&self, p: Vec2, limit: f32) -> bool {
        let thresh = limit + self.radius;
        if thresh <= 0.0 {
            return false;
        }
        let clamped = p.clamp(self.lo, self.hi);
        p.distance_squared(clamped) < thresh * thresh
    }
}

/// Metres to a line, and its nearest place (uses distance_squared in the loop, 1 sqrt at end).
fn to_curve(p: Vec2, l: &[Vec2]) -> (f32, Vec2) {
    let mut best_sq = f32::INFINITY;
    let mut best_q = p;
    if let [a] = l {
        return (p.distance(*a), *a);
    }
    for w in l.windows(2) {
        let ab = w[1] - w[0];
        let t = ((p - w[0]).dot(ab) / ab.length_squared().max(1.0e-12)).clamp(0.0, 1.0);
        let q = w[0] + ab * t;
        let d_sq = p.distance_squared(q);
        if d_sq < best_sq {
            best_sq = d_sq;
            best_q = q;
        }
    }
    (best_sq.sqrt(), best_q)
}

/// How much is left at so many metres from the edge, negative inside.
pub(crate) fn soft(edge: f32, over: f32) -> f32 {
    if over > 1.0e-3 {
        (0.3 - edge / over).clamp(0.0, 1.0)
    } else {
        f32::from(edge <= 0.0)
    }
}

impl Drawn {
    pub(crate) fn new(patch: &Patch) -> Self {
        let (mut outline, mut strokes, mut curve) = (Vec::new(), Vec::new(), Vec::new());
        let pulls = |s: &[crate::Stroke]| -> Vec<Pull> {
            let some = s.iter().filter(|s| !s.points.is_empty());
            some.map(|s| Pull::new(s.points.clone(), s.radius, s.amount, s.erase))
                .collect()
        };
        match &patch.shape {
            Shape::Painted(s) => strokes = pulls(s),
            Shape::Outline { points, strokes: s } => {
                outline.clone_from(points);
                strokes = pulls(s);
            }
            Shape::Line { points, width } => {
                curve = smooth_line(points, 0.5);
                if !curve.is_empty() {
                    strokes.push(Pull::new(curve.clone(), 0.5 * width, 1.0, false));
                }
            }
            Shape::Spots(_) => {}
        }
        let spots = match &patch.shape {
            Shape::Spots(s) => s.iter().map(|s| s.at).collect(),
            _ => Vec::new(),
        };
        let more = patch.rules.wider + patch.rules.soft_edge.max(0.0);
        let bounds = match &patch.shape {
            Shape::Spots(_) => None,
            s => s.bounds().map(|[a, b]| (a - more, b + more)),
        };
        let max_amount = strokes
            .iter()
            .filter(|s| !s.erase)
            .map(|s| s.amount.max(0.0))
            .fold(1.0_f32, f32::max);
        let stroke_grid = if outline.is_empty() && spots.is_empty() {
            let query_pad = patch.rules.wider.max(0.0) + 2.0 * patch.rules.soft_edge.max(0.0);
            StrokeGrid::build(&strokes, bounds, query_pad)
        } else {
            None
        };
        Self {
            outline,
            strokes,
            stroke_grid,
            max_amount,
            curve,
            spots,
            bounds,
        }
    }

    /// Metres from the edge, negative inside, and how thickly it was painted there.
    pub(crate) fn edge(&self, p: Vec2) -> (f32, f32) {
        let mut d = self.spots.iter().map(|s| s.distance(p)).fold(f32::INFINITY, f32::min);
        let n = self.outline.len();
        if n > 2 {
            let mut inside = false;
            let mut best_sq = d * d;
            for i in 0..n {
                let (a, b) = (self.outline[i], self.outline[(i + 1) % n]);
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(1.0e-12)).clamp(0.0, 1.0);
                best_sq = best_sq.min(p.distance_squared(a + ab * t));
                if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x
                {
                    inside = !inside;
                }
            }
            d = best_sq.sqrt();
            if inside {
                d = -d;
            }
        }
        let mut amount = 1.0;
        if let Some(grid) = &self.stroke_grid
            && let Some(bucket) = grid.bucket(p)
        {
            for &si in bucket {
                let s = &self.strokes[si as usize];
                if s.erase {
                    let least = s.at_least(p);
                    if -least > d {
                        d = d.max(-s.edge(p));
                    }
                } else if s.could_beat(p, d.max(0.0)) {
                    let e = s.edge(p);
                    if e <= 0.0 || e < d {
                        amount = s.amount;
                    }
                    d = d.min(e);
                }
            }
            if d <= grid.query_pad {
                return (d, amount);
            }
            d = f32::INFINITY;
            amount = 1.0;
        }
        for s in &self.strokes {
            if s.erase {
                let least = s.at_least(p);
                if -least > d {
                    d = d.max(-s.edge(p));
                }
            } else if s.could_beat(p, d.max(0.0)) {
                let e = s.edge(p);
                // the last one over a place says how thick
                if e <= 0.0 || e < d {
                    amount = s.amount;
                }
                d = d.min(e);
            }
        }
        (d, amount)
    }
}

struct Work<'a> {
    patch: &'a Patch,
    ground: &'a dyn Ground,
    clear: &'a (dyn Fn(Vec2) -> f32 + Sync),
    drawn: Drawn,
    /// The formulas for how many, how big and which way.
    own: [Option<Formula>; 3],
    /// The patches they ask about.
    others: HashMap<String, (Drawn, f32)>,
    sorts: Vec<Sort<'a>>,
    /// The strewn picks, the most important first.
    order: Vec<usize>,
    /// How thick a patch must be before so many of the tries are made, in even steps.
    needs: &'static [f32; 513],
    rows: Vec<Stand>,
    row_grid: Option<RowGrid>,
    cells: Kept<Cell>,
    stand: Kept<Vec<Stand>>,
}

impl<'a> Work<'a> {
    fn new(
        patch: &'a Patch,
        habits: &'a [Habits],
        Around { ground, clear, others }: Around<'a>,
    ) -> Self {
        let r = &patch.rules;
        let own = [&r.own.thick, &r.own.size, &r.own.facing].map(|t| Formula::read(t).ok().flatten());
        let most_follow = |f: &Follow| f.factor[0].max(f.factor[1]).max(0.0);
        let size_follow_max: f32 = r.size_follows.iter().map(most_follow).product();
        let own_size_max = own[1].as_ref().map_or(1.0, |f| f.reach()[1].clamp(0.0, Own::LARGEST));
        let size_scale_max = size_follow_max * own_size_max;
        let thick_follow_max: f32 = r.thick_follows.iter().map(most_follow).product();
        let own_thick_max = own[0].as_ref().map_or(1.0, |f| f.reach()[1].clamp(0.0, 50.0));
        let drawn = Drawn::new(patch);
        let thick_base_max = r.thick.max(0.0) * drawn.max_amount * thick_follow_max * own_thick_max;
        let asked = r.own.patches().into_iter().filter_map(|n| {
            let p = others.iter().find(|p| p.name.eq_ignore_ascii_case(&n))?;
            Some((n, (Drawn::new(p), p.rules.wider)))
        });
        let others = asked.collect();
        let whole: f32 = patch.mix.iter().map(|p| p.share.max(0.0)).sum();
        let line = matches!(patch.shape, Shape::Line { .. });
        let mut sorts: Vec<Sort> = patch
            .mix
            .iter()
            .zip(habits)
            .enumerate()
            .map(|(i, (pick, h))| {
                // its name counts and not its place in the mix, so others can come and go
                let twin = patch.mix[..i]
                    .iter()
                    .filter(|p| p.places_name() == pick.places_name())
                    .count();
                let tag = pick
                    .places_name()
                    .bytes()
                    .fold(twin as u64 + 1, |h, b| mix(h, u64::from(b)));
                let middle = 0.5 * (h.size[0] + h.size[1]);
                let half = 0.5 * (h.size[1] - h.size[0]) * r.vary.max(0.0);
                let least = (middle - half).max(0.15 * middle);
                let size = [least, (middle + half).max(least)].map(|s| s * r.size.max(0.01));
                let spacing = h.spacing.max(0.02);
                let cell = pick.cell.unwrap_or(spacing).max(0.02);
                let foot = FOOT * spacing;
                let mean = 0.65 * size[0] + 0.35 * size[1];
                let foot_area = std::f32::consts::PI * (foot * mean).powi(2);
                let tries = (FULL * cell * cell / foot_area).clamp(1.0, MOST_TRIES);
                let widest = foot * size[1] * size_scale_max;
                let clump = r.clump.unwrap_or(h.clump).clamp(0.0, 1.0);
                // Exact upper bound on Work::thick (noise-smoothed `group` is in [0, 1]).
                let thick_max = thick_base_max * (1.0 + clump * 1.3) * 1.0001;
                Sort {
                    habits: h,
                    tag: tag & 0x3F_FFFF,
                    share: pick.share.max(0.0) / whole.max(1.0e-6),
                    cell,
                    cell_inv: 1.0 / cell,
                    class: (h.rank, (cell.log2() / 1.6).round() as i32),
                    foot,
                    size,
                    clump,
                    strewn: !line || h.on_line == OnLine::Strew,
                    tries,
                    widest,
                    thick_max,
                    first_in_class: 0,
                    peers: Vec::new(),
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..sorts.len())
            .filter(|&s| sorts[s].strewn && sorts[s].share > 0.0)
            .collect();
        order.sort_by_key(|&s| std::cmp::Reverse(sorts[s].class));
        for s in 0..sorts.len() {
            let class = sorts[s].class;
            sorts[s].first_in_class = order.iter().position(|&o| sorts[o].class == class).unwrap_or(0);
            sorts[s].peers = order.iter().copied().filter(|&o| sorts[o].class == class).collect();
        }
        let pad_m = r.soft_edge.max(0.0) + 12.0;
        let padded_bounds = drawn.bounds.map(|(lo, hi)| (lo - pad_m, hi + pad_m));
        let cells: Kept<Cell> = sorts
            .iter()
            .map(|s| RefCell::new(PickCache::new(padded_bounds, s.cell_inv, 2)))
            .collect();
        let stand: Kept<Vec<Stand>> = sorts
            .iter()
            .map(|s| RefCell::new(PickCache::new(padded_bounds, s.cell_inv, 2)))
            .collect();
        let mut work = Self {
            patch,
            ground,
            clear,
            drawn,
            own,
            others,
            sorts,
            order,
            needs: needs(),
            rows: Vec::new(),
            row_grid: None,
            cells,
            stand,
        };
        work.rows = work.set_rows();
        work.row_grid = RowGrid::build(&work.rows);
        work
    }

    #[inline]
    fn cell_of(&self, s: usize, p: Vec2) -> CellId {
        let q = (p * self.sorts[s].cell_inv).floor();
        [q.x as i32, q.y as i32]
    }

    /// What a rule reads at a place.
    fn follow(&self, all: &[Follow], p: Vec2) -> f32 {
        all.iter()
            .map(|f| {
                f.at(match f.what {
                    FollowWhat::Height => self.ground.height(p.x, p.y),
                    FollowWhat::Slope => steep(self.ground.normal(p.x, p.y)),
                    FollowWhat::Depth => self.ground.depth(p.x, p.y),
                    FollowWhat::Edge => self.patch.rules.wider - self.drawn.edge(p).0,
                    FollowWhat::Way => self.ground.to_way(p.x, p.y),
                    FollowWhat::Patchy(m) => {
                        let n = noise(self.patch.seed ^ 0x9A7C, p / m.max(0.05));
                        (0.5 + 0.85 * n).clamp(0.0, 1.0)
                    }
                })
                .max(0.0)
            })
            .product()
    }

    /// What a formula reads at a place.
    fn read(&self, r: &Read, p: Vec2) -> f32 {
        let g = self.ground;
        let degrees = |v: Vec2| if v == Vec2::ZERO { 0.0 } else { v.x.atan2(v.y).to_degrees() };
        match r {
            Read::Height => g.height(p.x, p.y),
            Read::Slope => steep(g.normal(p.x, p.y)),
            Read::Depth => g.depth(p.x, p.y).max(0.0),
            Read::Edge => self.patch.rules.wider - self.drawn.edge(p).0,
            Read::Road => g.to_way(p.x, p.y),
            Read::Gap => (self.clear)(p).min(4.0),
            Read::X => p.x,
            Read::Z => p.y,
            Read::Chance => {
                let at = u64::from(p.x.to_bits()) << 32 | u64::from(p.y.to_bits());
                Rng(mix(self.patch.seed ^ 0xC4A2, at)).f()
            }
            Read::Downhill => {
                let n = g.normal(p.x, p.y);
                degrees(Vec2::new(n.x, n.z))
            }
            Read::ToRoad => degrees(self.way(p)),
            Read::On(m) => f32::from(g.matter(p.x, p.y) == *m),
            Read::Noise(m, k) => {
                let n = noise(self.patch.seed ^ 0xF0A7 ^ u64::from(*k) << 20, p / *m);
                (0.5 + 0.85 * n).clamp(0.0, 1.0)
            }
            Read::To(name) => self.others.get(name).map_or(f32::INFINITY, |(d, wider)| d.edge(p).0 - wider),
        }
    }

    /// A formula at a place, or 1 without one.
    fn own(&self, i: usize, p: Vec2) -> f32 {
        self.own[i].as_ref().map_or(1.0, |f| f.at(&|r| self.read(r, p)))
    }

    /// Towards the nearest way, or nowhere when there is none.
    fn way(&self, p: Vec2) -> Vec2 {
        let far = |d: Vec2| self.ground.to_way(p.x + d.x, p.y + d.y);
        let x = far(Vec2::NEG_X) - far(Vec2::X);
        let z = far(Vec2::NEG_Y) - far(Vec2::Y);
        let way = Vec2::new(x, z);
        if way.is_finite() { way } else { Vec2::ZERO }
    }

    /// Size that the rules give to everything here.
    fn scale(&self, p: Vec2) -> f32 {
        self.follow(&self.patch.rules.size_follows, p) * self.own(1, p).clamp(0.0, Own::LARGEST)
    }

    /// How many the rules let stand here.
    fn many(&self, p: Vec2) -> f32 {
        self.follow(&self.patch.rules.thick_follows, p) * self.own(0, p).clamp(0.0, 50.0)
    }

    /// How much of the drawing reaches this place: 1 well inside, 0 outside.
    fn cover(&self, p: Vec2) -> f32 {
        let (edge, amount) = self.drawn.edge(p);
        let d = edge - self.patch.rules.wider;
        let over = self.patch.rules.soft_edge;
        // no edge in nature is a drawn line
        let wander = if over > 1.0e-3 && d.abs() < 2.0 * over {
            0.7 * over * noise(self.patch.seed ^ 0xED6E, p / (1.7 * over))
        } else {
            0.0
        };
        soft(d + wander, over) * amount.max(0.0)
    }

    /// How thick the patch is for a pick here.
    fn thick(&self, s: usize, p: Vec2) -> f32 {
        let (sort, r) = (&self.sorts[s], &self.patch.rules);
        let mut want = r.thick.max(0.0) * self.cover(p);
        if want <= 0.0 {
            return 0.0;
        }
        if sort.clump > 0.0 {
            let m = 5.0 * sort.habits.spacing.max(0.02);
            let seed = self.patch.seed ^ sort.tag;
            let n = 0.75 * noise(seed ^ 0x6709, p / m) + 0.35 * noise(seed ^ 0x671B, p * 2.3 / m);
            let t = ((n + 0.12) / 0.4).clamp(0.0, 1.0);
            let group = t * t * (3.0 - 2.0 * t);
            // as many as without groups, but closer together
            want *= 1.0 + sort.clump * (2.3 * group - 1.0);
        }
        want * self.many(p)
    }

    /// The least thickness at which a try as late as this one is made.
    fn need(&self, s: usize, late: f32) -> f32 {
        let at = late.clamp(0.0, 1.0) * (self.needs.len() - 1) as f32;
        let i = (at as usize).min(self.needs.len() - 2);
        let (a, b) = (self.needs[i], self.needs[i + 1]);
        (a + (b - a) * (at - i as f32)) / self.sorts[s].share.max(1.0e-6)
    }

    #[inline]
    fn tries(&self, s: usize) -> f32 {
        self.sorts[s].tries
    }

    fn make_seat(&self, s: usize, id: CellId, i: u32) -> Seat {
        let sort = &self.sorts[s];
        let [x, z] = id.map(|c| u64::from(c as u16));
        let key = sort.tag << 42 | x << 26 | z << 10 | u64::from(i);
        let mut r = Rng(mix(self.patch.seed, key));
        let at = Vec2::new(id[0] as f32 + r.f(), id[1] as f32 + r.f()) * sort.cell;
        let late = ((i as f32 + r.f()) / self.tries(s)).min(1.0);
        // old ones are large and few
        let age = (1.0 - late).powi(2) * (0.5 + 0.5 * r.f());
        let size = sort.size[0] + (sort.size[1] - sort.size[0]) * age;
        let size = size * self.scale(at);
        Seat {
            key,
            at,
            late,
            need: self.need(s, late),
            size,
            foot: sort.foot * size,
        }
    }

    /// The seat with this key.
    fn seat(&self, key: SlotKey) -> Option<(usize, Seat)> {
        let s = self.sorts.iter().position(|s| s.tag == key >> 42)?;
        let id = [key >> 26, key >> 10].map(|c| i32::from(c as u16 as i16));
        let seat = self.make_seat(s, id, (key & 0x3FF) as u32);
        Some((s, seat))
    }

    fn cell(&self, s: usize, id: CellId) -> Rc<Cell> {
        if let Some(c) = self.cells[s].borrow().get(id) {
            return c;
        }
        let tries = self.tries(s).ceil() as u32;
        let seats: Vec<Seat> = (0..tries).map(|i| self.make_seat(s, id, i)).collect();
        let holds = RefCell::new(vec![None; seats.len()]);
        let c = Rc::new(Cell { seats, holds });
        self.cells[s].borrow_mut().insert(id, Rc::clone(&c));
        c
    }

    /// Largest room a thing of this pick may take.
    #[inline]
    fn widest(&self, s: usize) -> f32 {
        self.sorts[s].widest
    }

    /// Whether a seat holds its own: the ground is good, and no earlier one of its class that holds
    /// is too close. This looks at the pattern and the map and not at the drawing, so the drawing
    /// can change freely.
    fn holds(&self, s: usize, id: CellId, i: usize) -> bool {
        let cell = self.cell(s, id);
        if let Some(known) = cell.holds.borrow()[i] {
            return known;
        }
        let me = cell.seats[i];
        let free = self.stands(s, me.at, me.foot).is_ok() && !self.gives_way(s, &me);
        cell.holds.borrow_mut()[i] = Some(free);
        free
    }

    fn gives_way(&self, s: usize, me: &Seat) -> bool {
        for &o in &self.sorts[s].peers {
            let reach = Vec2::splat(me.foot + self.widest(o));
            let (a, b) = (
                self.cell_of(o, me.at - reach),
                self.cell_of(o, me.at + reach),
            );
            for z in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    let other = self.cell(o, [x, z]);
                    for (j, q) in other.seats.iter().enumerate() {
                        if (q.need, q.key) < (me.need, me.key)
                            && q.at.distance_squared(me.at) < (q.foot + me.foot).powi(2)
                            && self.holds(o, [x, z], j)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// What of the rows and of the first `n` strewn picks stands within `foot` of a place.
    fn in_the_way(&self, n: usize, at: Vec2, foot: f32) -> Option<usize> {
        let near = |p: &Stand| p.spot.distance_squared(at) < (p.foot + foot).powi(2);
        if let Some(grid) = &self.row_grid {
            if let Some(pick) = grid.find_near(&self.rows, at, foot) {
                return Some(pick);
            }
        } else if let Some(p) = self.rows.iter().find(|p| near(p)) {
            return Some(p.pick);
        }
        self.order[..n].iter().copied().find(|&o| {
            let reach = Vec2::splat(foot + self.widest(o));
            let (a, b) = (self.cell_of(o, at - reach), self.cell_of(o, at + reach));
            (a[1]..=b[1]).any(|z| (a[0]..=b[0]).any(|x| self.standing(o, [x, z]).iter().any(near)))
        })
    }

    /// Whether the ground is good for it.
    fn stands(&self, s: usize, at: Vec2, foot: f32) -> Result<(), Why> {
        let [lo, hi] = self.ground.bounds().map(Vec2::from);
        if !(at.cmpge(lo).all() && at.cmple(hi).all()) {
            return Err(Why::OffTheMap);
        }
        let h = self.sorts[s].habits;
        if !self.patch.rules.anywhere {
            let ways = h.on.contains(&Matter::Way);
            let matter = self.ground.matter(at.x, at.y);
            if !h.on.contains(&matter) && (matter == Matter::Way || !h.on.is_empty()) {
                return Err(Why::WrongGround);
            }
            let depth = self.ground.depth(at.x, at.y);
            if depth < h.depth[0] || h.floats && depth <= 0.0 {
                return Err(Why::TooShallow);
            }
            if depth > h.depth[1] {
                return Err(Why::TooDeep);
            }
            // the bed does not matter to what floats over it
            if !h.floats {
                let slope = steep(self.ground.normal(at.x, at.y));
                if slope > h.slope[1] {
                    return Err(Why::TooSteep);
                }
                if slope < h.slope[0] {
                    return Err(Why::TooLevel);
                }
            }
            if !ways && self.ground.to_way(at.x, at.y) < foot {
                return Err(Why::Blocked);
            }
        }
        if (self.clear)(at) < foot {
            return Err(Why::Blocked);
        }
        Ok(())
    }

    /// Everything of a pick that stands in a cell.
    fn standing(&self, s: usize, id: CellId) -> Rc<Vec<Stand>> {
        if let Some(c) = self.stand[s].borrow().get(id) {
            return c;
        }
        let cell = self.sorts[s].cell;
        let middle = Vec2::new(id[0] as f32 + 0.5, id[1] as f32 + 0.5) * cell;
        let r = &self.patch.rules;
        let far = 0.71 * cell + 1.5 * r.soft_edge.max(0.0) + r.wider;
        let mut out = Vec::new();
        if self.drawn.edge(middle).0 < far {
            let n = self.sorts[s].first_in_class;
            let thick_max = self.sorts[s].thick_max;
            for (i, seat) in self.cell(s, id).seats.iter().enumerate() {
                if seat.need < thick_max
                    && seat.need < self.thick(s, seat.at)
                    && self.holds(s, id, i)
                    && self.in_the_way(n, seat.at, seat.foot).is_none()
                {
                    out.push(Stand {
                        pick: s,
                        spot: seat.at,
                        foot: seat.foot,
                        place: self.grown(s, seat, None),
                    });
                }
            }
        }
        let out = Rc::new(out);
        self.stand[s].borrow_mut().insert(id, Rc::clone(&out));
        out
    }

    /// A seat as far as it has grown, or nothing yet.
    fn grown(&self, s: usize, seat: &Seat, front: Option<Vec2>) -> Option<Place> {
        let grown = self.growth(seat.late)?;
        // what stands at the rim stays a little smaller
        let rim = match front {
            Some(_) => 1.0,
            None => 0.7 + 0.3 * self.cover(seat.at).min(1.0),
        };
        Some(self.place(s, seat, grown * rim, front))
    }

    /// The old ones come up first, and the young ones follow.
    fn growth(&self, late: f32) -> Option<f32> {
        let born = 0.6 * late;
        let t = (self.patch.rules.grown.clamp(0.0, 1.0) - born) / (1.0 - born);
        (t > 0.0).then_some(0.15 + 0.85 * t * (2.0 - t))
    }

    fn place(&self, s: usize, seat: &Seat, grown: f32, front: Option<Vec2>) -> Place {
        let h = self.sorts[s].habits;
        let mut r = Rng(mix(mix(self.patch.seed, seat.key), 0x7A11));
        let any = r.dir();
        let front = front.unwrap_or_else(|| self.front(h.turn, seat.at, any));
        let size = seat.size * grown;
        Place {
            key: seat.key,
            pick: s,
            variant: (r.next() >> 33) as u32 % h.variants.max(1),
            at: self.foot(s, seat.at, size),
            turn: self.turned(s, seat.at, front),
            size,
            late: seat.late,
            depth: self.ground.depth(seat.at.x, seat.at.y),
        }
    }

    fn tilt(&self, s: usize) -> f32 {
        let h = self.sorts[s].habits;
        if h.floats {
            return 0.0;
        }
        let usual = h.tilt;
        self.patch.rules.tilt.unwrap_or(usual).clamp(0.0, 1.0)
    }

    /// Its place on the ground, down until its foot meets the ground all round.
    fn foot(&self, s: usize, at: Vec2, size: f32) -> Vec3 {
        let y = self.ground.height(at.x, at.y);
        if self.sorts[s].habits.floats {
            let water = self.ground.water(at.x, at.y).unwrap_or(y);
            return Vec3::new(at.x, water.max(y), at.y);
        }
        let foot = 0.6 * self.sorts[s].foot * size;
        let low = [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y]
            .map(|d| at + d * foot)
            .iter()
            .map(|p| self.ground.height(p.x, p.y))
            .fold(y, f32::min);
        Vec3::new(at.x, y + (low - y) * (1.0 - self.tilt(s)), at.y)
    }

    fn turned(&self, s: usize, at: Vec2, front: Vec2) -> Quat {
        let normal = self.ground.normal(at.x, at.y);
        let up = Vec3::Y.lerp(normal, self.tilt(s)).normalize_or(Vec3::Y);
        let x = up.cross(Vec3::new(front.x, 0.0, front.y));
        let x = x.normalize_or(up.any_orthonormal_vector());
        Quat::from_mat3(&Mat3::from_cols(x, up, x.cross(up)))
    }

    /// Which way it looks.
    fn front(&self, turn: Turn, p: Vec2, any: Vec2) -> Vec2 {
        if self.own[2].is_some() {
            return towards(self.own(2, p)) + 0.05 * any;
        }
        if let Some(deg) = self.patch.rules.facing {
            let a = deg.to_radians();
            // no two exactly alike
            return Vec2::new(a.sin(), a.cos()) + 0.12 * any;
        }
        match turn {
            Turn::Any => any,
            Turn::Downhill => {
                let n = self.ground.normal(p.x, p.y);
                let down = Vec2::new(n.x, n.z);
                // on level ground there is no downhill
                down.normalize_or_zero() * (down.length() * 6.0).min(1.0) + 0.3 * any
            }
            Turn::ToWay if !self.drawn.curve.is_empty() => {
                let way = to_curve(p, &self.drawn.curve).1 - p;
                way.normalize_or(any)
            }
            Turn::ToWay => self.way(p).normalize_or(any),
            Turn::ToWater => {
                let ring = [2.0f32, 6.0, 18.0, 54.0, 160.0];
                for m in ring {
                    let mut way = Vec2::ZERO;
                    for x in -2i8..=2 {
                        for z in -2i8..=2 {
                            let d = Vec2::new(f32::from(x), f32::from(z)) * 0.5;
                            let q = p + d * m;
                            if self.ground.depth(q.x, q.y) > 0.0 {
                                way += d.normalize_or_zero();
                            }
                        }
                    }
                    if way.length() > 0.5 {
                        return way.normalize();
                    }
                }
                any
            }
        }
    }

    /// The pick for a place that takes any of the mix.
    fn choose(&self, by: f32, of: impl Fn(&Sort) -> bool) -> Option<usize> {
        let all = || self.sorts.iter().enumerate().filter(|(_, s)| of(s));
        let mut left = by * all().map(|(_, s)| s.share).sum::<f32>();
        let mut last = None;
        for (i, s) in all().filter(|(_, s)| s.share > 0.0) {
            last = Some(i);
            left -= s.share;
            if left < 0.0 {
                break;
            }
        }
        last
    }

    /// One thing a spot, whatever the ground is like.
    fn spot(&self, i: usize) -> Option<Place> {
        let Shape::Spots(spots) = &self.patch.shape else {
            return None;
        };
        let spot = &spots[i];
        let key = 0x5907 << 32 | i as u64;
        let mut r = Rng(mix(self.patch.seed, key));
        let s = self.choose(r.f(), |_| true)?;
        let [a, b] = self.sorts[s].size;
        let vary = (0.5 * (a + b)) * (1.0 + 0.25 * (b - a) / (a + b) * (2.0 * r.f() - 1.0));
        let size = vary * spot.scale;
        let seat = Seat {
            key,
            at: spot.at,
            late: 0.0,
            need: 0.0,
            size,
            foot: self.sorts[s].foot * size,
        };
        let front = spot.yaw.map(towards);
        let any = self.front(self.sorts[s].habits.turn, spot.at, r.dir());
        self.grown(s, &seat, Some(front.unwrap_or(any)))
    }

    /// Things one after another along the line, on both sides of a wide one.
    fn set_rows(&self) -> Vec<Stand> {
        let mut out: Vec<Stand> = Vec::new();
        let Shape::Line { width, .. } = &self.patch.shape else {
            return out;
        };
        let row = |s: &Sort| s.habits.on_line == OnLine::Row;
        let l = &self.drawn.curve;
        if l.len() < 2 || !self.sorts.iter().any(|s| row(s) && s.share > 0.0) {
            return out;
        }
        let mut upto = vec![0.0f32];
        for w in l.windows(2) {
            upto.push(upto[upto.len() - 1] + w[0].distance(w[1]));
        }
        let long = upto[l.len() - 1];
        let off = 0.5 * width + self.patch.rules.wider;
        let least = self.sorts.iter().filter(|s| row(s)).map(|s| s.foot);
        let both = off > least.fold(f32::INFINITY, f32::min);
        let sides: &[f32] = if both { &[1.0, -1.0] } else { &[0.0] };
        for (k, side) in sides.iter().enumerate() {
            let mut gone = 0.0;
            for i in 0..100_000u64 {
                let key = 0x4035 << 32 | (k as u64) << 24 | i;
                let mut r = Rng(mix(self.patch.seed, key));
                let Some(s) = self.choose(r.f(), row) else {
                    break;
                };
                let sort = &self.sorts[s];
                let size = sort.size[0] + (sort.size[1] - sort.size[0]) * r.f();
                let half = 0.5 * sort.habits.spacing.max(0.02) * size;
                let half = half / self.patch.rules.thick.clamp(0.05, 1.25);
                gone += half;
                if gone > long {
                    break;
                }
                let j = upto.partition_point(|u| *u < gone).clamp(1, l.len() - 1);
                let way = l[j] - l[j - 1];
                let t = (gone - upto[j - 1]) / (upto[j] - upto[j - 1]).max(1.0e-6);
                let out_way = way.normalize_or(Vec2::X).perp() * *side;
                let at = l[j - 1] + way * t + out_way * off;
                gone += half;
                // a rule can thin a row out too, and make it lower
                if self.many(at) <= Rng(mix(self.patch.seed ^ 0x7417, key)).f() {
                    continue;
                }
                let size = size * self.scale(at);
                let foot = sort.foot * size;
                // on the inside of a bend they would crowd
                let crowd = |p: &Stand| p.spot.distance(at) < 0.9 * (p.foot + foot);
                if out.iter().any(crowd) || self.stands(s, at, foot).is_err() {
                    continue;
                }
                let front = if both {
                    -out_way
                } else {
                    way.normalize_or(Vec2::X).perp()
                };
                let front = match sort.habits.turn {
                    Turn::ToWay if self.patch.rules.facing.is_none() && self.own[2].is_none() => front,
                    other => self.front(other, at, r.dir()),
                };
                let seat = Seat {
                    key,
                    at,
                    late: 0.0,
                    need: 0.0,
                    size,
                    foot,
                };
                out.push(Stand {
                    pick: s,
                    spot: at,
                    foot,
                    place: self.grown(s, &seat, Some(front)),
                });
            }
        }
        out
    }

    fn touch(&self, p: &mut Place, e: &Edit) {
        if let Some(scale) = e.scale {
            p.size = scale;
        }
        let at = e.at.unwrap_or(Vec2::new(p.at.x, p.at.z));
        let front = p.turn * Vec3::Z;
        let front = e.yaw.map_or(Vec2::new(front.x, front.z), towards);
        p.turn = self.turned(p.pick, at, front);
        p.at = self.foot(p.pick, at, p.size);
        p.at.y += e.lift.unwrap_or(0.0);
        p.depth = self.ground.depth(at.x, at.y);
    }
}

/// See [`Work::needs`].
fn needs() -> &'static [f32; 513] {
    static NEEDS: OnceLock<[f32; 513]> = OnceLock::new();
    NEEDS.get_or_init(|| {
        // tries needed until so many stand: the last ones find hardly any room
        let tries = |thick: f32| {
            let full = 1.0 - (-1.5 * thick).exp();
            0.82 * thick * (1.0 + 2.0 * full.powi(4)) / FULL
        };
        let mut thick = 0.0;
        std::array::from_fn(|i| {
            while tries(thick) < i as f32 / 512.0 {
                thick += 0.002;
            }
            thick
        })
    })
}

/// Where +z points after a turn of so many degrees about the upright.
fn towards(yaw: f32) -> Vec2 {
    let (s, c) = yaw.to_radians().sin_cos();
    Vec2::new(s, c)
}

/// Degrees of a slope.
fn steep(normal: Vec3) -> f32 {
    normal.y.clamp(-1.0, 1.0).acos().to_degrees()
}

fn mix(a: u64, b: u64) -> u64 {
    Rng(a ^ b.wrapping_mul(0xD6E8_FEB8_6659_FD93)).next()
}

/// SplitMix64: whole numbers only, so a seed gives the same everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }

    /// Any way on the level.
    fn dir(&mut self) -> Vec2 {
        loop {
            let v = Vec2::new(2.0 * self.f() - 1.0, 2.0 * self.f() - 1.0);
            let l = v.length_squared();
            if l > 1.0e-3 && l <= 1.0 {
                return v / l.sqrt();
            }
        }
    }
}

/// Smooth noise with waves of about one, mostly within ±0.6.
fn noise(seed: u64, p: Vec2) -> f32 {
    let c = p.floor();
    let f = p - c;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let corner = |x: i32, y: i32| {
        let id = mix(seed, (c.x as i32).wrapping_add(x) as u32 as u64);
        let id = mix(id, (c.y as i32).wrapping_add(y) as u32 as u64);
        Rng(id).dir().dot(f - Vec2::new(x as f32, y as f32))
    };
    let row = |y: i32| {
        let (a, b) = (corner(0, y), corner(1, y));
        a + (b - a) * u.x
    };
    let (a, b) = (row(0), row(1));
    a + (b - a) * u.y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Areas, Pick, Plan, Shelf, Spot, Stroke, area};

    struct Hills;

    impl Ground for Hills {
        fn bounds(&self) -> [[f32; 2]; 2] {
            [[-500.0; 2], [500.0; 2]]
        }
        fn height(&self, x: f32, z: f32) -> f32 {
            2.0 * (x * 0.15).sin() + 1.5 * (z * 0.21).cos()
        }
        fn water(&self, x: f32, _z: f32) -> Option<f32> {
            (x < -20.0).then_some(6.0)
        }
    }

    fn free(_: Vec2) -> f32 {
        f32::INFINITY
    }

    fn square(x: f32, z: f32) -> Shape {
        let points = [[0.0, 0.0], [x, 0.0], [x, z], [0.0, z]];
        Shape::Outline {
            points: points.map(Vec2::from).to_vec(),
            strokes: Vec::new(),
        }
    }

    fn some() -> (Patch, Vec<Habits>) {
        let mut plan = Plan::default();
        let mut mix = vec![Pick::new("rock"), Pick::new("fern")];
        mix[0].share = 0.4;
        let id = plan.add("Wood", square(30.0, 20.0), mix);
        let habits = |spacing, rank| Habits {
            spacing,
            rank,
            size: [0.6, 1.4],
            tilt: 0.3,
            ..Habits::default()
        };
        (
            plan.get(id).unwrap().clone(),
            vec![habits(3.5, 1), habits(1.0, 0)],
        )
    }

    fn all(p: &Patch, h: &[Habits]) -> HashMap<SlotKey, Place> {
        let out = fill(p, h, &Hills, &free, None);
        let n = out.len();
        let map: HashMap<SlotKey, Place> = out.into_iter().map(|p| (p.key, p)).collect();
        assert_eq!(map.len(), n, "two places have one key");
        map
    }

    fn flat(p: &Place) -> Vec2 {
        Vec2::new(p.at.x, p.at.z)
    }

    #[test]
    fn as_many_as_the_spacing_says_and_never_too_close() {
        let (mut p, mut h) = some();
        p.mix.truncate(1);
        h.truncate(1);
        p.shape = square(100.0, 100.0);
        for clump in [0.0, 1.0] {
            p.rules.clump = Some(clump);
            let mut before = 0;
            for thick in [0.5, 1.0, 2.0] {
                p.rules.thick = thick;
                let out = fill(&p, &h, &Hills, &free, None);
                println!("clump {clump}, {thick} times: {} things", out.len());
                assert!(out.len() > before);
                before = out.len();
                if thick == 1.0 {
                    assert!((400..1200).contains(&out.len()));
                }
                for (i, a) in out.iter().enumerate() {
                    for b in &out[..i] {
                        let r = 0.99 * FOOT * 3.5 * (a.size + b.size);
                        assert!(flat(a).distance(flat(b)) > r);
                    }
                }
            }
        }
    }

    #[test]
    fn wider_ground_keeps_what_stands() {
        let (p, h) = some();
        let a = all(&p, &h);
        let mut wide = p.clone();
        wide.rules.wider = 6.0;
        let b = all(&wide, &h);
        assert!(b.len() > a.len() * 3 / 2);
        for q in a.values().filter(|q| q.pick == 0) {
            let r = b.get(&q.key).expect("a rock is gone");
            assert_eq!((flat(q), q.turn), (flat(r), r.turn));
        }
        // of the small ones only those at the old rim may give way to a new large one
        let gone = a.values().filter(|p| !b.contains_key(&p.key)).count();
        assert!(gone * 8 < a.len(), "{gone} of {}", a.len());
    }

    #[test]
    fn thicker_adds_and_moves_none() {
        let (mut p, h) = some();
        p.mix.truncate(1);
        let a = all(&p, &h);
        p.rules.thick = 2.0;
        let b = all(&p, &h);
        assert!(b.len() > a.len());
        assert!(a.iter().all(|(k, v)| b.get(k) == Some(v)));
        // also in a mix of things of one rank and about one size
        let (mut p, mut h) = some();
        h[0].rank = 0;
        h[0].spacing = 1.2;
        p.rules.clump = Some(0.3);
        let a = all(&p, &h);
        p.rules.thick = 1.8;
        p.rules.wider = 3.0;
        let b = all(&p, &h);
        assert!(b.len() > a.len() * 3 / 2);
        assert!(
            a.values()
                .all(|v| b.get(&v.key).is_some_and(|w| flat(w) == flat(v)))
        );
    }

    #[test]
    fn a_new_pick_leaves_the_others_where_they_were() {
        let (p, h) = some();
        let a = all(&p, &h);
        let (mut q, mut g) = (p, h);
        q.mix.insert(0, Pick::new("moss"));
        g.insert(
            0,
            Habits {
                rank: -1,
                spacing: 0.5,
                ..Habits::default()
            },
        );
        // shares are against each other, so keep the first two as thick as they were
        q.mix[0].share = 1.4;
        q.rules.thick = 2.0;
        let b = all(&q, &g);
        assert!(b.len() > a.len());
        assert!(
            a.iter()
                .all(|(k, v)| b.get(k).is_some_and(|w| w.at == v.at))
        );
    }

    #[test]
    fn growing_moves_nothing() {
        let (mut p, h) = some();
        let full = all(&p, &h);
        let mut before = 0;
        for grown in [0.0, 0.2, 0.5, 0.8] {
            p.rules.grown = grown;
            let now = all(&p, &h);
            assert!(now.len() >= before);
            before = now.len();
            for (k, v) in &now {
                assert!(flat(v) == flat(&full[k]) && v.size < full[k].size);
            }
        }
        assert!(before > full.len() / 2);
    }

    #[test]
    fn a_window_gives_just_what_the_whole_has_there() {
        let (p, h) = some();
        let w = Window {
            min: Vec2::new(8.0, 5.0),
            max: Vec2::new(17.0, 13.0),
        };
        let mut whole = fill(&p, &h, &Hills, &free, None);
        whole.retain(|p| w.holds(flat(p)));
        let mut part = fill(&p, &h, &Hills, &free, Some(w));
        whole.sort_by_key(|p| p.key);
        part.sort_by_key(|p| p.key);
        assert!(!part.is_empty());
        assert_eq!(whole, part);
    }

    #[test]
    fn strokes_add_and_erase_as_the_shape_says() {
        let (mut p, h) = some();
        let pull = |x: f32, radius, erase| Stroke {
            points: vec![
                Vec2::new(x, 0.0),
                Vec2::new(x, 20.0),
                Vec2::new(x + 8.0, 25.0),
            ],
            radius,
            amount: 1.0,
            erase,
        };
        p.shape = Shape::Painted(vec![
            pull(0.0, 6.0, false),
            pull(20.0, 5.0, false),
            pull(10.0, 3.0, true),
            pull(14.0, 1.0, false),
        ]);
        p.rules.soft_edge = 0.0;
        let drawn = Drawn::new(&p);
        for i in 0..4000 {
            let mut r = Rng(i);
            let q = Vec2::new(r.f() * 60.0 - 20.0, r.f() * 60.0 - 20.0);
            let (a, b) = (drawn.edge(q).0, p.shape.edge(q));
            // far out only the side counts
            assert!(
                (a > 0.0) == (b > 0.0) && (a - b).abs() < 1.0e-4,
                "{q} {a} {b}"
            );
        }
        let out = fill(&p, &h, &Hills, &free, None);
        assert!(out.len() > 50);
        assert!(out.iter().all(|q| p.shape.edge(flat(q)) <= 0.0));
    }

    #[test]
    fn what_was_there_before_stays_free() {
        let (p, h) = some();
        let road = |q: Vec2| (q.y - 10.0).abs() - 1.0;
        let out = fill(&p, &h, &Hills, &road, None);
        assert!(out.len() > 50);
        assert!(out.iter().all(|q| road(flat(q)) > 0.0));
    }

    #[test]
    fn it_says_why_a_place_stays_empty() {
        let (p, mut h) = some();
        let ask = |h: &[Habits], at: [f32; 2]| why(&p, h, Around { ground: &Hills, clear: &free, others: &[] }, 1, at.into());
        assert_eq!(ask(&h, [-10.0, -10.0]), Why::Outside);
        assert_eq!(ask(&h, [900.0, 0.0]), Why::OffTheMap);
        assert_eq!(ask(&h, [-30.0, 5.0]), Why::TooDeep);
        let mid = Vec2::new(15.0, 10.0);
        assert_eq!(why(&p, &h, Around { ground: &Hills, clear: &|_| 0.0, others: &[] }, 1, mid), Why::Blocked);
        let all = all(&p, &h);
        let rock = flat(all.values().find(|p| p.pick == 0).unwrap());
        assert_eq!(ask(&h, rock.into()), Why::Taken(0));
        h[1].slope = [0.0, 0.01];
        assert_eq!(ask(&h, [1.0, 10.0]), Why::TooSteep);
        h[1].slope = [80.0, 90.0];
        assert_eq!(ask(&h, [1.0, 10.0]), Why::TooLevel);
        h[1].on = &[Matter::Sand];
        assert_eq!(ask(&h, [1.0, 10.0]), Why::WrongGround);
    }

    #[test]
    fn hand_changes_stay_whatever_happens_to_the_patch() {
        let (mut p, h) = some();
        let before = fill(&p, &h, &Hills, &free, None);
        let (a, b, c) = (before[0], before[1], before[2]);
        let to = Vec2::new(70.0, -30.0);
        p.edits.insert(
            a.key,
            Edit {
                gone: true,
                ..Edit::default()
            },
        );
        let moved = Edit {
            at: Some(to),
            lift: Some(0.5),
            ..Edit::default()
        };
        p.edits.insert(b.key, moved);
        let turned = Edit {
            yaw: Some(90.0),
            scale: Some(3.0),
            ..Edit::default()
        };
        p.edits.insert(c.key, turned);
        let with = |p: &Patch| {
            let mut out = fill(p, &h, &Hills, &free, None);
            apply_edits(p, &h, &Hills, None, &mut out);
            out.into_iter()
                .map(|p| (p.key, p))
                .collect::<HashMap<_, _>>()
        };
        let now = with(&p);
        assert_eq!(now.len(), before.len() - 1);
        assert!(!now.contains_key(&a.key));
        assert_eq!(flat(&now[&b.key]), to);
        assert!(now[&b.key].at.y > Hills.height(to.x, to.y));
        assert!(now[&c.key].size == 3.0 && (now[&c.key].turn * Vec3::Z).x > 0.9);
        // the moved one stays when its patch is gone from under it
        p.shape = Shape::Painted(Vec::new());
        let left = with(&p);
        assert_eq!(left.len(), 1);
        assert_eq!(
            (left[&b.key].at, left[&b.key].pick),
            (now[&b.key].at, b.pick)
        );
    }

    #[test]
    fn spots_and_rows() {
        let (mut p, mut h) = some();
        let spot = |x: f32, yaw| Spot {
            at: Vec2::new(x, 0.0),
            yaw,
            scale: 1.0,
        };
        p.shape = Shape::Spots(vec![
            spot(0.0, Some(90.0)),
            spot(-40.0, None),
            spot(5.0, None),
        ]);
        let out = fill(&p, &h, &Hills, &free, None);
        assert_eq!(out.len(), 3);
        assert!((out[0].turn * Vec3::Z).x > 0.9);

        h[0].on_line = OnLine::Row;
        h[0].turn = Turn::ToWay;
        h[0].spacing = 6.0;
        p.shape = Shape::Line {
            points: vec![Vec2::ZERO, Vec2::new(30.0, 3.0), Vec2::new(60.0, 0.0)],
            width: 16.0,
        };
        let out = fill(&p, &h, &Hills, &free, None);
        let houses: Vec<_> = out.iter().filter(|p| p.pick == 0).collect();
        println!(
            "{} houses, {} ferns",
            houses.len(),
            out.len() - houses.len()
        );
        assert!(houses.len() > 12 && out.len() > houses.len());
        for q in &houses {
            let face = q.turn * Vec3::Z;
            assert!(
                face.z * (q.at.z - 1.5) < 0.0,
                "a house looks away from the street"
            );
        }
    }

    #[test]
    fn what_floats_lies_on_the_water_and_nowhere_else() {
        let (mut p, mut h) = some();
        p.shape = square(30.0, 20.0);
        p.shape.shift(Vec2::new(-35.0, 0.0));
        for h in &mut h {
            h.floats = true;
            h.depth = [0.0, 100.0];
        }
        let out = fill(&p, &h, &Hills, &free, None);
        assert!(out.len() > 20);
        for q in &out {
            assert!(q.at.y == 6.0 && q.at.x < -20.0 && (q.turn * Vec3::Y).y > 0.999);
        }
    }

    #[test]
    fn rules_follow_the_ground() {
        let (mut p, h) = some();
        p.rules.size_follows = vec![Follow {
            what: FollowWhat::Edge,
            from_to: [0.0, 8.0],
            factor: [0.3, 1.0],
        }];
        p.rules.thick_follows = vec![Follow {
            what: FollowWhat::Height,
            from_to: [0.0, 0.1],
            factor: [0.0, 1.0],
        }];
        let out = fill(&p, &h, &Hills, &free, None);
        assert!(!out.is_empty());
        for q in &out {
            assert!(Hills.height(q.at.x, q.at.z) > 0.0);
        }
        let mean = |rim: bool| {
            let v: Vec<f32> = out
                .iter()
                .filter(|q| (p.shape.edge(flat(q)) > -3.0) == rim)
                .map(|q| q.size)
                .collect();
            v.iter().sum::<f32>() / v.len() as f32
        };
        assert!(mean(true) < 0.8 * mean(false));
    }

    #[test]
    fn a_big_patch_fills_quickly() {
        let (mut p, h) = some();
        p.shape = square(200.0, 200.0);
        let t = std::time::Instant::now();
        let n = fill(&p, &h, &Hills, &free, None).len();
        println!("{n} things in {:?}", t.elapsed());
        let w = Window {
            min: Vec2::splat(100.0),
            max: Vec2::splat(106.0),
        };
        let t = std::time::Instant::now();
        let n = fill(&p, &h, &Hills, &free, Some(w)).len();
        println!("{n} things of a stroke in {:?}", t.elapsed());
        assert!(n > 0);
    }

    #[test]
    fn own_rules_decide_how_many_how_big_and_which_way() {
        let (mut p, h) = some();
        p.shape = square(80.0, 60.0);
        let mut other = p.clone();
        other.name = "Pond".into();
        other.shape = Shape::Painted(vec![Stroke { points: vec![Vec2::new(40.0, 30.0)], radius: 12.0, amount: 1.0, erase: false }]);
        let others = [other];
        let around = Around { ground: &Hills, clear: &free, others: &others };
        let everywhere = vec![vec![Window::EVERYWHERE]; 2];
        let before = fill_in(&p, &h, around, &everywhere);

        p.rules.own.thick = "slope < 12 and not in(\"pond\")".into();
        let some = fill_in(&p, &h, around, &everywhere);
        assert!(some.len() > 100 && some.len() < before.len());
        for a in &some {
            assert!(steep(Hills.normal(a.at.x, a.at.z)) < 12.0);
            assert!(flat(a).distance(Vec2::new(40.0, 30.0)) >= 12.0);
        }
        // the small ones come where the large ones left room, and nothing else moves
        let old: HashMap<SlotKey, Vec2> = before.iter().map(|a| (a.key, flat(a))).collect();
        assert!(some.iter().all(|a| old.get(&a.key).is_none_or(|o| *o == flat(a))));

        p.rules.own.size = "if(x < 40, 2, 0.5)".into();
        p.rules.own.thick.clear();
        p.rules.own.facing = "90".into();
        let sized = fill_in(&p, &h, around, &everywhere);
        let mean = |left: bool| {
            let s: Vec<f32> = sized.iter().filter(|a| a.pick == 0 && (a.at.x < 40.0) == left).map(|a| a.size).collect();
            s.iter().sum::<f32>() / s.len() as f32
        };
        assert!(mean(true) > 3.0 * mean(false));
        assert!(sized.iter().all(|a| (a.turn * Vec3::Z).x > 0.8));
        for (i, a) in sized.iter().enumerate() {
            for b in &sized[..i] {
                let r = |p: &Place| 0.99 * FOOT * h[p.pick].spacing * p.size;
                assert!(flat(a).distance(flat(b)) > r(a) + r(b));
            }
        }
        // a window agrees with its surroundings also under these rules
        let w = Window { min: Vec2::new(30.0, 10.0), max: Vec2::new(50.0, 35.0) };
        let mut part = fill_in(&p, &h, around, &[vec![w], vec![w]]);
        let mut whole: Vec<Place> = sized.into_iter().filter(|a| w.holds(flat(a))).collect();
        part.sort_by_key(|a| a.key);
        whole.sort_by_key(|a| a.key);
        assert_eq!(part, whole);

        // one that cannot be read does nothing
        p.rules.own = Own { thick: "slop <".into(), ..Own::default() };
        assert_eq!(fill_in(&p, &h, around, &everywhere).len(), before.len());
    }

    #[test]
    fn an_area_says_what_a_place_is_for() {
        let mut shelf = Shelf::default();
        shelf.add(Relax);
        let mut plan = Plan::default();
        let id = plan.add("By the pond", square(20.0, 10.0), vec![Pick::new("area.relax")]);
        plan.add("Bench", Shape::Spots(vec![Spot { at: Vec2::new(50.0, 0.0), yaw: None, scale: 1.0 }]), vec![Pick::new("area.relax")]);
        plan.patches[0].rules.soft_edge = 4.0;
        plan.patches[1].rules.soft_edge = 0.0;
        plan.patches[1].mix[0].settings.0.insert(area::REACH.into(), crate::Value::Number(3.0));
        plan.patches[1].mix[0].settings.0.insert(area::STRENGTH.into(), crate::Value::Number(0.5));
        let areas = Areas::of(&plan, &shelf);
        let much = |x: f32, z: f32| areas.much("area.relax", Vec2::new(x, z));
        assert_eq!([much(10.0, 5.0), much(50.0, 2.9), much(50.0, 3.1), much(30.0, 5.0)], [1.0, 0.5, 0.0, 0.0]);
        assert!(much(10.0, 0.0) > 0.0 && much(10.0, 0.0) < 0.5, "it fades towards the edge");
        assert_eq!(areas.at(Vec2::new(10.0, 5.0)).next().map(|a| a.0.patch), Some(id));
        plan.patches[0].hidden = true;
        assert_eq!(Areas::of(&plan, &shelf).all.len(), 1);
    }

    #[test]
    fn stroke_grid_with_erases_matches_shape_edge_exactly() {
        let mut strokes = Vec::new();
        for k in 0..16 {
            let x = (k % 4) as f32 * 10.0;
            let z = (k / 4) as f32 * 10.0;
            strokes.push(Stroke {
                points: vec![Vec2::new(x, z), Vec2::new(x + 8.0, z + 4.0)],
                radius: if k % 4 == 3 { 3.5 } else { 6.0 },
                amount: 1.0,
                erase: k % 4 == 3,
            });
        }
        let (mut p, _) = some();
        p.shape = Shape::Painted(strokes);
        p.rules.wider = 0.5;
        p.rules.soft_edge = 1.5;
        let drawn = Drawn::new(&p);
        assert!(drawn.stroke_grid.is_some());
        for i in 0..2000 {
            let mut r = Rng(i ^ 0x5EED_1234);
            let q = Vec2::new(r.f() * 60.0 - 10.0, r.f() * 60.0 - 10.0);
            let (a, b) = (drawn.edge(q).0, p.shape.edge(q));
            assert!(
                (a > 0.0) == (b > 0.0) && (a - b).abs() < 1.0e-4,
                "mismatch at {q}: drawn={a} shape={b}"
            );
        }
    }

    struct Relax;
    impl crate::Kind for Relax {
        fn card(&self) -> &crate::Card {
            static CARD: std::sync::OnceLock<crate::Card> = std::sync::OnceLock::new();
            CARD.get_or_init(|| crate::Card { id: "area.relax".into(), name: "Relax".into(), family: crate::Family::Areas, words: String::new() })
        }
        fn settings(&self) -> &[crate::Setting] {
            static ALL: std::sync::OnceLock<Vec<crate::Setting>> = std::sync::OnceLock::new();
            ALL.get_or_init(area::settings)
        }
        fn habits(&self, _: &crate::Settings) -> Habits {
            Habits::default()
        }
        fn grow(&self, _: &crate::Ask<'_>) -> Result<crate::Grown, String> {
            Ok(crate::Grown::default())
        }
    }
}
