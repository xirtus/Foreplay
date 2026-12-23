// SPDX-License-Identifier: MPL-2.0
//! GA4 Paged Structure-of-Arrays Geometry Detail (`foreplay-polyamour::geo_detail`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Attribution: Paged Copy-on-Write (`AttrPage`) and GA4 domain architecture adapts
//! MIT/Apache-2.0 patterns from `Stream` (paged constant-compressed SoA attributes),
//! `Blackjack` (procedural mesh/vertex-corner separation), `Graphite` (live spreadsheet
//! inspection), and `Manifold` (watertight topology preservation).

use crate::mesh::{PolyMesh, TriangulatedMesh};
use crate::selection_raycast::canonical_edge;
use crate::semantic_tags::PolyamourSemanticAttributes;
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

/// Edges of a rebuilt edge table, by lower point: the higher point and the table index.
pub(crate) struct EdgeRows {
    start: Vec<u32>,
    far: Vec<(u32, u32)>,
}

impl EdgeRows {
    /// Numbers the different edges of `uses` (lower point first) in the order they appear.
    fn new(uses: &[[u32; 2]]) -> Self {
        let points = uses.iter().map(|e| e[0] as usize + 1).max().unwrap_or(0);
        let mut fill = vec![0u32; points + 1];
        for e in uses {
            fill[e[0] as usize + 1] += 1;
        }
        for i in 0..points {
            fill[i + 1] += fill[i];
        }
        let mut all = vec![(0u32, 0u32); uses.len()];
        let mut at = fill.clone();
        for (i, e) in uses.iter().enumerate() {
            let k = &mut at[e[0] as usize];
            all[*k as usize] = (e[1], i as u32);
            *k += 1;
        }
        // keep the first use of each edge
        let mut start = Vec::with_capacity(points + 1);
        let mut far: Vec<(u32, u32)> = Vec::with_capacity(uses.len() / 2 + 1);
        let mut number = vec![u32::MAX; uses.len()];
        for p in 0..points {
            start.push(far.len() as u32);
            let row = &mut all[fill[p] as usize..fill[p + 1] as usize];
            row.sort_unstable();
            let begin = far.len();
            for &(b, i) in row.iter() {
                if far.len() == begin || far[far.len() - 1].0 != b {
                    far.push((b, i));
                    number[i as usize] = 0;
                }
            }
        }
        start.push(far.len() as u32);
        let mut next = 0;
        for n in number.iter_mut().filter(|n| **n == 0) {
            *n = next;
            next += 1;
        }
        for f in &mut far {
            f.1 = number[f.1 as usize];
        }
        Self { start, far }
    }

    fn iter(&self) -> impl Iterator<Item = ([u32; 2], usize)> + '_ {
        self.start.windows(2).enumerate().flat_map(|(p, w)| {
            self.far[w[0] as usize..w[1] as usize]
                .iter()
                .map(move |f| ([p as u32, f.0], f.1 as usize))
        })
    }

    pub(crate) fn find(&self, a: u32, b: u32) -> Option<usize> {
        let [a, b] = canonical_edge(a, b);
        let (s, e) = (self.start.get(a as usize)?, self.start.get(a as usize + 1)?);
        let row = &self.far[*s as usize..*e as usize];
        row.binary_search_by_key(&b, |f| f.0)
            .ok()
            .map(|k| row[k].1 as usize)
    }
}

/// Text formats such as JSON cannot encode composite map keys as object names.
/// Binary formats retain the existing map representation.
mod serde_composite_map {
    use super::*;

    pub fn serialize<K: Serialize, V: Serialize, S: Serializer>(
        entries: &BTreeMap<K, V>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            serializer.collect_seq(entries)
        } else {
            entries.serialize(serializer)
        }
    }

    pub fn deserialize<'de, K, V, D>(deserializer: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Ord + Deserialize<'de>,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum TextMap<K: Ord, V> {
            Entries(Vec<(K, V)>),
            Legacy(BTreeMap<K, V>),
        }

        if deserializer.is_human_readable() {
            match TextMap::deserialize(deserializer)? {
                TextMap::Entries(entries) => Ok(entries.into_iter().collect()),
                TextMap::Legacy(map) => Ok(map),
            }
        } else {
            BTreeMap::deserialize(deserializer)
        }
    }
}

pub(crate) mod serde_arc {
    use super::*;

    pub fn ser_arc<T: Serialize, S: Serializer>(arc: &Arc<T>, s: S) -> Result<S::Ok, S::Error> {
        (**arc).serialize(s)
    }

    pub fn de_arc<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Arc<T>, D::Error> {
        T::deserialize(d).map(Arc::new)
    }

    pub mod opt {
        use super::*;
        pub fn serialize<T: Serialize, S: Serializer>(
            val: &Option<Arc<T>>,
            s: S,
        ) -> Result<S::Ok, S::Error> {
            val.as_deref().serialize(s)
        }
        pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
            d: D,
        ) -> Result<Option<Arc<T>>, D::Error> {
            Option::<T>::deserialize(d).map(|o| o.map(Arc::new))
        }
    }

    pub mod vec {
        use super::*;
        pub fn serialize<T: Serialize, S: Serializer>(
            val: &[Arc<T>],
            s: S,
        ) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeSeq;
            let mut seq = s.serialize_seq(Some(val.len()))?;
            for item in val {
                seq.serialize_element(&**item)?;
            }
            seq.end()
        }
        pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
            d: D,
        ) -> Result<Vec<Arc<T>>, D::Error> {
            Vec::<T>::deserialize(d).map(|v| v.into_iter().map(Arc::new).collect())
        }
    }
}

/// Standard page size for GA4 paged attribute columns (`1024` elements per page).
pub const PAGE_SIZE: usize = 1024;

/// Strict 4 GA4 attribute domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AttrDomain {
    /// Unique spatial positions (`$P`), never duplicated by UV or hard-normal seams.
    Point,
    /// Face-corners (`point_ref`, `uv0`, `uv1`, hard `N`, `tangent`).
    Vertex,
    /// Polygons, polylines, packed instances, or VDB volumes (`material_id`, `hole_flag`, `fracture_piece_id`).
    Primitive,
    /// Global strata, seed, and scene metadata.
    Detail,
}

/// Bitset group domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GroupDomain {
    Point,
    Edge,
    Prim,
}

/// Attribute data types supported by [`AttrColumn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AttrType {
    F32,
    I32,
    U32,
    Vec2,
    Vec3,
    Vec4,
    Quat,
    Mat4,
    InternedStr,
}

/// Topology-aware interpolation rules applied when splitting edges, subdividing faces,
/// or transferring attributes across surfaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttrInterpRule {
    Lerp,
    Barycentric,
    CopyParent,
    Max,
    OrBitmask,
    RecomputeNormal,
}

/// Packed primitive payload kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PackedGeoKind {
    Geometry,
    Fragment,
    Disk,
}

/// Single page of up to [`PAGE_SIZE`] elements with constant-page compression for `O(1)` CoW.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AttrPage<T> {
    Constant(T),
    Dense(
        #[serde(
            serialize_with = "serde_arc::ser_arc",
            deserialize_with = "serde_arc::de_arc"
        )]
        Arc<Vec<T>>,
    ),
}

impl<T: Clone + PartialEq> AttrPage<T> {
    #[inline]
    pub fn get(&self, local_idx: usize) -> T {
        match self {
            Self::Constant(v) => v.clone(),
            Self::Dense(buf) => buf[local_idx].clone(),
        }
    }

    /// Sets an element at `local_idx` inside a page of logical size `page_len`,
    /// preserving constant-page compression whenever possible and performing `O(1)`
    /// page-level CoW on shared `Dense` pages.
    pub fn set(&mut self, local_idx: usize, page_len: usize, value: T) {
        match self {
            Self::Constant(cur) => {
                if *cur == value {
                    return;
                }
                let mut vec = vec![cur.clone(); page_len.max(local_idx + 1)];
                vec[local_idx] = value;
                *self = Self::Dense(Arc::new(vec));
            }
            Self::Dense(arc) => {
                if arc.get(local_idx).is_some_and(|v| *v == value) {
                    return;
                }
                let vec = Arc::make_mut(arc);
                if local_idx >= vec.len() {
                    let fill = vec.last().cloned().unwrap_or_else(|| value.clone());
                    vec.resize(local_idx + 1, fill);
                }
                vec[local_idx] = value;
            }
        }
    }

    /// Same page as `n` calls of [`Self::set`] on `at..at + n`, with one look at the storage.
    fn write_run(&mut self, at: usize, page_len: usize, n: usize, value: impl Fn(usize) -> T) {
        let mut j = 0;
        if let Self::Constant(cur) = self {
            while j < n && value(j) == *cur {
                j += 1;
            }
            if j == n {
                return;
            }
            *self = Self::Dense(Arc::new(vec![cur.clone(); page_len.max(at + n)]));
        }
        if let Self::Dense(arc) = self {
            if arc.len() < at + n {
                for j in j..n {
                    self.set(at + j, page_len, value(j));
                }
                return;
            }
            // A page that already holds the values stays shared.
            while j < n && arc[at + j] == value(j) {
                j += 1;
            }
            if j < n {
                for (k, slot) in Arc::make_mut(arc)[at + j..at + n].iter_mut().enumerate() {
                    let v = value(j + k);
                    // Not a plain store: `set` keeps the old value when the two compare equal.
                    if *slot != v {
                        *slot = v;
                    }
                }
            }
        }
    }

    /// Collapses a `Dense` page to `Constant` if all active elements are identical.
    pub fn try_collapse(&mut self, active_len: usize) {
        if let Self::Dense(arc) = self {
            let n = active_len.min(arc.len());
            if n == 0 {
                return;
            }
            let first = &arc[0];
            if arc[..n].iter().all(|v| v == first) {
                *self = Self::Constant(first.clone());
            }
        }
    }

    pub fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }
}

/// Paged SoA column backed by 1024-element [`AttrPage`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PagedColumn<T> {
    pub pages: Vec<AttrPage<T>>,
    pub len: usize,
    pub default_value: T,
}

/// Columns at least this long are read and written by several threads.
const PARALLEL_LEN: usize = 64 * 1024;

impl<T: Clone + PartialEq + Send + Sync> PagedColumn<T> {
    pub fn new(len: usize, default_value: T) -> Self {
        let num_pages = len.div_ceil(PAGE_SIZE);
        let pages = (0..num_pages)
            .map(|_| AttrPage::Constant(default_value.clone()))
            .collect();
        Self {
            pages,
            len,
            default_value,
        }
    }

    pub fn from_vec(values: Vec<T>, default_value: T) -> Self {
        let len = values.len();
        let page = |chunk: &[T]| {
            let first = &chunk[0];
            if chunk.iter().all(|v| v == first) {
                AttrPage::Constant(first.clone())
            } else {
                AttrPage::Dense(Arc::new(chunk.to_vec()))
            }
        };
        let pages = if len < PARALLEL_LEN {
            values.chunks(PAGE_SIZE).map(page).collect()
        } else {
            values.par_chunks(PAGE_SIZE).map(page).collect()
        };
        Self {
            pages,
            len,
            default_value,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn constant_page_count(&self) -> usize {
        self.pages.iter().filter(|p| p.is_constant()).count()
    }

    pub fn is_all_constant(&self) -> bool {
        if self.pages.is_empty() {
            return true;
        }
        let Some(first_val) = self.get(0) else {
            return true;
        };
        self.pages.iter().all(|p| match p {
            AttrPage::Constant(v) => *v == first_val,
            AttrPage::Dense(_) => false,
        })
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<T> {
        if idx >= self.len {
            return None;
        }
        let page_idx = idx / PAGE_SIZE;
        let local_idx = idx % PAGE_SIZE;
        self.pages.get(page_idx).map(|p| p.get(local_idx))
    }

    #[inline]
    pub fn get_or_default(&self, idx: usize) -> T {
        self.get(idx).unwrap_or_else(|| self.default_value.clone())
    }

    pub fn set(&mut self, idx: usize, value: T) {
        if idx >= self.len {
            self.resize(idx + 1);
        }
        let page_idx = idx / PAGE_SIZE;
        let local_idx = idx % PAGE_SIZE;
        let page_len = self.page_active_len(page_idx);
        if let Some(page) = self.pages.get_mut(page_idx) {
            page.set(local_idx, page_len, value);
        }
    }

    /// Same column as `set(base + i, value(i))` for `i` in `0..n`, page by page.
    pub(crate) fn write_run(&mut self, base: usize, n: usize, value: impl Fn(usize) -> T + Sync) {
        if n == 0 {
            return;
        }
        if base + n > self.len {
            self.resize(base + n);
        }
        let len = self.len;
        let first = base / PAGE_SIZE;
        let last = (base + n - 1) / PAGE_SIZE;
        let write = |k: usize, page: &mut AttrPage<T>| {
            let start = (first + k) * PAGE_SIZE;
            let (a, b) = (base.max(start), (base + n).min(start + PAGE_SIZE));
            page.write_run(a - start, (len - start).min(PAGE_SIZE), b - a, |j| {
                value(a - base + j)
            });
        };
        let pages = &mut self.pages[first..=last];
        if n < PARALLEL_LEN {
            pages.iter_mut().enumerate().for_each(|(k, p)| write(k, p));
        } else {
            pages
                .par_iter_mut()
                .enumerate()
                .for_each(|(k, p)| write(k, p));
        }
    }

    pub fn push(&mut self, value: T) -> usize {
        let idx = self.len;
        let page_idx = idx / PAGE_SIZE;
        let local_idx = idx % PAGE_SIZE;
        if page_idx >= self.pages.len() {
            self.pages.push(AttrPage::Constant(value));
            self.len += 1;
            return idx;
        }
        self.len += 1;
        let page_len = self.page_active_len(page_idx);
        self.pages[page_idx].set(local_idx, page_len, value);
        idx
    }

    pub fn resize(&mut self, new_len: usize) {
        if new_len == self.len {
            return;
        }
        if new_len < self.len {
            let needed_pages = new_len.div_ceil(PAGE_SIZE);
            self.pages.truncate(needed_pages);
            if let Some(last) = self.pages.last_mut() {
                let rem = new_len % PAGE_SIZE;
                let active = if rem == 0 && new_len > 0 {
                    PAGE_SIZE
                } else {
                    rem
                };
                if let AttrPage::Dense(arc) = last
                    && arc.len() > active
                {
                    Arc::make_mut(arc).truncate(active);
                }
            }
            self.len = new_len;
            return;
        }
        // Growing: fill gap in current last page if partial, then add constant pages.
        let old_len = self.len;
        let old_rem = old_len % PAGE_SIZE;
        if old_rem != 0 && !self.pages.is_empty() {
            let last_idx = self.pages.len() - 1;
            let target_in_last = new_len.min((last_idx + 1) * PAGE_SIZE) - last_idx * PAGE_SIZE;
            if let AttrPage::Dense(arc) = &mut self.pages[last_idx] {
                if arc.len() < target_in_last {
                    Arc::make_mut(arc).resize(target_in_last, self.default_value.clone());
                }
            } else if let AttrPage::Constant(c) = &self.pages[last_idx]
                && *c != self.default_value
            {
                let mut vec = vec![c.clone(); target_in_last];
                for slot in &mut vec[old_rem..] {
                    *slot = self.default_value.clone();
                }
                self.pages[last_idx] = AttrPage::Dense(Arc::new(vec));
            }
        }
        let needed_pages = new_len.div_ceil(PAGE_SIZE);
        while self.pages.len() < needed_pages {
            self.pages
                .push(AttrPage::Constant(self.default_value.clone()));
        }
        self.len = new_len;
    }

    pub fn fill_constant(&mut self, value: T) {
        for p in &mut self.pages {
            *p = AttrPage::Constant(value.clone());
        }
    }

    pub fn collapse_constant_pages(&mut self) {
        let num_pages = self.pages.len();
        for p_idx in 0..num_pages {
            let active = self.page_active_len(p_idx);
            self.pages[p_idx].try_collapse(active);
        }
    }

    pub fn to_vec(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        for (p_idx, page) in self.pages.iter().enumerate() {
            let active = self.page_active_len(p_idx);
            match page {
                AttrPage::Constant(v) => out.resize(out.len() + active, v.clone()),
                AttrPage::Dense(arc) => {
                    let take = active.min(arc.len());
                    out.extend_from_slice(&arc[..take]);
                    for _ in take..active {
                        out.push(self.default_value.clone());
                    }
                }
            }
        }
        out
    }

    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        (0..self.len).filter_map(|i| self.get(i))
    }

    #[inline]
    fn page_active_len(&self, page_idx: usize) -> usize {
        let start = page_idx * PAGE_SIZE;
        self.len.saturating_sub(start).min(PAGE_SIZE)
    }
}

impl<T: Clone + PartialEq + Send + Sync> PagedColumn<T> {
    /// Same result as [`Self::set`] on every element for which `f` has a value, in order.
    /// Pages are independent, so they run in parallel.
    pub(crate) fn set_each(&mut self, f: impl Fn(usize) -> Option<T> + Sync) {
        use rayon::prelude::*;
        let (len, default) = (self.len, &self.default_value);
        let page = |(pi, page): (usize, &mut AttrPage<T>)| {
            let base = pi * PAGE_SIZE;
            let active = len.saturating_sub(base).min(PAGE_SIZE);
            let mut from = 0;
            if let AttrPage::Constant(cur) = page {
                let first =
                    (0..active).find_map(|i| f(base + i).filter(|v| *v != *cur).map(|v| (i, v)));
                let Some((i, v)) = first else { return };
                let mut buf = vec![cur.clone(); active];
                buf[i] = v;
                from = i + 1;
                *page = AttrPage::Dense(Arc::new(buf));
            }
            if let AttrPage::Dense(buf) = page {
                let buf = Arc::make_mut(buf);
                if buf.len() < active {
                    buf.resize(active, default.clone());
                }
                for (i, slot) in buf[..active].iter_mut().enumerate().skip(from) {
                    if let Some(v) = f(base + i)
                        && *slot != v
                    {
                        *slot = v;
                    }
                }
            }
        };
        if self.pages.len() < 4 {
            self.pages.iter_mut().enumerate().for_each(page);
        } else {
            self.pages.par_iter_mut().enumerate().for_each(page);
        }
    }
}

/// Typed SoA attribute column stored in [`GeoDetail`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AttrColumn {
    F32(PagedColumn<f32>),
    I32(PagedColumn<i32>),
    U32(PagedColumn<u32>),
    Vec2(PagedColumn<[f32; 2]>),
    Vec3(PagedColumn<[f32; 3]>),
    Vec4(PagedColumn<[f32; 4]>),
    Quat(PagedColumn<[f32; 4]>),
    Mat4(PagedColumn<[f32; 16]>),
    InternedStr(PagedColumn<u32>),
}

/// Dynamic owned attribute value for spreadsheet inspection, detail queries, and scripting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AttrValue {
    F32(f32),
    I32(i32),
    U32(u32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Quat([f32; 4]),
    Mat4([f32; 16]),
    InternedStr(u32, String),
}

impl AttrColumn {
    pub fn new_default(kind: AttrType, len: usize) -> Self {
        match kind {
            AttrType::F32 => Self::F32(PagedColumn::new(len, 0.0)),
            AttrType::I32 => Self::I32(PagedColumn::new(len, 0)),
            AttrType::U32 => Self::U32(PagedColumn::new(len, 0)),
            AttrType::Vec2 => Self::Vec2(PagedColumn::new(len, [0.0, 0.0])),
            AttrType::Vec3 => Self::Vec3(PagedColumn::new(len, [0.0, 0.0, 0.0])),
            AttrType::Vec4 => Self::Vec4(PagedColumn::new(len, [0.0, 0.0, 0.0, 0.0])),
            AttrType::Quat => Self::Quat(PagedColumn::new(len, [0.0, 0.0, 0.0, 1.0])),
            AttrType::Mat4 => Self::Mat4(PagedColumn::new(len, Mat4::IDENTITY.to_cols_array())),
            AttrType::InternedStr => Self::InternedStr(PagedColumn::new(len, 0)),
        }
    }

    pub fn kind(&self) -> AttrType {
        match self {
            Self::F32(_) => AttrType::F32,
            Self::I32(_) => AttrType::I32,
            Self::U32(_) => AttrType::U32,
            Self::Vec2(_) => AttrType::Vec2,
            Self::Vec3(_) => AttrType::Vec3,
            Self::Vec4(_) => AttrType::Vec4,
            Self::Quat(_) => AttrType::Quat,
            Self::Mat4(_) => AttrType::Mat4,
            Self::InternedStr(_) => AttrType::InternedStr,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(c) => c.len(),
            Self::I32(c) => c.len(),
            Self::U32(c) => c.len(),
            Self::Vec2(c) => c.len(),
            Self::Vec3(c) => c.len(),
            Self::Vec4(c) => c.len(),
            Self::Quat(c) => c.len(),
            Self::Mat4(c) => c.len(),
            Self::InternedStr(c) => c.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn resize(&mut self, new_len: usize) {
        match self {
            Self::F32(c) => c.resize(new_len),
            Self::I32(c) => c.resize(new_len),
            Self::U32(c) => c.resize(new_len),
            Self::Vec2(c) => c.resize(new_len),
            Self::Vec3(c) => c.resize(new_len),
            Self::Vec4(c) => c.resize(new_len),
            Self::Quat(c) => c.resize(new_len),
            Self::Mat4(c) => c.resize(new_len),
            Self::InternedStr(c) => c.resize(new_len),
        }
    }

    pub fn is_all_constant(&self) -> bool {
        match self {
            Self::F32(c) => c.is_all_constant(),
            Self::I32(c) => c.is_all_constant(),
            Self::U32(c) => c.is_all_constant(),
            Self::Vec2(c) => c.is_all_constant(),
            Self::Vec3(c) => c.is_all_constant(),
            Self::Vec4(c) => c.is_all_constant(),
            Self::Quat(c) => c.is_all_constant(),
            Self::Mat4(c) => c.is_all_constant(),
            Self::InternedStr(c) => c.is_all_constant(),
        }
    }

    pub fn collapse_constant_pages(&mut self) {
        match self {
            Self::F32(c) => c.collapse_constant_pages(),
            Self::I32(c) => c.collapse_constant_pages(),
            Self::U32(c) => c.collapse_constant_pages(),
            Self::Vec2(c) => c.collapse_constant_pages(),
            Self::Vec3(c) => c.collapse_constant_pages(),
            Self::Vec4(c) => c.collapse_constant_pages(),
            Self::Quat(c) => c.collapse_constant_pages(),
            Self::Mat4(c) => c.collapse_constant_pages(),
            Self::InternedStr(c) => c.collapse_constant_pages(),
        }
    }

    /// Reads an element as a dynamic [`AttrValue`].
    pub fn get_value(&self, idx: usize, interner: &StringInterner) -> Option<AttrValue> {
        match self {
            Self::F32(c) => c.get(idx).map(AttrValue::F32),
            Self::I32(c) => c.get(idx).map(AttrValue::I32),
            Self::U32(c) => c.get(idx).map(AttrValue::U32),
            Self::Vec2(c) => c.get(idx).map(AttrValue::Vec2),
            Self::Vec3(c) => c.get(idx).map(AttrValue::Vec3),
            Self::Vec4(c) => c.get(idx).map(AttrValue::Vec4),
            Self::Quat(c) => c.get(idx).map(AttrValue::Quat),
            Self::Mat4(c) => c.get(idx).map(AttrValue::Mat4),
            Self::InternedStr(c) => c
                .get(idx)
                .map(|id| AttrValue::InternedStr(id, interner.resolve(id).to_string())),
        }
    }

    /// Writes a dynamic [`AttrValue`] into `idx`.
    pub fn set_value(&mut self, idx: usize, val: AttrValue) {
        match (self, val) {
            (Self::F32(c), AttrValue::F32(v)) => c.set(idx, v),
            (Self::I32(c), AttrValue::I32(v)) => c.set(idx, v),
            (Self::U32(c), AttrValue::U32(v)) => c.set(idx, v),
            (Self::Vec2(c), AttrValue::Vec2(v)) => c.set(idx, v),
            (Self::Vec3(c), AttrValue::Vec3(v)) => c.set(idx, v),
            (Self::Vec4(c), AttrValue::Vec4(v)) => c.set(idx, v),
            (Self::Quat(c), AttrValue::Quat(v)) => c.set(idx, v),
            (Self::Mat4(c), AttrValue::Mat4(v)) => c.set(idx, v),
            (Self::InternedStr(c), AttrValue::InternedStr(id, _)) => c.set(idx, id),
            (Self::InternedStr(c), AttrValue::U32(id)) => c.set(idx, id),
            _ => {}
        }
    }

    /// Copies element `src_idx` from `src` into `dst_idx` of `self`.
    pub fn copy_from(&mut self, dst_idx: usize, src: &AttrColumn, src_idx: usize) {
        match (self, src) {
            (Self::F32(d), Self::F32(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::I32(d), Self::I32(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::U32(d), Self::U32(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::Vec2(d), Self::Vec2(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::Vec3(d), Self::Vec3(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::Vec4(d), Self::Vec4(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::Quat(d), Self::Quat(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::Mat4(d), Self::Mat4(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            (Self::InternedStr(d), Self::InternedStr(s)) => {
                if let Some(v) = s.get(src_idx) {
                    d.set(dst_idx, v);
                }
            }
            _ => {}
        }
    }

    /// Same column as `copy_from(base + i, src, at(i))` for `i` in `0..n`.
    pub(crate) fn copy_run(
        &mut self,
        base: usize,
        src: &AttrColumn,
        n: usize,
        at: impl Fn(usize) -> usize + Sync,
    ) {
        macro_rules! go {
            ($($v:ident),*) => {
                match (self, src) {
                    $((Self::$v(d), Self::$v(s)) => {
                        if (0..n).all(|i| at(i) < s.len()) {
                            d.write_run(base, n, |i| s.get_or_default(at(i)));
                        } else {
                            for i in 0..n {
                                if let Some(v) = s.get(at(i)) {
                                    d.set(base + i, v);
                                }
                            }
                        }
                    })*
                    _ => {}
                }
            };
        }
        go!(F32, I32, U32, Vec2, Vec3, Vec4, Quat, Mat4, InternedStr);
    }

    /// Same column as `set_value(i, value(i))` for every `i` in `0..n` with a value of the
    /// column's own type.
    pub(crate) fn fill_values(
        &mut self,
        n: usize,
        value: impl Fn(usize) -> Option<AttrValue> + Sync + Send,
    ) {
        macro_rules! go {
            ($($v:ident),*) => {
                match self {
                    $(Self::$v(d) => {
                        let vals: Vec<_> = (0..n)
                            .into_par_iter()
                            .with_min_len(2048)
                            .map(|i| match value(i) {
                                Some(AttrValue::$v(v)) => v,
                                _ => d.get_or_default(i),
                            })
                            .collect();
                        d.write_run(0, n, |i| vals[i]);
                    })*
                    Self::InternedStr(d) => {
                        let vals: Vec<u32> = (0..n)
                            .into_par_iter()
                            .with_min_len(2048)
                            .map(|i| match value(i) {
                                Some(AttrValue::InternedStr(v, _) | AttrValue::U32(v)) => v,
                                _ => d.get_or_default(i),
                            })
                            .collect();
                        d.write_run(0, n, |i| vals[i]);
                    }
                }
            };
        }
        go!(F32, I32, U32, Vec2, Vec3, Vec4, Quat, Mat4);
    }

    /// Interpolates two entries `(i0, i1)` with blend factor `t` according to `rule`.
    pub fn interpolate_2(
        &self,
        i0: usize,
        i1: usize,
        t: f32,
        rule: AttrInterpRule,
        interner: &StringInterner,
    ) -> Option<AttrValue> {
        self.interpolate_barycentric([i0, i1, i0], [1.0 - t, t, 0.0], rule, interner)
    }

    /// Interpolates three entries `indices = [i0, i1, i2]` with barycentric weights `bary`
    /// according to `rule`.
    pub fn interpolate_barycentric(
        &self,
        indices: [usize; 3],
        bary: [f32; 3],
        rule: AttrInterpRule,
        interner: &StringInterner,
    ) -> Option<AttrValue> {
        let [i0, i1, i2] = indices;
        let [w0, w1, w2] = bary;
        let dominant = if w1 > w0 && w1 >= w2 {
            i1
        } else if w2 > w0 && w2 > w1 {
            i2
        } else {
            i0
        };
        if matches!(rule, AttrInterpRule::CopyParent) {
            return self.get_value(dominant, interner);
        }
        match self {
            Self::F32(c) => {
                let a = c.get(i0)?;
                let b = c.get(i1).unwrap_or(a);
                let d = c.get(i2).unwrap_or(a);
                let v = match rule {
                    AttrInterpRule::Max => a.max(b).max(d),
                    _ => a * w0 + b * w1 + d * w2,
                };
                Some(AttrValue::F32(v))
            }
            Self::I32(c) => {
                let a = c.get(i0)?;
                let b = c.get(i1).unwrap_or(a);
                let d = c.get(i2).unwrap_or(a);
                let v = match rule {
                    AttrInterpRule::Max => a.max(b).max(d),
                    AttrInterpRule::OrBitmask => a | b | d,
                    AttrInterpRule::Lerp | AttrInterpRule::Barycentric => {
                        (a as f32 * w0 + b as f32 * w1 + d as f32 * w2).round() as i32
                    }
                    _ => c.get(dominant)?,
                };
                Some(AttrValue::I32(v))
            }
            Self::U32(c) => {
                let a = c.get(i0)?;
                let b = c.get(i1).unwrap_or(a);
                let d = c.get(i2).unwrap_or(a);
                let v = match rule {
                    AttrInterpRule::Max => a.max(b).max(d),
                    AttrInterpRule::OrBitmask => a | b | d,
                    AttrInterpRule::Lerp | AttrInterpRule::Barycentric => {
                        (a as f32 * w0 + b as f32 * w1 + d as f32 * w2)
                            .round()
                            .max(0.0) as u32
                    }
                    _ => c.get(dominant)?,
                };
                Some(AttrValue::U32(v))
            }
            Self::Vec2(c) => {
                let a = Vec2::from_array(c.get(i0)?);
                let b = Vec2::from_array(c.get(i1).unwrap_or(a.to_array()));
                let d = Vec2::from_array(c.get(i2).unwrap_or(a.to_array()));
                let out = match rule {
                    AttrInterpRule::Max => a.max(b).max(d),
                    _ => a * w0 + b * w1 + d * w2,
                };
                Some(AttrValue::Vec2(out.to_array()))
            }
            Self::Vec3(c) => {
                let a = Vec3::from_array(c.get(i0)?);
                let b = Vec3::from_array(c.get(i1).unwrap_or(a.to_array()));
                let d = Vec3::from_array(c.get(i2).unwrap_or(a.to_array()));
                let out = match rule {
                    AttrInterpRule::Max => a.max(b).max(d),
                    AttrInterpRule::RecomputeNormal => {
                        (a * w0 + b * w1 + d * w2).normalize_or(Vec3::Y)
                    }
                    _ => a * w0 + b * w1 + d * w2,
                };
                Some(AttrValue::Vec3(out.to_array()))
            }
            Self::Vec4(c) => {
                let a = Vec4::from_array(c.get(i0)?);
                let b = Vec4::from_array(c.get(i1).unwrap_or(a.to_array()));
                let d = Vec4::from_array(c.get(i2).unwrap_or(a.to_array()));
                let out = match rule {
                    AttrInterpRule::Max => a.max(b).max(d),
                    AttrInterpRule::RecomputeNormal => {
                        let xyz = (a.truncate() * w0 + b.truncate() * w1 + d.truncate() * w2)
                            .normalize_or(Vec3::X);
                        let handed = a.w * w0 + b.w * w1 + d.w * w2;
                        xyz.extend(if handed >= 0.0 { 1.0 } else { -1.0 })
                    }
                    _ => a * w0 + b * w1 + d * w2,
                };
                Some(AttrValue::Vec4(out.to_array()))
            }
            Self::Quat(c) => {
                let qa = Quat::from_array(c.get(i0)?);
                let mut qb = Quat::from_array(c.get(i1).unwrap_or(qa.to_array()));
                let mut qc = Quat::from_array(c.get(i2).unwrap_or(qa.to_array()));
                if qa.dot(qb) < 0.0 {
                    qb = -qb;
                }
                if qa.dot(qc) < 0.0 {
                    qc = -qc;
                }
                let blended = (qa * w0 + qb * w1 + qc * w2).normalize();
                Some(AttrValue::Quat(blended.to_array()))
            }
            Self::Mat4(c) => {
                let a = c.get(i0)?;
                let b = c.get(i1).unwrap_or(a);
                let d = c.get(i2).unwrap_or(a);
                let mut out = [0.0f32; 16];
                for k in 0..16 {
                    out[k] = a[k] * w0 + b[k] * w1 + d[k] * w2;
                }
                Some(AttrValue::Mat4(out))
            }
            Self::InternedStr(_) => self.get_value(dominant, interner),
        }
    }
}

/// Attribute schema metadata entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttrMeta {
    pub name: String,
    pub domain: AttrDomain,
    pub kind: AttrType,
    pub interp_rule: AttrInterpRule,
}

/// Deterministic string interner for [`AttrType::InternedStr`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StringInterner {
    strings: Vec<String>,
    index: BTreeMap<String, u32>,
}

impl StringInterner {
    pub fn new() -> Self {
        let mut s = Self::default();
        s.intern("");
        s
    }

    pub fn intern(&mut self, value: &str) -> u32 {
        if let Some(&id) = self.index.get(value) {
            return id;
        }
        let id = self.strings.len() as u32;
        let owned = value.to_string();
        self.strings.push(owned.clone());
        self.index.insert(owned, id);
        id
    }

    /// Stored strings and the reverse index, for hashing.
    pub(crate) fn parts(&self) -> (&[String], &BTreeMap<String, u32>) {
        (&self.strings, &self.index)
    }

    /// Interns every string of `self` into `into`; entry `id` is the id there.
    pub(crate) fn remap_into(&self, into: &mut StringInterner) -> Vec<u32> {
        self.strings.iter().map(|s| into.intern(s)).collect()
    }

    pub fn resolve(&self, id: u32) -> &str {
        self.strings
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }
}

/// Packed 64-bit word bitset group (`Point`, `Edge`, or `Prim`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeoGroup {
    pub domain: Option<GroupDomain>,
    pub len: usize,
    pub words: Vec<u64>,
}

impl GeoGroup {
    pub fn new(domain: GroupDomain, len: usize) -> Self {
        let word_count = len.div_ceil(64);
        Self {
            domain: Some(domain),
            len,
            words: vec![0u64; word_count],
        }
    }

    pub fn resize(&mut self, new_len: usize) {
        let word_count = new_len.div_ceil(64);
        self.words.resize(word_count, 0);
        if new_len < self.len && !self.words.is_empty() {
            let rem = new_len % 64;
            if rem != 0 {
                let mask = (1u64 << rem) - 1;
                if let Some(last) = self.words.last_mut() {
                    *last &= mask;
                }
            }
        }
        self.len = new_len;
    }

    #[inline]
    pub fn set(&mut self, idx: usize, member: bool) {
        if idx >= self.len {
            self.resize(idx + 1);
        }
        let word = idx / 64;
        let bit = idx % 64;
        if member {
            self.words[word] |= 1u64 << bit;
        } else {
            self.words[word] &= !(1u64 << bit);
        }
    }

    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        let word = idx / 64;
        let bit = idx % 64;
        (self.words.get(word).copied().unwrap_or(0) & (1u64 << bit)) != 0
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn union_with(&mut self, other: &GeoGroup) {
        let max_len = self.len.max(other.len);
        self.resize(max_len);
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    pub fn intersect_with(&mut self, other: &GeoGroup) {
        let min_words = self.words.len().min(other.words.len());
        for i in 0..min_words {
            self.words[i] &= other.words[i];
        }
        for w in &mut self.words[min_words..] {
            *w = 0;
        }
    }

    pub fn iter_set_bits(&self) -> impl Iterator<Item = usize> + '_ {
        let len = self.len;
        self.words
            .iter()
            .enumerate()
            .flat_map(|(k, &word)| {
                let mut left = word;
                std::iter::from_fn(move || {
                    let bit = left.trailing_zeros() as usize;
                    left &= left.wrapping_sub(1);
                    (bit < 64).then_some(k * 64 + bit)
                })
            })
            .take_while(move |&i| i < len)
    }
}

/// Primitive payload topology record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeoPrimKind {
    Polygon {
        vert_start: u32,
        vert_count: u32,
    },
    Polyline {
        vert_start: u32,
        vert_count: u32,
    },
    Packed {
        kind: PackedGeoKind,
        packed_idx: u32,
    },
    Vdb {
        volume_idx: u32,
    },
}

/// Packed geometry instance stored in [`GeoDetail::packed_payloads`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackedGeoPayload {
    pub kind: PackedGeoKind,
    pub label: String,
    pub disk_path: Option<String>,
    pub fragment_id: i32,
    pub position: [f32; 3],
    pub orient: [f32; 4],
    pub scale: [f32; 3],
    #[serde(with = "serde_arc::opt")]
    pub geo: Option<Arc<GeoDetail>>,
}

/// Compact `GeoDetail` representation of a sparse VDB handle (stored on `GeoDetail::vdb_volumes`
/// or serialized alongside primitives).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeoVdbAttachment {
    pub name: String,
    pub voxel_size: f32,
    pub narrow_band_half_width: f32,
    pub brick_count: usize,
    pub tree: crate::sparse_sdf::GpuSparseSdfTree,
}

/// GA4 Paged Structure-of-Arrays Geometry Container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeoDetail {
    pub point_count: usize,
    pub vertex_count: usize,
    pub prim_count: usize,
    pub detail_count: usize,

    pub point_attrs: BTreeMap<String, AttrColumn>,
    pub vertex_attrs: BTreeMap<String, AttrColumn>,
    pub prim_attrs: BTreeMap<String, AttrColumn>,
    pub detail_attrs: BTreeMap<String, AttrColumn>,
    #[serde(with = "serde_composite_map")]
    pub attr_interp_rules: BTreeMap<(AttrDomain, String), AttrInterpRule>,

    pub primitives: Vec<GeoPrimKind>,
    pub loose_edges: Vec<[u32; 2]>,

    pub point_groups: BTreeMap<String, GeoGroup>,
    pub edge_table: Vec<[u32; 2]>,
    #[serde(with = "serde_composite_map")]
    pub edge_index_map: BTreeMap<[u32; 2], usize>,
    pub edge_groups: BTreeMap<String, GeoGroup>,
    pub prim_groups: BTreeMap<String, GeoGroup>,

    pub packed_payloads: Vec<PackedGeoPayload>,
    #[serde(with = "serde_arc::vec")]
    pub vdb_volumes: Vec<Arc<GeoVdbAttachment>>,
    pub interner: StringInterner,
}

impl Default for GeoDetail {
    fn default() -> Self {
        Self::new()
    }
}

impl GeoDetail {
    /// Creates an empty GA4 [`GeoDetail`] with canonical schema columns initialized.
    pub fn new() -> Self {
        let mut detail = Self {
            point_count: 0,
            vertex_count: 0,
            prim_count: 0,
            detail_count: 1,
            point_attrs: BTreeMap::new(),
            vertex_attrs: BTreeMap::new(),
            prim_attrs: BTreeMap::new(),
            detail_attrs: BTreeMap::new(),
            attr_interp_rules: BTreeMap::new(),
            primitives: Vec::new(),
            loose_edges: Vec::new(),
            point_groups: BTreeMap::new(),
            edge_table: Vec::new(),
            edge_index_map: BTreeMap::new(),
            edge_groups: BTreeMap::new(),
            prim_groups: BTreeMap::new(),
            packed_payloads: Vec::new(),
            vdb_volumes: Vec::new(),
            interner: StringInterner::new(),
        };
        detail.ensure_attr(AttrDomain::Point, "P", AttrType::Vec3, AttrInterpRule::Lerp);
        detail.ensure_attr(
            AttrDomain::Vertex,
            "point_ref",
            AttrType::U32,
            AttrInterpRule::CopyParent,
        );
        detail.ensure_attr(
            AttrDomain::Vertex,
            "uv0",
            AttrType::Vec2,
            AttrInterpRule::Lerp,
        );
        detail.ensure_attr(
            AttrDomain::Vertex,
            "uv1",
            AttrType::Vec2,
            AttrInterpRule::Lerp,
        );
        detail.ensure_attr(
            AttrDomain::Vertex,
            "N",
            AttrType::Vec3,
            AttrInterpRule::RecomputeNormal,
        );
        detail.ensure_attr(
            AttrDomain::Vertex,
            "tangent",
            AttrType::Vec4,
            AttrInterpRule::RecomputeNormal,
        );
        detail.ensure_attr(
            AttrDomain::Primitive,
            "material_id",
            AttrType::U32,
            AttrInterpRule::CopyParent,
        );
        detail.ensure_attr(
            AttrDomain::Primitive,
            "hole_flag",
            AttrType::U32,
            AttrInterpRule::OrBitmask,
        );
        detail.ensure_attr(
            AttrDomain::Primitive,
            "fracture_piece_id",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        detail.ensure_attr(
            AttrDomain::Primitive,
            "smooth",
            AttrType::U32,
            AttrInterpRule::CopyParent,
        );
        detail.ensure_attr(
            AttrDomain::Detail,
            "seed",
            AttrType::I32,
            AttrInterpRule::CopyParent,
        );
        detail
    }

    pub fn domain_len(&self, domain: AttrDomain) -> usize {
        match domain {
            AttrDomain::Point => self.point_count,
            AttrDomain::Vertex => self.vertex_count,
            AttrDomain::Primitive => self.prim_count,
            AttrDomain::Detail => self.detail_count,
        }
    }

    pub fn domain_attrs(&self, domain: AttrDomain) -> &BTreeMap<String, AttrColumn> {
        match domain {
            AttrDomain::Point => &self.point_attrs,
            AttrDomain::Vertex => &self.vertex_attrs,
            AttrDomain::Primitive => &self.prim_attrs,
            AttrDomain::Detail => &self.detail_attrs,
        }
    }

    pub fn domain_attrs_mut(&mut self, domain: AttrDomain) -> &mut BTreeMap<String, AttrColumn> {
        match domain {
            AttrDomain::Point => &mut self.point_attrs,
            AttrDomain::Vertex => &mut self.vertex_attrs,
            AttrDomain::Primitive => &mut self.prim_attrs,
            AttrDomain::Detail => &mut self.detail_attrs,
        }
    }

    pub fn ensure_attr(
        &mut self,
        domain: AttrDomain,
        name: &str,
        kind: AttrType,
        rule: AttrInterpRule,
    ) {
        let target_len = self.domain_len(domain);
        self.attr_interp_rules
            .entry((domain, name.to_string()))
            .or_insert(rule);
        let map = self.domain_attrs_mut(domain);
        map.entry(name.to_string())
            .or_insert_with(|| AttrColumn::new_default(kind, target_len));
    }

    pub fn set_attr_interp_rule(&mut self, domain: AttrDomain, name: &str, rule: AttrInterpRule) {
        self.attr_interp_rules
            .insert((domain, name.to_string()), rule);
    }

    pub fn get_attr_interp_rule(&self, domain: AttrDomain, name: &str) -> AttrInterpRule {
        self.attr_interp_rules
            .get(&(domain, name.to_string()))
            .copied()
            .unwrap_or(AttrInterpRule::Lerp)
    }

    /// Appends a unique point with position `p` and returns its point index.
    pub fn add_point(&mut self, p: Vec3) -> u32 {
        let idx = self.point_count;
        self.point_count += 1;
        for col in self.point_attrs.values_mut() {
            col.resize(self.point_count);
        }
        if let Some(AttrColumn::Vec3(pos_col)) = self.point_attrs.get_mut("P") {
            pos_col.set(idx, p.to_array());
        }
        for grp in self.point_groups.values_mut() {
            grp.resize(self.point_count);
        }
        idx as u32
    }

    /// Adds a face-corner vertex referencing `point_ref`.
    pub fn add_vertex(&mut self, point_ref: u32, uv0: [f32; 2], normal: Vec3) -> u32 {
        let idx = self.vertex_count;
        self.vertex_count += 1;
        for col in self.vertex_attrs.values_mut() {
            col.resize(self.vertex_count);
        }
        if let Some(AttrColumn::U32(c)) = self.vertex_attrs.get_mut("point_ref") {
            c.set(idx, point_ref);
        }
        if let Some(AttrColumn::Vec2(c)) = self.vertex_attrs.get_mut("uv0") {
            c.set(idx, uv0);
        }
        if let Some(AttrColumn::Vec3(c)) = self.vertex_attrs.get_mut("N") {
            c.set(idx, normal.to_array());
        }
        idx as u32
    }

    /// Appends a polygon primitive over existing point indices, creating unique face-corner vertices.
    pub fn add_polygon(
        &mut self,
        point_indices: &[u32],
        uvs: &[[f32; 2]],
        normals: Option<&[Vec3]>,
        material_id: u32,
        smooth: bool,
    ) -> usize {
        let vert_start = self.vertex_count as u32;
        let face_normal = if normals.is_none() {
            self.compute_polygon_normal(point_indices)
        } else {
            Vec3::Y
        };
        for (i, &pt) in point_indices.iter().enumerate() {
            let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let n = normals
                .and_then(|ns| ns.get(i).copied())
                .unwrap_or(face_normal);
            self.add_vertex(pt, uv, n);
        }
        let vert_count = point_indices.len() as u32;
        let prim_idx = self.prim_count;
        self.prim_count += 1;
        self.primitives.push(GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        });
        for col in self.prim_attrs.values_mut() {
            col.resize(self.prim_count);
        }
        if let Some(AttrColumn::U32(c)) = self.prim_attrs.get_mut("material_id") {
            c.set(prim_idx, material_id);
        }
        if let Some(AttrColumn::U32(c)) = self.prim_attrs.get_mut("smooth") {
            c.set(prim_idx, u32::from(smooth));
        }
        if let Some(AttrColumn::I32(c)) = self.prim_attrs.get_mut("fracture_piece_id") {
            c.set(prim_idx, -1);
        }
        for grp in self.prim_groups.values_mut() {
            grp.resize(self.prim_count);
        }
        prim_idx
    }

    /// Appends a polyline primitive over existing point indices (used for KineFX bones, splines).
    pub fn add_polyline(&mut self, point_indices: &[u32]) -> usize {
        let vert_start = self.vertex_count as u32;
        for &pt in point_indices {
            self.add_vertex(pt, [0.0, 0.0], Vec3::Y);
        }
        let vert_count = point_indices.len() as u32;
        let prim_idx = self.prim_count;
        self.prim_count += 1;
        self.primitives.push(GeoPrimKind::Polyline {
            vert_start,
            vert_count,
        });
        for col in self.prim_attrs.values_mut() {
            col.resize(self.prim_count);
        }
        for grp in self.prim_groups.values_mut() {
            grp.resize(self.prim_count);
        }
        prim_idx
    }

    /// Appends a packed primitive referencing `payload`.
    pub fn add_packed_primitive(&mut self, payload: PackedGeoPayload) -> usize {
        self.add_point(Vec3::from_array(payload.position));
        self.push_packed_primitive(payload)
    }

    /// Like [`Self::add_packed_primitive`] for callers that already copied the instance's point.
    pub(crate) fn push_packed_primitive(&mut self, payload: PackedGeoPayload) -> usize {
        let packed_idx = self.packed_payloads.len() as u32;
        let kind = payload.kind;
        let frag_id = payload.fragment_id;
        self.packed_payloads.push(payload);

        let prim_idx = self.prim_count;
        self.prim_count += 1;
        self.primitives
            .push(GeoPrimKind::Packed { kind, packed_idx });
        for col in self.prim_attrs.values_mut() {
            col.resize(self.prim_count);
        }
        if let Some(AttrColumn::I32(c)) = self.prim_attrs.get_mut("fracture_piece_id") {
            c.set(prim_idx, frag_id);
        }
        for grp in self.prim_groups.values_mut() {
            grp.resize(self.prim_count);
        }
        prim_idx
    }

    /// Appends a sparse VDB volume primitive.
    pub fn add_vdb_primitive(&mut self, volume: Arc<GeoVdbAttachment>) -> usize {
        let volume_idx = self.vdb_volumes.len() as u32;
        self.vdb_volumes.push(volume);
        let prim_idx = self.prim_count;
        self.prim_count += 1;
        self.primitives.push(GeoPrimKind::Vdb { volume_idx });
        for col in self.prim_attrs.values_mut() {
            col.resize(self.prim_count);
        }
        for grp in self.prim_groups.values_mut() {
            grp.resize(self.prim_count);
        }
        prim_idx
    }

    #[inline]
    pub fn point_position(&self, pt: usize) -> Vec3 {
        if let Some(AttrColumn::Vec3(c)) = self.point_attrs.get("P") {
            Vec3::from_array(c.get(pt).unwrap_or([0.0, 0.0, 0.0]))
        } else {
            Vec3::ZERO
        }
    }

    #[inline]
    pub fn set_point_position(&mut self, pt: usize, p: Vec3) {
        if let Some(AttrColumn::Vec3(c)) = self.point_attrs.get_mut("P") {
            c.set(pt, p.to_array());
        }
    }

    #[inline]
    /// Point of every vertex.
    pub(crate) fn point_refs(&self) -> Vec<u32> {
        match self.vertex_attrs.get("point_ref") {
            Some(AttrColumn::U32(c)) => c.to_vec(),
            _ => vec![0; self.vertex_count],
        }
    }

    pub fn vertex_point_ref(&self, vert: usize) -> u32 {
        if let Some(AttrColumn::U32(c)) = self.vertex_attrs.get("point_ref") {
            c.get(vert).unwrap_or(0)
        } else {
            0
        }
    }

    pub fn compute_polygon_normal(&self, point_indices: &[u32]) -> Vec3 {
        let n = point_indices.len();
        if n < 3 {
            return Vec3::Y;
        }
        let mut normal = Vec3::ZERO;
        for i in 0..n {
            let vi = self.point_position(point_indices[i] as usize);
            let vj = self.point_position(point_indices[(i + 1) % n] as usize);
            normal.x += (vi.y - vj.y) * (vi.z + vj.z);
            normal.y += (vi.z - vj.z) * (vi.x + vj.x);
            normal.z += (vi.x - vj.x) * (vi.y + vj.y);
        }
        normal.normalize_or(Vec3::Y)
    }

    pub fn bounding_box(&self) -> (Vec3, Vec3) {
        if self.point_count == 0 {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        if let Some(AttrColumn::Vec3(p_col)) = self.point_attrs.get("P") {
            for i in 0..self.point_count {
                let p = Vec3::from_array(p_col.get_or_default(i));
                min = min.min(p);
                max = max.max(p);
            }
        }
        if !min.is_finite() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        (min, max)
    }

    /// Registers an undirected canonical edge in `edge_table` and returns its edge index.
    pub fn intern_edge(&mut self, v0: u32, v1: u32) -> usize {
        let canon = canonical_edge(v0, v1);
        if let Some(&idx) = self.edge_index_map.get(&canon) {
            return idx;
        }
        let idx = self.edge_table.len();
        self.edge_table.push(canon);
        self.edge_index_map.insert(canon, idx);
        for grp in self.edge_groups.values_mut() {
            grp.resize(self.edge_table.len());
        }
        idx
    }

    /// Rebuilds `edge_table` from all polygon edges and `loose_edges`.
    pub fn rebuild_edge_table(&mut self) {
        let _ = self.rebuild_edge_rows();
    }

    /// [`Self::rebuild_edge_table`] that also returns a quick lookup for the new edges.
    pub(crate) fn rebuild_edge_rows(&mut self) -> EdgeRows {
        let existing_groups = self.edge_groups.clone();
        let old_edges = self.edge_table.clone();

        let refs = self.point_refs();
        let mut uses: Vec<[u32; 2]> = Vec::with_capacity(refs.len());
        for prim in &self.primitives {
            if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *prim
            {
                let at = |i: u32| refs.get((vert_start + i) as usize).copied().unwrap_or(0);
                uses.extend(
                    (0..vert_count).map(|i| canonical_edge(at(i), at((i + 1) % vert_count))),
                );
            }
        }
        uses.extend(self.loose_edges.iter().map(|e| canonical_edge(e[0], e[1])));
        let rows = EdgeRows::new(&uses);
        self.edge_table = vec![[0; 2]; rows.far.len()];
        let sorted: Vec<([u32; 2], usize)> = rows.iter().collect();
        for (e, i) in &sorted {
            self.edge_table[*i] = *e;
        }
        // a map built from a sorted list is filled in one pass
        self.edge_index_map = sorted.into_iter().collect();
        // Preserve previously tagged edges even if loose
        for (name, old_grp) in existing_groups {
            let mut new_grp = GeoGroup::new(GroupDomain::Edge, self.edge_table.len());
            for old_idx in old_grp.iter_set_bits() {
                if let Some(&e) = old_edges.get(old_idx) {
                    let new_idx = self.intern_edge(e[0], e[1]);
                    new_grp.set(new_idx, true);
                }
            }
            self.edge_groups.insert(name, new_grp);
        }
        rows
    }

    /// Sets membership in a Point or Prim group.
    pub fn set_group_member(
        &mut self,
        domain: GroupDomain,
        group_name: &str,
        idx: usize,
        member: bool,
    ) {
        match domain {
            GroupDomain::Point => {
                let len = self.point_count.max(idx + 1);
                let grp = self
                    .point_groups
                    .entry(group_name.to_string())
                    .or_insert_with(|| GeoGroup::new(GroupDomain::Point, len));
                grp.set(idx, member);
            }
            GroupDomain::Edge => {
                let len = self.edge_table.len().max(idx + 1);
                let grp = self
                    .edge_groups
                    .entry(group_name.to_string())
                    .or_insert_with(|| GeoGroup::new(GroupDomain::Edge, len));
                grp.set(idx, member);
            }
            GroupDomain::Prim => {
                let len = self.prim_count.max(idx + 1);
                let grp = self
                    .prim_groups
                    .entry(group_name.to_string())
                    .or_insert_with(|| GeoGroup::new(GroupDomain::Prim, len));
                grp.set(idx, member);
            }
        }
    }

    /// Bidirectionally imports edge and face tags from [`PolyamourSemanticAttributes`]
    /// into bitset [`GeoGroup`]s (`Edge` and `Prim`).
    pub fn sync_from_semantic_attributes(&mut self, attrs: &PolyamourSemanticAttributes) {
        self.rebuild_edge_table();
        self.edge_groups.clear();
        self.prim_groups.clear();

        for (&edge, tags) in &attrs.edge_tags {
            let e_idx = self.intern_edge(edge[0], edge[1]);
            for tag in tags {
                let len = self.edge_table.len();
                let grp = self
                    .edge_groups
                    .entry(tag.clone())
                    .or_insert_with(|| GeoGroup::new(GroupDomain::Edge, len));
                grp.set(e_idx, true);
            }
        }

        for (&face_idx, tags) in &attrs.face_tags {
            let f = face_idx as usize;
            if f >= self.prim_count {
                continue;
            }
            for tag in tags {
                let len = self.prim_count;
                let grp = self
                    .prim_groups
                    .entry(tag.clone())
                    .or_insert_with(|| GeoGroup::new(GroupDomain::Prim, len));
                grp.set(f, true);
            }
        }
    }

    /// Bidirectionally exports `Edge` and `Prim` bitset [`GeoGroup`]s back into
    /// [`PolyamourSemanticAttributes`].
    pub fn to_semantic_attributes(&self) -> PolyamourSemanticAttributes {
        let mut attrs = PolyamourSemanticAttributes::new();
        for (tag, grp) in &self.edge_groups {
            for e_idx in grp.iter_set_bits() {
                if let Some(&edge) = self.edge_table.get(e_idx) {
                    attrs.tag_edge(edge, tag.clone());
                }
            }
        }
        for (tag, grp) in &self.prim_groups {
            for p_idx in grp.iter_set_bits() {
                attrs.tag_face(p_idx as u32, tag.clone());
            }
        }
        attrs
    }

    /// Converts a [`PolyMesh`] into a GA4 [`GeoDetail`] keeping unique `$P` points
    /// (never duplicated by UV or hard-normal seams) and per-corner `Vertex` attributes.
    pub fn from_polymesh(mesh: &PolyMesh) -> Self {
        let mut geo = Self::new();
        geo.loose_edges = mesh.loose_edges.clone();

        for &p in &mesh.positions {
            geo.add_point(p);
        }

        // Precompute smooth point normals if any face uses smooth shading
        let mut smooth_normals = vec![Vec3::ZERO; mesh.positions.len()];
        let mut smooth_counts = vec![0u32; mesh.positions.len()];
        for face in &mesh.faces {
            if face.smooth && face.verts.len() >= 3 {
                let fn_vec = mesh.compute_face_normal(face);
                for &v in &face.verts {
                    if let Some(slot) = smooth_normals.get_mut(v as usize) {
                        *slot += fn_vec;
                        smooth_counts[v as usize] += 1;
                    }
                }
            }
        }
        for (i, n) in smooth_normals.iter_mut().enumerate() {
            if smooth_counts[i] > 0 {
                *n = n.normalize_or(Vec3::Y);
            }
        }

        for face in &mesh.faces {
            let face_n = mesh.compute_face_normal(face);
            let corner_normals: Vec<Vec3> = face
                .verts
                .iter()
                .map(|&v| {
                    if face.smooth && smooth_counts.get(v as usize).copied().unwrap_or(0) > 0 {
                        smooth_normals[v as usize]
                    } else {
                        face_n
                    }
                })
                .collect();
            geo.add_polygon(
                &face.verts,
                &face.uvs,
                Some(&corner_normals),
                face.material_slot as u32,
                face.smooth,
            );
        }

        geo.rebuild_edge_table();
        geo
    }

    pub fn from_polymesh_with_semantics(
        mesh: &PolyMesh,
        semantics: &PolyamourSemanticAttributes,
    ) -> Self {
        let mut geo = Self::from_polymesh(mesh);
        geo.sync_from_semantic_attributes(semantics);
        geo
    }

    /// Converts this [`GeoDetail`] back into a [`PolyMesh`] losslessly for polygon primitives.
    pub fn to_polymesh(&self) -> PolyMesh {
        let mut mesh = PolyMesh::new();
        for pt in 0..self.point_count {
            mesh.add_vertex(self.point_position(pt));
        }
        mesh.loose_edges = self.loose_edges.clone();

        let point_ref_col = self.vertex_attrs.get("point_ref");
        let uv0_col = self.vertex_attrs.get("uv0");
        let mat_col = self.prim_attrs.get("material_id");
        let smooth_col = self.prim_attrs.get("smooth");

        for (prim_idx, prim) in self.primitives.iter().enumerate() {
            if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *prim
            {
                let mut verts = Vec::with_capacity(vert_count as usize);
                let mut uvs = Vec::with_capacity(vert_count as usize);
                for offset in 0..vert_count as usize {
                    let v_idx = vert_start as usize + offset;
                    let pt_ref = match point_ref_col {
                        Some(AttrColumn::U32(c)) => c.get_or_default(v_idx),
                        _ => 0,
                    };
                    let uv = match uv0_col {
                        Some(AttrColumn::Vec2(c)) => c.get_or_default(v_idx),
                        _ => [0.0, 0.0],
                    };
                    verts.push(pt_ref);
                    uvs.push(uv);
                }
                let mat = match mat_col {
                    Some(AttrColumn::U32(c)) => c.get_or_default(prim_idx) as u16,
                    _ => 0,
                };
                let smooth = match smooth_col {
                    Some(AttrColumn::U32(c)) => c.get_or_default(prim_idx) != 0,
                    _ => false,
                };
                mesh.add_face(verts, uvs, smooth, mat);
            }
        }
        mesh
    }

    pub fn to_polymesh_with_semantics(&self) -> (PolyMesh, PolyamourSemanticAttributes) {
        (self.to_polymesh(), self.to_semantic_attributes())
    }

    /// Triangulates all polygon primitives (including holes filtered by `hole_flag == 0`)
    /// into a GPU-ready [`TriangulatedMesh`].
    pub fn to_triangulated_mesh(&self) -> TriangulatedMesh {
        self.to_polymesh().triangulate()
    }

    /// Inspects a domain slice as a spreadsheet table for live inspector or MCP queries.
    pub fn inspect_spreadsheet(&self, slice: &SpreadsheetSlice) -> SpreadsheetTable {
        let total_rows = self.domain_len(slice.domain);
        let start = slice.row_range.start.min(total_rows);
        let end = slice.row_range.end.min(total_rows);

        let group_map = match slice.domain {
            AttrDomain::Point => Some(&self.point_groups),
            AttrDomain::Primitive => Some(&self.prim_groups),
            AttrDomain::Vertex | AttrDomain::Detail => None,
        };

        let mut row_indices = Vec::new();
        for row in start..end {
            if slice.group_filters.is_empty() {
                row_indices.push(row);
            } else if let Some(gmap) = group_map {
                let passes = slice
                    .group_filters
                    .iter()
                    .all(|g| gmap.get(g).is_some_and(|grp| grp.contains(row)));
                if passes {
                    row_indices.push(row);
                }
            }
        }

        let attrs = self.domain_attrs(slice.domain);
        let column_names: Vec<String> = if slice.columns.is_empty() {
            attrs.keys().cloned().collect()
        } else {
            slice
                .columns
                .iter()
                .filter(|c| attrs.contains_key(c.as_str()))
                .cloned()
                .collect()
        };

        let column_types: Vec<AttrType> = column_names
            .iter()
            .filter_map(|name| attrs.get(name).map(AttrColumn::kind))
            .collect();

        let mut rows = Vec::with_capacity(row_indices.len());
        for &row in &row_indices {
            let mut row_vals = Vec::with_capacity(column_names.len());
            for name in &column_names {
                if let Some(col) = attrs.get(name)
                    && let Some(val) = col.get_value(row, &self.interner)
                {
                    row_vals.push(val);
                }
            }
            rows.push(row_vals);
        }

        SpreadsheetTable {
            domain: slice.domain,
            total_rows,
            row_indices,
            column_names,
            column_types,
            rows,
        }
    }
}

/// Request parameters for live spreadsheet / MCP inspection of a [`GeoDetail`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpreadsheetSlice {
    pub domain: AttrDomain,
    pub row_range: Range<usize>,
    pub columns: Vec<String>,
    pub group_filters: Vec<String>,
}

/// Evaluated tabular view returned by [`GeoDetail::inspect_spreadsheet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpreadsheetTable {
    pub domain: AttrDomain,
    pub total_rows: usize,
    pub row_indices: Vec<usize>,
    pub column_names: Vec<String>,
    pub column_types: Vec<AttrType>,
    pub rows: Vec<Vec<AttrValue>>,
}

/// Bitflags for `ClusterHeader::const_attr_mask` indicating cluster-constant attributes.
pub const CLUSTER_CONST_UV0: u32 = 1 << 0;
pub const CLUSTER_CONST_UV1: u32 = 1 << 1;
pub const CLUSTER_CONST_NORMAL: u32 = 1 << 2;
pub const CLUSTER_CONST_TANGENT: u32 = 1 << 3;
pub const CLUSTER_CONST_MATERIAL: u32 = 1 << 4;
pub const CLUSTER_CONST_FRACTURE_ID: u32 = 1 << 5;

/// Header for a single GPU cluster splitting Point vs Corner attributes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterHeader {
    pub point_offset: u32,
    pub point_count: u32,
    pub corner_offset: u32,
    pub corner_count: u32,
    pub tri_offset: u32,
    pub tri_count: u32,
    /// Bitmask of `CLUSTER_CONST_*` attributes that are uniform across this cluster.
    pub const_attr_mask: u32,
    pub const_uv0: [f32; 2],
    pub const_uv1: [f32; 2],
    pub const_normal: [f32; 3],
    pub const_tangent: [f32; 4],
    pub const_material_id: u32,
    pub const_fracture_piece_id: i32,
}

/// Per-corner cluster payload referencing a cluster-local point index.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterCorner {
    pub local_point_idx: u8,
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub material_id: u32,
    pub fracture_piece_id: i32,
}

/// GPU-ready cluster-packed geometry splitting unique `Point` streams from `Corner` streams.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PackedClusterGeo {
    pub clusters: Vec<ClusterHeader>,
    pub cluster_points: Vec<[f32; 3]>,
    pub cluster_corners: Vec<ClusterCorner>,
    pub cluster_tri_indices: Vec<[u8; 3]>,
}

/// Encoder/decoder splitting [`GeoDetail`] into cache-local GPU meshlet clusters
/// (`<= 64` points, `<= 124` triangles per cluster) with `const_attr_mask` deduplication.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClusterGeoCodec;

impl ClusterGeoCodec {
    pub const MAX_CLUSTER_POINTS: usize = 64;
    pub const MAX_CLUSTER_TRIS: usize = 124;

    pub fn encode(geo: &GeoDetail) -> PackedClusterGeo {
        let mut out = PackedClusterGeo::default();

        let point_ref_col = geo.vertex_attrs.get("point_ref");
        let uv0_col = geo.vertex_attrs.get("uv0");
        let uv1_col = geo.vertex_attrs.get("uv1");
        let norm_col = geo.vertex_attrs.get("N");
        let tan_col = geo.vertex_attrs.get("tangent");
        let mat_col = geo.prim_attrs.get("material_id");
        let frac_col = geo.prim_attrs.get("fracture_piece_id");

        // Build triangle list referencing `(global_pt, vert_idx, prim_idx)`
        let mut tris: Vec<[(u32, usize, usize); 3]> = Vec::new();
        for (prim_idx, prim) in geo.primitives.iter().enumerate() {
            if let GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } = *prim
            {
                let n = vert_count as usize;
                if n < 3 {
                    continue;
                }
                let v0 = vert_start as usize;
                let p0 = match point_ref_col {
                    Some(AttrColumn::U32(c)) => c.get_or_default(v0),
                    _ => 0,
                };
                for k in 1..(n - 1) {
                    let v1 = vert_start as usize + k;
                    let v2 = vert_start as usize + k + 1;
                    let p1 = match point_ref_col {
                        Some(AttrColumn::U32(c)) => c.get_or_default(v1),
                        _ => 0,
                    };
                    let p2 = match point_ref_col {
                        Some(AttrColumn::U32(c)) => c.get_or_default(v2),
                        _ => 0,
                    };
                    tris.push([(p0, v0, prim_idx), (p1, v1, prim_idx), (p2, v2, prim_idx)]);
                }
            }
        }

        let mut cursor = 0;
        while cursor < tris.len() {
            let point_offset = out.cluster_points.len() as u32;
            let corner_offset = out.cluster_corners.len() as u32;
            let tri_offset = out.cluster_tri_indices.len() as u32;

            let mut local_pt_map: BTreeMap<u32, u8> = BTreeMap::new();
            let mut cluster_local_tris: Vec<[u8; 3]> = Vec::new();
            let mut cluster_local_corners: Vec<ClusterCorner> = Vec::new();

            while cursor < tris.len() && cluster_local_tris.len() < Self::MAX_CLUSTER_TRIS {
                let tri = tris[cursor];
                let mut new_pts = 0usize;
                let mut seen_new = BTreeSet::new();
                for &(gpt, _, _) in &tri {
                    if !local_pt_map.contains_key(&gpt) && seen_new.insert(gpt) {
                        new_pts += 1;
                    }
                }
                if local_pt_map.len() + new_pts > Self::MAX_CLUSTER_POINTS {
                    break;
                }

                let mut tri_corner_local = [0u8; 3];
                for (ci, &(gpt, v_idx, p_idx)) in tri.iter().enumerate() {
                    let local_pt = if let Some(&lp) = local_pt_map.get(&gpt) {
                        lp
                    } else {
                        let lp = local_pt_map.len() as u8;
                        local_pt_map.insert(gpt, lp);
                        out.cluster_points
                            .push(geo.point_position(gpt as usize).to_array());
                        lp
                    };

                    let uv0 = match uv0_col {
                        Some(AttrColumn::Vec2(c)) => c.get_or_default(v_idx),
                        _ => [0.0, 0.0],
                    };
                    let uv1 = match uv1_col {
                        Some(AttrColumn::Vec2(c)) => c.get_or_default(v_idx),
                        _ => [0.0, 0.0],
                    };
                    let normal = match norm_col {
                        Some(AttrColumn::Vec3(c)) => c.get_or_default(v_idx),
                        _ => [0.0, 1.0, 0.0],
                    };
                    let tangent = match tan_col {
                        Some(AttrColumn::Vec4(c)) => c.get_or_default(v_idx),
                        _ => [1.0, 0.0, 0.0, 1.0],
                    };
                    let material_id = match mat_col {
                        Some(AttrColumn::U32(c)) => c.get_or_default(p_idx),
                        _ => 0,
                    };
                    let fracture_piece_id = match frac_col {
                        Some(AttrColumn::I32(c)) => c.get_or_default(p_idx),
                        _ => -1,
                    };

                    let corner_idx = cluster_local_corners.len() as u8;
                    tri_corner_local[ci] = corner_idx;
                    cluster_local_corners.push(ClusterCorner {
                        local_point_idx: local_pt,
                        uv0,
                        uv1,
                        normal,
                        tangent,
                        material_id,
                        fracture_piece_id,
                    });
                }
                cluster_local_tris.push(tri_corner_local);
                cursor += 1;
            }

            let (
                const_attr_mask,
                const_uv0,
                const_uv1,
                const_normal,
                const_tangent,
                const_material_id,
                const_fracture_piece_id,
            ) = if let Some(first) = cluster_local_corners.first() {
                let mut mask = 0u32;
                if cluster_local_corners.iter().all(|c| c.uv0 == first.uv0) {
                    mask |= CLUSTER_CONST_UV0;
                }
                if cluster_local_corners.iter().all(|c| c.uv1 == first.uv1) {
                    mask |= CLUSTER_CONST_UV1;
                }
                if cluster_local_corners
                    .iter()
                    .all(|c| c.normal == first.normal)
                {
                    mask |= CLUSTER_CONST_NORMAL;
                }
                if cluster_local_corners
                    .iter()
                    .all(|c| c.tangent == first.tangent)
                {
                    mask |= CLUSTER_CONST_TANGENT;
                }
                if cluster_local_corners
                    .iter()
                    .all(|c| c.material_id == first.material_id)
                {
                    mask |= CLUSTER_CONST_MATERIAL;
                }
                if cluster_local_corners
                    .iter()
                    .all(|c| c.fracture_piece_id == first.fracture_piece_id)
                {
                    mask |= CLUSTER_CONST_FRACTURE_ID;
                }
                (
                    mask,
                    first.uv0,
                    first.uv1,
                    first.normal,
                    first.tangent,
                    first.material_id,
                    first.fracture_piece_id,
                )
            } else {
                (
                    0,
                    [0.0; 2],
                    [0.0; 2],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                    0,
                    -1,
                )
            };

            let point_count = local_pt_map.len() as u32;
            let corner_count = cluster_local_corners.len() as u32;
            let tri_count = cluster_local_tris.len() as u32;

            out.cluster_corners.extend(cluster_local_corners);
            out.cluster_tri_indices.extend(cluster_local_tris);

            out.clusters.push(ClusterHeader {
                point_offset,
                point_count,
                corner_offset,
                corner_count,
                tri_offset,
                tri_count,
                const_attr_mask,
                const_uv0,
                const_uv1,
                const_normal,
                const_tangent,
                const_material_id,
                const_fracture_piece_id,
            });
        }

        out
    }

    pub fn decode(packed: &PackedClusterGeo) -> GeoDetail {
        let mut geo = GeoDetail::new();
        for cluster in &packed.clusters {
            let p_start = cluster.point_offset as usize;
            let p_end = p_start + cluster.point_count as usize;
            let base_pt = geo.point_count as u32;
            for &pos in &packed.cluster_points[p_start..p_end] {
                geo.add_point(Vec3::from_array(pos));
            }

            let c_start = cluster.corner_offset as usize;
            let t_start = cluster.tri_offset as usize;
            let t_end = t_start + cluster.tri_count as usize;
            for &tri in &packed.cluster_tri_indices[t_start..t_end] {
                let c0 = packed.cluster_corners[c_start + tri[0] as usize];
                let c1 = packed.cluster_corners[c_start + tri[1] as usize];
                let c2 = packed.cluster_corners[c_start + tri[2] as usize];

                let pts = [
                    base_pt + c0.local_point_idx as u32,
                    base_pt + c1.local_point_idx as u32,
                    base_pt + c2.local_point_idx as u32,
                ];
                let uvs = [
                    if (cluster.const_attr_mask & CLUSTER_CONST_UV0) != 0 {
                        cluster.const_uv0
                    } else {
                        c0.uv0
                    },
                    if (cluster.const_attr_mask & CLUSTER_CONST_UV0) != 0 {
                        cluster.const_uv0
                    } else {
                        c1.uv0
                    },
                    if (cluster.const_attr_mask & CLUSTER_CONST_UV0) != 0 {
                        cluster.const_uv0
                    } else {
                        c2.uv0
                    },
                ];
                let normals = [
                    Vec3::from_array(if (cluster.const_attr_mask & CLUSTER_CONST_NORMAL) != 0 {
                        cluster.const_normal
                    } else {
                        c0.normal
                    }),
                    Vec3::from_array(if (cluster.const_attr_mask & CLUSTER_CONST_NORMAL) != 0 {
                        cluster.const_normal
                    } else {
                        c1.normal
                    }),
                    Vec3::from_array(if (cluster.const_attr_mask & CLUSTER_CONST_NORMAL) != 0 {
                        cluster.const_normal
                    } else {
                        c2.normal
                    }),
                ];
                let mat = if (cluster.const_attr_mask & CLUSTER_CONST_MATERIAL) != 0 {
                    cluster.const_material_id
                } else {
                    c0.material_id
                };
                let frac = if (cluster.const_attr_mask & CLUSTER_CONST_FRACTURE_ID) != 0 {
                    cluster.const_fracture_piece_id
                } else {
                    c0.fracture_piece_id
                };
                let prim_idx = geo.add_polygon(&pts, &uvs, Some(&normals), mat, false);
                if let Some(AttrColumn::I32(col)) = geo.prim_attrs.get_mut("fracture_piece_id") {
                    col.set(prim_idx, frac);
                }
            }
        }
        geo
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::primitive_cube;

    #[test]
    fn geo_detail_json_preserves_composite_maps_and_accepts_legacy_empty_maps() {
        let geo = GeoDetail::from_polymesh(&primitive_cube(2.0));
        assert!(!geo.attr_interp_rules.is_empty());
        assert!(!geo.edge_index_map.is_empty());
        let json = serde_json::to_string(&geo).unwrap();
        let restored: GeoDetail = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, geo);
        assert_eq!(serde_json::to_string(&restored).unwrap(), json);

        let mut legacy: serde_json::Value = serde_json::from_str(&json).unwrap();
        legacy["attr_interp_rules"] = serde_json::json!({});
        legacy["edge_index_map"] = serde_json::json!({});
        let old = serde_json::from_value::<GeoDetail>(legacy).unwrap();
        assert!(old.attr_interp_rules.is_empty());
        assert!(old.edge_index_map.is_empty());
        assert_eq!(old.edge_table, geo.edge_table);
    }

    #[test]
    fn paged_column_constant_compression_and_o1_cow() {
        let mut col = PagedColumn::new(2500, 1.0f32);
        assert_eq!(col.page_count(), 3);
        assert_eq!(col.constant_page_count(), 3);
        assert!(col.is_all_constant());

        // Clone branch in O(1)
        let mut branch_b = col.clone();
        // Mutating page 1 in branch_b only materializes page 1; pages 0 and 2 remain Constant
        branch_b.set(1024, 5.0);
        assert_eq!(branch_b.constant_page_count(), 2);
        assert_eq!(col.constant_page_count(), 3);
        assert_eq!(col.get(1024), Some(1.0));
        assert_eq!(branch_b.get(1024), Some(5.0));

        // Resetting back and collapsing restores constant compression
        branch_b.set(1024, 1.0);
        branch_b.collapse_constant_pages();
        assert_eq!(branch_b.constant_page_count(), 3);
        assert!(branch_b.is_all_constant());

        // Dense CoW sharing: mutate element 10 in col, verify branch_c keeps old value
        col.set(10, 2.0);
        let mut branch_c = col.clone();
        assert_eq!(col.get(10), Some(2.0));
        branch_c.set(10, 9.0);
        assert_eq!(col.get(10), Some(2.0));
        assert_eq!(branch_c.get(10), Some(9.0));
    }

    #[test]
    fn polymesh_geo_detail_lossless_and_unique_points() {
        let cube = primitive_cube(2.0);
        let mut attrs = PolyamourSemanticAttributes::new();
        attrs.tag_edge([0, 1], "sharp_crease");
        attrs.tag_face(2, "walkable_nav");

        let geo = GeoDetail::from_polymesh_with_semantics(&cube, &attrs);
        // Cube has 8 unique points (never duplicated by UV/normal seams) and 24 face corners
        assert_eq!(geo.point_count, 8);
        assert_eq!(geo.vertex_count, 24);
        assert_eq!(geo.prim_count, 6);

        let (restored, restored_attrs) = geo.to_polymesh_with_semantics();
        assert_eq!(restored.positions.len(), cube.positions.len());
        assert_eq!(restored.faces.len(), cube.faces.len());
        assert!(restored_attrs.has_edge_tag([0, 1], "sharp_crease"));
        assert!(restored_attrs.has_face_tag(2, "walkable_nav"));
    }

    #[test]
    fn cluster_geo_codec_and_spreadsheet_slice() {
        let cube = primitive_cube(2.0);
        let mut geo = GeoDetail::from_polymesh(&cube);
        geo.set_group_member(GroupDomain::Point, "top_pts", 2, true);
        geo.set_group_member(GroupDomain::Point, "top_pts", 3, true);

        let packed = ClusterGeoCodec::encode(&geo);
        assert_eq!(packed.clusters.len(), 1);
        assert!(
            (packed.clusters[0].const_attr_mask & CLUSTER_CONST_MATERIAL) != 0,
            "uniform material_id=0 across cube must set const_attr_mask"
        );
        let decoded = ClusterGeoCodec::decode(&packed);
        assert_eq!(decoded.prim_count, 12); // 6 quads -> 12 tris

        let slice = SpreadsheetSlice {
            domain: AttrDomain::Point,
            row_range: 0..8,
            columns: vec!["P".into()],
            group_filters: vec!["top_pts".into()],
        };
        let table = geo.inspect_spreadsheet(&slice);
        assert_eq!(table.row_indices, vec![2, 3]);
        assert_eq!(table.rows.len(), 2);
    }
}
