// SPDX-License-Identifier: MPL-2.0
//! Content fingerprints of [`GeoDetail`] for the cook cache (`foreplay-polyamour::geo_fingerprint`).
//!
//! * [`content_hash`] hashes every field of a geometry in binary form (exact float bits, one
//!   parallel task per attribute column).
//! * [`GeoHashMemo`] remembers the hash of an `Arc<GeoDetail>` by address, so an unchanged input
//!   costs a map lookup.
//!
//! Why the address is safe to trust: the memo keeps a [`Weak`] next to each address. While a
//! `Weak` exists the allocation cannot be freed, so the address cannot be handed to another
//! geometry. Safe code cannot change the contents either: `Arc::get_mut` refuses while a `Weak`
//! exists, and `Arc::make_mut` moves the value to a new allocation. (`GeoDetail` has no interior
//! mutability.) The `Weak` does not keep the geometry's data alive.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{
    AttrColumn, AttrPage, GeoDetail, GeoGroup, GeoPrimKind, GeoVdbAttachment, PackedGeoPayload,
    PagedColumn,
};
use crate::sop_dag::MerkleHash;
use crate::sparse_sdf::GpuSparseSdfTree;
use bytemuck::Pod;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Weak};

/// Streaming 256-bit hash over 64-bit words.
///
/// For a fixed input word each step is a bijection of the state, so a difference, once in the
/// state, is never lost; every word enters two lanes. Not cryptographic.
struct Hasher([u64; 4], usize);

impl Hasher {
    fn new(tag: u64) -> Self {
        let mut h = Self(
            [
                0x243f_6a88_85a3_08d3,
                0x1319_8a2e_0370_7344,
                0xa409_3822_299f_31d0,
                0x082e_fa98_ec4e_6c89,
            ],
            0,
        );
        h.word(tag);
        h
    }

    #[inline(always)]
    fn word(&mut self, w: u64) {
        let i = self.1;
        self.1 = (i + 1) & 3;
        let mut x = (self.0[i] ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 32;
        self.0[i] = x;
        let n = &mut self.0[self.1];
        *n = (*n ^ x.rotate_left(23)).wrapping_add(w.rotate_left(41));
    }

    fn len(&mut self, n: usize) {
        self.word(n as u64);
    }

    fn slice<T: Pod>(&mut self, items: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(items);
        self.len(bytes.len());
        let (words, tail) = bytes.as_chunks::<8>();
        for w in words {
            self.word(u64::from_le_bytes(*w));
        }
        if !tail.is_empty() {
            let mut last = [0u8; 8];
            last[..tail.len()].copy_from_slice(tail);
            self.word(u64::from_le_bytes(last));
        }
    }

    fn str(&mut self, s: &str) {
        self.slice(s.as_bytes());
    }

    fn hash(&mut self, h: MerkleHash) {
        for w in h.0 {
            self.word(w);
        }
    }

    fn finish(mut self) -> MerkleHash {
        for i in 0..8 {
            self.word(i);
        }
        MerkleHash(self.0)
    }
}

fn hash_paged<T: Pod>(tag: u64, col: &PagedColumn<T>) -> MerkleHash {
    let PagedColumn {
        pages,
        len,
        default_value,
    } = col;
    let mut h = Hasher::new(tag);
    h.len(*len);
    h.slice(std::slice::from_ref(default_value));
    h.len(pages.len());
    for page in pages {
        match page {
            AttrPage::Constant(v) => {
                h.word(0);
                h.slice(std::slice::from_ref(v));
            }
            AttrPage::Dense(values) => {
                h.word(1);
                h.slice(values);
            }
        }
    }
    h.finish()
}

fn hash_column(col: &AttrColumn) -> MerkleHash {
    match col {
        AttrColumn::F32(c) => hash_paged(1, c),
        AttrColumn::I32(c) => hash_paged(2, c),
        AttrColumn::U32(c) => hash_paged(3, c),
        AttrColumn::Vec2(c) => hash_paged(4, c),
        AttrColumn::Vec3(c) => hash_paged(5, c),
        AttrColumn::Vec4(c) => hash_paged(6, c),
        AttrColumn::Quat(c) => hash_paged(7, c),
        AttrColumn::Mat4(c) => hash_paged(8, c),
        AttrColumn::InternedStr(c) => hash_paged(9, c),
    }
}

fn hash_groups(h: &mut Hasher, groups: &BTreeMap<String, GeoGroup>) {
    h.len(groups.len());
    for (name, GeoGroup { domain, len, words }) in groups {
        h.str(name);
        h.word(domain.map_or(0, |d| d as u64 + 1));
        h.len(*len);
        h.slice(words);
    }
}

fn hash_primitives(prims: &[GeoPrimKind]) -> MerkleHash {
    let pair = |a: u32, b: u32| u64::from(a) | u64::from(b) << 32;
    let mut h = Hasher::new(20);
    h.len(prims.len());
    for p in prims {
        let (kind, data) = match *p {
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } => (0, pair(vert_start, vert_count)),
            GeoPrimKind::Polyline {
                vert_start,
                vert_count,
            } => (1, pair(vert_start, vert_count)),
            GeoPrimKind::Packed { kind, packed_idx } => (2, pair(kind as u32, packed_idx)),
            GeoPrimKind::Vdb { volume_idx } => (3, pair(volume_idx, 0)),
        };
        h.word(kind);
        h.word(data);
    }
    h.finish()
}

fn hash_edges(geo: &GeoDetail) -> MerkleHash {
    let mut h = Hasher::new(21);
    h.slice(&geo.edge_table);
    h.slice(&geo.loose_edges);
    h.len(geo.edge_index_map.len());
    for (edge, index) in &geo.edge_index_map {
        h.word(u64::from(edge[0]) | u64::from(edge[1]) << 32);
        h.len(*index);
    }
    h.finish()
}

fn hash_packed(h: &mut Hasher, p: &PackedGeoPayload) {
    let PackedGeoPayload {
        kind,
        label,
        disk_path,
        fragment_id,
        position,
        orient,
        scale,
        geo,
    } = p;
    h.word(*kind as u64);
    h.str(label);
    h.word(u64::from(disk_path.is_some()));
    h.str(disk_path.as_deref().unwrap_or_default());
    h.word(*fragment_id as u32 as u64);
    h.slice(position);
    h.slice(orient);
    h.slice(scale);
    h.word(u64::from(geo.is_some()));
    if let Some(geo) = geo {
        h.hash(content_hash(geo));
    }
}

fn hash_vdb(h: &mut Hasher, v: &GeoVdbAttachment) {
    let GeoVdbAttachment {
        name,
        voxel_size,
        narrow_band_half_width,
        brick_count,
        tree,
    } = v;
    h.str(name);
    h.slice(&[*voxel_size, *narrow_band_half_width]);
    h.len(*brick_count);
    let GpuSparseSdfTree {
        voxel_size,
        narrow_band_half_width,
        root_tiles,
        leaf_bricks,
        tile_lookup,
        brick_lookup,
        brick_coords,
    } = tree;
    h.slice(&[*voxel_size, *narrow_band_half_width]);
    h.slice(root_tiles);
    h.slice(leaf_bricks);
    h.slice(brick_coords);
    for map in [tile_lookup, brick_lookup] {
        h.len(map.len());
        for (k, i) in map {
            h.slice(k);
            h.word(u64::from(*i));
        }
    }
}

/// Below this many elements a geometry is hashed on the calling thread.
const SMALL: usize = 4096;

/// Fingerprint of one piece of a loop. `schema` stands for all that the pieces share: names,
/// rules, detail values, and whether they have an edge table (which follows from the rest).
pub(crate) fn piece_hash(geo: &GeoDetail, schema: MerkleHash) -> MerkleHash {
    let GeoDetail {
        point_count,
        vertex_count,
        prim_count,
        detail_count: _,
        point_attrs,
        vertex_attrs,
        prim_attrs,
        detail_attrs: _,
        attr_interp_rules: _,
        primitives,
        loose_edges,
        point_groups,
        edge_table: _,
        edge_index_map: _,
        edge_groups,
        prim_groups,
        packed_payloads,
        vdb_volumes,
        interner,
    } = geo;
    let mut h = Hasher::new(23);
    h.hash(schema);
    for n in [point_count, vertex_count, prim_count] {
        h.len(*n);
    }
    for col in [point_attrs, vertex_attrs, prim_attrs]
        .into_iter()
        .flat_map(BTreeMap::values)
    {
        h.hash(hash_column(col));
    }
    h.hash(hash_primitives(primitives));
    h.slice(loose_edges);
    for groups in [point_groups, edge_groups, prim_groups] {
        hash_groups(&mut h, groups);
    }
    h.len(packed_payloads.len());
    for p in packed_payloads {
        hash_packed(&mut h, p);
    }
    h.len(vdb_volumes.len());
    for v in vdb_volumes {
        hash_vdb(&mut h, v);
    }
    let strings = interner.parts().0;
    h.len(strings.len());
    for s in strings {
        h.str(s);
    }
    h.finish()
}

/// Fingerprint of everything stored in `geo`. Equal hashes mean equal contents (up to a 256-bit
/// collision); a constant and an expanded page with the same values may hash differently, which
/// costs at most a cook.
pub(crate) fn content_hash(geo: &GeoDetail) -> MerkleHash {
    // No `..`: a new field must be added to the hash before this compiles again.
    let GeoDetail {
        point_count,
        vertex_count,
        prim_count,
        detail_count,
        point_attrs,
        vertex_attrs,
        prim_attrs,
        detail_attrs,
        attr_interp_rules,
        primitives,
        loose_edges: _, // hash_edges
        point_groups,
        edge_table: _,     // hash_edges
        edge_index_map: _, // hash_edges
        edge_groups,
        prim_groups,
        packed_payloads,
        vdb_volumes,
        interner,
    } = geo;

    let domains = [point_attrs, vertex_attrs, prim_attrs, detail_attrs];
    let columns: Vec<&AttrColumn> = domains.iter().flat_map(|m| m.values()).collect();
    let small = point_count + vertex_count + prim_count + primitives.len() < SMALL;
    let (column_hashes, (prims, edges)) = if small {
        (
            columns.iter().map(|c| hash_column(c)).collect::<Vec<_>>(),
            (hash_primitives(primitives), hash_edges(geo)),
        )
    } else {
        rayon::join(
            || {
                columns
                    .par_iter()
                    .map(|c| hash_column(c))
                    .collect::<Vec<_>>()
            },
            || rayon::join(|| hash_primitives(primitives), || hash_edges(geo)),
        )
    };

    let mut h = Hasher::new(22);
    for n in [point_count, vertex_count, prim_count, detail_count] {
        h.len(*n);
    }
    let mut hashes = column_hashes.into_iter();
    for map in domains {
        h.len(map.len());
        for (name, col_hash) in map.keys().zip(&mut hashes) {
            h.str(name);
            h.hash(col_hash);
        }
    }
    h.len(attr_interp_rules.len());
    for ((domain, name), rule) in attr_interp_rules {
        h.word(*domain as u64);
        h.str(name);
        h.word(*rule as u64);
    }
    h.hash(prims);
    h.hash(edges);
    for groups in [point_groups, edge_groups, prim_groups] {
        hash_groups(&mut h, groups);
    }
    h.len(packed_payloads.len());
    for p in packed_payloads {
        hash_packed(&mut h, p);
    }
    h.len(vdb_volumes.len());
    for v in vdb_volumes {
        hash_vdb(&mut h, v);
    }
    let (strings, index) = interner.parts();
    h.len(strings.len());
    for s in strings {
        h.str(s);
    }
    h.len(index.len());
    for (s, i) in index {
        h.str(s);
        h.word(u64::from(*i));
    }
    h.finish()
}

/// Content hashes remembered per live `Arc<GeoDetail>` (see the module docs for why it is safe).
#[derive(Clone, Debug, Default)]
pub(crate) struct GeoHashMemo {
    known: HashMap<usize, (Weak<GeoDetail>, MerkleHash)>,
    prune_at: usize,
}

impl GeoHashMemo {
    pub(crate) fn hash(&mut self, geo: &Arc<GeoDetail>) -> MerkleHash {
        let address = Arc::as_ptr(geo) as usize;
        // The stored `Weak` owns this address, and so does `geo`: same allocation.
        if let Some((_, hash)) = self.known.get(&address) {
            return *hash;
        }
        if self.known.len() >= self.prune_at {
            self.known.retain(|_, (weak, _)| weak.strong_count() > 0);
            self.prune_at = (2 * self.known.len()).max(64);
        }
        let hash = content_hash(geo);
        self.known.insert(address, (Arc::downgrade(geo), hash));
        hash
    }

    /// Uses `hash`, which must identify the contents within this memo's cache, for `geo`.
    pub(crate) fn remember(&mut self, geo: &Arc<GeoDetail>, hash: MerkleHash) {
        self.known
            .insert(Arc::as_ptr(geo) as usize, (Arc::downgrade(geo), hash));
    }

    pub(crate) fn clear(&mut self) {
        self.known.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.known.len()
    }
}

/// Memory held by `geo`, counting pages and volumes shared with other geometries in full, so a
/// sum over several geometries is an upper bound.
pub(crate) fn resident_bytes(geo: &GeoDetail) -> usize {
    fn paged<T>(c: &PagedColumn<T>) -> usize {
        let dense: usize = c
            .pages
            .iter()
            .map(|p| match p {
                AttrPage::Constant(_) => 0,
                AttrPage::Dense(v) => v.capacity() * size_of::<T>() + 40,
            })
            .sum();
        c.pages.capacity() * size_of::<AttrPage<T>>() + dense
    }
    let column = |c: &AttrColumn| match c {
        AttrColumn::F32(c) => paged(c),
        AttrColumn::I32(c) => paged(c),
        AttrColumn::U32(c) | AttrColumn::InternedStr(c) => paged(c),
        AttrColumn::Vec2(c) => paged(c),
        AttrColumn::Vec3(c) => paged(c),
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) => paged(c),
        AttrColumn::Mat4(c) => paged(c),
    };
    // Allowance per map entry or string for tree nodes and heap headers.
    const ENTRY: usize = 64;
    let attrs: usize = [
        &geo.point_attrs,
        &geo.vertex_attrs,
        &geo.prim_attrs,
        &geo.detail_attrs,
    ]
    .iter()
    .flat_map(|m| m.iter())
    .map(|(name, c)| name.len() + size_of::<AttrColumn>() + ENTRY + column(c))
    .sum();
    let groups: usize = [&geo.point_groups, &geo.edge_groups, &geo.prim_groups]
        .iter()
        .flat_map(|m| m.iter())
        .map(|(name, g)| name.len() + size_of::<GeoGroup>() + ENTRY + g.words.capacity() * 8)
        .sum();
    let packed: usize = geo
        .packed_payloads
        .iter()
        .map(|p| {
            size_of::<PackedGeoPayload>()
                + p.label.len()
                + p.disk_path.as_ref().map_or(0, String::len)
                + p.geo.as_ref().map_or(0, |g| resident_bytes(g))
        })
        .sum();
    let vdb: usize = geo
        .vdb_volumes
        .iter()
        .map(|v| {
            size_of::<GeoVdbAttachment>()
                + std::mem::size_of_val(v.tree.leaf_bricks.as_slice())
                + std::mem::size_of_val(v.tree.root_tiles.as_slice())
                + v.tree.brick_coords.len() * (12 + ENTRY)
        })
        .sum();
    let strings: usize = geo
        .interner
        .parts()
        .0
        .iter()
        .map(|s| 2 * (s.len() + ENTRY))
        .sum();
    size_of::<GeoDetail>()
        + attrs
        + groups
        + packed
        + vdb
        + strings
        + geo.attr_interp_rules.len() * ENTRY
        + geo.primitives.capacity() * size_of::<GeoPrimKind>()
        + (geo.edge_table.capacity() + geo.loose_edges.capacity()) * 8
        + geo.edge_index_map.len() * 32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::{AttrDomain, AttrInterpRule, AttrType, GroupDomain, PackedGeoKind};
    use crate::primitives::primitive_cube;
    use crate::sparse_sdf::vdb_from_polygons;
    use bevy_math::Vec3;

    fn rich() -> GeoDetail {
        let cube = GeoDetail::from_polymesh(&primitive_cube(2.0));
        let tree = vdb_from_polygons(&cube, 0.5, 2.0);
        let mut g = cube.clone();
        g.ensure_attr(AttrDomain::Point, "m", AttrType::F32, AttrInterpRule::Lerp);
        for name in ["a", "b"] {
            g.point_groups
                .insert(name.into(), GeoGroup::new(GroupDomain::Point, 8));
        }
        g.add_vdb_primitive(Arc::new(GeoVdbAttachment {
            name: "v".into(),
            voxel_size: tree.voxel_size,
            narrow_band_half_width: tree.narrow_band_half_width,
            brick_count: tree.leaf_bricks.len(),
            tree,
        }));
        g.add_packed_primitive(PackedGeoPayload {
            kind: PackedGeoKind::Geometry,
            label: "p".into(),
            disk_path: None,
            fragment_id: 0,
            position: [0.0; 3],
            orient: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            geo: Some(Arc::new(cube)),
        });
        g
    }

    #[test]
    fn content_hash_sees_every_kind_of_edit() {
        let base = rich();
        let edits: Vec<fn(&mut GeoDetail)> = vec![
            |_| {},
            |g| g.set_point_position(0, Vec3::splat(9.0)),
            |g| g.set_point_position(0, Vec3::splat(f32::NAN)),
            |g| g.set_point_position(0, Vec3::splat(f32::INFINITY)),
            |g| g.set_point_position(0, Vec3::ZERO),
            |g| g.set_point_position(0, Vec3::new(-0.0, 0.0, 0.0)),
            |g| g.point_groups.get_mut("a").unwrap().set(3, true),
            |g| g.point_groups.get_mut("b").unwrap().set(3, true),
            |g| {
                let c = g.point_attrs.remove("m").unwrap();
                g.point_attrs.insert("n".into(), c);
            },
            |g| {
                g.point_attrs
                    .insert("m".into(), AttrColumn::new_default(AttrType::I32, 8));
            },
            |g| g.set_attr_interp_rule(AttrDomain::Point, "m", AttrInterpRule::Max),
            |g| g.primitives.swap(0, 1),
            |g| g.loose_edges.push([0, 1]),
            |g| g.edge_table.push([0, 1]),
            |g| {
                g.edge_index_map.insert([0, 7], 0);
            },
            |g| {
                g.interner.intern("x");
            },
            |g| g.packed_payloads[0].disk_path = Some(String::new()),
            |g| g.packed_payloads[0].position[1] = 1.0,
            |g| {
                let inner = g.packed_payloads[0].geo.as_mut().unwrap();
                Arc::make_mut(inner).set_point_position(1, Vec3::ZERO);
            },
            |g| {
                let v = Arc::make_mut(&mut g.vdb_volumes[0]);
                v.tree.leaf_bricks[0].set_quantized(1, 2, 3, 5);
            },
            |g| g.detail_count = 2,
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (i, edit) in edits.iter().enumerate() {
            let mut g = base.clone();
            edit(&mut g);
            assert!(seen.insert(content_hash(&g)), "edit {i} not seen");
        }
        assert_eq!(content_hash(&base), content_hash(&rich()));
    }

    #[test]
    fn hasher_has_no_collisions_on_small_structured_inputs() {
        let mut seen = std::collections::BTreeSet::new();
        for len in 0..12usize {
            for bit in 0..64 * len.max(1) {
                let mut words = vec![0u64; len];
                if len > 0 {
                    words[bit / 64] = 1 << (bit % 64);
                }
                let mut h = Hasher::new(0);
                h.slice(&words);
                let out = h.finish();
                // Compare lanes alone: each must already separate all inputs.
                for (i, lane) in out.0.iter().enumerate() {
                    if len > 0 || bit == 0 {
                        assert!(seen.insert((i, *lane)));
                    }
                }
            }
        }
    }

    #[test]
    fn memo_never_trusts_a_recycled_or_edited_address() {
        let mut memo = GeoHashMemo::default();
        let mut geo = GeoDetail::new();
        geo.add_point(Vec3::ZERO);
        let mut arc = Arc::new(geo);
        let before = memo.hash(&arc);
        let address = Arc::as_ptr(&arc);
        assert!(Arc::get_mut(&mut arc).is_none(), "no in-place edit");
        Arc::make_mut(&mut arc).set_point_position(0, Vec3::X);
        assert_ne!(Arc::as_ptr(&arc), address);
        assert_ne!(memo.hash(&arc), before);

        // Drop and reallocate many times: same size class, so the allocator would reuse the
        // address if the memo let it.
        for i in 0..2000 {
            let mut g = GeoDetail::new();
            g.add_point(Vec3::splat(i as f32));
            let arc = Arc::new(g);
            assert_eq!(memo.hash(&arc), content_hash(&arc));
        }
        assert!(memo.len() <= 65, "dead entries are pruned: {}", memo.len());
    }
}
