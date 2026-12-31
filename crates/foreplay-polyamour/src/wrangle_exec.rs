// SPDX-License-Identifier: MPL-2.0
//! Block evaluators for [`crate::wrangle_vm`]: flat register-arena + linear-scan colored
//! L1d sub-tiled CPU evaluator, scalar tape with reverse sweep, and WGSL text. All three walk
//! the same instruction list, including nested [`IrLoop`] bodies.
//!
//! A loop is a pure region: its body reads *slots* (carried values first, then captured outer
//! values) and yields a condition plus the next carried values. An element leaves the loop when
//! its condition is 0; its carried values then stay frozen while its tile neighbours go on.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrColumn, AttrDomain, AttrPage, GeoDetail, GeoPrimKind, PAGE_SIZE};
use crate::wrangle_geo::{PointGrid, SurfaceIndex, WrangleRuntime};
use crate::wrangle_math as wm;
use crate::wrangle_vm::{
    AttrStore, IrInstr, SpatialOp, WrangleError, WrangleEvalContext, eval_fbm3,
    eval_nearpoints_count, eval_noise3, eval_xyzdist, read_attr_scalar, spatial_query_row,
};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// L1d-resident sub-tile length inside each [`PAGE_SIZE`] (`1024`) attribute page.
/// At 256 `f32` lanes (`1 KiB` per physical register), typical colored wrangles (`<= 26` regs)
/// stay well within L1d while amortizing per-op dispatch overhead across NEON vector loops.
pub(crate) const TILE_SIZE: usize = 256;

/// Body of a native loop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IrLoop {
    /// Number of carried slots (`0..carry`); higher slots are captured outer values.
    pub carry: usize,
    pub instrs: Vec<IrInstr>,
    /// Register that decides whether this iteration counts.
    pub cond: usize,
    /// Next value of each carried slot.
    pub next: Vec<usize>,
    /// Registers that can change between iterations (the rest is computed once).
    pub variant: Vec<bool>,
    /// Source line, for the step budget error.
    pub line: u32,
}

/// Everything a program reads while it runs. The geometry is the frozen input.
pub(crate) struct ExecEnv<'a> {
    pub geo: &'a GeoDetail,
    pub domain: AttrDomain,
    pub time: f32,
    pub params: &'a BTreeMap<String, f32>,
    pub rt: &'a WrangleRuntime,
    pub len: usize,
    pub grid: OnceLock<PointGrid>,
    pub surf: OnceLock<SurfaceIndex>,
    /// Point to prims, for `neighbours` (CSR).
    pub adjacency: OnceLock<Vec<Vec<u32>>>,
    /// Reads by an index outside the element range (`-1` means "none" and is not counted).
    pub bad_index: AtomicUsize,
}

impl<'a> ExecEnv<'a> {
    pub fn new(
        geo: &'a GeoDetail,
        domain: AttrDomain,
        ctx: &'a WrangleEvalContext,
        rt: &'a WrangleRuntime,
    ) -> Self {
        Self {
            geo,
            domain,
            time: ctx.time,
            params: &ctx.params,
            rt,
            len: geo.domain_len(domain),
            grid: OnceLock::new(),
            surf: OnceLock::new(),
            adjacency: OnceLock::new(),
            bad_index: AtomicUsize::new(0),
        }
    }

    fn builtin(&self, name: &str) -> f32 {
        match name {
            "Time" => self.time,
            "numpt" => self.len as f32,
            "ptcount" => self.geo.point_count as f32,
            "primcount" => self.geo.prim_count as f32,
            _ => 0.0,
        }
    }

    fn checked(&self, id: f32, len: usize) -> Option<usize> {
        let r = id.round();
        if r >= 0.0 && (r as usize) < len {
            return Some(r as usize);
        }
        if r != -1.0 {
            self.bad_index.fetch_add(1, Ordering::Relaxed);
        }
        None
    }

    /// Point ids around `prim` in vertex order.
    fn prim_points(&self, prim: usize) -> Vec<u32> {
        match self.geo.primitives.get(prim) {
            Some(GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            }) => (0..*vert_count as usize)
                .map(|k| self.geo.vertex_point_ref(*vert_start as usize + k))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Points joined to `pt` by a polygon edge, ascending.
    fn neighbours(&self, pt: usize) -> &[u32] {
        let table = self.adjacency.get_or_init(|| {
            let mut t = vec![Vec::new(); self.geo.point_count];
            for prim in 0..self.geo.primitives.len() {
                let p = self.prim_points(prim);
                for (i, &a) in p.iter().enumerate() {
                    let b = p[(i + 1) % p.len()];
                    if a != b && (a as usize) < t.len() && (b as usize) < t.len() {
                        t[a as usize].push(b);
                        t[b as usize].push(a);
                    }
                }
            }
            for row in &mut t {
                row.sort_unstable();
                row.dedup();
            }
            t
        });
        table.get(pt).map_or(&[], Vec::as_slice)
    }

    fn array_row(ids: &[u32], cap: usize) -> Vec<f32> {
        let mut row = vec![-1.0f32; cap + 1];
        row[0] = ids.len().min(cap) as f32;
        for (slot, id) in row[1..].iter_mut().zip(ids) {
            *slot = *id as f32;
        }
        row
    }

    /// All lanes of one spatial / indexed read.
    fn query_row(&self, op: &SpatialOp, a: &[f32]) -> Result<Vec<f32>, WrangleError> {
        Ok(match op {
            SpatialOp::Field { name } => {
                let p = Vec3::new(a[0], a[1], a[2]);
                let v = match self.rt.fields.get(name) {
                    Some(f) => f.sample(p),
                    None => self
                        .geo
                        .vdb_volumes
                        .iter()
                        .find(|v| v.name == *name)
                        .map(|v| v.tree.sample_trilinear(p))
                        .ok_or_else(|| WrangleError::UnknownField(name.clone()))?,
                };
                vec![v]
            }
            SpatialOp::PointAttr { name, lane } => {
                vec![self.elem_attr(AttrDomain::Point, name, *lane, a[0])]
            }
            SpatialOp::PrimAttr { name, lane } => {
                vec![self.elem_attr(AttrDomain::Primitive, name, *lane, a[0])]
            }
            SpatialOp::DetailAttr { name, lane } => {
                vec![self.elem_attr(AttrDomain::Detail, name, *lane, 0.0)]
            }
            SpatialOp::PrimPoints { cap, .. } => {
                let ids = self
                    .checked(a[0], self.geo.primitives.len())
                    .map(|i| self.prim_points(i))
                    .unwrap_or_default();
                Self::array_row(&ids, *cap as usize)
            }
            SpatialOp::Neighbours { cap, .. } => {
                let ids = self
                    .checked(a[0], self.geo.point_count)
                    .map_or(&[][..], |i| self.neighbours(i));
                Self::array_row(ids, *cap as usize)
            }
            _ => spatial_query_row(self.geo, op, a, &self.grid, &self.surf),
        })
    }

    fn elem_attr(&self, domain: AttrDomain, name: &str, lane: u8, id: f32) -> f32 {
        self.checked(id, self.geo.domain_len(domain))
            .map_or(0.0, |i| read_attr_scalar(self.geo, domain, name, lane, i))
    }

    fn step_limit(&self, line: u32, elem: usize) -> WrangleError {
        WrangleError::Budget {
            what: format!(
                "loop steps at line {line}, element {elem}; check that the loop ends, or raise \
                 `max_loop_steps`"
            ),
            limit: self.rt.budget.max_loop_steps,
        }
    }
}

// ---------------------------------------------------------------------------
// Linear-scan register coloring, hoisted attribute loads & flat RegArena
// ---------------------------------------------------------------------------

/// Unbounded lowest-index physical slot allocator backed by a 64-bit word bitset.
struct FreeSlotSet {
    words: Vec<u64>,
    num_slots: usize,
}

impl FreeSlotSet {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            num_slots: 0,
        }
    }

    #[inline]
    fn alloc(&mut self) -> usize {
        for (wi, w) in self.words.iter_mut().enumerate() {
            if *w != 0 {
                let bit = w.trailing_zeros() as usize;
                *w &= !(1u64 << bit);
                return wi * 64 + bit;
            }
        }
        let slot = self.num_slots;
        self.num_slots += 1;
        if slot / 64 >= self.words.len() {
            self.words.push(0);
        }
        slot
    }

    #[inline]
    fn free(&mut self, slot: usize) {
        self.words[slot / 64] |= 1u64 << (slot % 64);
    }
}

fn visit_operands(instr: &IrInstr, mut f: impl FnMut(usize)) {
    match instr {
        IrInstr::Const(_)
        | IrInstr::LoadAttr { .. }
        | IrInstr::LoadParam(_)
        | IrInstr::LoadBuiltin(_)
        | IrInstr::Slot(_)
        | IrInstr::LoopOut { .. } => {}
        IrInstr::Neg(a)
        | IrInstr::Sin(a)
        | IrInstr::Cos(a)
        | IrInstr::Sqrt(a)
        | IrInstr::Abs(a)
        | IrInstr::Fn1(_, a) => f(*a),
        IrInstr::Add(a, b)
        | IrInstr::Sub(a, b)
        | IrInstr::Mul(a, b)
        | IrInstr::Div(a, b)
        | IrInstr::Min(a, b)
        | IrInstr::Max(a, b)
        | IrInstr::CmpLt(a, b)
        | IrInstr::Fn2(_, a, b) => {
            f(*a);
            f(*b);
        }
        IrInstr::Fma(a, b, c)
        | IrInstr::Clamp(a, b, c)
        | IrInstr::Mix(a, b, c)
        | IrInstr::Select(a, b, c)
        | IrInstr::Noise3(a, b, c)
        | IrInstr::Fbm3(a, b, c)
        | IrInstr::Curl3(a, b, c, _)
        | IrInstr::XyzDist(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        IrInstr::NearPoints(x, y, z, r) => {
            f(*x);
            f(*y);
            f(*z);
            f(*r);
        }
        IrInstr::Spatial { args, .. } | IrInstr::Loop { args, .. } => {
            for &a in args {
                f(a);
            }
        }
        IrInstr::Rand { seed, .. } => {
            for &s in seed.iter().take(4) {
                f(s);
            }
        }
    }
}

/// Pre-colored, pre-hoisted instruction targeting physical slots in [`RegArena`].
enum PhysOp<'a> {
    Const {
        dst: usize,
        val: f32,
    },
    LoadPtnum {
        dst: usize,
    },
    LoadAttr {
        dst: usize,
        col: Option<&'a AttrColumn>,
        lane: u8,
        fallback: f32,
    },
    Slot {
        dst: usize,
        slot: usize,
    },
    Add {
        dst: usize,
        a: usize,
        b: usize,
    },
    Sub {
        dst: usize,
        a: usize,
        b: usize,
    },
    Mul {
        dst: usize,
        a: usize,
        b: usize,
    },
    Div {
        dst: usize,
        a: usize,
        b: usize,
    },
    Neg {
        dst: usize,
        a: usize,
    },
    Fma {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    Sin {
        dst: usize,
        a: usize,
    },
    Cos {
        dst: usize,
        a: usize,
    },
    Sqrt {
        dst: usize,
        a: usize,
    },
    Abs {
        dst: usize,
        a: usize,
    },
    Min {
        dst: usize,
        a: usize,
        b: usize,
    },
    Max {
        dst: usize,
        a: usize,
        b: usize,
    },
    Clamp {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    Mix {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    CmpLt {
        dst: usize,
        a: usize,
        b: usize,
    },
    Select {
        dst: usize,
        c: usize,
        t: usize,
        f: usize,
    },
    Fn1 {
        dst: usize,
        f: wm::Fn1,
        a: usize,
    },
    Fn2 {
        dst: usize,
        f: wm::Fn2,
        a: usize,
        b: usize,
    },
    Rand {
        dst: usize,
        lane: u8,
        seed: [usize; 4],
        seed_len: u8,
    },
    Noise3 {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    Fbm3 {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    Curl3 {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
        lane: u8,
    },
    XyzDist {
        dst: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    NearPoints {
        dst: usize,
        x: usize,
        y: usize,
        z: usize,
        rad: usize,
    },
    Spatial {
        dst: usize,
        op: &'a SpatialOp,
        args: Vec<usize>,
        cache_slot: Option<usize>,
    },
    Loop {
        loop_idx: usize,
    },
    LoopOut {
        dst: usize,
        loop_idx: usize,
        lane: usize,
    },
}

struct LoopPlan<'a> {
    line: u32,
    arg_phys: Vec<usize>,
    cond_phys: usize,
    next_phys: Vec<usize>,
    body: BlockPlan<'a>,
}

/// Linear-scan colored execution plan for one instruction block (top-level or loop body).
pub(crate) struct BlockPlan<'a> {
    ops: Vec<(PhysOp<'a>, bool)>,
    pub num_phys: usize,
    pub phys_of_ssa: Vec<usize>,
    loops: Vec<LoopPlan<'a>>,
    num_qcache: usize,
    max_spatial_args: usize,
}

impl<'a> BlockPlan<'a> {
    /// Computes liveness + closed-interval linear-scan coloring (`phys[dst] != phys[src]` for all
    /// operands) and hoists attribute/parameter/builtin lookups once per cook.
    pub fn build(
        instrs: &'a [IrInstr],
        roots: &[usize],
        variant: Option<&[bool]>,
        env: &ExecEnv<'a>,
    ) -> Self {
        let n = instrs.len();
        let mut phys = vec![usize::MAX; n];
        let mut last_use: Vec<usize> = (0..n).collect();
        let mut persistent = vec![false; n];

        for (r, instr) in instrs.iter().enumerate() {
            let is_var = variant.is_some_and(|v| v[r]);
            visit_operands(instr, |u| {
                if r > last_use[u] {
                    last_use[u] = r;
                }
                if let Some(v) = variant
                    && !v[u]
                    && is_var
                {
                    last_use[u] = n;
                    persistent[u] = true;
                }
            });
        }
        for &root in roots {
            last_use[root] = n;
            if let Some(v) = variant
                && !v[root]
            {
                persistent[root] = true;
            }
        }

        let mut die_head = vec![usize::MAX; n];
        let mut die_next = vec![usize::MAX; n];
        let mut free = FreeSlotSet::new();

        // Loop-invariant registers consumed by variant instructions or loop roots survive across
        // iterations (`only = Some(variant)`), so reserve dedicated slots across the entire block.
        for (r, instr) in instrs.iter().enumerate() {
            if persistent[r] && !matches!(instr, IrInstr::Loop { .. }) {
                phys[r] = free.alloc();
            }
        }

        // Closed-interval linear scan: free operands whose last_use == r AFTER allocating phys[r]
        // so dst is strictly disjoint from every source slot of instruction r.
        for (r, instr) in instrs.iter().enumerate() {
            if phys[r] == usize::MAX && !matches!(instr, IrInstr::Loop { .. }) {
                let slot = free.alloc();
                phys[r] = slot;
                let lu = last_use[r];
                if lu < n {
                    die_next[r] = die_head[lu];
                    die_head[lu] = r;
                }
            }
            let mut cur = die_head[r];
            while cur != usize::MAX {
                free.free(phys[cur]);
                cur = die_next[cur];
            }
        }

        let mut loop_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut loops = Vec::new();
        let mut qcache_map: BTreeMap<((u8, u8), &[usize]), usize> = BTreeMap::new();
        let mut max_spatial_args = 0usize;
        let mut ops = Vec::with_capacity(n);
        let attrs = env.geo.domain_attrs(env.domain);

        for (r, instr) in instrs.iter().enumerate() {
            let is_var = variant.is_none_or(|v| v[r]);
            let dst = phys[r];
            let op = match instr {
                IrInstr::Const(c) => PhysOp::Const { dst, val: *c },
                IrInstr::LoadParam(p) => PhysOp::Const {
                    dst,
                    val: env.params.get(p).copied().unwrap_or(0.0),
                },
                IrInstr::LoadBuiltin(b) if b == "ptnum" => PhysOp::LoadPtnum { dst },
                IrInstr::LoadBuiltin(b) => PhysOp::Const {
                    dst,
                    val: env.builtin(b),
                },
                IrInstr::LoadAttr { name, lane } => PhysOp::LoadAttr {
                    dst,
                    col: attrs.get(name.as_str()),
                    lane: *lane,
                    fallback: if name == "pscale" { 1.0 } else { 0.0 },
                },
                IrInstr::Slot(s) => PhysOp::Slot { dst, slot: *s },
                IrInstr::Add(a, b) => PhysOp::Add {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Sub(a, b) => PhysOp::Sub {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Mul(a, b) => PhysOp::Mul {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Div(a, b) => PhysOp::Div {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Neg(a) => PhysOp::Neg { dst, a: phys[*a] },
                IrInstr::Fma(a, b, c) => PhysOp::Fma {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                    c: phys[*c],
                },
                IrInstr::Sin(a) => PhysOp::Sin { dst, a: phys[*a] },
                IrInstr::Cos(a) => PhysOp::Cos { dst, a: phys[*a] },
                IrInstr::Sqrt(a) => PhysOp::Sqrt { dst, a: phys[*a] },
                IrInstr::Abs(a) => PhysOp::Abs { dst, a: phys[*a] },
                IrInstr::Min(a, b) => PhysOp::Min {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Max(a, b) => PhysOp::Max {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Clamp(a, b, c) => PhysOp::Clamp {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                    c: phys[*c],
                },
                IrInstr::Mix(a, b, c) => PhysOp::Mix {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                    c: phys[*c],
                },
                IrInstr::CmpLt(a, b) => PhysOp::CmpLt {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Select(c, t, f) => PhysOp::Select {
                    dst,
                    c: phys[*c],
                    t: phys[*t],
                    f: phys[*f],
                },
                IrInstr::Fn1(f, a) => PhysOp::Fn1 {
                    dst,
                    f: *f,
                    a: phys[*a],
                },
                IrInstr::Fn2(f, a, b) => PhysOp::Fn2 {
                    dst,
                    f: *f,
                    a: phys[*a],
                    b: phys[*b],
                },
                IrInstr::Rand { lane, seed } => {
                    let mut s = [0usize; 4];
                    let len = seed.len().min(4);
                    for (slot, &reg) in s.iter_mut().zip(seed.iter().take(len)) {
                        *slot = phys[reg];
                    }
                    PhysOp::Rand {
                        dst,
                        lane: *lane,
                        seed: s,
                        seed_len: len as u8,
                    }
                }
                IrInstr::Noise3(a, b, c) => PhysOp::Noise3 {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                    c: phys[*c],
                },
                IrInstr::Fbm3(a, b, c) => PhysOp::Fbm3 {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                    c: phys[*c],
                },
                IrInstr::Curl3(a, b, c, lane) => PhysOp::Curl3 {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                    c: phys[*c],
                    lane: *lane,
                },
                IrInstr::XyzDist(a, b, c) => PhysOp::XyzDist {
                    dst,
                    a: phys[*a],
                    b: phys[*b],
                    c: phys[*c],
                },
                IrInstr::NearPoints(x, y, z, rad) => PhysOp::NearPoints {
                    dst,
                    x: phys[*x],
                    y: phys[*y],
                    z: phys[*z],
                    rad: phys[*rad],
                },
                IrInstr::Spatial { op, args } => {
                    max_spatial_args = max_spatial_args.max(args.len());
                    let cache_slot = op.cache_key().map(|k| {
                        let next = qcache_map.len();
                        *qcache_map.entry((k, args.as_slice())).or_insert(next)
                    });
                    PhysOp::Spatial {
                        dst,
                        op,
                        args: args.iter().map(|&i| phys[i]).collect(),
                        cache_slot,
                    }
                }
                IrInstr::Loop { body, args } => {
                    let loop_idx = loops.len();
                    loop_map.insert(r, loop_idx);
                    let mut loop_roots = Vec::with_capacity(1 + body.next.len());
                    loop_roots.push(body.cond);
                    loop_roots.extend_from_slice(&body.next);
                    let body_plan =
                        BlockPlan::build(&body.instrs, &loop_roots, Some(&body.variant), env);
                    let cond_phys = body_plan.phys_of_ssa[body.cond];
                    let next_phys = body
                        .next
                        .iter()
                        .map(|&i| body_plan.phys_of_ssa[i])
                        .collect();
                    loops.push(LoopPlan {
                        line: body.line,
                        arg_phys: args.iter().map(|&a| phys[a]).collect(),
                        cond_phys,
                        next_phys,
                        body: body_plan,
                    });
                    PhysOp::Loop { loop_idx }
                }
                IrInstr::LoopOut { of, lane } => PhysOp::LoopOut {
                    dst,
                    loop_idx: loop_map[of],
                    lane: *lane,
                },
            };
            ops.push((op, is_var));
        }

        Self {
            ops,
            num_phys: free.num_slots,
            phys_of_ssa: phys,
            loops,
            num_qcache: qcache_map.len(),
            max_spatial_args,
        }
    }
}

/// Reusable contiguous register arena allocated once per worker thread across all pages & tiles.
pub(crate) struct RegArena {
    pub regs: Vec<f32>,
    pub stride: usize,
    loops: Vec<LoopArena>,
    qcache: Vec<Option<Vec<f32>>>,
    spatial_args: Vec<f32>,
}

struct LoopArena {
    slots: Vec<f32>,
    body: RegArena,
}

impl RegArena {
    pub fn new(plan: &BlockPlan<'_>, stride: usize) -> Self {
        Self {
            regs: vec![0.0; plan.num_phys * stride],
            stride,
            loops: plan
                .loops
                .iter()
                .map(|lp| LoopArena {
                    slots: vec![0.0; lp.arg_phys.len() * stride],
                    body: RegArena::new(&lp.body, stride),
                })
                .collect(),
            qcache: vec![None; plan.num_qcache],
            spatial_args: vec![0.0; plan.max_spatial_args],
        }
    }

    #[inline]
    pub fn reg_slice(&self, phys: usize, count: usize) -> &[f32] {
        let s = phys * self.stride;
        &self.regs[s..s + count]
    }
}

#[inline(always)]
fn fill_const_bounded(dst: &mut [f32], count: usize, valid: usize, val: f32, default: f32) {
    dst[..valid].fill(val);
    if valid < count {
        dst[valid..count].fill(default);
    }
}

#[inline]
fn load_attr_page_tile(
    col: Option<&AttrColumn>,
    lane: u8,
    fallback: f32,
    page_idx: usize,
    local_start: usize,
    count: usize,
    dst: &mut [f32],
) {
    let Some(col) = col else {
        dst[..count].fill(fallback);
        return;
    };
    let li = lane as usize;
    let base = page_idx * PAGE_SIZE + local_start;
    match col {
        AttrColumn::F32(c) => {
            let valid = c.len.saturating_sub(base).min(count);
            match c.pages.get(page_idx) {
                Some(AttrPage::Constant(v)) => {
                    fill_const_bounded(dst, count, valid, *v, c.default_value);
                }
                Some(AttrPage::Dense(arc)) if valid == count && local_start + count <= arc.len() => {
                    dst[..count].copy_from_slice(&arc[local_start..local_start + count]);
                }
                _ => {
                    for (k, d) in dst[..count].iter_mut().enumerate() {
                        *d = c.get_or_default(base + k);
                    }
                }
            }
        }
        AttrColumn::Vec3(c) => {
            if li >= 3 {
                dst[..count].fill(0.0);
                return;
            }
            let valid = c.len.saturating_sub(base).min(count);
            match c.pages.get(page_idx) {
                Some(AttrPage::Constant(v)) => {
                    fill_const_bounded(dst, count, valid, v[li], c.default_value[li]);
                }
                Some(AttrPage::Dense(arc)) if valid == count && local_start + count <= arc.len() => {
                    let src = &arc[local_start..local_start + count];
                    match li {
                        0 => {
                            for (d, v) in dst[..count].iter_mut().zip(src) {
                                *d = v[0];
                            }
                        }
                        1 => {
                            for (d, v) in dst[..count].iter_mut().zip(src) {
                                *d = v[1];
                            }
                        }
                        _ => {
                            for (d, v) in dst[..count].iter_mut().zip(src) {
                                *d = v[2];
                            }
                        }
                    }
                }
                _ => {
                    for (k, d) in dst[..count].iter_mut().enumerate() {
                        *d = c.get_or_default(base + k)[li];
                    }
                }
            }
        }
        AttrColumn::Vec2(c) => {
            if li >= 2 {
                dst[..count].fill(0.0);
                return;
            }
            let valid = c.len.saturating_sub(base).min(count);
            match c.pages.get(page_idx) {
                Some(AttrPage::Constant(v)) => {
                    fill_const_bounded(dst, count, valid, v[li], c.default_value[li]);
                }
                Some(AttrPage::Dense(arc)) if valid == count && local_start + count <= arc.len() => {
                    let src = &arc[local_start..local_start + count];
                    for (d, v) in dst[..count].iter_mut().zip(src) {
                        *d = v[li];
                    }
                }
                _ => {
                    for (k, d) in dst[..count].iter_mut().enumerate() {
                        *d = c.get_or_default(base + k)[li];
                    }
                }
            }
        }
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) => {
            if li >= 4 {
                dst[..count].fill(0.0);
                return;
            }
            let valid = c.len.saturating_sub(base).min(count);
            match c.pages.get(page_idx) {
                Some(AttrPage::Constant(v)) => {
                    fill_const_bounded(dst, count, valid, v[li], c.default_value[li]);
                }
                Some(AttrPage::Dense(arc)) if valid == count && local_start + count <= arc.len() => {
                    let src = &arc[local_start..local_start + count];
                    for (d, v) in dst[..count].iter_mut().zip(src) {
                        *d = v[li];
                    }
                }
                _ => {
                    for (k, d) in dst[..count].iter_mut().enumerate() {
                        *d = c.get_or_default(base + k)[li];
                    }
                }
            }
        }
        AttrColumn::I32(c) => {
            let valid = c.len.saturating_sub(base).min(count);
            match c.pages.get(page_idx) {
                Some(AttrPage::Constant(v)) => {
                    fill_const_bounded(dst, count, valid, *v as f32, c.default_value as f32);
                }
                Some(AttrPage::Dense(arc)) if valid == count && local_start + count <= arc.len() => {
                    for (d, &v) in dst[..count]
                        .iter_mut()
                        .zip(&arc[local_start..local_start + count])
                    {
                        *d = v as f32;
                    }
                }
                _ => {
                    for (k, d) in dst[..count].iter_mut().enumerate() {
                        *d = c.get_or_default(base + k) as f32;
                    }
                }
            }
        }
        AttrColumn::U32(c) | AttrColumn::InternedStr(c) => {
            let valid = c.len.saturating_sub(base).min(count);
            match c.pages.get(page_idx) {
                Some(AttrPage::Constant(v)) => {
                    fill_const_bounded(dst, count, valid, *v as f32, c.default_value as f32);
                }
                Some(AttrPage::Dense(arc)) if valid == count && local_start + count <= arc.len() => {
                    for (d, &v) in dst[..count]
                        .iter_mut()
                        .zip(&arc[local_start..local_start + count])
                    {
                        *d = v as f32;
                    }
                }
                _ => {
                    for (k, d) in dst[..count].iter_mut().enumerate() {
                        *d = c.get_or_default(base + k) as f32;
                    }
                }
            }
        }
        AttrColumn::Mat4(c) => {
            if li >= 16 {
                dst[..count].fill(0.0);
                return;
            }
            let valid = c.len.saturating_sub(base).min(count);
            match c.pages.get(page_idx) {
                Some(AttrPage::Constant(v)) => {
                    fill_const_bounded(dst, count, valid, v[li], c.default_value[li]);
                }
                Some(AttrPage::Dense(arc)) if valid == count && local_start + count <= arc.len() => {
                    for (d, v) in dst[..count]
                        .iter_mut()
                        .zip(&arc[local_start..local_start + count])
                    {
                        *d = v[li];
                    }
                }
                _ => {
                    for (k, d) in dst[..count].iter_mut().enumerate() {
                        *d = c.get_or_default(base + k)[li];
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn split_reg_dst(
    regs: &mut [f32],
    stride: usize,
    dst_slot: usize,
    count: usize,
) -> (&[f32], &mut [f32], &[f32]) {
    let (lo, rest) = regs.split_at_mut(dst_slot * stride);
    let (dst_full, hi) = rest.split_at_mut(stride);
    (lo, &mut dst_full[..count], hi)
}

#[inline(always)]
fn get_src<'r>(
    lo: &'r [f32],
    hi: &'r [f32],
    stride: usize,
    dst_slot: usize,
    src_slot: usize,
    count: usize,
) -> &'r [f32] {
    if src_slot < dst_slot {
        let s = src_slot * stride;
        &lo[s..s + count]
    } else {
        let s = (src_slot - dst_slot - 1) * stride;
        &hi[s..s + count]
    }
}

/// Evaluates a compiled [`BlockPlan`] for one tile (`local_start..local_start + count`) inside
/// page `page_idx`, keeping all live registers hot in `arena` with zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_block_plan(
    env: &ExecEnv<'_>,
    plan: &BlockPlan<'_>,
    arena: &mut RegArena,
    slots: &[f32],
    steps: &mut [u32],
    page_idx: usize,
    local_start: usize,
    count: usize,
    variant_only: bool,
) -> Result<(), WrangleError> {
    let stride = arena.stride;
    let start = page_idx * PAGE_SIZE + local_start;
    for q in &mut arena.qcache {
        *q = None;
    }

    for (op, is_var) in &plan.ops {
        if variant_only && !*is_var {
            continue;
        }
        match *op {
            PhysOp::Const { dst, val } => {
                let s = dst * stride;
                arena.regs[s..s + count].fill(val);
            }
            PhysOp::LoadPtnum { dst } => {
                let s = dst * stride;
                for (k, d) in arena.regs[s..s + count].iter_mut().enumerate() {
                    *d = (start + k) as f32;
                }
            }
            PhysOp::LoadAttr {
                dst,
                col,
                lane,
                fallback,
            } => {
                let s = dst * stride;
                load_attr_page_tile(
                    col,
                    lane,
                    fallback,
                    page_idx,
                    local_start,
                    count,
                    &mut arena.regs[s..s + count],
                );
            }
            PhysOp::Slot { dst, slot } => {
                let ds = dst * stride;
                let ss = slot * stride;
                arena.regs[ds..ds + count].copy_from_slice(&slots[ss..ss + count]);
            }
            PhysOp::Add { dst, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                    *o = x + y;
                }
            }
            PhysOp::Sub { dst, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                    *o = x - y;
                }
            }
            PhysOp::Mul { dst, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                    *o = x * y;
                }
            }
            PhysOp::Div { dst, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                    *o = wm::safe_div(x, y);
                }
            }
            PhysOp::Neg { dst, a } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                for (o, &x) in d.iter_mut().zip(sa) {
                    *o = -x;
                }
            }
            PhysOp::Fma { dst, a, b, c } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                for (((o, &x), &y), &z) in d.iter_mut().zip(sa).zip(sb).zip(sc) {
                    *o = x.mul_add(y, z);
                }
            }
            PhysOp::Sin { dst, a } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                for (o, &x) in d.iter_mut().zip(sa) {
                    *o = x.sin();
                }
            }
            PhysOp::Cos { dst, a } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                for (o, &x) in d.iter_mut().zip(sa) {
                    *o = x.cos();
                }
            }
            PhysOp::Sqrt { dst, a } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                for (o, &x) in d.iter_mut().zip(sa) {
                    *o = x.max(0.0).sqrt();
                }
            }
            PhysOp::Abs { dst, a } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                for (o, &x) in d.iter_mut().zip(sa) {
                    *o = x.abs();
                }
            }
            PhysOp::Min { dst, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                    *o = x.min(y);
                }
            }
            PhysOp::Max { dst, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                    *o = x.max(y);
                }
            }
            PhysOp::Clamp { dst, a, b, c } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                for (((o, &x), &y), &z) in d.iter_mut().zip(sa).zip(sb).zip(sc) {
                    *o = wm::clamp(x, y, z);
                }
            }
            PhysOp::Mix { dst, a, b, c } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                for (((o, &x), &y), &t) in d.iter_mut().zip(sa).zip(sb).zip(sc) {
                    *o = x + (y - x) * t;
                }
            }
            PhysOp::CmpLt { dst, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                    *o = if x < y { 1.0 } else { 0.0 };
                }
            }
            PhysOp::Select { dst, c, t, f } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                let st = get_src(lo, hi, stride, dst, t, count);
                let sf = get_src(lo, hi, stride, dst, f, count);
                for (((o, &cv), &tv), &fv) in d.iter_mut().zip(sc).zip(st).zip(sf) {
                    *o = if cv != 0.0 { tv } else { fv };
                }
            }
            PhysOp::Fn1 { dst, f, a } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                match f {
                    wm::Fn1::Floor => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = x.floor();
                        }
                    }
                    wm::Fn1::Ceil => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = x.ceil();
                        }
                    }
                    wm::Fn1::Round => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = x.round_ties_even();
                        }
                    }
                    wm::Fn1::Trunc => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = x.trunc();
                        }
                    }
                    wm::Fn1::Sign => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = wm::Fn1::Sign.eval(x);
                        }
                    }
                    wm::Fn1::Exp => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = wm::Fn1::Exp.eval(x);
                        }
                    }
                    wm::Fn1::Log => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = wm::Fn1::Log.eval(x);
                        }
                    }
                    wm::Fn1::Tan => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = wm::Fn1::Tan.eval(x);
                        }
                    }
                    wm::Fn1::Asin => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = wm::Fn1::Asin.eval(x);
                        }
                    }
                    wm::Fn1::Acos => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = wm::Fn1::Acos.eval(x);
                        }
                    }
                    wm::Fn1::Atan => {
                        for (o, &x) in d.iter_mut().zip(sa) {
                            *o = wm::Fn1::Atan.eval(x);
                        }
                    }
                }
            }
            PhysOp::Fn2 { dst, f, a, b } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                match f {
                    wm::Fn2::Pow => {
                        for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                            *o = wm::Fn2::Pow.eval(x, y);
                        }
                    }
                    wm::Fn2::Atan2 => {
                        for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                            *o = wm::Fn2::Atan2.eval(x, y);
                        }
                    }
                    wm::Fn2::Rem => {
                        for ((o, &x), &y) in d.iter_mut().zip(sa).zip(sb) {
                            *o = wm::Fn2::Rem.eval(x, y);
                        }
                    }
                }
            }
            PhysOp::Rand {
                dst,
                lane,
                seed,
                seed_len,
            } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let n = seed_len as usize;
                let mut s = [0.0f32; 4];
                for (k, o) in d.iter_mut().enumerate() {
                    for (slot, &reg) in s.iter_mut().zip(seed.iter().take(n)) {
                        *slot = get_src(lo, hi, stride, dst, reg, count)[k];
                    }
                    *o = wm::rand(lane, &s[..n]);
                }
            }
            PhysOp::Noise3 { dst, a, b, c } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                for (((o, &x), &y), &z) in d.iter_mut().zip(sa).zip(sb).zip(sc) {
                    *o = eval_noise3(Vec3::new(x, y, z));
                }
            }
            PhysOp::Fbm3 { dst, a, b, c } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                for (((o, &x), &y), &z) in d.iter_mut().zip(sa).zip(sb).zip(sc) {
                    *o = eval_fbm3(Vec3::new(x, y, z), 4);
                }
            }
            PhysOp::Curl3 {
                dst,
                a,
                b,
                c,
                lane,
            } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                let li = lane as usize;
                for (((o, &x), &y), &z) in d.iter_mut().zip(sa).zip(sb).zip(sc) {
                    *o = crate::sparse_sdf::curl_noise_3d(Vec3::new(x, y, z))[li];
                }
            }
            PhysOp::XyzDist { dst, a, b, c } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sa = get_src(lo, hi, stride, dst, a, count);
                let sb = get_src(lo, hi, stride, dst, b, count);
                let sc = get_src(lo, hi, stride, dst, c, count);
                for (((o, &x), &y), &z) in d.iter_mut().zip(sa).zip(sb).zip(sc) {
                    *o = eval_xyzdist(env.geo, Vec3::new(x, y, z));
                }
            }
            PhysOp::NearPoints { dst, x, y, z, rad } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let sx = get_src(lo, hi, stride, dst, x, count);
                let sy = get_src(lo, hi, stride, dst, y, count);
                let sz = get_src(lo, hi, stride, dst, z, count);
                let sr = get_src(lo, hi, stride, dst, rad, count);
                for ((((o, &px), &py), &pz), &r) in d.iter_mut().zip(sx).zip(sy).zip(sz).zip(sr) {
                    *o = eval_nearpoints_count(env.geo, Vec3::new(px, py, pz), r.max(0.0)) as f32;
                }
            }
            PhysOp::Spatial {
                dst,
                op,
                ref args,
                cache_slot,
            } => {
                let (lo, d, hi) = split_reg_dst(&mut arena.regs, stride, dst, count);
                let arg_buf = &mut arena.spatial_args[..args.len()];
                if let Some(cs) = cache_slot {
                    if arena.qcache[cs].is_none() {
                        let mut rows = Vec::new();
                        for k in 0..count {
                            for (ab, &a) in arg_buf.iter_mut().zip(args) {
                                *ab = get_src(lo, hi, stride, dst, a, count)[k];
                            }
                            rows.extend(env.query_row(op, arg_buf)?);
                        }
                        arena.qcache[cs] = Some(rows);
                    }
                    if let Some(rows) = arena.qcache[cs].as_deref() {
                        let width = rows.len() / count.max(1);
                        let lane = op.row_lane();
                        for (k, o) in d.iter_mut().enumerate() {
                            *o = rows.get(k * width + lane).copied().unwrap_or(0.0);
                        }
                    }
                } else {
                    for (k, o) in d.iter_mut().enumerate() {
                        for (ab, &a) in arg_buf.iter_mut().zip(args) {
                            *ab = get_src(lo, hi, stride, dst, a, count)[k];
                        }
                        *o = env.query_row(op, arg_buf)?.first().copied().unwrap_or(0.0);
                    }
                }
            }
            PhysOp::Loop { loop_idx } => {
                let lp = &plan.loops[loop_idx];
                let la = &mut arena.loops[loop_idx];
                for (si, &ap) in lp.arg_phys.iter().enumerate() {
                    la.slots[si * stride..si * stride + count]
                        .copy_from_slice(&arena.regs[ap * stride..ap * stride + count]);
                }
                let limit = env.rt.budget.max_loop_steps;
                let mut var_only = false;
                loop {
                    eval_block_plan(
                        env,
                        &lp.body,
                        &mut la.body,
                        &la.slots,
                        steps,
                        page_idx,
                        local_start,
                        count,
                        var_only,
                    )?;
                    var_only = true;
                    let cs = lp.cond_phys * stride;
                    let live = &la.body.regs[cs..cs + count];
                    let mut live_cnt = 0usize;
                    for (k, &c) in live.iter().enumerate() {
                        if c != 0.0 {
                            live_cnt += 1;
                            steps[k] += 1;
                            if steps[k] as usize > limit {
                                return Err(env.step_limit(lp.line, start + k));
                            }
                        }
                    }
                    if live_cnt == 0 {
                        break;
                    }
                    if live_cnt == count {
                        for (si, &np) in lp.next_phys.iter().enumerate() {
                            let ns = np * stride;
                            la.slots[si * stride..si * stride + count]
                                .copy_from_slice(&la.body.regs[ns..ns + count]);
                        }
                    } else {
                        for (si, &np) in lp.next_phys.iter().enumerate() {
                            let ns = np * stride;
                            let slot_slice = &mut la.slots[si * stride..si * stride + count];
                            let next_slice = &la.body.regs[ns..ns + count];
                            for ((s, &v), &c) in slot_slice.iter_mut().zip(next_slice).zip(live) {
                                if c != 0.0 {
                                    *s = v;
                                }
                            }
                        }
                    }
                }
            }
            PhysOp::LoopOut {
                dst,
                loop_idx,
                lane,
            } => {
                let la = &arena.loops[loop_idx];
                let ds = dst * stride;
                let ss = lane * stride;
                arena.regs[ds..ds + count].copy_from_slice(&la.slots[ss..ss + count]);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hoisted page-direct attribute writeback (zero per-point c.set / Arc::make_mut)
// ---------------------------------------------------------------------------

enum StoreTargetKind {
    F32(usize),
    I32(usize),
    U32(usize),
    Vec2([Option<usize>; 2]),
    Vec3([Option<usize>; 3]),
    Vec4([Option<usize>; 4]),
}

/// Resolved writeback specification grouping all stored lanes per target attribute column.
pub(crate) struct StorePlan<'a> {
    names: Vec<&'a str>,
    kinds: Vec<StoreTargetKind>,
    orig_cols: Vec<&'a AttrColumn>,
}

/// Pre-built output pages for one [`PAGE_SIZE`] chunk across all stored attribute columns.
pub(crate) struct BuiltPageSet {
    pages: Vec<BuiltPage>,
}

enum BuiltPage {
    F32(AttrPage<f32>),
    I32(AttrPage<i32>),
    U32(AttrPage<u32>),
    Vec2(AttrPage<[f32; 2]>),
    Vec3(AttrPage<[f32; 3]>),
    Vec4(AttrPage<[f32; 4]>),
}

pub(crate) struct PageScratchSet {
    scratches: Vec<PageScratch>,
}

enum PageScratch {
    F32(Vec<f32>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    Vec2(Vec<[f32; 2]>),
    Vec3(Vec<[f32; 3]>),
    Vec4(Vec<[f32; 4]>),
}

impl<'a> StorePlan<'a> {
    pub fn build(
        stores: &'a [AttrStore],
        phys_of_ssa: &[usize],
        snapshot: &'a GeoDetail,
        domain: AttrDomain,
    ) -> Self {
        let mut by_name: BTreeMap<&'a str, Vec<(u8, usize)>> = BTreeMap::new();
        for s in stores {
            by_name
                .entry(s.attr_name.as_str())
                .or_default()
                .push((s.lane, phys_of_ssa[s.ssa_idx]));
        }
        let mut names = Vec::with_capacity(by_name.len());
        let mut kinds = Vec::with_capacity(by_name.len());
        let mut orig_cols = Vec::with_capacity(by_name.len());
        let attrs = snapshot.domain_attrs(domain);
        for (name, lanes) in by_name {
            let Some(col) = attrs.get(name) else {
                continue;
            };
            let kind = match col {
                AttrColumn::F32(_) => StoreTargetKind::F32(lanes[lanes.len() - 1].1),
                AttrColumn::I32(_) => StoreTargetKind::I32(lanes[lanes.len() - 1].1),
                AttrColumn::U32(_) => StoreTargetKind::U32(lanes[lanes.len() - 1].1),
                AttrColumn::Vec2(_) => {
                    let mut arr = [None; 2];
                    for (l, p) in lanes {
                        if (l as usize) < 2 {
                            arr[l as usize] = Some(p);
                        }
                    }
                    StoreTargetKind::Vec2(arr)
                }
                AttrColumn::Vec3(_) => {
                    let mut arr = [None; 3];
                    for (l, p) in lanes {
                        if (l as usize) < 3 {
                            arr[l as usize] = Some(p);
                        }
                    }
                    StoreTargetKind::Vec3(arr)
                }
                AttrColumn::Vec4(_) | AttrColumn::Quat(_) => {
                    let mut arr = [None; 4];
                    for (l, p) in lanes {
                        if (l as usize) < 4 {
                            arr[l as usize] = Some(p);
                        }
                    }
                    StoreTargetKind::Vec4(arr)
                }
                _ => continue,
            };
            names.push(name);
            kinds.push(kind);
            orig_cols.push(col);
        }
        Self {
            names,
            kinds,
            orig_cols,
        }
    }

    pub fn init_page(&self, page_idx: usize, page_len: usize) -> PageScratchSet {
        let scratches = self
            .orig_cols
            .iter()
            .map(|col| init_page_scratch(col, page_idx, page_len))
            .collect();
        PageScratchSet { scratches }
    }

    pub fn scatter_tile(
        &self,
        set: &mut PageScratchSet,
        arena: &RegArena,
        local_start: usize,
        count: usize,
    ) {
        for (kind, scratch) in self.kinds.iter().zip(&mut set.scratches) {
            scatter_tile_into_scratch(kind, scratch, &arena.regs, arena.stride, local_start, count);
        }
    }

    pub fn finalize_page(&self, page_idx: usize, set: PageScratchSet) -> BuiltPageSet {
        let pages = self
            .orig_cols
            .iter()
            .zip(set.scratches)
            .map(|(col, sc)| match (col, sc) {
                (AttrColumn::F32(c), PageScratch::F32(b)) => {
                    BuiltPage::F32(finalize_attr_page(c.pages.get(page_idx), b))
                }
                (AttrColumn::I32(c), PageScratch::I32(b)) => {
                    BuiltPage::I32(finalize_attr_page(c.pages.get(page_idx), b))
                }
                (AttrColumn::U32(c), PageScratch::U32(b)) => {
                    BuiltPage::U32(finalize_attr_page(c.pages.get(page_idx), b))
                }
                (AttrColumn::Vec2(c), PageScratch::Vec2(b)) => {
                    BuiltPage::Vec2(finalize_attr_page(c.pages.get(page_idx), b))
                }
                (AttrColumn::Vec3(c), PageScratch::Vec3(b)) => {
                    BuiltPage::Vec3(finalize_attr_page(c.pages.get(page_idx), b))
                }
                (AttrColumn::Vec4(c) | AttrColumn::Quat(c), PageScratch::Vec4(b)) => {
                    BuiltPage::Vec4(finalize_attr_page(c.pages.get(page_idx), b))
                }
                _ => unreachable!("PageScratch variant always matches target AttrColumn"),
            })
            .collect();
        BuiltPageSet { pages }
    }

    /// Moves finalized pages directly into `geo` with zero `Arc` cloning.
    pub fn commit_pages(
        &self,
        geo: &mut GeoDetail,
        domain: AttrDomain,
        len: usize,
        built: Vec<BuiltPageSet>,
    ) {
        let attrs_mut = geo.domain_attrs_mut(domain);
        for &name in &self.names {
            if let Some(col) = attrs_mut.get_mut(name) {
                match col {
                    AttrColumn::F32(c) if c.len < len => c.resize(len),
                    AttrColumn::I32(c) if c.len < len => c.resize(len),
                    AttrColumn::U32(c) if c.len < len => c.resize(len),
                    AttrColumn::Vec2(c) if c.len < len => c.resize(len),
                    AttrColumn::Vec3(c) if c.len < len => c.resize(len),
                    AttrColumn::Vec4(c) | AttrColumn::Quat(c) if c.len < len => c.resize(len),
                    _ => {}
                }
            }
        }
        // Transpose `built[page][target]` by draining each target column in reverse so
        // `BuiltPage` values move directly without cloning `Arc`s.
        let mut by_target: Vec<Vec<BuiltPage>> = (0..self.names.len())
            .map(|_| Vec::with_capacity(built.len()))
            .collect();
        for page_set in built {
            for (ti, page) in page_set.pages.into_iter().enumerate() {
                by_target[ti].push(page);
            }
        }
        for (&name, target_pages) in self.names.iter().zip(by_target) {
            let Some(col) = attrs_mut.get_mut(name) else {
                continue;
            };
            match col {
                AttrColumn::F32(c) => {
                    for (pi, bp) in target_pages.into_iter().enumerate() {
                        if let BuiltPage::F32(p) = bp {
                            c.pages[pi] = p;
                        }
                    }
                }
                AttrColumn::I32(c) => {
                    for (pi, bp) in target_pages.into_iter().enumerate() {
                        if let BuiltPage::I32(p) = bp {
                            c.pages[pi] = p;
                        }
                    }
                }
                AttrColumn::U32(c) => {
                    for (pi, bp) in target_pages.into_iter().enumerate() {
                        if let BuiltPage::U32(p) = bp {
                            c.pages[pi] = p;
                        }
                    }
                }
                AttrColumn::Vec2(c) => {
                    for (pi, bp) in target_pages.into_iter().enumerate() {
                        if let BuiltPage::Vec2(p) = bp {
                            c.pages[pi] = p;
                        }
                    }
                }
                AttrColumn::Vec3(c) => {
                    for (pi, bp) in target_pages.into_iter().enumerate() {
                        if let BuiltPage::Vec3(p) = bp {
                            c.pages[pi] = p;
                        }
                    }
                }
                AttrColumn::Vec4(c) | AttrColumn::Quat(c) => {
                    for (pi, bp) in target_pages.into_iter().enumerate() {
                        if let BuiltPage::Vec4(p) = bp {
                            c.pages[pi] = p;
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn init_page_scratch(col: &AttrColumn, page_idx: usize, page_len: usize) -> PageScratch {
    match col {
        AttrColumn::F32(c) => PageScratch::F32(copy_page_values(c, page_idx, page_len)),
        AttrColumn::I32(c) => PageScratch::I32(copy_page_values(c, page_idx, page_len)),
        AttrColumn::U32(c) => PageScratch::U32(copy_page_values(c, page_idx, page_len)),
        AttrColumn::Vec2(c) => PageScratch::Vec2(copy_page_values(c, page_idx, page_len)),
        AttrColumn::Vec3(c) => PageScratch::Vec3(copy_page_values(c, page_idx, page_len)),
        AttrColumn::Vec4(c) | AttrColumn::Quat(c) => {
            PageScratch::Vec4(copy_page_values(c, page_idx, page_len))
        }
        _ => PageScratch::F32(Vec::new()),
    }
}

fn copy_page_values<T: Clone + PartialEq + Send + Sync>(
    col: &crate::geo_detail::PagedColumn<T>,
    page_idx: usize,
    page_len: usize,
) -> Vec<T> {
    let base = page_idx * PAGE_SIZE;
    let valid = col.len.saturating_sub(base).min(page_len);
    match col.pages.get(page_idx) {
        Some(AttrPage::Constant(x)) if valid == page_len => vec![x.clone(); page_len],
        Some(AttrPage::Constant(x)) => {
            let mut out = Vec::with_capacity(page_len);
            out.resize(valid, x.clone());
            out.resize(page_len, col.default_value.clone());
            out
        }
        Some(AttrPage::Dense(a)) if valid == page_len && a.len() >= page_len => {
            a[..page_len].to_vec()
        }
        _ => (0..page_len)
            .map(|k| col.get_or_default(base + k))
            .collect(),
    }
}

fn finalize_attr_page<T: Clone + PartialEq>(
    orig: Option<&AttrPage<T>>,
    buf: Vec<T>,
) -> AttrPage<T> {
    match orig {
        Some(AttrPage::Constant(cur)) if buf.iter().all(|v| v == cur) => {
            AttrPage::Constant(cur.clone())
        }
        Some(AttrPage::Dense(arc)) if arc.len() == buf.len() && arc.as_slice() == buf.as_slice() => {
            AttrPage::Dense(Arc::clone(arc))
        }
        _ => AttrPage::Dense(Arc::new(buf)),
    }
}

fn scatter_tile_into_scratch(
    kind: &StoreTargetKind,
    scratch: &mut PageScratch,
    regs: &[f32],
    stride: usize,
    local_start: usize,
    count: usize,
) {
    match (kind, scratch) {
        (StoreTargetKind::F32(p), PageScratch::F32(buf)) => {
            let src = &regs[p * stride..p * stride + count];
            for (slot, &v) in buf[local_start..local_start + count].iter_mut().zip(src) {
                if *slot != v {
                    *slot = v;
                }
            }
        }
        (StoreTargetKind::I32(p), PageScratch::I32(buf)) => {
            let src = &regs[p * stride..p * stride + count];
            for (slot, &v) in buf[local_start..local_start + count].iter_mut().zip(src) {
                *slot = v.round() as i32;
            }
        }
        (StoreTargetKind::U32(p), PageScratch::U32(buf)) => {
            let src = &regs[p * stride..p * stride + count];
            for (slot, &v) in buf[local_start..local_start + count].iter_mut().zip(src) {
                *slot = v.round().max(0.0) as u32;
            }
        }
        (StoreTargetKind::Vec2([p0, p1]), PageScratch::Vec2(buf)) => {
            let dst = &mut buf[local_start..local_start + count];
            if let (Some(a), Some(b)) = (p0, p1) {
                let s0 = &regs[a * stride..a * stride + count];
                let s1 = &regs[b * stride..b * stride + count];
                for ((o, &x), &y) in dst.iter_mut().zip(s0).zip(s1) {
                    if o[0] != x {
                        o[0] = x;
                    }
                    if o[1] != y {
                        o[1] = y;
                    }
                }
            } else {
                if let Some(a) = p0 {
                    for (o, &x) in dst.iter_mut().zip(&regs[a * stride..a * stride + count]) {
                        if o[0] != x {
                            o[0] = x;
                        }
                    }
                }
                if let Some(b) = p1 {
                    for (o, &y) in dst.iter_mut().zip(&regs[b * stride..b * stride + count]) {
                        if o[1] != y {
                            o[1] = y;
                        }
                    }
                }
            }
        }
        (StoreTargetKind::Vec3([p0, p1, p2]), PageScratch::Vec3(buf)) => {
            let dst = &mut buf[local_start..local_start + count];
            if let (Some(a), Some(b), Some(c)) = (p0, p1, p2) {
                let s0 = &regs[a * stride..a * stride + count];
                let s1 = &regs[b * stride..b * stride + count];
                let s2 = &regs[c * stride..c * stride + count];
                for (((o, &x), &y), &z) in dst.iter_mut().zip(s0).zip(s1).zip(s2) {
                    if o[0] != x {
                        o[0] = x;
                    }
                    if o[1] != y {
                        o[1] = y;
                    }
                    if o[2] != z {
                        o[2] = z;
                    }
                }
            } else {
                for (li, opt) in [p0, p1, p2].iter().enumerate() {
                    if let Some(p) = opt {
                        let s = &regs[p * stride..p * stride + count];
                        for (o, &v) in dst.iter_mut().zip(s) {
                            if o[li] != v {
                                o[li] = v;
                            }
                        }
                    }
                }
            }
        }
        (StoreTargetKind::Vec4(ps), PageScratch::Vec4(buf)) => {
            let dst = &mut buf[local_start..local_start + count];
            for (li, opt) in ps.iter().enumerate() {
                if let Some(p) = opt {
                    let s = &regs[p * stride..p * stride + count];
                    for (o, &v) in dst.iter_mut().zip(s) {
                        if o[li] != v {
                            o[li] = v;
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Scalar tape
// ---------------------------------------------------------------------------

/// Values of one element, plus the slot history of every loop (register -> slots at the start
/// of each iteration, final slots last).
#[derive(Default)]
pub(crate) struct Tape {
    pub primal: Vec<f32>,
    loops: BTreeMap<usize, Vec<Vec<f32>>>,
}

pub(crate) fn forward(
    env: &ExecEnv,
    instrs: &[IrInstr],
    slots: &[f32],
    elem: usize,
    steps: &mut usize,
) -> Result<Tape, WrangleError> {
    let mut t = Tape {
        primal: vec![0.0; instrs.len()],
        ..Tape::default()
    };
    for (i, instr) in instrs.iter().enumerate() {
        let p = &t.primal;
        let v3 = |x: usize, y: usize, z: usize| Vec3::new(p[x], p[y], p[z]);
        let v = match instr {
            IrInstr::Const(c) => *c,
            IrInstr::LoadParam(n) => env.params.get(n).copied().unwrap_or(0.0),
            IrInstr::LoadBuiltin(b) if b == "ptnum" => elem as f32,
            IrInstr::LoadBuiltin(b) => env.builtin(b),
            IrInstr::LoadAttr { name, lane } => {
                read_attr_scalar(env.geo, env.domain, name, *lane, elem)
            }
            IrInstr::Slot(s) => slots[*s],
            IrInstr::Add(a, b) => p[*a] + p[*b],
            IrInstr::Sub(a, b) => p[*a] - p[*b],
            IrInstr::Mul(a, b) => p[*a] * p[*b],
            IrInstr::Div(a, b) => wm::safe_div(p[*a], p[*b]),
            IrInstr::Neg(a) => -p[*a],
            IrInstr::Fma(a, b, c) => p[*a].mul_add(p[*b], p[*c]),
            IrInstr::Sin(a) => p[*a].sin(),
            IrInstr::Cos(a) => p[*a].cos(),
            IrInstr::Sqrt(a) => p[*a].max(0.0).sqrt(),
            IrInstr::Abs(a) => p[*a].abs(),
            IrInstr::Min(a, b) => p[*a].min(p[*b]),
            IrInstr::Max(a, b) => p[*a].max(p[*b]),
            IrInstr::Clamp(x, lo, hi) => wm::clamp(p[*x], p[*lo], p[*hi]),
            IrInstr::Mix(a, b, k) => p[*a] + (p[*b] - p[*a]) * p[*k],
            IrInstr::CmpLt(a, b) => f32::from(u8::from(p[*a] < p[*b])),
            IrInstr::Select(c, a, b) => {
                if p[*c] != 0.0 {
                    p[*a]
                } else {
                    p[*b]
                }
            }
            IrInstr::Fn1(f, a) => f.eval(p[*a]),
            IrInstr::Fn2(f, a, b) => f.eval(p[*a], p[*b]),
            IrInstr::Rand { lane, seed } => {
                let s: Vec<f32> = seed.iter().map(|&i| p[i]).collect();
                wm::rand(*lane, &s)
            }
            IrInstr::Noise3(x, y, z) => eval_noise3(v3(*x, *y, *z)),
            IrInstr::Fbm3(x, y, z) => eval_fbm3(v3(*x, *y, *z), 4),
            IrInstr::Curl3(x, y, z, lane) => {
                crate::sparse_sdf::curl_noise_3d(v3(*x, *y, *z))[*lane as usize]
            }
            IrInstr::XyzDist(x, y, z) => eval_xyzdist(env.geo, v3(*x, *y, *z)),
            IrInstr::NearPoints(x, y, z, r) => {
                eval_nearpoints_count(env.geo, v3(*x, *y, *z), p[*r].max(0.0)) as f32
            }
            IrInstr::Spatial { op, args } => {
                let a: Vec<f32> = args.iter().map(|&i| p[i]).collect();
                env.query_row(op, &a)?
                    .get(op.row_lane())
                    .copied()
                    .unwrap_or(0.0)
            }
            IrInstr::Loop { body, args } => {
                let mut cur: Vec<f32> = args.iter().map(|&a| p[a]).collect();
                let mut history = vec![cur.clone()];
                loop {
                    let it = forward(env, &body.instrs, &cur, elem, steps)?;
                    if it.primal[body.cond] == 0.0 {
                        break;
                    }
                    *steps += 1;
                    if *steps > env.rt.budget.max_loop_steps {
                        return Err(env.step_limit(body.line, elem));
                    }
                    for (s, &n) in cur.iter_mut().zip(&body.next) {
                        *s = it.primal[n];
                    }
                    history.push(cur.clone());
                }
                t.loops.insert(i, history);
                0.0
            }
            IrInstr::LoopOut { of, lane } => t
                .loops
                .get(of)
                .and_then(|h| h.last())
                .and_then(|s| s.get(*lane))
                .copied()
                .unwrap_or(0.0),
        };
        t.primal[i] = v;
    }
    Ok(t)
}

/// Pushes the adjoints `adj` back through `instrs`. Slot adjoints are added to `slot_adj`,
/// parameter adjoints to `params`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward(
    env: &ExecEnv,
    instrs: &[IrInstr],
    tape: &Tape,
    adj: &mut [f32],
    slot_adj: &mut [f32],
    params: &mut BTreeMap<String, f32>,
    elem: usize,
) -> Result<(), WrangleError> {
    let p = &tape.primal;
    let mut loop_adj: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for (i, instr) in instrs.iter().enumerate().rev() {
        let g = adj[i];
        if let IrInstr::Loop { body, args } = instr {
            let (Some(mut carry), Some(history)) = (loop_adj.remove(&i), tape.loops.get(&i)) else {
                continue;
            };
            let mut captured = vec![0.0f32; args.len()];
            for slots in history[..history.len() - 1].iter().rev() {
                let it = forward(env, &body.instrs, slots, elem, &mut 0)?;
                let mut a = vec![0.0f32; body.instrs.len()];
                for (&n, c) in body.next.iter().zip(&carry) {
                    a[n] += c;
                }
                let mut s = vec![0.0f32; args.len()];
                backward(env, &body.instrs, &it, &mut a, &mut s, params, elem)?;
                carry.copy_from_slice(&s[..body.carry]);
                for (c, v) in captured.iter_mut().zip(&s).skip(body.carry) {
                    *c += v;
                }
            }
            captured[..body.carry].copy_from_slice(&carry);
            for (&a, c) in args.iter().zip(&captured) {
                adj[a] += c;
            }
            continue;
        }
        if g == 0.0 {
            continue;
        }
        match instr {
            IrInstr::LoadParam(n) => *params.entry(n.clone()).or_default() += g,
            IrInstr::Slot(s) => slot_adj[*s] += g,
            IrInstr::LoopOut { of, lane } => {
                if let IrInstr::Loop { body, .. } = &instrs[*of] {
                    loop_adj.entry(*of).or_insert_with(|| vec![0.0; body.carry])[*lane] += g;
                }
            }
            IrInstr::Add(a, b) => {
                adj[*a] += g;
                adj[*b] += g;
            }
            IrInstr::Sub(a, b) => {
                adj[*a] += g;
                adj[*b] -= g;
            }
            IrInstr::Mul(a, b) => {
                adj[*a] += g * p[*b];
                adj[*b] += g * p[*a];
            }
            IrInstr::Div(a, b) => {
                let den = p[*b];
                if den.abs() > 1e-12 {
                    adj[*a] += g / den;
                    adj[*b] -= g * p[*a] / (den * den);
                }
            }
            IrInstr::Neg(a) => adj[*a] -= g,
            IrInstr::Fma(a, b, c) => {
                adj[*a] += g * p[*b];
                adj[*b] += g * p[*a];
                adj[*c] += g;
            }
            IrInstr::Sin(a) => adj[*a] += g * p[*a].cos(),
            IrInstr::Cos(a) => adj[*a] -= g * p[*a].sin(),
            IrInstr::Sqrt(a) => {
                if p[*a] > 1e-12 {
                    adj[*a] += g * 0.5 / p[*a].sqrt();
                }
            }
            IrInstr::Abs(a) => adj[*a] += g * wm::Fn1::Sign.eval(p[*a]),
            IrInstr::Min(a, b) => adj[if p[*a] <= p[*b] { *a } else { *b }] += g,
            IrInstr::Max(a, b) => adj[if p[*a] >= p[*b] { *a } else { *b }] += g,
            IrInstr::Clamp(x, lo, hi) => {
                let to = if p[*x] >= p[*lo] && p[*x] <= p[*hi] {
                    x
                } else if p[*x] < p[*lo] {
                    lo
                } else {
                    hi
                };
                adj[*to] += g;
            }
            IrInstr::Mix(a, b, t) => {
                adj[*a] += g * (1.0 - p[*t]);
                adj[*b] += g * p[*t];
                adj[*t] += g * (p[*b] - p[*a]);
            }
            IrInstr::Select(c, t, f) => adj[if p[*c] != 0.0 { *t } else { *f }] += g,
            IrInstr::Fn1(f, a) => adj[*a] += g * f.derivative(p[*a], p[i]),
            IrInstr::Fn2(f, a, b) => {
                let (da, db) = f.derivatives(p[*a], p[*b], p[i]);
                adj[*a] += g * da;
                adj[*b] += g * db;
            }
            // Piecewise constant or not differentiated (noise, spatial queries).
            _ => {}
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WGSL text
// ---------------------------------------------------------------------------

/// Emits `instrs` as WGSL statements. Registers are named `{prefix}{index}`.
pub(crate) fn emit_wgsl(
    out: &mut String,
    instrs: &[IrInstr],
    prefix: &str,
    slots: &[String],
    params: &mut BTreeMap<String, usize>,
    limit: usize,
    load_attr: &dyn Fn(&str, u8) -> String,
) {
    let r = |i: &usize| format!("{prefix}{i}");
    for (i, instr) in instrs.iter().enumerate() {
        let v3 = |x: &usize, y: &usize, z: &usize| {
            format!("vec3<f32>({prefix}{x}, {prefix}{y}, {prefix}{z})")
        };
        let expr = match instr {
            // `{:?}` is the shortest text that parses back to the same `f32`.
            IrInstr::Const(v) => format!("{:?}", if v.is_finite() { *v } else { 0.0 }),
            IrInstr::LoadBuiltin(b) => match b.as_str() {
                "Time" => "u_wrangle.time".to_string(),
                "ptnum" => "f32(idx)".to_string(),
                "numpt" => "f32(u_wrangle.count)".to_string(),
                _ => "0.0".to_string(),
            },
            IrInstr::LoadParam(name) => {
                let next = params.len();
                let slot = *params.entry(name.clone()).or_insert(next);
                let lane = ["x", "y", "z", "w"][slot % 4];
                format!("u_wrangle.params[{}].{lane}", (slot / 4).min(3))
            }
            IrInstr::LoadAttr { name, lane } => load_attr(name, *lane),
            IrInstr::Slot(s) => slots[*s].clone(),
            IrInstr::Add(a, b) => format!("({} + {})", r(a), r(b)),
            IrInstr::Sub(a, b) => format!("({} - {})", r(a), r(b)),
            IrInstr::Mul(a, b) => format!("({} * {})", r(a), r(b)),
            IrInstr::Div(a, b) => format!("w_div({}, {})", r(a), r(b)),
            IrInstr::Neg(a) => format!("(-{})", r(a)),
            IrInstr::Fma(a, b, c) => format!("fma({}, {}, {})", r(a), r(b), r(c)),
            IrInstr::Sin(a) => format!("sin({})", r(a)),
            IrInstr::Cos(a) => format!("cos({})", r(a)),
            IrInstr::Sqrt(a) => format!("sqrt(max({}, 0.0))", r(a)),
            IrInstr::Abs(a) => format!("abs({})", r(a)),
            IrInstr::Min(a, b) => format!("min({}, {})", r(a), r(b)),
            IrInstr::Max(a, b) => format!("max({}, {})", r(a), r(b)),
            IrInstr::Clamp(x, lo, hi) => format!("min(max({}, {}), {})", r(x), r(lo), r(hi)),
            // Same steps as the CPU; the built-in `mix` may use another formula.
            IrInstr::Mix(a, b, t) => format!("({0} + ({1} - {0}) * {2})", r(a), r(b), r(t)),
            IrInstr::CmpLt(a, b) => format!("select(0.0, 1.0, {} < {})", r(a), r(b)),
            IrInstr::Select(c, t, f) => format!("select({}, {}, {} != 0.0)", r(f), r(t), r(c)),
            IrInstr::Fn1(f, a) => f.wgsl(&r(a)),
            IrInstr::Fn2(f, a, b) => f.wgsl(&r(a), &r(b)),
            IrInstr::Rand { lane, seed } => {
                wm::rand_wgsl(*lane, &seed.iter().map(&r).collect::<Vec<_>>())
            }
            IrInstr::Noise3(x, y, z) => format!("noise3({})", v3(x, y, z)),
            IrInstr::Fbm3(x, y, z) => format!("fbm3({})", v3(x, y, z)),
            IrInstr::Curl3(x, y, z, lane) => {
                let lc = ["x", "y", "z"][(*lane as usize).min(2)];
                format!("curl3({}).{lc}", v3(x, y, z))
            }
            // CPU-only queries; see `CompiledWrangle::runs_on_gpu`.
            IrInstr::XyzDist(..) | IrInstr::NearPoints(..) | IrInstr::Spatial { .. } => {
                "0.0".to_string()
            }
            IrInstr::Loop { body, args } => {
                let mut names = Vec::with_capacity(args.len());
                for (j, a) in args.iter().enumerate() {
                    if j < body.carry {
                        let name = format!("{prefix}{i}_c{j}");
                        out.push_str(&format!("\tvar {name}: f32 = {};\n", r(a)));
                        names.push(name);
                    } else {
                        names.push(r(a));
                    }
                }
                let inner = format!("{prefix}{i}_");
                out.push_str(&format!(
                    "\tloop {{\n\tif (w_steps >= {limit}u) {{ break; }}\n"
                ));
                emit_wgsl(out, &body.instrs, &inner, &names, params, limit, load_attr);
                out.push_str(&format!(
                    "\tif ({inner}{} == 0.0) {{ break; }}\n\tw_steps = w_steps + 1u;\n",
                    body.cond
                ));
                // Every `let` above was read before any carried variable changes.
                for (name, n) in names.iter().zip(&body.next) {
                    out.push_str(&format!("\t{name} = {inner}{n};\n"));
                }
                out.push_str("\t}\n");
                continue;
            }
            IrInstr::LoopOut { of, lane } => format!("{prefix}{of}_c{lane}"),
        };
        out.push_str(&format!("\tlet {prefix}{i}: f32 = {expr};\n"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, PagedColumn};
    use crate::wrangle_geo::WrangleRuntime;
    use crate::wrangle_math as wm;
    use crate::wrangle_vm::{CompiledWrangle, WrangleEvalContext};
    use std::hint::black_box;
    use std::time::Instant;

    fn make_geo(n: usize) -> GeoDetail {
        let mut g = GeoDetail::new();
        g.ensure_attr(AttrDomain::Point, "P", AttrType::Vec3, AttrInterpRule::Lerp);
        g.ensure_attr(AttrDomain::Point, "N", AttrType::Vec3, AttrInterpRule::Lerp);
        let mut ps = Vec::with_capacity(n);
        let mut ns = Vec::with_capacity(n);
        for i in 0..n {
            let v = |k: u8| (wm::rand(k, &[i as f32, 31.0]) * 2.0 - 1.0) * 5.0;
            ps.push([v(0), v(1), v(2)]);
            ns.push([v(3) * 0.2, v(4) * 0.2, v(5) * 0.2]);
        }
        g.point_count = n;
        g.point_attrs.insert(
            "P".into(),
            AttrColumn::Vec3(PagedColumn::from_vec(ps, [0.0; 3])),
        );
        g.point_attrs.insert(
            "N".into(),
            AttrColumn::Vec3(PagedColumn::from_vec(ns, [0.0, 1.0, 0.0])),
        );
        g
    }

    /// Reference scalar oracle checking every stored element against `forward()`.
    fn assert_matches_scalar_oracle(prog: &CompiledWrangle, base: &GeoDetail, ctx: &WrangleEvalContext) {
        let mut got = base.clone();
        prog.execute(&mut got, ctx).unwrap();

        let rt = WrangleRuntime::default();
        let env = ExecEnv::new(base, prog.domain, ctx, &rt);
        let n = base.domain_len(prog.domain);
        for i in 0..n {
            let mut steps = 0usize;
            let tape = forward(&env, &prog.ir.instrs, &[], i, &mut steps).unwrap();
            for st in &prog.ir.stores {
                let want = tape.primal[st.ssa_idx];
                let actual = read_attr_scalar(&got, prog.domain, &st.attr_name, st.lane, i);
                if want.is_nan() {
                    assert!(
                        actual.is_nan(),
                        "elem {i} {}[{}]: expected NaN, got {actual}",
                        st.attr_name,
                        st.lane
                    );
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        want.to_bits(),
                        "elem {i} {}[{}]: got {actual} ({:08x}) != want {want} ({:08x})",
                        st.attr_name,
                        st.lane,
                        actual.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn regression_short_constant_page_returns_default_past_col_len() {
        let mut g = GeoDetail::new();
        g.point_count = 2;
        g.point_attrs.insert(
            "a".into(),
            AttrColumn::F32(PagedColumn {
                pages: vec![AttrPage::Constant(7.0)],
                len: 1,
                default_value: 0.0,
            }),
        );
        g.point_attrs.insert(
            "iv".into(),
            AttrColumn::I32(PagedColumn {
                pages: vec![AttrPage::Constant(5)],
                len: 1,
                default_value: -3,
            }),
        );
        g.point_attrs.insert(
            "uv".into(),
            AttrColumn::U32(PagedColumn {
                pages: vec![AttrPage::Constant(9)],
                len: 1,
                default_value: 2,
            }),
        );
        g.point_attrs.insert(
            "uv0".into(),
            AttrColumn::Vec2(PagedColumn {
                pages: vec![AttrPage::Constant([3.0, 4.0])],
                len: 1,
                default_value: [10.0, 20.0],
            }),
        );
        g.point_attrs.insert(
            "P".into(),
            AttrColumn::Vec3(PagedColumn {
                pages: vec![AttrPage::Constant([7.0, 8.0, 9.0])],
                len: 1,
                default_value: [0.0, 1.0, 2.0],
            }),
        );
        g.point_attrs.insert(
            "orient".into(),
            AttrColumn::Vec4(PagedColumn {
                pages: vec![AttrPage::Constant([1.0, 2.0, 3.0, 4.0])],
                len: 1,
                default_value: [5.0, 6.0, 7.0, 8.0],
            }),
        );
        g.point_attrs.insert(
            "d_short".into(),
            AttrColumn::F32(PagedColumn {
                pages: vec![AttrPage::Dense(Arc::new(vec![11.0, 99.0]))],
                len: 1,
                default_value: -4.0,
            }),
        );

        let src = "@out = @a;
            @iout = i@iv;
            @uout = @uv;
            @v2out = @uv0.y;
            @v3out = @P.z;
            @v4out = @orient.w;
            @dout = @d_short;
            @P.y = 42.0;";
        let prog = CompiledWrangle::compile(src, AttrDomain::Point).unwrap();
        let ctx = WrangleEvalContext::default();
        assert_matches_scalar_oracle(&prog, &g, &ctx);

        let mut got = g.clone();
        prog.execute(&mut got, &ctx).unwrap();
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "out", 0, 0), 7.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "out", 0, 1), 0.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "iout", 0, 0), 5.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "iout", 0, 1), -3.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "uout", 0, 0), 9.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "uout", 0, 1), 2.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "v2out", 0, 0), 4.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "v2out", 0, 1), 20.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "v3out", 0, 0), 9.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "v3out", 0, 1), 2.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "v4out", 0, 0), 4.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "v4out", 0, 1), 8.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "dout", 0, 0), 11.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "dout", 0, 1), -4.0);
        // Partial-lane writeback on short Constant Vec3 page must preserve default on lane x/z for pt 1.
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "P", 0, 0), 7.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "P", 1, 0), 42.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "P", 2, 0), 9.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "P", 0, 1), 0.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "P", 1, 1), 42.0);
        assert_eq!(read_attr_scalar(&got, AttrDomain::Point, "P", 2, 1), 2.0);
    }

    #[test]
    fn adversarial_zero_one_and_unaligned_counts_match_scalar_oracle() {
        let src = "vec3 p = @P; vec3 n = @N;
            float r = sqrt(p.x * p.x + p.y * p.y + p.z * p.z + 1e-4);
            float w = sin(r * 1.7 + $t) + cos(p.x - p.z) * exp(-r * 0.2);
            float g = p.x > p.y ? w * 1.5 : -w * 0.5;
            @P = vec3(p.x + n.x * g, p.y + w * 0.25, p.z - n.z * g);
            @out = g + log(r + 1.0) + @ptnum * 0.001;";
        let prog = CompiledWrangle::compile(src, AttrDomain::Point).unwrap();
        let mut ctx = WrangleEvalContext::default();
        ctx.params.insert("t".into(), 0.75);

        for &n in &[0usize, 1, 2, 7, 255, 256, 257, 511, 513, 1023, 1024, 1025, 2305] {
            let base = make_geo(n);
            assert_matches_scalar_oracle(&prog, &base, &ctx);
        }
    }

    #[test]
    fn adversarial_high_register_pressure_above_64_live_regs() {
        // Construct >72 simultaneously live SSA values derived from @P, all kept live until the
        // final sum so the linear-scan allocator must expand `FreeSlotSet` beyond 64 slots.
        let mut src = String::from("float x = @P.x; float y = @P.y; float z = @P.z;\n");
        let n_live = 76usize;
        for i in 0..n_live {
            let k = (i as f32 + 1.0) * 0.13;
            src.push_str(&format!(
                "float v{i} = sin(x * {k:.4} + y * {:.4}) + z * {:.4};\n",
                k * 0.7,
                k * 0.3
            ));
        }
        src.push_str("float acc = 0.0;\n");
        for i in 0..n_live {
            let w = ((n_live - i) as f32) * 0.01;
            src.push_str(&format!("acc = acc + v{i} * {w:.4};\n"));
        }
        // Reverse-order second pass keeps all 76 values live simultaneously past the first loop.
        for i in (0..n_live).rev() {
            src.push_str(&format!("acc = acc - v{i} * 0.005;\n"));
        }
        src.push_str("@out = acc;");

        let prog = CompiledWrangle::compile(&src, AttrDomain::Point).unwrap();
        let base = make_geo(515);
        let ctx = WrangleEvalContext::default();
        let rt = WrangleRuntime::default();
        let env = ExecEnv::new(&base, AttrDomain::Point, &ctx, &rt);
        let roots: Vec<usize> = prog.ir.stores.iter().map(|s| s.ssa_idx).collect();
        let plan = BlockPlan::build(&prog.ir.instrs, &roots, None, &env);
        assert!(
            plan.num_phys > 64,
            "expected >64 simultaneously live physical slots, got {}",
            plan.num_phys
        );
        assert_matches_scalar_oracle(&prog, &base, &ctx);
    }

    #[test]
    fn adversarial_self_aliasing_rmw_and_partial_lane_writes() {
        // 3-way cyclic swap on @P + partial-lane write on @N + identity constant page preservation.
        let src = "float ox = @P.x; float oy = @P.y; float oz = @P.z;
            @P.x = oy + oz * 0.5;
            @P.y = oz - ox * 0.25;
            @P.z = ox + oy * 0.75;
            @N.y = @N.y * 2.0 + 0.1;
            @stay = 0.0;";
        let prog = CompiledWrangle::compile(src, AttrDomain::Point).unwrap();
        let ctx = WrangleEvalContext::default();
        for &n in &[1usize, 255, 257, 1025] {
            let base = make_geo(n);
            assert_matches_scalar_oracle(&prog, &base, &ctx);

            // Verify partial write left N.x and N.z untouched and constant page stayed Constant.
            let mut got = base.clone();
            prog.execute(&mut got, &ctx).unwrap();
            for i in 0..n {
                assert_eq!(
                    read_attr_scalar(&got, AttrDomain::Point, "N", 0, i).to_bits(),
                    read_attr_scalar(&base, AttrDomain::Point, "N", 0, i).to_bits()
                );
                assert_eq!(
                    read_attr_scalar(&got, AttrDomain::Point, "N", 2, i).to_bits(),
                    read_attr_scalar(&base, AttrDomain::Point, "N", 2, i).to_bits()
                );
            }
            if let Some(AttrColumn::F32(c)) = got.point_attrs.get("stay") {
                assert!(c.is_all_constant(), "all-zero store must preserve Constant pages");
            } else {
                panic!("missing @stay");
            }
        }
    }

    #[test]
    fn adversarial_nan_inf_neg_zero_and_div_by_zero() {
        let mut g = GeoDetail::new();
        g.ensure_attr(AttrDomain::Point, "P", AttrType::Vec3, AttrInterpRule::Lerp);
        let vals = [
            [0.0, 0.0, 0.0],
            [-0.0, 0.0, -0.0],
            [1.0, 0.0, -4.0],
            [1.0, 1e-13, -1e-13],
            [1.0, 1e-11, 2.0],
            [f32::NAN, 1.0, 2.0],
            [1.0, f32::NAN, 2.0],
            [f32::INFINITY, 2.0, -f32::INFINITY],
            [-f32::INFINITY, f32::INFINITY, 0.0],
            [3.4e38, -3.4e38, 1e-38],
        ];
        // Pad past 257 elements so both full tiles and tail tiles hit edge values.
        let mut ps = Vec::with_capacity(260);
        for i in 0..260 {
            ps.push(vals[i % vals.len()]);
        }
        g.point_count = ps.len();
        g.point_attrs.insert(
            "P".into(),
            AttrColumn::Vec3(PagedColumn::from_vec(ps, [0.0; 3])),
        );

        let src = "float a = @P.x; float b = @P.y; float c = @P.z;
            float d = a / b;
            float s = sqrt(c);
            float cl = clamp(a, -10.0, 10.0);
            float sel = b != 0.0 ? d + s : cl - a;
            @out = d + s + cl + sel;
            @rem = a % b;
            @lg = log(c);";
        let prog = CompiledWrangle::compile(src, AttrDomain::Point).unwrap();
        assert_matches_scalar_oracle(&prog, &g, &WrangleEvalContext::default());
    }

    #[test]
    fn adversarial_nested_loops_invariants_and_step_budget() {
        // Outer + inner native loops with loop-invariant expressions consumed by variant ops,
        // heterogeneous iteration counts per point across non-tile-aligned 1025 points.
        let src = "float py = @P.y; float pz = @P.z;
            float acc = @P.x;
            int lim = int(clamp(abs(py) * 2.0, 1.0, 6.0));
            int i = 0;
            while (i < lim) {
                float inv_outer = py * 0.3 + 0.5;
                int j = 0;
                while (j < 4) {
                    float inv_inner = pz * 0.2 - 0.1;
                    acc = acc * 0.8 + sin(acc + inv_outer) * 0.15 + inv_inner;
                    j++;
                }
                i++;
            }
            @out = acc;
            @P.z += acc * 0.05;";
        let prog = CompiledWrangle::compile(src, AttrDomain::Point).unwrap();
        let base = make_geo(1025);
        assert_matches_scalar_oracle(&prog, &base, &WrangleEvalContext::default());

        // Step budget across nested loops must sum outer + inner iterations per element.
        let budget_src = "float acc = 0.0;
            int i = 0;
            while (i < 5) {
                int j = 0;
                while (j < 5) {
                    acc += @P.x + 1.0;
                    j++;
                }
                i++;
            }
            @out = acc;";
        let bp = CompiledWrangle::compile(budget_src, AttrDomain::Point).unwrap();
        assert!(
            bp.ir.instrs.iter().any(|i| matches!(i, IrInstr::Loop { body, .. }
                if body.instrs.iter().any(|j| matches!(j, IrInstr::Loop { .. })))),
            "expected live nested IrInstr::Loop"
        );
        let mut g = make_geo(4);
        let rt_tight = WrangleRuntime {
            budget: crate::wrangle_geo::WrangleBudget {
                max_loop_steps: 20,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(matches!(
            bp.execute_with(&mut g, &WrangleEvalContext::default(), &rt_tight),
            Err(WrangleError::Budget { limit: 20, .. })
        ));
        let rt_ok = WrangleRuntime {
            budget: crate::wrangle_geo::WrangleBudget {
                max_loop_steps: 35,
                ..Default::default()
            },
            ..Default::default()
        };
        bp.execute_with(&mut g, &WrangleEvalContext::default(), &rt_ok)
            .unwrap();
    }

    const BENCH_WORKLOADS: &[(&str, &str)] = &[
        (
            "W1_arith_rw",
            "vec3 p = @P; vec3 n = @N;
             float len2 = p.x * p.x + p.y * p.y + p.z * p.z + 0.001;
             float inv = 1.0 / sqrt(len2);
             vec3 dir = p * inv;
             float d = dir.x * n.x + dir.y * n.y + dir.z * n.z;
             vec3 c = cross(dir, n);
             vec3 w = p * 0.75 + c * (0.25 + d * 0.15) + n * (d * 0.5);
             vec3 q = w * 1.1 - p * 0.3 + vec3(c.y - dir.z, c.z - dir.x, c.x - dir.y) * 0.2;
             float k = clamp(d * 0.5 + 0.5, 0.0, 1.0);
             @P = mix(p, q, k);
             v@v = (q - p) * (1.0 + abs(d)) + c * 0.5;
             @out = len2 * inv + d * k + q.x - q.y + q.z;",
        ),
        (
            "W2_trig_math",
            "vec3 p = @P; vec3 n = @N;
             float r = sqrt(p.x * p.x + p.z * p.z + 1e-4);
             float ang = atan2(p.z, p.x);
             float w1 = sin(r * 2.3 + ang * 3.0 + $t);
             float w2 = cos(p.x * 1.7 - p.y * 1.1) * exp(-r * 0.15);
             float w3 = sin(p.z * 2.9 + w1) * cos(p.y * 1.9 - w2);
             float env = smoothstep(0.5, 6.0, r) * log(r + 1.2);
             float disp = (w1 * 0.5 + w2 * 0.35 + w3 * 0.25) * env;
             @P = p + n * disp + vec3(w2 * 0.1, disp * 0.4, w3 * 0.1);
             @out = disp + env * 0.25 + pow(abs(w1) + 0.1, 1.5);",
        ),
        (
            "W3_select_branch",
            "vec3 p = @P; vec3 n = @N;
             float ax = abs(p.x); float ay = abs(p.y); float az = abs(p.z);
             float m = max(ax, max(ay, az));
             float s1 = p.x > p.y ? (p.x - p.y) * 0.5 : (p.y - p.x) * 0.25;
             float s2 = p.z < 0.0 ? -p.z * 1.2 + n.x : p.z * 0.8 + n.y;
             float band = fit(m, 0.5, 5.0, 0.1, 2.0);
             float gate = (p.x > 0.0 && p.y > -1.0) || (p.z < -2.0);
             float gain = select(gate, band * 1.5 + s1, band * 0.5 - s2);
             float nx = p.y * 0.6 + p.x * 0.4 + gain * 0.1;
             float ny = p.z * 0.6 + p.y * 0.4 - s1 * 0.2;
             float nz = p.x * 0.6 + p.z * 0.4 + s2 * 0.15;
             @P = vec3(nx, ny, nz);
             @weight = clamp(gain, -4.0, 4.0);
             @out = gain + s1 - s2 + band;",
        ),
        (
            "W4_native_loop",
            "float s = @P.x; float py = @P.y; float pz = @P.z;
             int i = 0;
             while (i < 12) {
                 s = s * 0.85 + sin(s + py) * 0.25 + pz * 0.05;
                 i++;
             }
             @out = s;
             @P.y += s * 0.1;",
        ),
    ];

    #[test]
    #[ignore = "release benchmark; run with --release --ignored --nocapture"]
    fn bench_wrangle_after() {
        let mut ctx = WrangleEvalContext::default();
        ctx.params.insert("t".into(), 1.25);
        let sizes = [1_024usize, 16_384, 100_000];
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();

        for (wname, src) in BENCH_WORKLOADS {
            let prog = CompiledWrangle::compile(src, AttrDomain::Point).unwrap();
            let probe = make_geo(1_024);
            let rt = WrangleRuntime::default();
            let env = ExecEnv::new(&probe, AttrDomain::Point, &ctx, &rt);
            let roots: Vec<usize> = prog.ir.stores.iter().map(|s| s.ssa_idx).collect();
            let plan = BlockPlan::build(&prog.ir.instrs, &roots, None, &env);
            eprintln!(
                "=== {wname} (virt_instrs={}, phys_slots={}, stores={}) ===",
                prog.ir.instrs.len(),
                plan.num_phys,
                prog.ir.stores.len()
            );
            for &n in &sizes {
                let base = make_geo(n);
                let iters = if n <= 1_024 {
                    60
                } else if n <= 16_384 {
                    25
                } else {
                    12
                };
                for _ in 0..3 {
                    let mut g = base.clone();
                    prog.execute(black_box(&mut g), black_box(&ctx)).unwrap();
                    black_box(&g);
                }
                let mut times_par = Vec::with_capacity(iters);
                let mut digest = 0u64;
                for _ in 0..iters {
                    let mut g = base.clone();
                    let t0 = Instant::now();
                    prog.execute(black_box(&mut g), black_box(&ctx)).unwrap();
                    times_par.push(t0.elapsed().as_secs_f64() * 1e6);
                    digest = crate::geo_fingerprint::content_hash(&g).0[0];
                    black_box(&g);
                }
                times_par.sort_by(|a, b| a.total_cmp(b));

                let mut times_1t = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let mut g = base.clone();
                    let t0 = Instant::now();
                    pool_1t.install(|| {
                        prog.execute(black_box(&mut g), black_box(&ctx)).unwrap();
                    });
                    times_1t.push(t0.elapsed().as_secs_f64() * 1e6);
                    assert_eq!(crate::geo_fingerprint::content_hash(&g).0[0], digest);
                    black_box(&g);
                }
                times_1t.sort_by(|a, b| a.total_cmp(b));

                eprintln!(
                    "  n={n:>6} | par min={:>7.1}us p50={:>7.1}us p99={:>7.1}us | 1T min={:>7.1}us p50={:>7.1}us p99={:>7.1}us | hash={digest:016x}",
                    times_par[0],
                    times_par[iters / 2],
                    times_par[(iters * 99) / 100],
                    times_1t[0],
                    times_1t[iters / 2],
                    times_1t[(iters * 99) / 100],
                );
            }
        }
    }
}
