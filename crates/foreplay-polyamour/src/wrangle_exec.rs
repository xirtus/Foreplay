// SPDX-License-Identifier: MPL-2.0
//! Block evaluators for [`crate::wrangle_vm`]: chunked CPU, scalar tape with reverse sweep, and
//! WGSL text. All three walk the same instruction list, including nested [`IrLoop`] bodies.
//!
//! A loop is a pure region: its body reads *slots* (carried values first, then captured outer
//! values) and yields a condition plus the next carried values. An element leaves the loop when
//! its condition is 0; its carried values then stay frozen while its chunk neighbours go on.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrDomain, GeoDetail, GeoPrimKind, PAGE_SIZE};
use crate::wrangle_geo::{PointGrid, SurfaceIndex, WrangleRuntime};
use crate::wrangle_math::{self as wm};
use crate::wrangle_vm::{
    IrInstr, SpatialOp, WrangleError, WrangleEvalContext, eval_fbm3, eval_nearpoints_count,
    eval_noise3, eval_xyzdist, load_attr_chunk, read_attr_scalar, spatial_query_row,
};
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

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

/// Element range of a chunk plus the loop steps each element has used.
pub(crate) struct Chunk {
    pub start: usize,
    pub count: usize,
    pub steps: Vec<u32>,
}

/// Evaluates `instrs` for a chunk. With `only`, registers marked `false` keep their value.
pub(crate) fn eval_block(
    env: &ExecEnv,
    chunk: &mut Chunk,
    instrs: &[IrInstr],
    slots: &[Vec<f32>],
    regs: &mut [Vec<f32>],
    only: Option<&[bool]>,
) -> Result<(), WrangleError> {
    let count = chunk.count;
    let mut qcache: BTreeMap<((u8, u8), &[usize]), Vec<f32>> = BTreeMap::new();
    let mut outs: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    for (r, instr) in instrs.iter().enumerate() {
        if only.is_some_and(|v| !v[r]) {
            continue;
        }
        let (left, right) = regs.split_at_mut(r);
        let left: &[Vec<f32>] = left;
        let dst = &mut right[0][..count];
        macro_rules! un {
            ($a:expr, $f:expr) => {{
                let f = $f;
                for (d, &x) in dst.iter_mut().zip(&left[*$a]) {
                    *d = f(x);
                }
            }};
        }
        macro_rules! bin {
            ($a:expr, $b:expr, $f:expr) => {{
                let f = $f;
                for ((d, &x), &y) in dst.iter_mut().zip(&left[*$a]).zip(&left[*$b]) {
                    *d = f(x, y);
                }
            }};
        }
        macro_rules! tri {
            ($a:expr, $b:expr, $c:expr, $f:expr) => {{
                let f = $f;
                let it = left[*$a].iter().zip(&left[*$b]).zip(&left[*$c]);
                for (d, ((&x, &y), &z)) in dst.iter_mut().zip(it) {
                    *d = f(x, y, z);
                }
            }};
        }
        match instr {
            IrInstr::Const(c) => dst.fill(*c),
            IrInstr::LoadParam(p) => dst.fill(env.params.get(p).copied().unwrap_or(0.0)),
            IrInstr::LoadBuiltin(b) if b == "ptnum" => {
                for (k, d) in dst.iter_mut().enumerate() {
                    *d = (chunk.start + k) as f32;
                }
            }
            IrInstr::LoadBuiltin(b) => dst.fill(env.builtin(b)),
            IrInstr::LoadAttr { name, lane } => {
                load_attr_chunk(env.geo, env.domain, name, *lane, chunk.start, count, dst);
            }
            IrInstr::Slot(s) => dst.copy_from_slice(&slots[*s][..count]),
            IrInstr::Add(a, b) => bin!(a, b, |x: f32, y: f32| x + y),
            IrInstr::Sub(a, b) => bin!(a, b, |x: f32, y: f32| x - y),
            IrInstr::Mul(a, b) => bin!(a, b, |x: f32, y: f32| x * y),
            IrInstr::Div(a, b) => bin!(a, b, wm::safe_div),
            IrInstr::Neg(a) => un!(a, |x: f32| -x),
            IrInstr::Fma(a, b, c) => tri!(a, b, c, |x: f32, y: f32, z: f32| x.mul_add(y, z)),
            IrInstr::Sin(a) => un!(a, f32::sin),
            IrInstr::Cos(a) => un!(a, f32::cos),
            IrInstr::Sqrt(a) => un!(a, |x: f32| x.max(0.0).sqrt()),
            IrInstr::Abs(a) => un!(a, f32::abs),
            IrInstr::Min(a, b) => bin!(a, b, f32::min),
            IrInstr::Max(a, b) => bin!(a, b, f32::max),
            IrInstr::Clamp(a, b, c) => tri!(a, b, c, wm::clamp),
            IrInstr::Mix(a, b, c) => tri!(a, b, c, |x: f32, y: f32, t: f32| x + (y - x) * t),
            IrInstr::CmpLt(a, b) => bin!(a, b, |x: f32, y: f32| f32::from(u8::from(x < y))),
            IrInstr::Select(c, t, f) => {
                tri!(c, t, f, |c: f32, t: f32, f: f32| if c != 0.0 {
                    t
                } else {
                    f
                });
            }
            IrInstr::Fn1(f, a) => un!(a, |x: f32| f.eval(x)),
            IrInstr::Fn2(f, a, b) => bin!(a, b, |x: f32, y: f32| f.eval(x, y)),
            IrInstr::Rand { lane, seed } => {
                let mut s = [0.0f32; 4];
                let n = seed.len().min(4);
                for (k, d) in dst.iter_mut().enumerate() {
                    for (v, &reg) in s.iter_mut().zip(seed) {
                        *v = left[reg][k];
                    }
                    *d = wm::rand(*lane, &s[..n]);
                }
            }
            IrInstr::Noise3(a, b, c) => {
                tri!(a, b, c, |x, y, z| eval_noise3(Vec3::new(x, y, z)));
            }
            IrInstr::Fbm3(a, b, c) => {
                tri!(a, b, c, |x, y, z| eval_fbm3(Vec3::new(x, y, z), 4));
            }
            IrInstr::Curl3(a, b, c, lane) => tri!(a, b, c, |x, y, z| {
                crate::sparse_sdf::curl_noise_3d(Vec3::new(x, y, z))[*lane as usize]
            }),
            IrInstr::XyzDist(a, b, c) => {
                tri!(a, b, c, |x, y, z| eval_xyzdist(env.geo, Vec3::new(x, y, z)));
            }
            IrInstr::NearPoints(x, y, z, rad) => {
                for (k, d) in dst.iter_mut().enumerate() {
                    let p = Vec3::new(left[*x][k], left[*y][k], left[*z][k]);
                    *d = eval_nearpoints_count(env.geo, p, left[*rad][k].max(0.0)) as f32;
                }
            }
            IrInstr::Spatial { op, args } => {
                let row_of = |k: usize| {
                    let a: Vec<f32> = args.iter().map(|&i| left[i][k]).collect();
                    env.query_row(op, &a)
                };
                if let Some(key) = op.cache_key() {
                    let key = (key, args.as_slice());
                    if !qcache.contains_key(&key) {
                        let mut rows = Vec::new();
                        for k in 0..count {
                            rows.extend(row_of(k)?);
                        }
                        qcache.insert(key, rows);
                    }
                    let rows = &qcache[&key];
                    let width = rows.len() / count.max(1);
                    for (k, d) in dst.iter_mut().enumerate() {
                        *d = rows[k * width + op.row_lane()];
                    }
                } else {
                    for (k, d) in dst.iter_mut().enumerate() {
                        *d = row_of(k)?[0];
                    }
                }
            }
            IrInstr::Loop { body, args } => {
                let mut s: Vec<Vec<f32>> = args.iter().map(|&a| left[a].clone()).collect();
                run_loop(env, chunk, body, &mut s)?;
                s.truncate(body.carry);
                outs.insert(r, s);
            }
            IrInstr::LoopOut { of, lane } => {
                if let Some(v) = outs.get(of).and_then(|o| o.get(*lane)) {
                    dst.copy_from_slice(&v[..count]);
                }
            }
        }
    }
    Ok(())
}

fn run_loop(
    env: &ExecEnv,
    chunk: &mut Chunk,
    body: &IrLoop,
    slots: &mut [Vec<f32>],
) -> Result<(), WrangleError> {
    let limit = env.rt.budget.max_loop_steps;
    let mut regs = vec![vec![0.0f32; PAGE_SIZE]; body.instrs.len()];
    let mut only = None;
    loop {
        eval_block(env, chunk, &body.instrs, slots, &mut regs, only)?;
        only = Some(body.variant.as_slice());
        let live = &regs[body.cond][..chunk.count];
        let mut any = false;
        for (k, &c) in live.iter().enumerate() {
            if c != 0.0 {
                any = true;
                chunk.steps[k] += 1;
                if chunk.steps[k] as usize > limit {
                    return Err(env.step_limit(body.line, chunk.start + k));
                }
            }
        }
        if !any {
            return Ok(());
        }
        for (slot, &n) in slots.iter_mut().zip(&body.next) {
            for ((s, &v), &c) in slot.iter_mut().zip(&regs[n]).zip(live) {
                if c != 0.0 {
                    *s = v;
                }
            }
        }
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
