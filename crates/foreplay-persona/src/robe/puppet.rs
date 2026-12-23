// SPDX-License-Identifier: MPL-2.0
//! A person in loose clothes for live use: the body's walk is worked out beforehand, the clothes hang
//! on it live. Cheap enough for a browser, since nothing of the body has to be posed any more.

use super::{Body, Cloth, Dress, Room, Sheet, Worn, probe};
use bevy_math::{IVec3, Vec3};

/// What is left of a posed body: the skin that shows and the room it takes.
#[derive(Clone, Debug, Default)]
struct Phase {
    skin: Vec<Vec3>,
    normals: Vec<Vec3>,
    /// Signed distance to the body, on the puppet's grid.
    far: Vec<f32>,
    /// Points of the body that the clothes hold on to.
    holds: Vec<Vec3>,
}

/// One posed body, all of its points.
#[derive(Clone, Debug)]
pub struct Posed {
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// What the clothes lie on where that is not just the body: the same points in the same order
    /// (hands drawn back into the sleeves, say), then those of a seat or a mount; and normals.
    pub shape: Option<(Vec<Vec3>, Vec<Vec3>)>,
}

/// See the module.
#[derive(Clone, Debug)]
pub struct Puppet {
    low: Vec3,
    size: IVec3,
    cell: f32,
    /// The walk, evenly spaced over one loop, then whatever else they can do, and standing still at
    /// the end.
    phases: Vec<Phase>,
    /// How many of them are the walk.
    pub walk: usize,
    pub colors: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    cloak: Cloth,
    head: Cloth,
    cord: Vec<(u32, u32, Vec3)>,
    late: f32,
    /// The cloak as it hangs now, for the head cloth to lie on, and the middle of the neck.
    robe: Vec<Vec3>,
    axis: [f32; 2],
    pub skin: Vec<Vec3>,
    pub skin_normals: Vec<Vec3>,
    pub cloak_now: Sheet,
    pub head_now: Sheet,
    pub cord_now: Vec<Vec3>,
}

const GRID: f32 = 0.032;

/// Four moments of the body at once, each as much as it counts.
struct Between<'a> {
    low: Vec3,
    size: IVec3,
    cell: f32,
    far: [(&'a [f32], f32); 4],
}

impl Room for Between<'_> {
    fn at(&self, p: Vec3) -> (f32, Vec3) {
        let [a, b, c, d] = self.far;
        probe(self.low, self.size, self.cell, p, |i| a.0[i] * a.1 + b.0[i] * b.1 + c.0[i] * c.1 + d.0[i] * d.1)
    }
}

impl Puppet {
    /// Dresses the body that stands (`still`) and works the walk out. `triangles` are the ones that
    /// show under the clothes, over the points of the body. `acts` are other moments, for [`Self::play`].
    pub fn new(walk: &[Posed], acts: &[Posed], still: &Posed, triangles: &[[u32; 3]], colors: &[[f32; 3]], cut: &Dress) -> Self {
        let (under, out) = still.shape.as_ref().map_or((&still.points, &still.normals), |s| (&s.0, &s.1));
        let mut worn = Worn::new(under, out, cut);
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for p in walk.iter().chain(acts).chain([still]).flat_map(|b| b.points.iter().chain(b.shape.iter().flat_map(|s| &s.0))) {
            (lo, hi) = (lo.min(*p), hi.max(*p));
        }
        let low = lo - 0.14;
        let size = ((hi + 0.14 - low) / GRID).ceil().as_ivec3() + 1;
        // only what shows, and only the points that hold cloth
        let few = |of: &mut dyn Iterator<Item = &mut u32>| {
            let mut kept = Vec::new();
            let mut new = std::collections::HashMap::new();
            for i in of {
                *i = *new.entry(*i).or_insert_with(|| {
                    kept.push(*i);
                    kept.len() as u32 - 1
                });
            }
            kept
        };
        let mut triangles = triangles.to_vec();
        let shown = few(&mut triangles.iter_mut().flatten());
        let held = few(&mut worn.cloak.pins.iter_mut().chain(&mut worn.head.pins).chain(&mut worn.cord).map(|p| &mut p.1));
        let phases = walk.iter().chain(acts).chain([still]).map(|b| Phase {
            skin: shown.iter().map(|&i| b.points[i as usize]).collect(),
            normals: shown.iter().map(|&i| b.normals[i as usize]).collect(),
            far: b.shape.as_ref().map_or_else(|| Body::banded(&b.points, low, size, GRID), |s| Body::on(&s.0, &s.1, low, size, GRID)).far,
            holds: held.iter().map(|&i| b.points[i as usize]).collect(),
        });
        let phases: Vec<_> = phases.collect();
        let colors = shown.iter().map(|&i| colors[i as usize]).collect();
        Self::whole(low, size, GRID, phases, walk.len(), colors, triangles, worn.cloak, worn.head, worn.cord, worn.now.cloak.uv, worn.now.head.uv)
    }

    #[allow(clippy::too_many_arguments)]
    fn whole(low: Vec3, size: IVec3, cell: f32, phases: Vec<Phase>, walk: usize, colors: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>, mut cloak: Cloth, mut head: Cloth, cord: Vec<(u32, u32, Vec3)>, cloak_uv: Vec<[f32; 2]>, head_uv: Vec<[f32; 2]>) -> Self {
        for c in [&mut cloak, &mut head] {
            (c.rate, c.rounds) = (120.0, 6);
        }
        // the head cloth lies over the cloak, which it only knows as a thicker body
        head.thick = 0.022;
        let neck = cloak.p[..cloak.cols].iter().sum::<Vec3>() / cloak.cols as f32;
        let last = &phases[phases.len() - 1];
        let body = Body { low, size, cell, far: last.far.clone() };
        let (cloak_now, head_now) = (cloak.sheet(&[&body], cloak_uv), head.sheet(&[&body], head_uv));
        Self { low, size, cell, walk, colors, triangles, late: 0.0, robe: cloak.p.clone(), axis: [neck.x, neck.z], skin: last.skin.clone(), skin_normals: last.normals.clone(), phases, cloak, head, cord, cloak_now, head_now, cord_now: Vec::new() }
    }

    /// `beat` runs from 0 to 1 over one loop of the walk, `goes` from 0 (stands) to 1 (walks). `wind`
    /// is what they feel, in their own axes, m/s; `floor` is the ground's height above their soles.
    pub fn go_on(&mut self, beat: f32, goes: f32, wind: Vec3, floor: f32, dt: f32) {
        let n = self.walk;
        let u = beat.rem_euclid(1.0) * n as f32;
        let t = u.fract();
        let still = self.phases.len() - 1;
        self.play([(u as usize % n, (1.0 - t) * goes), ((u as usize + 1) % n, t * goes), (still, 1.0 - goes), (still, 0.0)], wind, floor, dt);
    }

    /// The number of the moment they stand still in; the acts lie between `walk` and it.
    pub fn still(&self) -> usize {
        self.phases.len() - 1
    }

    /// Goes on with the body as a mix of up to four moments, whose shares make 1 together.
    pub fn play(&mut self, of: [(usize, f32); 4], wind: Vec3, floor: f32, dt: f32) {
        let now = of.map(|(k, w)| (&self.phases[k.min(self.phases.len() - 1)], w));
        let mix = |of: fn(&Phase) -> &Vec<Vec3>| -> Vec<Vec3> {
            let [a, b, c, d] = now.map(|(p, w)| (of(p), w));
            (0..a.0.len()).map(|i| a.0[i] * a.1 + b.0[i] * b.1 + c.0[i] * c.1 + d.0[i] * d.1).collect()
        };
        self.skin = mix(|p| &p.skin);
        self.skin_normals = mix(|p| &p.normals);
        let holds = mix(|p| &p.holds);
        let body = Between { low: self.low, size: self.size, cell: self.cell, far: now.map(|(p, w)| (&p.far[..], w)) };
        self.late = (self.late + dt).min(0.05);
        let step = 1.0 / self.cloak.rate;
        let steps = (self.late / step).floor();
        self.late -= steps * step;
        for (cloth, now, under) in [(&mut self.cloak, &mut self.cloak_now, None), (&mut self.head, &mut self.head_now, Some(()))] {
            cloth.floor = floor;
            cloth.follow(&holds);
            cloth.fall(&[&body], wind, steps * step, 0.012);
            if under.is_some() {
                cloth.over(&self.robe, self.axis);
            } else {
                self.robe.clone_from(&cloth.p);
            }
            *now = cloth.sheet(&[&body], std::mem::take(&mut now.uv));
        }
        self.cord_now = self.cord.iter().map(|&(_, k, off)| holds[k as usize] + off).collect();
    }

    /// For a file. Little-endian, lengths before lists; positions to a tenth of a millimetre.
    pub fn bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let num = |o: &mut Vec<u8>, v: f32| o.extend(v.to_le_bytes());
        let len = |o: &mut Vec<u8>, v: usize| o.extend((v as u32).to_le_bytes());
        let points = |o: &mut Vec<u8>, a: &[Vec3], per: f32| {
            len(o, a.len());
            a.iter().flat_map(|p| p.to_array()).for_each(|v| o.extend(((v * per).round().clamp(-32767.0, 32767.0) as i16).to_le_bytes()));
        };
        self.low.to_array().iter().for_each(|v| num(&mut o, *v));
        num(&mut o, self.cell);
        self.size.to_array().iter().for_each(|v| len(&mut o, *v as usize));
        len(&mut o, self.phases.len());
        len(&mut o, self.walk);
        for p in &self.phases {
            points(&mut o, &p.skin, 1e4);
            points(&mut o, &p.normals, 3e4);
            points(&mut o, &p.holds, 1e4);
            p.far.iter().for_each(|v| o.extend(((v * 1e4).round().clamp(-32767.0, 32767.0) as i16).to_le_bytes()));
        }
        self.colors.iter().flatten().for_each(|v| num(&mut o, *v));
        len(&mut o, self.triangles.len());
        self.triangles.iter().flatten().for_each(|v| len(&mut o, *v as usize));
        let pins = |o: &mut Vec<u8>, a: &[(u32, u32, Vec3)]| {
            len(o, a.len());
            for (i, k, d) in a {
                len(o, *i as usize);
                len(o, *k as usize);
                d.to_array().iter().for_each(|v| num(o, *v));
            }
        };
        for (c, now) in [(&self.cloak, &self.cloak_now), (&self.head, &self.head_now)] {
            len(&mut o, c.rows);
            len(&mut o, c.cols);
            len(&mut o, usize::from(c.round));
            c.p.iter().flat_map(|p| p.to_array()).for_each(|v| num(&mut o, v));
            c.give.iter().for_each(|v| num(&mut o, *v));
            now.uv.iter().flatten().for_each(|v| num(&mut o, *v));
            len(&mut o, c.ties.len());
            for (a, b, rest, k) in &c.ties {
                len(&mut o, *a as usize);
                len(&mut o, *b as usize);
                num(&mut o, *rest);
                num(&mut o, *k);
            }
            pins(&mut o, &c.pins);
        }
        pins(&mut o, &self.cord);
        o
    }

    /// The other way round. `None` if the file is not whole.
    pub fn read(file: &[u8]) -> Option<Self> {
        let mut r = Reader(file);
        let low = r.v3()?;
        let cell = r.num()?;
        let size = IVec3::new(r.len()? as i32, r.len()? as i32, r.len()? as i32);
        if size.min_element() < 2 || size.max_element() > 512 {
            return None;
        }
        let count = (size.x * size.y * size.z) as usize;
        let (moments, walk) = (r.len()?.min(256), r.len()?);
        if walk == 0 || walk >= moments {
            return None;
        }
        let mut phases = Vec::new();
        for _ in 0..moments {
            phases.push(Phase { skin: r.points(1e4)?, normals: r.points(3e4)?, holds: r.points(1e4)?, far: r.shorts(count)?.iter().map(|v| f32::from(*v) * 1e-4).collect() });
        }
        let shown = phases.first()?.skin.len();
        let colors = (0..shown).map(|_| r.v3().map(|v| v.to_array())).collect::<Option<_>>()?;
        let triangles = (0..r.len()?).map(|_| Some([r.len()? as u32, r.len()? as u32, r.len()? as u32])).collect::<Option<Vec<_>>>()?;
        let mut cloths = Vec::new();
        for _ in 0..2 {
            let (rows, cols, round) = (r.len()?, r.len()?, r.len()? == 1);
            let n = rows.checked_mul(cols)?;
            let p: Vec<Vec3> = (0..n).map(|_| r.v3()).collect::<Option<_>>()?;
            let give = (0..n).map(|_| r.num()).collect::<Option<_>>()?;
            let uv: Vec<[f32; 2]> = (0..n).map(|_| Some([r.num()?, r.num()?])).collect::<Option<_>>()?;
            let ties = (0..r.len()?).map(|_| Some((r.len()? as u32, r.len()? as u32, r.num()?, r.num()?))).collect::<Option<Vec<_>>>()?;
            if ties.iter().any(|t| t.0.max(t.1) as usize >= n) {
                return None;
            }
            cloths.push((Cloth { old: p.clone(), p, give, ties, rows, cols, round, thick: 0.011, floor: 0.0, time: 0.0, pins: r.pins()?, rate: 120.0, rounds: 6 }, uv));
        }
        let (head, head_uv) = cloths.pop()?;
        let (cloak, cloak_uv) = cloths.pop()?;
        let cord = r.pins()?;
        Some(Self::whole(low, size, cell, phases, walk, colors, triangles, cloak, head, cord, cloak_uv, head_uv))
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn four(&mut self) -> Option<[u8; 4]> {
        let (a, b) = self.0.split_first_chunk::<4>()?;
        self.0 = b;
        Some(*a)
    }
    fn num(&mut self) -> Option<f32> {
        self.four().map(f32::from_le_bytes)
    }
    fn len(&mut self) -> Option<usize> {
        self.four().map(|b| u32::from_le_bytes(b) as usize)
    }
    fn v3(&mut self) -> Option<Vec3> {
        Some(Vec3::new(self.num()?, self.num()?, self.num()?))
    }
    fn shorts(&mut self, n: usize) -> Option<Vec<i16>> {
        let (a, b) = self.0.split_at_checked(n.checked_mul(2)?)?;
        self.0 = b;
        Some(a.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
    }
    fn points(&mut self, per: f32) -> Option<Vec<Vec3>> {
        let n = self.len()?;
        Some(self.shorts(n.checked_mul(3)?)?.chunks_exact(3).map(|c| Vec3::new(f32::from(c[0]), f32::from(c[1]), f32::from(c[2])) / per).collect())
    }
    fn pins(&mut self) -> Option<Vec<(u32, u32, Vec3)>> {
        (0..self.len()?).map(|_| Some((self.len()? as u32, self.len()? as u32, self.v3()?))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_puppet_survives_its_file_and_its_clothes_stay_on() {
        let (points, normals) = super::super::tests::post();
        let still = Posed { points, normals, shape: None };
        let walk: Vec<_> = (0..4).map(|k| {
            let up = Vec3::new(0.0, 0.02, 0.03) * (k as f32 * 1.57).sin();
            Posed { points: still.points.iter().map(|p| *p + up).collect(), normals: still.normals.clone(), shape: None }
        }).collect();
        let colors = vec![[0.5; 3]; still.points.len()];
        let p = Puppet::new(&walk, &[], &still, &[[7, 8, 107], [300, 8, 9]], &colors, &Dress { fine: 0.4, ..Default::default() });
        let file = p.bytes();
        assert!(Puppet::read(&file[..file.len() - 9]).is_none());
        let mut q = Puppet::read(&file).unwrap();
        assert_eq!(q.skin.len(), 5);
        for k in 0..240 {
            q.go_on(k as f32 / 60.0, 1.0, Vec3::new(5.0, 0.0, 1.0), 0.0, 1.0 / 60.0);
        }
        let body = Body { low: q.low, size: q.size, cell: q.cell, far: q.phases[4].far.clone() };
        for s in [&q.cloak_now, &q.head_now] {
            assert!(s.points.iter().all(|p| p.is_finite() && (-0.05..2.6).contains(&p.y)));
            let far = s.points.iter().map(|p| body.at(*p).0).fold(0.0, f32::max);
            assert!(far < 1.6, "cloth {far} m away");
        }
    }
}
