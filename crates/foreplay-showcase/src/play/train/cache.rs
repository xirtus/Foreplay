// SPDX-License-Identifier: GPL-3.0-only
//! Keep the walkable plan with the distant train, including the exact doors
//! used for drawing. Only approaching a car reads its finest geometry.

use super::{kind, look, Look, NAME};
use crate::cave::file;
use crate::railway;
use bevy_math::Affine3A;
use foreplay_rail::lite::{Lite, Piece, Step, STEPS};
use foreplay_rail::model::Door;
use foreplay_rail::ride::Plan;
use foreplay_rail::track::TrackSpec;
use foreplay_rail::train::Stock;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const LIMIT: u64 = 512 << 20;

fn recipe(input: &str) -> u64 {
    file::hash(file::hash(0, env!("FP_TRAIN_COOK_ID").as_bytes()), input.as_bytes())
}

#[derive(Clone, Debug)]
struct Product {
    path: PathBuf,
    prefix: String,
    key: u64,
}

impl Product {
    fn new(dir: &Path, name: &str, key: u64) -> Self {
        let prefix = format!("{NAME}{name}-");
        let key = file::hash(key, prefix.as_bytes());
        Self { path: dir.join(format!("{prefix}{key:016x}.bin")), prefix, key }
    }

    fn load(&self) -> Option<Vec<u8>> {
        let meta = self.path.metadata().ok()?;
        if !meta.is_file() || meta.len() > LIMIT {
            return None;
        }
        let mut b = file::read(&self.path)?;
        if !b.ends_with(&self.key.to_le_bytes()) {
            return None;
        }
        b.truncate(b.len() - 8);
        Some(b)
    }

    fn store(&self, mut b: Vec<u8>) -> bool {
        if b.len() as u64 + 24 > LIMIT {
            return false;
        }
        b.extend(self.key.to_le_bytes());
        if let Err(e) = file::write(&self.path, &self.prefix, &b) {
            crate::load_log::note(&format!("[train] {} not kept: {e}", self.prefix));
            return false;
        }
        true
    }
}

fn valid(steps: &[Vec<Piece>], pages: usize) -> bool {
    steps.iter().all(|pieces| !pieces.is_empty() && pieces.iter().all(|p| {
        usize::from(p.page) < pages && p.tris.len().is_multiple_of(3)
            && p.tris.iter().all(|&i| (i as usize) < p.dots.len())
    }))
}

const BAY: [Step; 1] = [Step { fine: 0.0025, long: 9.0, least: 0.0, painted: true }];

fn bay_file(dir: &Path, track: &TrackSpec, v: u32) -> Product {
    Product::new(dir, &format!("bay{v}_far"), recipe(&format!("{track:?} {BAY:?}")))
}

pub(super) fn bay(dir: Option<&Path>, track: &TrackSpec, v: u32) -> Look {
    let entry = dir.map(|d| bay_file(d, track, v));
    let hit = entry.as_ref().and_then(Product::load).and_then(|b| Lite::from_bytes(&b))
        .filter(|l| l.steps.len() == 1 && valid(&l.steps, l.pages.len()));
    let lite = hit.unwrap_or_else(|| {
        let made = Lite::new(&railway::near_bay(track, v), &[], &BAY);
        if let Some(p) = entry { p.store(made.to_bytes()); }
        made
    });
    look(lite, vec![], None)
}

fn detail(s: Stock) -> [Step; 4] {
    let mut steps = STEPS;
    // Pipes and rods want a finer hand than rooms.
    if matches!(s, Stock::Engine | Stock::Tender) {
        (steps[0].fine, steps[1].fine) = (0.0005, 0.002);
    }
    steps
}

#[derive(Clone, Debug)]
pub(super) struct Fine {
    near: Product,
    stock: Stock,
    rest: Vec<Affine3A>,
    pages: usize,
}

impl Fine {
    pub(super) fn read(&self) -> Vec<Piece> {
        self.read_or_make(|| Lite::new(&self.stock.build(), &self.rest, &detail(self.stock)[..1]))
    }

    fn read_or_make(&self, make: impl FnOnce() -> Lite) -> Vec<Piece> {
        if let Some(mut l) = self.near.load().and_then(|b| Lite::from_bytes(&b))
            && l.pages.is_empty() && l.steps.len() == 1 && valid(&l.steps, self.pages)
        {
            return l.steps.remove(0);
        }
        // A file can be evicted after launch. Rebuild only this step, with
        // the same book and rest pose as its installed texture pages.
        let mut l = make();
        l.pages.clear();
        // Return exactly what a subsequent close-up will read.
        let bytes = l.to_bytes();
        if let Some(packed) = Lite::from_bytes(&bytes) {
            l = packed;
            self.near.store(bytes);
        }
        l.steps.remove(0)
    }
}

fn products(dir: &Path, stock: Stock, rest: &[Affine3A]) -> (Product, Product) {
    let key = rest.iter().fold(recipe(&format!("{stock:?} {:?}", detail(stock))), |key, at| {
        file::hash(key, bytemuck::bytes_of(&at.to_cols_array()))
    });
    let item = |part| Product::new(dir, &format!("{}_{part}", kind(stock)), key);
    (item("far"), item("near"))
}

fn restore(far: &Product, stock: Stock) -> Option<(Lite, Option<Plan>)> {
    let bytes = far.load()?;
    let (both, count) = bytes.split_last_chunk::<4>()?;
    let (mesh, plan) = both.split_at_checked(both.len().checked_sub(u32::from_le_bytes(*count) as usize)?)?;
    let plan = match stock {
        Stock::Tender if plan.is_empty() => None,
        Stock::Tender => return None,
        _ => Some(Plan::from_bytes(plan)?),
    };
    let l = Lite::from_bytes(mesh)?;
    (l.steps.len() == STEPS.len() && l.steps[0].is_empty() && valid(&l.steps[1..], l.pages.len())).then_some((l, plan))
}

type Car = (Option<Arc<Plan>>, Arc<Look>);

pub(super) fn car(dir: Option<&Path>, stock: Stock, rest: &[Affine3A], hits: &mut usize) -> Car {
    prepare(dir, stock, rest, hits, || {
        let model = stock.build();
        (Lite::new(&model, rest, &detail(stock)), stock.plan(&model), model.doors)
    })
}

fn prepare(dir: Option<&Path>, stock: Stock, rest: &[Affine3A], hits: &mut usize, make: impl FnOnce() -> (Lite, Option<Plan>, Vec<Door>)) -> Car {
    let entries = dir.map(|d| products(d, stock, rest));
    let fine = |near, pages| Fine { near, stock, rest: rest.to_vec(), pages };
    if let Some((far, near)) = &entries && let Some((l, plan)) = restore(far, stock) {
        *hits += 1;
        let doors = plan.as_ref().map_or_else(Vec::new, |p| p.doors.clone());
        let close = fine(near.clone(), l.pages.len());
        return (plan.map(Arc::new), Arc::new(look(l, doors, Some(close))));
    }
    let (mut l, plan, doors) = make();
    let mut close = None;
    if let Some((far, near)) = entries
        && plan.as_ref().map_or(&[][..], |p| p.doors.as_slice()) == doors
    {
        let mut first = Lite { pages: vec![], steps: vec![std::mem::take(&mut l.steps[0])] };
        if near.store(first.to_bytes()) {
            close = Some(fine(near, l.pages.len()));
            // Publish geometry and collision together, after the finest file.
            let mut bytes = l.to_bytes();
            let cells = plan.as_ref().map_or_else(Vec::new, Plan::to_bytes);
            bytes.extend_from_slice(&cells);
            bytes.extend((cells.len() as u32).to_le_bytes());
            far.store(bytes);
        } else {
            l.steps[0] = first.steps.remove(0);
        }
    }
    (plan.map(Arc::new), Arc::new(look(l, doors, close)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Vec2, Vec3};
    use foreplay_rail::lite::{Dot, Page};
    use foreplay_rail::model::Way;
    use std::fs;

    fn carriage() -> (Lite, Option<Plan>, Vec<Door>) {
        let mut p = Plan::new(Vec2::splat(-1.), Vec2::ONE, 1.234567);
        p.roof = Some([4.028, 0.95]);
        p.fill(Vec2::ZERO, Vec2::splat(0.5), true);
        for way in [Way::Side(true), Way::Side(false), Way::End(true), Way::End(false), Way::Room] {
            p.doors.push(Door {
                bone: p.doors.len() as u16 + 1, way, lo: Vec2::new(-0.0, 0.2), hi: Vec2::ONE,
                hinge: Vec3::new(-1.4, 0.002, 3.56), turn: -1.18, both_ways: way == Way::Room, slide: Vec3::Z,
            });
        }
        let pages = vec![Page { wide: 1, high: 1, color: vec![141; 4], bend: vec![128; 4], shine: vec![37; 4] }];
        let steps = (0..4).map(|i| {
            let dots = [Vec3::ZERO, Vec3::X, Vec3::Y].map(|v| Dot {
                pos: v.with_z(i as f32).to_array(), normal: Vec3::Z.to_array(), ..Dot::default()
            });
            vec![Piece { bone: i, dots: dots.to_vec(), tris: vec![0, 1, 2], ..Piece::default() }]
        }).collect();
        let doors = p.doors.clone();
        (Lite { pages, steps }, Some(p), doors)
    }

    #[test]
    fn stock_number_pose_and_track_are_recipe_inputs() {
        let d = Path::new(".");
        let id = |s, pose| products(d, s, &[pose]).0.key;
        let a = Stock::Sleeping("001");
        assert_ne!(id(a, Affine3A::IDENTITY), id(Stock::Sleeping("002"), Affine3A::IDENTITY));
        assert_ne!(id(a, Affine3A::IDENTITY), id(a, Affine3A::from_translation(Vec3::Y)));
        let track = TrackSpec::express();
        assert_ne!(bay_file(d, &track, 0).key, bay_file(d, &track, 1).key);
        assert_ne!(bay_file(d, &track, 0).key, bay_file(d, &TrackSpec::subway(), 0).key);
    }

    #[test]
    fn cache_failure_keeps_every_step_in_memory() {
        let file = std::env::current_exe().unwrap();
        for dir in [None, Some(file.as_path())] {
            let (_, car) = prepare(dir, Stock::Dining, &[], &mut 0, carriage);
            assert!(car.fine.is_none());
            assert_eq!(car.steps.len(), 4);
            assert!(car.steps.iter().all(|step| step.len() == 1));
        }
    }

    #[test]
    fn warm_stock_skips_builder_and_repairs_missing_or_damaged_products() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("fp-rail-{}-{unique}", std::process::id()));
        let mut tender_hits = 0;
        prepare(Some(&dir), Stock::Tender, &[], &mut tender_hits, || (carriage().0, None, vec![]));
        let (deck, tender) = prepare(Some(&dir), Stock::Tender, &[], &mut tender_hits, || panic!("tender rebuilt"));
        assert!(deck.is_none() && tender.doors.is_empty());
        assert_eq!(tender_hits, 1);
        let s = Stock::Dining;
        let mut hits = 0;
        let (original, cold) = prepare(Some(&dir), s, &[], &mut hits, carriage);
        let (plan, warm) = prepare(Some(&dir), s, &[], &mut hits, || panic!("warm model rebuilt"));
        assert_eq!(hits, 1);
        assert_eq!(original, plan);
        let bytes = original.unwrap().to_bytes();
        assert_eq!(plan.unwrap().to_bytes(), bytes);
        assert!(Plan::from_bytes(&bytes[..bytes.len() - 1]).is_none());
        assert_eq!(cold.doors, warm.doors);
        assert_eq!(cold.pages, warm.pages);
        assert_eq!(warm.steps.len(), 4);
        assert!(warm.steps[0].is_empty() && warm.steps[1..].iter().all(|s| s.len() == 1));
        let fine = warm.fine.as_ref().unwrap();
        let first = fine.read_or_make(|| panic!("warm fine model rebuilt"));
        assert_eq!(first.len(), 1);
        let (far, near) = products(&dir, s, &[]);
        for corrupt in [true, false] {
            let damage = |f: &Product| {
                if corrupt {
                    let mut data = fs::read(&f.path).unwrap();
                    data[20] ^= 1;
                    fs::write(&f.path, data).unwrap();
                } else {
                    fs::remove_file(&f.path).unwrap();
                }
            };
            damage(&near);
            let repaired = fine.read_or_make(|| {
                let mut l = carriage().0;
                l.steps.truncate(1);
                l
            });
            assert_eq!(first, repaired);
            assert_eq!(fine.read_or_make(|| panic!("near repair did not persist")), first);
            damage(&far);
            let (p, _) = prepare(Some(&dir), s, &[], &mut hits, carriage);
            assert_eq!(hits, 1);
            assert_eq!(p.unwrap().to_bytes(), bytes);
            assert!(restore(&far, s).is_some());
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
