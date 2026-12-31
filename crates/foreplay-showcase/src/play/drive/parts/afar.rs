//! The cars made of parts as they are drawn from further off: the same car in the same places,
//! with fewer triangles and without what nobody can see. A car drawn whole takes some thirty
//! megabytes of the graphics card, and thirty of them stand and drive round a town.

use super::{Goes, Pair, see_through};
use bevy_math::Vec3;
use foreplay_crumple::afar::{Near, afar};
use foreplay_crumple::kit::Finish;
use foreplay_crumple::live::Pattern;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, LazyLock, Mutex, Weak};

/// From how far off (m, through a lens of [`LENS`] degrees), how long edges may be drawn and how
/// far off its place the surface may lie: less than half a dot of a full HD screen.
const STEPS: [(f32, f32, f32); 3] = [(15.0, 0.12, 0.006), (50.0, 0.40, 0.020), (120.0, 0.90, 0.050)];
const LENS: f32 = 60.0;

/// `FP_WHOLE=1`: cars and clothes are drawn whole at any distance, to see what the lighter ones save.
pub(in crate::play) static WHOLE: LazyLock<bool> = LazyLock::new(|| std::env::var("FP_WHOLE").is_ok_and(|v| v != "0"));

/// One car, lighter step by step.
pub struct Afar([Step; STEPS.len()]);

pub(super) struct Step {
    pub body: Vec<(Goes, Pair)>,
    /// With their tyres, and without.
    pub wheels: [[Pair; 2]; 4],
}

/// How far off something looks to be when a lens of `fov` degrees brings it nearer.
#[must_use]
pub fn looks(far: f32, fov: f32) -> f32 {
    let half = |a: f32| (0.5 * a.to_radians()).tan();
    far * half(fov) / half(LENS)
}

/// From so far off (m, see [`looks`]) a dent is smaller than a dot of a full HD screen, which is
/// 16 cm there: a car that crashes keeps the shape it had until its metal rests.
pub const DENTS: f32 = 150.0;

/// Which step is right at this distance, 0 for the whole car. It keeps the one it has (`now`) for
/// a little, so that nothing flickers between two.
pub(super) fn step(now: usize, far: f32) -> usize {
    if *WHOLE {
        return 0;
    }
    STEPS.iter().enumerate().take_while(|(k, s)| far > s.0 * if now > *k { 0.9 } else { 1.0 }).count()
}

/// Is it rubber, which burns or flies off a wheel?
pub(super) fn rubber(pat: &Pattern, k: usize) -> bool {
    pat.parts[k].finish == Finish::Tyre || pat.parts[k].name.ends_with(" tyre")
}

/// Paint, chrome and glass mirror the sky and show every dent.
fn loose(f: Finish) -> f32 {
    match f {
        Finish::Paint | Finish::Second | Finish::Third | Finish::Carbon | Finish::Tape | Finish::Chrome | Finish::Mirror => 1.0,
        f if see_through(f) => 1.0,
        _ => 2.2,
    }
}

impl Afar {
    /// A car as it left the factory.
    #[must_use]
    pub fn new(pat: &Pattern, origin: Vec3, rides: bool) -> Self {
        let points: Vec<Vec3> = pat.skin.points.iter().map(|p| *p - origin).collect();
        Self::of(pat, &points, |_| true, rides)
    }

    /// A car whose points lie here now, in its own frame, with the parts that are still there.
    fn of(pat: &Pattern, points: &[Vec3], there: impl Fn(usize) -> bool, rides: bool) -> Self {
        let near = |points: &[Vec3], k: usize, left: Option<bool>| -> (Vec<Vec3>, Vec<[u32; 3]>) {
            let p = &pat.parts[k];
            let mine = |t: &&[u32; 3]| left.is_none_or(|left| (pat.skin.points[t[0] as usize].x > 0.0) == left);
            let tris = pat.skin.tris[p.tris.start as usize..p.tris.end as usize].iter().filter(mine).map(|t| t.map(|i| i - p.points.start)).collect();
            (points[p.points.start as usize..p.points.end as usize].to_vec(), tris)
        };
        let thin = |points: &[Vec3], left: Option<bool>, off: Vec3, (_, size, most): (f32, f32, f32), which: &dyn Fn(usize) -> bool| {
            let got: Vec<_> = (0..pat.parts.len()).filter(|k| which(*k)).map(|k| (k, near(points, k, left))).collect();
            let parts: Vec<Near> = got.iter().map(|(k, (p, t))| Near { id: *k as u32, points: p, tris: t.clone(), clear: see_through(pat.parts[*k].finish), loose: loose(pat.parts[*k].finish) }).collect();
            Pair::light(pat, &afar(&parts, size, most), off)
        };
        Self(STEPS.map(|s| {
            let body = |goes: Goes| {
                let left = goes.pedal();
                let x = if left == Some(true) { 1.0 } else { -1.0 };
                (goes, thin(points, left, Vec3::ZERO, s, &|k| pat.parts[k].wheel.is_none() && there(k) && (!rides || Goes::of(&pat.parts[k].name, x) == goes)))
            };
            Step {
                body: if rides { Goes::ALL.map(body).to_vec() } else { vec![body(Goes::Frame)] },
                wheels: std::array::from_fn(|w| [false, true].map(|bare| thin(&pat.skin.points, None, pat.hubs[w], s, &|k| pat.parts[k].wheel == Some(w as u8) && !(bare && rubber(pat, k))))),
            }
        }))
    }

    pub(super) fn step(&self, k: usize) -> &Step {
        &self.0[k - 1]
    }
}

/// The new cars that are about, each with its lighter ones.
#[derive(Default)]
pub struct Shelf(Vec<(Weak<Pattern>, Arc<Afar>)>);

impl Shelf {
    pub fn put(&mut self, pat: &Arc<Pattern>, afar: Arc<Afar>) {
        self.0.retain(|(p, _)| p.strong_count() > 0 && !std::ptr::eq(p.as_ptr(), Arc::as_ptr(pat)));
        self.0.push((Arc::downgrade(pat), afar));
    }

    #[must_use]
    pub fn get(&self, pat: &Arc<Pattern>) -> Option<Arc<Afar>> {
        self.0.iter().find(|(p, _)| std::ptr::eq(p.as_ptr(), Arc::as_ptr(pat))).map(|x| x.1.clone())
    }
}

/// The lighter ones of one car in the game, made anew beside the game once it has changed.
#[derive(Default)]
pub(super) struct Kept {
    of: Option<(u32, Arc<Afar>)>,
    /// Locked only so that the cars can be looked at from several threads.
    coming: Option<(u32, Mutex<Receiver<Afar>>)>,
    /// The shape seen last, and for how many pictures it has kept still.
    still: (u32, u32),
}

/// So many pictures a shape has to hold before it is worth the work.
const STILL: u32 = 40;

impl Kept {
    /// What there was last, whatever has happened to the car since.
    pub fn last(&self) -> Option<Arc<Afar>> {
        self.of.as_ref().map(|o| o.1.clone())
    }

    /// What there is for the car as it stands now (`revision`), `new` being the untouched one. `now`
    /// gives its points in its own frame, and which parts are there.
    pub fn get(&mut self, pat: &Arc<Pattern>, revision: u32, rides: bool, new: impl FnOnce() -> Option<Arc<Afar>>, now: impl FnOnce() -> (Vec<Vec3>, Vec<bool>)) -> Option<Arc<Afar>> {
        if let Some((r, from)) = &mut self.coming {
            match from.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).try_recv() {
                Ok(a) => {
                    self.of = Some((*r, Arc::new(a)));
                    self.coming = None;
                }
                Err(TryRecvError::Disconnected) => self.coming = None,
                Err(TryRecvError::Empty) => {}
            }
        }
        if revision == 0 && self.of.as_ref().is_none_or(|o| o.0 != 0) {
            self.of = new().map(|a| (0, a)).or(self.of.take());
        }
        if let Some((r, a)) = &self.of
            && *r == revision
        {
            return Some(a.clone());
        }
        self.still = if self.still.0 == revision { (revision, self.still.1 + 1) } else { (revision, 0) };
        if self.still.1 >= STILL && self.coming.is_none() {
            let (points, there) = now();
            let (pat, (to, from)) = (pat.clone(), channel());
            let work = move || {
                // one at a time, on two cores: the others belong to the game
                static ONE: Mutex<()> = Mutex::new(());
                let _one = ONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(2).build() {
                    let _ = to.send(pool.install(|| Afar::of(&pat, &points, |k| there[k], rides)));
                }
            };
            if std::thread::Builder::new().name("cars afar".into()).spawn(work).is_ok() {
                self.coming = Some((revision, Mutex::new(from)));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CARS, CYCLES, PartsSkin, made, ready_afar};
    use super::*;
    use crate::play::TexturedDraw;
    use foreplay_gameplay::Vehicle;

    fn weight(draws: &[TexturedDraw]) -> usize {
        draws.iter().map(|d| d.mesh.indices.len() / 3).sum()
    }

    fn bounds(draws: &[TexturedDraw]) -> (Vec3, Vec3) {
        draws.iter().flat_map(|d| d.mesh.vertices.iter().map(|v| d.model.transform_point3(v.pos.into()))).fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(p), h.max(p)))
    }

    /// The same car from everywhere, in the same place and as large, but lighter.
    #[test]
    fn cars_are_lighter_from_afar() {
        let world = crate::play::world::IslandWorld::new(crate::play::world::test_layout());
        let two = |name: &str| (0..CARS.len() + CYCLES.len()).find(|k| made(*k).name == name).expect("built");
        for k in [two("poplin"), two("velvet-v2"), CARS.len()] {
            let (pat, _) = ready_afar(k);
            let from = std::time::Instant::now();
            let light = Arc::new(Afar::new(&pat, foreplay_gameplay::vehicle::shell::Shell::origin_of(&pat), k >= CARS.len()));
            let took = from.elapsed().as_secs_f32();
            let car = Vehicle::from_parts(pat.clone(), Vec3::new(0.0, 60.0, 0.0), 0.7, &world);
            let mut shelf = Shelf::default();
            shelf.put(&pat, light);
            let mut skin = PartsSkin::default();
            let mut seen = vec![];
            for far in [200.0, 80.0, 30.0, 5.0f32] {
                let mut out = vec![];
                skin.draws(&car, car.shell().expect("parts"), false, far, &shelf, &mut out);
                seen.push((weight(&out), bounds(&out)));
            }
            println!("{}: {:?} triangles at 200, 80, 30 and 5 m, made in {took:.1} s", pat.name, seen.iter().map(|s| s.0).collect::<Vec<_>>());
            let whole = seen[3];
            assert!(seen[0].0 * 6 < whole.0 && seen[1].0 * 4 < whole.0 && seen[2].0 * 2 < whole.0, "{} is heavy", pat.name);
            for (_, (lo, hi)) in &seen[..3] {
                assert!(lo.distance(whole.1.0) < 0.16 && hi.distance(whole.1.1) < 0.16, "{}: {lo} {hi} for {:?}", pat.name, whole.1);
            }
        }
    }

    /// Nobody sees a dent from so far off: the metal is not bent anew for every picture there.
    #[test]
    fn a_crash_far_away_is_drawn_light() {
        let (lay, (pat, light)) = (crate::play::world::test_layout(), ready_afar(0));
        let world = crate::play::world::IslandWorld::new(lay);
        let mut g = crate::play::drive::Garage::new();
        for z in [0.0, 20.0] {
            g.push(Vehicle::from_parts(pat.clone(), Vec3::new(0.0, 50.0, z), 0.0, &world), [1.0; 4]);
        }
        g.clash_course(lay, &world, 100.0).expect("a straight road");
        let mut shelf = Shelf::default();
        shelf.put(&pat, light);
        let mut skin = PartsSkin::default();
        let mut weigh = |g: &crate::play::drive::Garage, far: f32| {
            let mut out = vec![];
            skin.draws(&g.cars[0], g.cars[0].shell().expect("parts"), false, far, &shelf, &mut out);
            weight(&out)
        };
        let before = weigh(&g, 400.0);
        for _ in 0..600 {
            g.step_120hz(None, &world);
            if g.cars[0].shell().is_some_and(|s| s.crashing() && s.revision() > 3) {
                break;
            }
        }
        assert!(g.cars[0].shell().is_some_and(|s| s.crashing()), "they never met");
        let (far, near) = (weigh(&g, 400.0), weigh(&g, 10.0));
        println!("{before} triangles before, {far} while it folds 400 m away, {near} at 10 m");
        assert!(far < 2 * before && 6 * far < near, "{before} {far} {near}");
    }

    /// A car that has changed is drawn whole until its lighter ones have been made anew.
    #[test]
    fn a_changed_car_gets_new_lighter_ones() {
        let (pat, light) = ready_afar(0);
        let mut kept = Kept::default();
        let now = || (vec![Vec3::ZERO; pat.skin.points.len()], vec![false; pat.parts.len()]);
        assert!(kept.get(&pat, 0, false, || Some(light.clone()), now).is_some());
        let from = std::time::Instant::now();
        let mut asked = 0;
        let got = loop {
            asked += 1;
            if let Some(a) = kept.get(&pat, 1, false, || Some(light.clone()), now) {
                break a;
            }
            assert!(from.elapsed().as_secs() < 60);
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert!(asked > STILL);
        // nothing of the body is there any more
        assert!(got.step(1).body.iter().all(|(_, p)| p.solid.is_none() && p.clear.is_none()));
        assert!(kept.get(&pat, 2, false, || Some(light.clone()), now).is_none());
    }

    #[test]
    fn a_step_is_kept_for_a_little() {
        assert_eq!([5.0, 20.0, 60.0, 200.0].map(|d| step(0, d)), [0, 1, 2, 3]);
        assert_eq!((step(0, 14.0), step(1, 14.0), step(1, 13.0), step(2, 46.0), step(1, 46.0)), (0, 1, 0, 2, 1));
        assert!(looks(100.0, 20.0) < 31.0);
    }
}
