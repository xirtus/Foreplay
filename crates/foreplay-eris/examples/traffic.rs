//! Drives a whole town for real and counts what the streets see.
use foreplay_eris::living::{World, land::PlaceKind, life::*, story::What};
fn main() {
    let a: Vec<f32> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (homes, days, mishaps) = (
        a.first().map_or(42, |v| *v as usize),
        a.get(1).map_or(2, |v| *v as u32),
        a.get(2).copied().unwrap_or(1.0),
    );
    let mut w = World::county(7, 1, homes);
    w.rules.mishaps = mishaps;
    w.rules.pace = a.get(3).copied().unwrap_or(1.0);
    let p = w.land.in_town(0, PlaceKind::Bar).next().unwrap();
    let c = w.land.places[p as usize].pos;
    w.watch(Some((c, 3000.0)));
    let t = std::time::Instant::now();
    let mut hours = vec![(0usize, 0usize); 24];
    let mut stopped = 0;
    for s in 0..days * DAY {
        w.advance(1);
        let n = w.street.cars.len();
        let h = &mut hours[(s % DAY / HOUR) as usize];
        h.0 = h.0.max(n);
        h.1 += n;
        stopped += w.street.cars.iter().filter(|c| c.speed < 0.3).count();
    }
    println!(
        "{} people, {days} days in {:.1} s",
        w.folk.len(),
        t.elapsed().as_secs_f32()
    );
    for (h, x) in hours.iter().enumerate() {
        println!(
            "{h:2}:00 most {:3} mean {:.1}",
            x.0,
            x.1 as f32 / (3600 * days) as f32
        );
    }
    let all: usize = hours.iter().map(|x| x.1).sum();
    println!(
        "standing still {:.0}% of the time",
        stopped as f32 * 100.0 / all as f32
    );
    for k in [
        What::Crashed,
        What::CrashedAlone,
        What::HitAnimal,
        What::WentRound,
    ] {
        println!(
            "{k:?} {}",
            w.book.events.iter().filter(|e| e.what == k).count()
        );
    }
}
