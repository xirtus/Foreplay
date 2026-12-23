//! Prints what food costs and what work pays through the years.
use foreplay_eris::living::{World, life::*, story::What};

fn main() {
    for seed in 1..=std::env::args().nth(1).map_or(3, |a| a.parse().unwrap()) {
        let mut w = World::small(seed);
        println!("seed {seed}");
        for _ in 0..16 {
            w.advance(12 * DAY);
            let m = &w.markets[0];
            let folk = || {
                (0..w.beings.len() as Id)
                    .filter(|&i| w.is_person(i) && w.beings[i as usize].alive)
                    .map(|i| w.who(i))
            };
            println!(
                "{:4} {:6} food {:5.0} ({:4.1} days) price {:.2} wages {} people {} idle {}",
                w.now / DAY,
                w.season().name(),
                m.food,
                m.food / m.eaten,
                m.price,
                m.wage.map(|x| format!("{x:.2}")).join(" "),
                folk().count(),
                folk().filter(|p| p.job.is_none() && p.can_work()).count(),
            );
        }
        use What::*;
        for k in [
            FoodDear, FoodCheap, PaysMore, WentHungry, Stole, Mugged, Evicted, LaidOff, Died, Fish,
            Reopened, ShopShut,
        ] {
            print!(
                "{k:?} {} ",
                w.book.events.iter().filter(|e| e.what == k).count()
            );
        }
        println!();
    }
}
