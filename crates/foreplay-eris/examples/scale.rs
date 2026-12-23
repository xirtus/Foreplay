//! How long the slowest moment takes as the world grows.
use foreplay_eris::living::{World, life::*};
use std::time::Instant;
fn main() {
    for towns in [1, 10, 60] {
        let mut w = World::county(1, towns, 60);
        let (mut worst, mut when, mut all) = (0.0f32, 0, 0.0f32);
        // One frame at 24 times real speed is about half a game second; a step here is one game minute.
        for _ in 0..15 * DAY / MINUTE {
            let t = Instant::now();
            w.advance(MINUTE);
            let ms = t.elapsed().as_secs_f32() * 1000.0;
            all += ms;
            if ms > worst {
                (worst, when) = (ms, w.now);
            }
        }
        println!(
            "{} beings: {:.3} ms for a game minute, slowest {worst:.1} ms at {}",
            w.beings.len(),
            all / (15 * DAY / MINUTE) as f32,
            foreplay_eris::living::story::clock(when)
        );
    }
}
