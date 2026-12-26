//! The shortest way to an animal in your own program: grow it, let it walk,
//! and get its triangles for this moment.
//!
//! ```sh
//! cargo run --release -p foreplay-fauna --example meet
//! ```

use foreplay_fauna::{Intent, Plan, Walker};

fn main() {
    // Another seed is another giraffe.
    let plan = Plan::giraffe(7);
    let body = plan.grow(0.03);
    let mut giraffe = Walker::new(&plan, [0.0; 3].into(), 0.0);

    // Every frame: where it wants to go, and how high the ground is there.
    let hill = |at: foreplay_fauna::Vec2| 0.4 * (at.x * 0.2).sin();
    for _ in 0..600 {
        giraffe.step(1.0 / 60.0, &Intent::go(1.4), hill);
    }
    let skin = body.posed(&giraffe.pose());

    println!("{} triangles", body.indices.len() / 3);
    println!("it stands at {:.1?} after ten seconds", giraffe.at);
    println!("first corner: {:.2?}", skin[0]);
}
