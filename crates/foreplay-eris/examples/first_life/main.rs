//! The first life in a browser: scripts/eris_page.sh builds it.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    println!("This one is a browser page: scripts/eris_page.sh");
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(target_arch = "wasm32")]
mod live {
    use foreplay_eris::cradle::{Cradle, Moment};
    use wasm_bindgen::prelude::*;

    fn list(items: impl Iterator<Item = String>) -> String {
        format!("[{}]", items.collect::<Vec<_>>().join(","))
    }

    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct Life {
        c: Cradle,
    }

    #[wasm_bindgen]
    impl Life {
        #[wasm_bindgen(constructor)]
        pub fn new(seed: u32, beings: usize, remembers: bool) -> Self {
            let mut c = Cradle::new(u64::from(seed), beings);
            for b in &mut c.beings {
                b.remembers = remembers;
            }
            Self { c }
        }

        pub fn step(&mut self, seconds: f32) {
            self.c.step(seconds);
        }

        /// Everything the page draws, as JSON.
        pub fn state(&self) -> String {
            let c = &self.c;
            let things = list(c.things.iter().map(|t| {
                format!(
                    "[{:.2},{:.2},{},{}]",
                    t.at.x,
                    t.at.y,
                    t.look,
                    u8::from(t.back <= c.now)
                )
            }));
            let beings = list(c.beings.iter().map(|b| {
                let doing = b.brain.doing().map_or(String::new(), |d| b.brain.mind().tasks[d.task.0 as usize].name.clone());
                let target = b.brain.doing().and_then(|d| b.places.iter().find(|p| p.thing == d.target)).map_or(-1, |p| i64::from(p.look));
                let left = b.drives.left().min(9999.0);
                let lore = list(b.lore.known.iter().map(|k| format!("[{},{:.3},{:.3},{:.2}]", k.kind, k.change[0], k.change[1], k.sure())));
                let places = list(b.places.iter().filter(|p| !p.gone).map(|p| format!("[{:.1},{:.1}]", p.at.x, p.at.y)));
                format!(
                    "{{\"x\":{:.2},\"y\":{:.2},\"energy\":{:.3},\"body\":{:.3},\"alive\":{},\"age\":{:.1},\"left\":{left:.0},\"doing\":\"{doing}\",\"target\":{target},\"lore\":{lore},\"places\":{places}}}",
                    b.at.x, b.at.y, b.drives.level[0], b.drives.level[1], b.alive, b.age
                )
            }));
            let found = c
                .story
                .iter()
                .filter(|s| matches!(s.2, Moment::FoundOut { .. } | Moment::Used { .. }))
                .count();
            format!(
                "{{\"now\":{:.1},\"things\":{things},\"beings\":{beings},\"used\":{found}}}",
                c.now
            )
        }
    }
}
