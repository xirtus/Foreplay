// SPDX-License-Identifier: MPL-2.0
//! Real clicks on the real tool, without a window.

use super::{Options, start};
use bevy_math::Vec2;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use foreplay_bouquet::Ground;
use foreplay_florist::map::Extent;
use foreplay_florist::look::{device, read_back};
use foreplay_florist::tool::{Card, Tool};
use std::path::Path;
use std::time::{Duration, Instant};

struct Hand {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    out: wgpu::Texture,
    tool: Tool,
    time: f64,
    size: (u32, u32),
}

impl Hand {
    fn frame(&mut self, events: Vec<Event>) {
        self.time += 1.0 / 60.0;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, vec2(self.size.0 as f32, self.size.1 as f32))),
            time: Some(self.time),
            events,
            focused: true,
            ..Default::default()
        };
        let view = self.out.create_view(&Default::default());
        let _ = self.tool.frame(Card { dev: &self.dev, queue: &self.queue }, input, self.size, &view, self.out.format());
    }

    fn button(at: Pos2, pressed: bool) -> Event {
        Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }
    }

    /// Presses, goes along the points and lets go.
    fn drag(&mut self, way: &[Pos2]) {
        self.frame(vec![Event::PointerMoved(way[0])]);
        self.frame(vec![Self::button(way[0], true)]);
        for w in way.windows(2) {
            for k in 1..=4 {
                self.frame(vec![Event::PointerMoved(w[0].lerp(w[1], k as f32 / 4.0))]);
            }
        }
        self.frame(vec![Self::button(way[way.len() - 1], false)]);
        // a second click soon after would count as a double click
        self.time += 1.0;
    }

    fn click(&mut self, at: Pos2) {
        self.drag(&[at]);
    }

    fn find(&mut self, words: &str) -> Pos2 {
        self.frame(Vec::new());
        let seen = self.tool.seen.clone().unwrap_or_default();
        seen.iter().find(|w| w.0 == words).map_or_else(|| panic!("nothing on screen says {words:?}, only {:?}", seen.iter().map(|w| &w.0).collect::<Vec<_>>()), |w| w.1)
    }

    fn press(&mut self, words: &str) {
        let at = self.find(words);
        self.click(at);
    }

    /// Rolls the panel on the right until this can be seen, and presses it.
    fn press_below(&mut self, words: &str) {
        // what was unfolded just now takes a moment to come out
        for _ in 0..30 {
            self.frame(Vec::new());
        }
        let over = pos2(self.size.0 as f32 - 120.0, 300.0);
        for _ in 0..40 {
            if self.find(words).y < self.size.1 as f32 - 110.0 {
                break;
            }
            let wheel = Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: vec2(0.0, -60.0), phase: egui::TouchPhase::Move, modifiers: Modifiers::NONE };
            self.frame(vec![Event::PointerMoved(over), wheel]);
            for _ in 0..12 {
                self.frame(Vec::new());
            }
        }
        self.press(words);
    }

    /// Types a word into the search and clicks the card.
    fn pick(&mut self, word: &str, id: &str) {
        self.press("search");
        let all = |pressed| Event::Key { key: egui::Key::A, physical_key: None, pressed, repeat: false, modifiers: Modifiers::COMMAND };
        self.frame(vec![all(true)]);
        self.frame(vec![all(false)]);
        self.frame(vec![Event::Text(word.into())]);
        self.press(id);
    }

    /// Drags a slider by a share of its length.
    fn turn(&mut self, dial: &str, by: f32) {
        let at = self.find(&format!("dial {dial}"));
        self.drag(&[at, at + vec2(98.0 * by, 0.0)]);
    }

    /// A place on the map, 0 to 1.
    fn on_map(&mut self, x: f32, y: f32) -> Pos2 {
        let m = self.find("the map");
        let left = 286.0;
        let half = vec2(m.x - left, m.y);
        pos2(left + half.x * 2.0 * x, half.y * 2.0 * y)
    }

    fn stroke(&mut self, way: &[Vec2]) {
        let way: Vec<Pos2> = way.iter().map(|p| self.on_map(p.x, p.y)).collect();
        self.drag(&way);
    }

    fn settle(&mut self) {
        let t = Instant::now();
        while self.tool.busy() {
            std::thread::sleep(Duration::from_millis(30));
            assert!(t.elapsed() < Duration::from_secs(240), "it never finished growing");
            if !self.tool.busy() {
                break;
            }
            let _ = self.tool.world();
            self.frame(Vec::new());
        }
    }

    fn keep(&mut self, dir: &Path, name: &str) {
        self.settle();
        self.tool.blind = false;
        let away = pos2(self.size.0 as f32 * 0.5, 4.0);
        self.frame(vec![Event::PointerMoved(away)]);
        for _ in 0..14 {
            self.frame(Vec::new());
        }
        // the clicks between need no picture
        self.tool.blind = true;
        let px = read_back(&self.dev, &self.queue, &self.out);
        let img = image::RgbaImage::from_raw(self.size.0, self.size.1, px).expect("size");
        let path = dir.join(format!("{name}.png"));
        image::DynamicImage::ImageRgba8(img).to_rgb8().save(&path).expect("write picture");
        println!("{} {:?}, {} things", path.display(), self.tool, self.tool.world().count());
    }
}

pub fn run(o: &Options, dir: &Path) {
    std::fs::create_dir_all(dir).expect("make the folder");
    let (dev, queue) = device().expect("graphics");
    let out = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("tour"),
        size: wgpu::Extent3d { width: o.size.0, height: o.size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut tool = start(&dev, o);
    tool.seen = Some(Vec::new());
    let mut h = Hand { dev, queue, out, tool, time: 0.0, size: o.size };
    let v = Vec2::new;
    h.frame(Vec::new());
    if o.extent != Extent::Garden {
        return large(&mut h, dir);
    }
    h.keep(dir, "1-start");

    // paint trees, then more of them, then in another colour
    h.pick("beech", "tree.beech");
    h.stroke(&[v(0.25, 0.42), v(0.45, 0.36), v(0.62, 0.40)]);
    h.settle();
    let few = h.tool.world().count();
    assert!(few > 0, "the brush planted nothing");
    h.turn("How many", 0.45);
    h.settle();
    assert!(h.tool.world().count() > few, "How many made no more");
    h.press("Leaf colour 3");
    h.keep(dir, "3-more-in-orange");

    h.pick("poppy", "plant.corn_poppy");
    h.stroke(&[v(0.30, 0.70), v(0.50, 0.66), v(0.66, 0.72)]);
    h.pick("granite", "rock.granite");
    h.stroke(&[v(0.74, 0.62), v(0.80, 0.66)]);
    h.pick("asphalt", "way.asphalt");
    h.stroke(&[v(0.12, 0.62), v(0.30, 0.58), v(0.50, 0.55), v(0.70, 0.52), v(0.92, 0.48)]);
    h.pick("family", "house.family");
    let at = h.on_map(0.52, 0.47);
    h.click(at);
    h.settle();
    assert_eq!(h.tool.world().planted.last().map(|p| p.stands().len()), Some(1), "a click with a house picked puts one house there");
    h.keep(dir, "4-place");

    // a swap keeps every place
    let before: usize = h.tool.world().count();
    h.press("mode Hand");
    h.tool.chosen = Some(1);
    h.press("Swap");
    h.pick("birch", "tree.birch");
    h.settle();
    println!("swapped: {before} things before, {} after", h.tool.world().count());
    h.keep(dir, "5-swapped");
    h.press("Undo");
    h.settle();
    assert_eq!(h.tool.plan.patches[0].mix[0].kind, "tree.beech", "undo did not bring the beeches back");

    // nothing grows where it is kept free, and it can be undone
    let before = h.tool.world().count();
    h.pick("area", "area.keep_free");
    let at = h.on_map(0.677, 0.545);
    h.click(at);
    h.settle();
    h.keep(dir, "6-keep-free");
    assert!(h.tool.world().count() < before, "it was not kept free");
    h.press("Undo");
    h.settle();
    assert_eq!(h.tool.world().count(), before);
}

/// On a large map: a forest by a rule of one's own, areas, and going somewhere else.
fn large(h: &mut Hand, dir: &Path) {
    let v = Vec2::new;
    h.tool.blind = true;
    let t = Instant::now();
    h.pick("fir", "tree.fir");
    h.press("Everywhere");
    h.settle();
    let all = h.tool.world().count();
    println!("{all} firs in {:?}", t.elapsed());
    h.press_below("More rules");
    h.press_below("write your own");
    h.press_below("rule How many");
    h.frame(vec![Event::Text("slop < 24".into())]);
    h.find("I don't know \"slop\". Did you mean \"slope\"?");
    h.settle();
    assert_eq!(h.tool.world().count(), all, "a rule that is not finished changes nothing");
    let key = |key, modifiers| [true, false].map(|pressed| Event::Key { key, physical_key: None, pressed, repeat: false, modifiers });
    h.frame(key(egui::Key::A, Modifiers::COMMAND).to_vec());
    h.frame(vec![Event::Text("slope < 24 and noise(140) > 0.45 and road > 6".into())]);
    h.settle();
    let ruled = h.tool.world().count();
    assert!(ruled > 0 && ruled < all * 3 / 4, "{ruled} of {all} are left by the rule");
    let steep = |h: &Hand| h.tool.world().planted[0].stands().iter().filter(|s| h.tool.world().map.normal(s.place.at.x, s.place.at.z).y < 24.5f32.to_radians().cos()).count();
    assert_eq!(steep(h), 0);
    h.keep(dir, "1-own-rule");

    h.pick("relax", "area.relax");
    h.stroke(&[v(0.42, 0.62), v(0.55, 0.60)]);
    h.pick("daisy", "plant.oxeye_daisy");
    h.stroke(&[v(0.62, 0.74), v(0.75, 0.72)]);
    h.settle();
    let mid = h.tool.world().areas.all[0].bounds;
    assert!(h.tool.world().areas.much("area.relax", (mid[0] + mid[1]) * 0.5) > 0.9);
    h.keep(dir, "2-people-relax-here");

    // away and over a hill
    h.press("mode Hand");
    let before = h.tool.world().planted.clone();
    h.tool.look.at.x += 700.0;
    h.tool.look.at.z += 300.0;
    h.tool.look.away = 420.0;
    h.tool.look.pitch = -0.25;
    h.frame(vec![Event::Key { key: egui::Key::W, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE }]);
    h.frame(vec![Event::Key { key: egui::Key::W, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE }]);
    let t = Instant::now();
    h.settle();
    println!("{} things there after {:?}", h.tool.world().count(), t.elapsed());
    assert!(h.tool.world().planted[2].stands().is_empty() && !before[2].stands().is_empty(), "nobody sees the daisies from here");
    h.tool.chosen = None;
    h.keep(dir, "3-far-away");
}
