// SPDX-License-Identifier: GPL-3.0-only
use foreplay_face_studio::body::*;
use foreplay_persona::person_draft::PersonDraft;
use foreplay_people::tailored::Outfit;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut d = PersonDraft::of(&a[1]).unwrap();
    d.wear = Outfit::named(&a[2]).or_else(|| Outfit::parse(&a[2]).ok()).unwrap();
    let w = BodyWorker::start(|| ());
    let t = Instant::now();
    let look = BodyLook { width: 480, height: 800, fine: a.len() > 3, ..Default::default() };
    w.ask(&d, &look);
    let mut n = 0;
    loop {
        if let Some(p) = w.newest() {
            let p = p.unwrap();
            println!("{:.2} s: {}x{} {:.2} took {:?}", t.elapsed().as_secs_f32(), p.width, p.height, p.dressed, p.took);
            if n % 8 == 0 || p.dressed >= 1.0 { image::save_buffer(format!("{}{n:03}.png", a[0]), &p.rgb, p.width as u32, p.height as u32, image::ColorType::Rgb8).unwrap(); }
            n += 1;
            if p.dressed >= 1.0 { break; }
        }
        std::thread::sleep(std::time::Duration::from_millis(3));
    }
}
