// SPDX-License-Identifier: MPL-2.0
//! forge title  --font F --top "TWO" --main WORDS -o title.mp4
//! forge morph  A.mp4@SECONDS B.mp4@SECONDS --secs 1.4 --way swirl -o cut.mp4
//! forge wall   --rows 2 --secs 6 pic1.jpg clip.mp4@3 ... -o wall.mp4
//! Shared: --size 1920x1080 --fps 24 --spp 15 --stills DIR --only 10,40
mod math;
mod morph;
mod rt;
mod title;
mod wall;
use rt::Pic;
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};

struct Out { child: Option<(Child, ChildStdin)>, stills: Option<String>, w: usize, h: usize }
impl Out {
    fn put(&mut self, i: u32, px: &[u8]) {
        if let Some(d) = &self.stills { image::save_buffer(format!("{d}/{i:04}.png"), px, self.w as u32, self.h as u32, image::ColorType::Rgb8).unwrap(); }
        if let Some((_, s)) = &mut self.child { s.write_all(px).unwrap(); }
    }
    fn end(mut self) { if let Some((mut c, s)) = self.child.take() { drop(s); assert!(c.wait().unwrap().success()); } }
}

/// Frames of a clip from a moment on, or one picture again and again.
struct Reel { w: usize, h: usize, pipe: Option<Child>, last: Vec<u8> }
impl Reel {
    fn open(spec: &str, w: usize, h: usize, fps: u32) -> Reel {
        let (path, at) = spec.rsplit_once('@').map_or((spec, 0.0), |(p, a)| (p, a.parse().expect("seconds after @")));
        let fit = format!("scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}");
        let still = ["png", "jpg", "jpeg", "webp"].iter().any(|e| path.ends_with(e));
        let mut c = Command::new("ffmpeg");
        c.args(["-v", "error"]);
        if !still { c.args(["-ss", &format!("{at:.4}")]); }
        c.args(["-i", path, "-vf", &if still { fit } else { format!("fps={fps},{fit}") }, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]);
        let child = c.stdin(Stdio::null()).stdout(Stdio::piped()).spawn().expect("ffmpeg");
        let mut r = Reel { w, h, pipe: Some(child), last: vec![0; w * h * 3] };
        r.next();
        r
    }
    fn next(&mut self) {
        let Some(c) = &mut self.pipe else { return };
        let mut b = vec![0; self.w * self.h * 3];
        if c.stdout.as_mut().unwrap().read_exact(&mut b).is_ok() { self.last = b; } else { let _ = c.wait(); self.pipe = None; }
    }
    fn pic(&self) -> Pic { Pic { w: self.w, h: self.h, px: self.last.clone() } }
}
impl Drop for Reel { fn drop(&mut self) { if let Some(c) = &mut self.pipe { let _ = c.kill(); let _ = c.wait(); } } }

fn main() {
    let mut a = std::env::args().skip(1);
    let what = a.next().unwrap_or_default();
    let (mut w, mut h, mut fps, mut spp, mut o, mut stills, mut only) = (1920usize, 1080usize, 24u32, 15u32, None, None, vec![]);
    let (mut font, mut top, mut word, mut secs, mut way, mut rows, mut hold, mut cols) = (String::new(), String::new(), String::from("TITLE"), 1.4f32, morph::Way::Swirl, 2usize, 1.0f32, 72usize);
    let mut files = vec![];
    while let Some(k) = a.next() {
        let mut v = || a.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--size" => { let s = v(); let (x, y) = s.split_once('x').expect("WxH"); w = x.parse().unwrap(); h = y.parse().unwrap(); }
            "--fps" => fps = v().parse().unwrap(),
            "--spp" => spp = v().parse().unwrap(),
            "-o" => o = Some(v()),
            "--stills" => stills = Some(v()),
            "--only" => only = v().split(',').map(|x| x.parse().unwrap()).collect(),
            "--font" => font = v(),
            "--top" => top = v(),
            "--main" => word = v(),
            "--secs" => secs = v().parse().unwrap(),
            "--hold" => hold = v().parse().unwrap(),
            "--rows" => rows = v().parse().unwrap(),
            "--cols" => cols = v().parse().unwrap(),
            "--way" => way = match v().as_str() { "wave" => morph::Way::Wave, "burst" => morph::Way::Burst, _ => morph::Way::Swirl },
            _ => files.push(k),
        }
    }
    let child = o.as_ref().map(|p: &String| {
        let mut c = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "10", "-pix_fmt", "yuv444p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", p]).stdin(Stdio::piped()).spawn().expect("ffmpeg");
        let s = c.stdin.take().unwrap();
        (c, s)
    });
    let mut out = Out { child, stills, w, h };
    let total = (secs * fps as f32).round() as u32;
    let start = std::time::Instant::now();
    let say = |i: u32| if i % 12 == 0 { eprintln!("frame {i} at {:.0} s", start.elapsed().as_secs_f32()) };
    match what.as_str() {
        "title" => {
            let job = title::Job { font: std::fs::read(&font).expect("--font"), top, main: word, w, h, fps, spp, only, hold, tint: math::V(0.40, 0.095, 0.050) };
            title::film(&job, |i, px| { out.put(i, &px); say(i); });
        }
        "morph" => {
            let mut a = Reel::open(&files[0], w, h, fps);
            let mut b = Reel::open(&files[1], w, h, fps);
            let grid = morph::Grid::new(cols, w as f32 / h as f32);
            for i in 0..total {
                if only.is_empty() || only.contains(&i) {
                    let pics = [a.pic(), b.pic()];
                    let t = |k: f32| k / total as f32;
                    out.put(i, &morph::frame(&grid, way, &pics[0], &pics[1], t(i as f32), t(i as f32 + 1.0), w, h, spp, i, &pics));
                    say(i);
                }
                a.next(); b.next();
            }
        }
        "wall" => {
            let (pw, ph) = (640, 360);
            let mut reels: Vec<Reel> = files.iter().map(|f| Reel::open(f, pw, ph, fps)).collect();
            let plan = wall::Plan { n: reels.len(), rows, total, asp: pw as f32 / ph as f32 };
            for i in 0..total {
                if only.is_empty() || only.contains(&i) {
                    let pics: Vec<Pic> = reels.iter().map(Reel::pic).collect();
                    out.put(i, &wall::frame(&plan, &pics, i, w, h, spp));
                    say(i);
                }
                reels.iter_mut().for_each(Reel::next);
            }
        }
        _ => { eprintln!("say title, morph or wall"); std::process::exit(2) }
    }
    out.end();
}
