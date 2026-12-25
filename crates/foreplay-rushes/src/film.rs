// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reads films with `ffmpeg` and cuts out the square the animal is in.

use crate::tapir::SIDE;
use rayon::prelude::*;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// One picture: rows of red, green and blue.
#[derive(Clone, Debug, Default)]
pub struct Picture {
    pub wide: usize,
    pub high: usize,
    pub rgb: Vec<u8>,
}

/// What a film file says about itself.
#[derive(Clone, Debug)]
pub struct Film {
    pub path: PathBuf,
    pub wide: usize,
    pub high: usize,
    /// Pictures a second as played. Slow motion does not show here.
    pub rate: f64,
    pub frames: usize,
    /// When each picture is shown, in seconds.
    pub times: Vec<f64>,
}

/// A square of the film, in its pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Square {
    pub left: f32,
    pub top: f32,
    pub side: f32,
}

fn missing(tool: &str, e: &std::io::Error) -> String {
    format!(
        "{tool} did not start ({e}). Rushes reads films with ffmpeg: `brew install ffmpeg`, `winget install ffmpeg` or `apt install ffmpeg`."
    )
}

impl Film {
    pub fn open(path: &Path) -> Result<Self, String> {
        let out = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v:0"])
            .args(["-show_entries", "stream=width,height:stream_side_data=rotation:format=start_time:packet=pts_time,flags", "-of", "default=nw=1"])
            .arg(path)
            .output()
            .map_err(|e| missing("ffprobe", &e))?;
        let text = String::from_utf8_lossy(&out.stdout);
        let get = |k: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(k)?.strip_prefix('='))
        };
        let number = |k: &str| get(k).and_then(|v| v.parse::<usize>().ok());
        // Phones do not take pictures evenly, so each one's own time counts.
        let begin = get("start_time")
            .and_then(|t| t.parse::<f64>().ok())
            .unwrap_or(0.0);
        let mut times = Vec::new();
        for l in text.lines() {
            if let Some(t) = l.strip_prefix("pts_time=") {
                times.push(t.parse::<f64>().unwrap_or(0.0) - begin);
            } else if l.strip_prefix("flags=").is_some_and(|f| f.contains('D')) {
                // Thrown away when it is played.
                times.pop();
            }
        }
        times.sort_by(f64::total_cmp);
        let (Some(wide), Some(high), Some(last)) =
            (number("width"), number("height"), times.last())
        else {
            return Err(format!(
                "{} holds no film: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        };
        let rate = if times.len() > 1 {
            (times.len() - 1) as f64 / (last - times[0]).max(1e-6)
        } else {
            1.0
        };
        // ffmpeg turns a film taken on its side upright.
        let on_side = get("rotation")
            .and_then(|r| r.parse::<i32>().ok())
            .is_some_and(|r| r % 180 != 0);
        let (wide, high) = if on_side { (high, wide) } else { (wide, high) };
        Ok(Self {
            path: path.into(),
            wide,
            high,
            rate,
            frames: times.len(),
            times,
        })
    }

    /// Hands over the pictures `from..=to`, counted from 0, each with its number.
    pub fn each(
        &self,
        from: usize,
        to: usize,
        mut see: impl FnMut(usize, &Picture),
    ) -> Result<(), String> {
        if from > to || to >= self.frames {
            return Err(format!(
                "the film has the pictures 0 to {}, not {from} to {to}",
                self.frames - 1
            ));
        }
        let mut ffmpeg = Command::new("ffmpeg");
        ffmpeg.args(["-v", "error", "-nostdin"]);
        if from > 0 {
            // Halfway between the picture before and this one.
            ffmpeg.args([
                "-ss",
                &format!("{:.6}", 0.5 * (self.times[from - 1] + self.times[from])),
            ]);
        }
        let mut child = ffmpeg
            .arg("-i")
            .arg(&self.path)
            .args(["-map", "0:v:0", "-fps_mode", "passthrough"])
            .args([
                "-frames:v",
                &(to + 1 - from).to_string(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| missing("ffmpeg", &e))?;
        let mut pipe = child.stdout.take().ok_or("ffmpeg gave no pictures")?;
        let mut p = Picture {
            wide: self.wide,
            high: self.high,
            rgb: vec![0; self.wide * self.high * 3],
        };
        let mut got = 0;
        for n in from..=to {
            if pipe.read_exact(&mut p.rgb).is_err() {
                break;
            }
            see(n, &p);
            got += 1;
        }
        drop(pipe);
        child.wait().map_err(|e| e.to_string())?;
        if got == to + 1 - from {
            Ok(())
        } else {
            Err(format!(
                "the film gave {got} of the pictures {from} to {to}"
            ))
        }
    }

    /// Where one shot ends and the next begins: the first picture of each.
    pub fn cuts(&self) -> Result<Vec<usize>, String> {
        let (w, h) = (64, 36);
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(&self.path)
            .args([
                "-map",
                "0:v:0",
                "-vf",
                &format!("scale={w}:{h}:flags=area"),
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| missing("ffmpeg", &e))?;
        let mut all = Vec::new();
        if let Some(mut pipe) = child.stdout.take() {
            pipe.read_to_end(&mut all).map_err(|e| e.to_string())?;
        }
        child.wait().map_err(|e| e.to_string())?;
        // A cut changes far more than the pictures around it do.
        let pictures: Vec<&[u8]> = all.chunks_exact(w * h).collect();
        let step: Vec<f32> = pictures
            .windows(2)
            .map(|p| {
                p[0].iter()
                    .zip(p[1])
                    .map(|(a, b)| f32::from(a.abs_diff(*b)))
                    .sum::<f32>()
                    / (w * h) as f32
            })
            .collect();
        let mut cuts = vec![0];
        for (i, s) in step.iter().enumerate() {
            let near = step[i.saturating_sub(4)..(i + 5).min(step.len())]
                .iter()
                .enumerate();
            let usual = near
                .filter(|(k, _)| *k != i.min(4))
                .map(|(_, s)| *s)
                .fold(0.0, f32::max);
            if *s > 12.0 && *s > 2.5 * usual {
                cuts.push(i + 1);
            }
        }
        Ok(cuts)
    }
}

impl Picture {
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        let x = (x - 0.5).clamp(0.0, self.wide as f32 - 1.0);
        let y = (y - 0.5).clamp(0.0, self.high as f32 - 1.0);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.wide - 1), (y0 + 1).min(self.high - 1));
        let (fx, fy) = (x.fract(), y.fract());
        let p = |x: usize, y: usize, c: usize| f32::from(self.rgb[(y * self.wide + x) * 3 + c]);
        std::array::from_fn(|c| {
            (p(x0, y0, c) * (1.0 - fx) + p(x1, y0, c) * fx) * (1.0 - fy)
                + (p(x0, y1, c) * (1.0 - fx) + p(x1, y1, c) * fx) * fy
        })
    }

    /// The square, drawn at `to` pixels a side. Past the film's edge its last
    /// pixels go on.
    #[must_use]
    pub fn cut(&self, s: Square, to: usize) -> Vec<u8> {
        let step = s.side / to as f32;
        let fine = (step.ceil() as usize).clamp(1, 6);
        let mut out = vec![0; to * to * 3];
        out.par_chunks_exact_mut(to * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let mut sum = [0.0; 3];
                    for k in 0..fine * fine {
                        let dx = ((k % fine) as f32 + 0.5) / fine as f32;
                        let dy = ((k / fine) as f32 + 0.5) / fine as f32;
                        let p = self.at(
                            s.left + (x as f32 + dx) * step,
                            s.top + (y as f32 + dy) * step,
                        );
                        for (s, p) in sum.iter_mut().zip(p) {
                            *s += p;
                        }
                    }
                    pixel.copy_from_slice(&sum.map(|v| (v / (fine * fine) as f32).round() as u8));
                }
            });
        out
    }

    /// Smaller, for sheets and windows.
    #[must_use]
    pub fn shrunk(&self, wide: usize) -> Self {
        let wide = wide.min(self.wide);
        let high = (self.high * wide / self.wide).max(1);
        let step = self.wide as f32 / wide as f32;
        let fine = (step.ceil() as usize).clamp(1, 4);
        let mut rgb = vec![0; wide * high * 3];
        rgb.par_chunks_exact_mut(3)
            .enumerate()
            .with_min_len(1024)
            .for_each(|(i, pixel)| {
                let mut sum = [0.0; 3];
                for k in 0..fine * fine {
                    let dx = ((k % fine) as f32 + 0.5) / fine as f32;
                    let dy = ((k / fine) as f32 + 0.5) / fine as f32;
                    for (s, p) in sum.iter_mut().zip(self.at(
                        ((i % wide) as f32 + dx) * step,
                        ((i / wide) as f32 + dy) * step,
                    )) {
                        *s += p;
                    }
                }
                pixel.copy_from_slice(&sum.map(|v| (v / (fine * fine) as f32).round() as u8));
            });
        Self { wide, high, rgb }
    }

    fn dot(&mut self, x: f32, y: f32, colour: [u8; 3], how: f32) {
        if x >= 0.0 && y >= 0.0 && (x as usize) < self.wide && (y as usize) < self.high {
            let i = (y as usize * self.wide + x as usize) * 3;
            for (p, c) in self.rgb[i..i + 3].iter_mut().zip(colour) {
                *p = (f32::from(*p) * (1.0 - how) + f32::from(c) * how) as u8;
            }
        }
    }

    pub fn line(&mut self, a: [f32; 2], b: [f32; 2], thick: f32, colour: [u8; 3]) {
        let r = 0.5 * thick;
        let long = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-3);
        let (x0, x1) = (a[0].min(b[0]) - r - 1.0, a[0].max(b[0]) + r + 1.0);
        let (y0, y1) = (a[1].min(b[1]) - r - 1.0, a[1].max(b[1]) + r + 1.0);
        for y in y0.max(0.0) as usize..=(y1.max(0.0) as usize).min(self.high - 1) {
            for x in x0.max(0.0) as usize..=(x1.max(0.0) as usize).min(self.wide - 1) {
                let p = [x as f32 + 0.5 - a[0], y as f32 + 0.5 - a[1]];
                let d = [(b[0] - a[0]) / long, (b[1] - a[1]) / long];
                let t = (p[0] * d[0] + p[1] * d[1]).clamp(0.0, long);
                let off = (p[0] - d[0] * t).hypot(p[1] - d[1] * t);
                self.dot(x as f32, y as f32, colour, (r + 0.5 - off).clamp(0.0, 1.0));
            }
        }
    }

    /// A ring, or a full disc when `full`.
    pub fn ring(&mut self, at: [f32; 2], r: f32, thick: f32, full: bool, colour: [u8; 3]) {
        let reach = r + thick + 1.0;
        for y in (at[1] - reach).max(0.0) as usize
            ..=((at[1] + reach).max(0.0) as usize).min(self.high - 1)
        {
            for x in (at[0] - reach).max(0.0) as usize
                ..=((at[0] + reach).max(0.0) as usize).min(self.wide - 1)
            {
                let d = (x as f32 + 0.5 - at[0]).hypot(y as f32 + 0.5 - at[1]);
                let how = if full {
                    r + 0.5 - d
                } else {
                    0.5 * thick + 0.5 - (d - r).abs()
                };
                self.dot(x as f32, y as f32, colour, how.clamp(0.0, 1.0));
            }
        }
    }

    /// A small number, for sheets that are read by eye.
    pub fn number(&mut self, n: usize, at: [f32; 2], size: f32, colour: [u8; 3]) {
        // Three wide, five high, a bit a square.
        const SHAPES: [u16; 10] = [
            0x7B6F, 0x2C97, 0x73E7, 0x73CF, 0x5BC9, 0x79CF, 0x79EF, 0x7252, 0x7BEF, 0x7BCF,
        ];
        for (k, d) in n.to_string().bytes().enumerate() {
            let shape = SHAPES[usize::from(d - b'0')];
            for i in 0..15 {
                if shape >> (14 - i) & 1 == 1 {
                    let x = at[0] + (k as f32 * 4.0 + (i % 3) as f32) * size;
                    let y = at[1] + (i / 3) as f32 * size;
                    for p in 0..(size * size) as usize {
                        self.dot(
                            x + (p % size as usize) as f32,
                            y + (p / size as usize) as f32,
                            colour,
                            1.0,
                        );
                    }
                }
            }
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        image::save_buffer(
            path,
            &self.rgb,
            self.wide as u32,
            self.high as u32,
            image::ColorType::Rgb8,
        )
        .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Many small pictures on one large one, their numbers on them.
#[must_use]
pub fn sheet(pictures: &[(usize, Picture)], across: usize) -> Picture {
    let Some((_, first)) = pictures.first() else {
        return Picture::default();
    };
    let (w, h) = (first.wide, first.high);
    let down = pictures.len().div_ceil(across);
    let mut all = Picture {
        wide: w * across,
        high: h * down,
        rgb: vec![0; w * across * h * down * 3],
    };
    for (k, (n, p)) in pictures.iter().enumerate() {
        let (left, top) = (k % across * w, k / across * h);
        for (y, row) in p.rgb.chunks_exact(w * 3).enumerate() {
            let i = ((top + y) * all.wide + left) * 3;
            all.rgb[i..i + w * 3].copy_from_slice(row);
        }
        let size = (w as f32 / 130.0).max(2.0).floor();
        all.number(
            *n,
            [
                left as f32 + 2.0 * size + 1.0,
                top as f32 + 2.0 * size + 1.0,
            ],
            size,
            [0, 0, 0],
        );
        all.number(
            *n,
            [left as f32 + 2.0 * size, top as f32 + 2.0 * size],
            size,
            [255, 230, 0],
        );
    }
    all
}

/// Writes a film from pictures as they come.
#[derive(Debug)]
pub struct Reel {
    child: Child,
}

impl Reel {
    pub fn new(path: &Path, wide: usize, high: usize, rate: f64) -> Result<Self, String> {
        let child = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &format!("{wide}x{high}"),
            ])
            .args([
                "-r",
                &format!("{rate}"),
                "-i",
                "-",
                "-vf",
                "crop=trunc(iw/2)*2:trunc(ih/2)*2",
            ])
            .args([
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| missing("ffmpeg", &e))?;
        Ok(Self { child })
    }

    pub fn add(&mut self, p: &Picture) -> Result<(), String> {
        let pipe = self.child.stdin.as_mut().ok_or("the film is closed")?;
        pipe.write_all(&p.rgb)
            .map_err(|e| format!("ffmpeg took no more pictures: {e}"))
    }

    pub fn done(mut self) -> Result<(), String> {
        drop(self.child.stdin.take());
        let end = self.child.wait().map_err(|e| e.to_string())?;
        if end.success() {
            Ok(())
        } else {
            Err("ffmpeg could not write the film".into())
        }
    }
}

impl Square {
    /// Whether a look at this square does for one at `wish` too: it shows all
    /// of it, and not much smaller.
    #[must_use]
    pub fn serves(&self, wish: Self) -> bool {
        let spare = 0.08 * wish.side;
        let end = |s: &Self| [s.left + s.side, s.top + s.side];
        self.left < wish.left + spare
            && self.top < wish.top + spare
            && end(self)[0] > end(&wish)[0] - spare
            && end(self)[1] > end(&wish)[1] - spare
            && self.side < 1.3 * wish.side
    }

    /// Film pixels to pixels of the square drawn at [`SIDE`].
    #[must_use]
    pub fn inside(&self, p: [f32; 2]) -> [f32; 2] {
        let k = SIDE as f32 / self.side;
        [(p[0] - self.left) * k, (p[1] - self.top) * k]
    }

    #[must_use]
    pub fn outside(&self, p: [f32; 2]) -> [f32; 2] {
        let k = self.side / SIDE as f32;
        [self.left + p[0] * k, self.top + p[1] * k]
    }
}
