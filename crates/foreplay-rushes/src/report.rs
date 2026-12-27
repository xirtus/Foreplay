// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What a person gets to see: the film with the lines drawn on it, and a page
//! that says what was measured, how sure it is, and what is not known.

use crate::film::{Film, Picture, Reel, Square};
use crate::marks::{Kind, MIDDLE, Marks};
use crate::measure::Measured;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Lines between points, by number of the point.
const BIRD: [[usize; 2]; 7] = [[0, 1], [1, 8], [2, 5], [2, 3], [3, 4], [5, 6], [6, 7]];
const HEAD: [[usize; 2]; 5] = [[0, 1], [1, 2], [2, 3], [2, 4], [2, 5]];

/// Draws what is known of picture `n`: white lines are the solved body, dots
/// are followed points, full dots are marks, and the ring around a dot is its
/// error.
pub fn draw(p: &mut Picture, all: &Measured, n: usize, part: Square) {
    let Some(t) = n.checked_sub(all.from) else {
        return;
    };
    let k = p.wide as f32 / part.side;
    let on = |q: [f32; 2]| [(q[0] - part.left) * k, (q[1] - part.top) * k];
    let seen = |s: usize| all.tracks[s].get(t).copied().flatten();
    let thick = (p.wide as f32 / 400.0).max(1.5);
    match (&all.flight, all.kind) {
        (Some(f), _) => {
            for [a, b] in BIRD {
                // Only what somebody marked.
                let known = |s: usize| f.misses[s].is_some();
                if let (Some(pose), true, true) = (f.poses.get(t), known(a), known(b)) {
                    p.line(
                        on(pose.points[a]),
                        on(pose.points[b]),
                        thick,
                        [255, 255, 255],
                    );
                }
            }
        }
        (None, Kind::Swimmer) => {
            let there: Vec<usize> = MIDDLE.into_iter().filter(|s| seen(*s).is_some()).collect();
            for w in there.windows(2) {
                if let (Some(a), Some(b)) = (seen(w[0]), seen(w[1])) {
                    p.line(on(a.at), on(b.at), thick, [255, 255, 255]);
                }
            }
        }
        (None, Kind::Head) => {
            for [a, b] in HEAD {
                if let (Some(p0), Some(p1)) = (seen(a), seen(b)) {
                    p.line(on(p0.at), on(p1.at), thick, [255, 255, 255]);
                }
            }
        }
        (None, Kind::Bird) => {}
    }
    for (s, spot) in all.kind.spots().iter().enumerate() {
        if let Some(q) = seen(s) {
            p.ring(on(q.at), 2.0 * thick, thick, q.marked, spot.colour);
            p.ring(
                on(q.at),
                (q.off * k).max(2.0 * thick),
                0.6 * thick,
                false,
                spot.colour,
            );
        }
    }
    p.number(
        n,
        [4.0 * thick, 4.0 * thick],
        (2.0 * thick).floor(),
        [255, 230, 0],
    );
}

/// A piece of the film that holds the animal the whole time.
fn part(film: &Film, marks: &Marks) -> Result<Square, String> {
    let all = marks.squares()?;
    let least = |f: fn(&Square) -> f32| all.iter().map(f).fold(f32::MAX, f32::min);
    let most = |f: fn(&Square) -> f32| all.iter().map(f).fold(f32::MIN, f32::max);
    let (x0, x1) = (
        least(|s| s.left).max(0.0),
        most(|s| s.left + s.side).min(film.wide as f32),
    );
    let (y0, y1) = (
        least(|s| s.top).max(0.0),
        most(|s| s.top + s.side).min(film.high as f32),
    );
    let side = (x1 - x0).max(y1 - y0);
    Ok(Square {
        left: 0.5 * (x0 + x1 - side),
        top: 0.5 * (y0 + y1 - side),
        side,
    })
}

/// The film with everything drawn on it.
pub fn reel(film: &Film, marks: &Marks, all: &Measured, to: &Path) -> Result<(), String> {
    let part = part(film, marks)?;
    let wide = (part.side as usize).clamp(480, 900) & !1;
    // The rows of the square that lie inside the film.
    let k = wide as f32 / part.side;
    let top = ((-part.top).max(0.0) * k).ceil() as usize;
    let end = (((film.high as f32 - part.top) * k) as usize).min(wide);
    let part = Square {
        top: part.top + top as f32 / k,
        ..part
    };
    let high = (end - top) & !1;
    let mut reel = Reel::new(to, wide, high, film.rate)?;
    let mut went = Ok(());
    film.each(marks.from, marks.to, |n, p| {
        let mut q = Picture {
            wide,
            high,
            rgb: p.cut(part, wide),
        };
        q.rgb.truncate(wide * high * 3);
        draw(&mut q, all, n, part);
        if went.is_ok() {
            went = reel.add(&q);
        }
    })?;
    went?;
    reel.done()
}

/// Bytes as text that a page can hold. By the system's own rules: three bytes
/// make four letters.
fn letters(bytes: &[u8]) -> String {
    const ALL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = c.iter().fold(0u32, |n, b| n << 8 | u32::from(*b)) << (8 * (3 - c.len()));
        for k in 0..4 {
            out.push(if k > c.len() {
                '='
            } else {
                char::from(ALL[(n >> (18 - 6 * k) & 63) as usize])
            });
        }
    }
    out
}

fn render_html(all: &Measured, code: Option<&str>, video_src: &str) -> String {
    let data = serde_json::json!({ "all": all, "code": code });
    include_str!("report.html")
        .replace("/*DATA*/null", &data.to_string().replace("</", "<\\/"))
        .replace("SEEN_FILM", video_src)
}

/// Writes it all into a folder: `report.html` (one file, film and all),
/// `seen.mp4`, `motion.json`, and for a bird `film.rs`, ready for Instinct.
pub fn write(film: &Film, marks: &Marks, all: &Measured, folder: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let save = |name: &str, bytes: &[u8]| {
        let path = folder.join(name);
        std::fs::File::create(&path)
            .and_then(|mut f| f.write_all(bytes))
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let seen = folder.join("seen.mp4");
    reel(film, marks, all, &seen)?;
    save(
        "motion.json",
        &serde_json::to_vec_pretty(all).map_err(|e| e.to_string())?,
    )?;
    let code = all.as_code();
    if let Some(c) = &code {
        save("film.rs", c.as_bytes())?;
    }
    let film = std::fs::read(&seen).map_err(|e| e.to_string())?;
    let video_src = format!("data:video/mp4;base64,{}", letters(&film));
    let page = render_html(all, code.as_deref(), &video_src);
    save("report.html", page.as_bytes())?;
    Ok(folder.join("report.html"))
}

/// Opens a file with whatever the computer opens it with.
pub fn open(path: &Path) {
    let tool = if cfg!(target_os = "macos") {
        "open"
    } else if cfg!(windows) {
        "explorer"
    } else {
        "xdg-open"
    };
    // Nothing is lost when it does not open: its path is said as well.
    let _ = Command::new(tool)
        .arg(path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::head;
    use crate::track::Place;

    #[test]
    fn letters_are_the_usual_ones() {
        assert_eq!(super::letters(b"Rushes"), "UnVzaGVz");
        assert_eq!(super::letters(b"Rushe"), "UnVzaGU=");
        assert_eq!(super::letters(b"Rush"), "UnVzaA==");
    }

    #[test]
    fn head_report_embeds_head_data_and_guards_beat_fact() {
        let p = |at: [f32; 2]| {
            Some(Place {
                at,
                off: 0.5,
                marked: true,
            })
        };
        let rows: Vec<[Option<[f32; 2]>; 6]> = vec![
            [
                Some([0.0, 0.0]),
                Some([10.0, 0.0]),
                Some([20.0, 0.0]),
                Some([30.0, -5.0]),
                Some([30.0, 5.0]),
                Some([35.0, 0.0]),
            ],
            [
                Some([1.0, 0.0]),
                Some([10.0, 0.0]),
                Some([20.0, 10.0]),
                Some([30.0, 0.0]),
                Some([30.0, 20.0]),
                Some([38.0, 4.0]),
            ],
        ];
        let tracks: Vec<Vec<Option<Place>>> = (0..6)
            .map(|s| rows.iter().map(|r| r[s].and_then(p)).collect())
            .collect();
        let motion = head::solve(&tracks, 30.0).expect("solve head motion");
        let measured = Measured {
            animal: "hawk".into(),
            film: "feed.mp4".into(),
            kind: Kind::Head,
            from: 10,
            to: 11,
            rate: 30.0,
            slower: None,
            marked: 2,
            beat: 0.0,
            beats: Vec::new(),
            a_second: None,
            wings: None,
            wave: None,
            head: Some(motion),
            held: vec!["camera still".into()],
            unknown: vec!["uncalibrated".into()],
            next: Vec::new(),
            flight: None,
            tracks,
        };

        let html = render_html(&measured, None, "data:video/mp4;base64,");
        assert!(html.contains("\"kind\":\"head\""));
        assert!(html.contains("\"max_gape_px\":20.0"));
        assert!(html.contains("\"max_gape_deg\":90.0"));
        assert!(html.contains("\"max_pull_speed_px_s\":300.0"));
        assert!(html.contains("\"mean_pull_speed_px_s\":300.0"));
        assert!(html.contains("\"valid_frames\":2"));
        assert!(html.contains("\"total_frames\":2"));
        assert!(html.contains("all.kind === \"head\" && h"));
        assert!(html.contains("else if (all.kind !== \"head\")"));
        assert!(html.contains("else if (h)"));
        assert!(html.contains("Jaw gape, head angle, and pull speed"));
    }
}
