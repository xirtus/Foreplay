// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! `rushes FILM` opens the window. The rest does the same without one.

use foreplay_rushes::film::{Film, Picture, sheet};
use foreplay_rushes::marks::Marks;
use foreplay_rushes::{report, run};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[cfg(feature = "app")]
mod window;

const HELP: &str = "Rushes: from a video of an animal to its measured motion.

  rushes [FILM]                open it, click the points, press Follow
  rushes run MARKS.json [OUT]  the same from saved marks, without a window
  rushes look FILM [OUT.png]   a sheet of small pictures, and where shots change
  rushes frame FILM N [OUT.png] [X Y SIDE]
                               one picture with a grid in pixels, to read marks from;
                               X Y SIDE is the part to enlarge

Pictures are counted from 0. The guide is docs/RUSHES.md.";

fn main() -> ExitCode {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = all.iter().map(String::as_str).collect();
    let went = match words[..] {
        ["run", marks] => measure(Path::new(marks), &Path::new(marks).with_extension("")),
        ["run", marks, out] => measure(Path::new(marks), Path::new(out)),
        ["look", film] => look(film, "sheet.png"),
        ["look", film, out] => look(film, out),
        ["frame", film, n] => frame(film, n, "frame.png", None),
        ["frame", film, n, out] => frame(film, n, out, None),
        ["frame", film, n, out, x, y, side] => frame(film, n, out, Some([x, y, side])),
        [] if cfg!(feature = "app") => window(None),
        [path] if !path.starts_with('-') && path != "help" => window(Some(Path::new(path))),
        _ => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
    };
    match went {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rushes: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(feature = "app")]
fn window(path: Option<&Path>) -> Result<(), String> {
    window::open(path)
}

#[cfg(not(feature = "app"))]
fn window(_: Option<&Path>) -> Result<(), String> {
    Err("this one was built without its window: add `--features app`".into())
}

fn tell(what: &str, part: f32) {
    eprint!("\r{what}: {:.0}%   ", 100.0 * part);
    let _ = std::io::stderr().flush();
}

fn summary_line(all: &foreplay_rushes::measure::Measured) -> String {
    if let Some(h) = &all.head {
        format!(
            "feeding head: {}/{} valid frames, max gape {:.1} px ({:.1}°), pull speed peak {:.1}, mean {:.1} px/s",
            h.valid_frames,
            h.total_frames,
            h.max_gape_px,
            h.max_gape_deg,
            h.max_pull_speed_px_s,
            h.mean_pull_speed_px_s
        )
    } else if all.kind == foreplay_rushes::marks::Kind::Head {
        "feeding head: no head motion measured".into()
    } else {
        format!("{:.1} pictures in a beat", all.beat)
    }
}

fn measure(path: &Path, out: &Path) -> Result<(), String> {
    let marks = Marks::load(path)?;
    let film = Film::open(&marks.film)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let all = run(&film, &marks, &out.join("followed.json"), &tell)?;
    eprintln!();
    println!("{}", summary_line(&all));
    if all.head.is_none() && !all.beats.is_empty() {
        println!("  every whole beat: {:.1?}", all.beats);
    }
    if let Some(w) = &all.wings {
        for j in &w.joints {
            println!(
                "  {:<22} {:>8.2} mean, ±{:.2} {}",
                j.name, j.line.terms[0], j.line.off, j.unit
            );
        }
        println!(
            "  down {:.0}% of the beat, {:.0}° ±{:.0} from top to bottom, pointing {:.0}° ±{:.0}, strain {:.2}",
            100.0 * w.down,
            w.range,
            w.range_off,
            w.heading,
            w.turned,
            w.strain
        );
    }
    for s in all.wave.iter().flat_map(|w| &w.stations) {
        println!(
            "  {:<8} swing {:.3} ±{:.3} body lengths, {:.3} ±{:.3} of a beat ahead of the tail",
            s.name, s.swing, s.swing_off, -s.late, s.late_off
        );
    }
    if let Some(w) = &all.wave {
        for p in &w.pieces {
            println!(
                "  {:<14} at {:.2} points {:.1}° up, {:.1}° down, ±{:.1}, {:.3} ±{:.3} of a beat ahead of the tail",
                p.name, p.at, p.up, -p.down, p.off, -p.late, p.late_off
            );
        }
        println!(
            "  turned out of the picture by {:.0}°, {:.0}°, {:.0}° ±{:.0}; lengths off by {:.1}% of the body; bend {:?}",
            w.slant[0],
            w.slant[1],
            w.slant[2],
            w.slant_off,
            100.0 * w.miss,
            w.bend
        );
    }
    for (n, spot) in &all.next {
        println!("  worth marking next: picture {n}, {spot}");
    }
    println!("{}", report::write(&film, &marks, &all, out)?.display());
    Ok(())
}

fn look(path: &str, out: &str) -> Result<(), String> {
    let film = Film::open(Path::new(path))?;
    println!(
        "{} pictures of {} by {}, {:.3} a second",
        film.frames, film.wide, film.high, film.rate
    );
    println!("shots begin at {:?}", film.cuts()?);
    let step = film.frames.div_ceil(48);
    let mut small: Vec<(usize, Picture)> = Vec::new();
    film.each(0, film.frames - 1, |n, p| {
        if n % step == 0 {
            small.push((n, p.shrunk(320)));
        }
    })?;
    sheet(&small, 6).save(Path::new(out))?;
    println!("{out}: every {step}. picture");
    Ok(())
}

fn frame(path: &str, n: &str, out: &str, part: Option<[&str; 3]>) -> Result<(), String> {
    let number = |s: &str| {
        s.parse::<usize>()
            .map_err(|_| format!("\"{s}\" is no number"))
    };
    let film = Film::open(Path::new(path))?;
    let n = number(n)?;
    let [left, top, side] = match part {
        Some([x, y, s]) => [number(x)?, number(y)?, number(s)?.max(8)],
        None => [0, 0, film.wide.max(film.high)],
    };
    let mut shown = Picture::default();
    film.each(n, n, |_, p| {
        let square = foreplay_rushes::film::Square {
            left: left as f32,
            top: top as f32,
            side: side as f32,
        };
        shown = Picture {
            wide: 1400,
            high: 1400,
            rgb: p.cut(square, 1400),
        };
    })?;
    let k = 1400.0 / side as f32;
    let step = [10, 20, 50, 100, 200, 500]
        .into_iter()
        .find(|s| side / s <= 14)
        .unwrap_or(1000);
    let first = |from: usize| from.next_multiple_of(step);
    for x in (first(left)..left + side).step_by(step) {
        let at = (x - left) as f32 * k;
        shown.line([at, 0.0], [at, 1400.0], 0.4, [255, 255, 255]);
        shown.number(x, [at + 3.0, 3.0], 3.0, [255, 230, 0]);
    }
    for y in (first(top)..top + side).step_by(step) {
        let at = (y - top) as f32 * k;
        shown.line([0.0, at], [1400.0, at], 0.4, [255, 255, 255]);
        shown.number(y, [3.0, at + 3.0], 3.0, [255, 230, 0]);
    }
    shown.save(&PathBuf::from(out))
}

#[cfg(test)]
mod tests {
    use super::summary_line;
    use foreplay_rushes::head::HeadMotion;
    use foreplay_rushes::marks::Kind;
    use foreplay_rushes::measure::Measured;

    fn sample(kind: Kind, head: Option<HeadMotion>) -> Measured {
        Measured {
            animal: "test".into(),
            film: "clip.mp4".into(),
            kind,
            from: 0,
            to: 10,
            rate: 30.0,
            slower: None,
            marked: 3,
            beat: 12.5,
            beats: Vec::new(),
            a_second: None,
            wings: None,
            wave: None,
            head,
            held: Vec::new(),
            unknown: Vec::new(),
            next: Vec::new(),
            flight: None,
            tracks: Vec::new(),
        }
    }

    #[test]
    fn summary_line_reports_head_stats_without_beats() {
        let head = HeadMotion {
            frames: Vec::new(),
            max_gape_px: 42.3,
            max_gape_deg: 28.7,
            max_pull_speed_px_s: 155.4,
            mean_pull_speed_px_s: 61.2,
            valid_frames: 8,
            total_frames: 10,
        };
        let line = summary_line(&sample(Kind::Head, Some(head)));
        assert!(!line.contains("pictures in a beat"), "got: {line}");
        assert!(line.contains("8/10"), "got: {line}");
        assert!(line.contains("42.3 px"), "got: {line}");
        assert!(line.contains("28.7°"), "got: {line}");
        assert!(line.contains("155.4"), "got: {line}");
        assert!(line.contains("61.2"), "got: {line}");

        let empty_head = summary_line(&sample(Kind::Head, None));
        assert!(
            !empty_head.contains("pictures in a beat"),
            "got: {empty_head}"
        );
    }

    #[test]
    fn summary_line_keeps_beat_for_periodic_kinds() {
        let line = summary_line(&sample(Kind::Bird, None));
        assert_eq!(line, "12.5 pictures in a beat");
    }
}
