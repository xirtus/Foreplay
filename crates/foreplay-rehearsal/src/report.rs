// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The report: one page to open in a browser, one table for other programs.

use crate::measure::{Card, TIPS, globals};
use crate::rights::Right;
use bevy_math::{Quat, Vec3};
use foreplay_motion::skeleton::{Clip, Globals, Skeleton};
use std::fmt::Write;

#[derive(Clone, Debug)]
pub struct Row {
    /// Folder inside the one that was given, and the move's name.
    pub group: String,
    pub name: String,
    pub right: Right,
    pub off: f32,
    pub clip: Clip,
    pub card: Card,
}

const BONES: [(&str, &str); 16] = [
    ("Hips", "Chest"), ("Chest", "Neck1"), ("Neck1", "Head"), ("Head", "HeadEnd"),
    ("LeftShoulder", "LeftArm"), ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"), ("LeftHand", "LeftHandEnd"),
    ("LeftLeg", "LeftShin"), ("LeftShin", "LeftFoot"), ("LeftFoot", "LeftToeBase"), ("Hips", "LeftLeg"),
    ("Chest", "LeftShoulder"), ("Neck1", "LeftShoulder"), ("LeftToeBase", "LeftToeEnd"), ("Hips", "Hips"),
];

pub fn plain(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Three moments of a move as a drawing, left side warm, right side cool.
fn picture(sk: &Skeleton, r: &Row) -> String {
    let gl = globals(sk, &r.clip);
    if gl.is_empty() {
        return String::from("<svg viewBox='0 0 330 120'></svg>");
    }
    let j = |n: &str| sk.names.iter().position(|m| m == n).unwrap();
    let mut s = String::from("<svg viewBox='0 0 330 120'>");
    for (k, i) in r.card.keys.iter().enumerate() {
        let g: &Globals = &gl[*i];
        // From the front and a little to the side of where it began.
        let f = gl[0].rot[0] * Vec3::Z;
        let turn = Quat::from_rotation_y(0.7 - f.x.atan2(f.z));
        let mid = (g.pos[j("Head")] + (g.pos[j("LeftFoot")] + g.pos[j("RightFoot")]) * 0.5) * 0.5;
        let at = |p: Vec3| { let q = turn * (p - mid); (55.0 + 110.0 * k as f32 + q.x * 52.0, 60.0 - q.y * 52.0) };
        for (a, b) in BONES {
            for side in ["Right", "Left"] {
                if side == "Right" && !a.starts_with("Left") && !b.starts_with("Left") { continue }
                let (a, b) = (a.replace("Left", side), b.replace("Left", side));
                let ((x1, y1), (x2, y2)) = (at(g.pos[j(&a)]), at(g.pos[j(&b)]));
                let c = if !b.starts_with(side) { "#ccc" } else if side == "Left" { "#ff8a3d" } else { "#35c2ff" };
                let _ = write!(s, "<path d='M{x1:.1} {y1:.1}L{x2:.1} {y2:.1}' stroke='{c}'/>");
            }
        }
    }
    s + "</svg>"
}

const TOP: &str = "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Rehearsal report</title><style>
body{font:15px/1.45 system-ui;background:#15161a;color:#e8e8ea;margin:0 auto;padding:24px;max-width:1500px}h1{font-size:26px}h2{margin:34px 0 8px;font-size:19px}
table{border-collapse:collapse}td,th{padding:3px 14px 3px 0;text-align:left;font-variant-numeric:tabular-nums}th{color:#9a9ca6;font-weight:500}
.moves{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}.move{background:#1e2026;border-radius:10px;padding:10px 12px}
svg{width:100%;background:#0f1013;border-radius:6px}path{stroke-width:3.2;stroke-linecap:round}small{color:#a5a7b1;display:block}b{font-weight:600}</style>";

pub fn page(title: &str, sk: &Skeleton, rows: &[Row], notes: &[String]) -> String {
    let mut o = format!("{TOP}<h1>{}</h1>", plain(title));
    for n in notes { let _ = write!(o, "<p>{}</p>", plain(n)); }
    let mut groups: Vec<&str> = rows.iter().map(|r| r.group.as_str()).collect();
    groups.dedup();
    o += "<h2>What is missing in our own moves</h2><table><tr><th>Folder<th>Moves<th>Seconds<th>Poses we already come near<th>Moves we lack most";
    let mut sums: Vec<(f32, String)> = groups.iter().map(|g| {
        let v: Vec<&Row> = rows.iter().filter(|r| r.group == *g).collect();
        let secs: f32 = v.iter().map(|r| r.card.seconds).sum();
        let near = v.iter().map(|r| r.card.covered * r.card.seconds).sum::<f32>() / secs.max(0.01);
        let mut far = v.clone();
        far.sort_by(|a, b| a.card.covered.total_cmp(&b.card.covered));
        let far: Vec<String> = far.iter().filter(|r| r.card.covered < 0.5).take(6).map(|r| plain(&r.name)).collect();
        (near, format!("<tr><td>{}<td>{}<td>{secs:.0}<td>{:.0} %<td>{}", plain(g), v.len(), near * 100.0, far.join(", ")))
    }).collect();
    sums.sort_by(|a, b| a.0.total_cmp(&b.0));
    sums.iter().for_each(|s| o += &s.1);
    o += "</table>";
    for g in groups {
        let _ = write!(o, "<h2>{}</h2><div class=moves>", plain(g));
        for r in rows.iter().filter(|r| r.group == g) {
            let c = &r.card;
            let fast = (0..5).max_by(|a, b| c.tips[*a].0.total_cmp(&c.tips[*b].0)).unwrap();
            let beat = c.beat.map_or(String::new(), |b| format!(", repeats every {:.2} s", b.0));
            let _ = write!(o, "<div class=move>{}<b>{}</b><small>{:.1} s{beat}, moves {:.1} m/s, fastest {} {:.1} m/s at {:.0} %</small><small>feet standing {:.0} % and {:.0} %, trunk leans {:.0}°, near ours {:.0} %{}</small></div>",
                picture(sk, r), plain(&r.name), c.seconds, c.speed, TIPS[fast], c.tips[fast].0, c.tips[fast].1 * 100.0, c.planted[0] * 100.0, c.planted[1] * 100.0, c.lean, c.covered * 100.0, if r.right == Right::Study { ", measured only" } else { "" });
        }
        o += "</div>";
    }
    o
}

pub fn table(rows: &[Row]) -> String {
    let mut o = String::from("folder\tmove\tright\tseconds\tbeat_s\tspeed_m_s\trise_m_s\thips_low\thips_mid\thips_high\tlean_deg\tleft_hand_m_s\tright_hand_m_s\tleft_foot_m_s\tright_foot_m_s\thead_m_s\tleft_planted\tright_planted\tstrain\tstrained_joint\tnear_ours\tfit_off_cm\n");
    for r in rows {
        let c = &r.card;
        let _ = writeln!(o, "{}\t{}\t{:?}\t{:.2}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{}\t{:.2}\t{:.2}\t{:.2}\t{}\t{:.2}\t{:.1}", r.group, r.name.replace('\t', " "), r.right, c.seconds, c.beat.map_or(String::new(), |b| format!("{:.2}", b.0)), c.speed, c.rise, c.hips[0], c.hips[1], c.hips[2], c.lean,
            c.tips.map(|t| format!("{:.1}", t.0)).join("\t"), c.planted[0], c.planted[1], c.strain.0, c.strain.1, c.covered, r.off * 100.0);
    }
    o
}
