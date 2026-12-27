//! Writes the net of an animal as it grew, for `tools/slices.py` to cut:
//! `net OUT.bin [NAME] [cell]`. The number of corners, then for each its place,
//! normal, the way its hair lies, how long that is, its bone and its colour as
//! `f32`, then the triangles as `u32`. Its size is that of the plan's sheet.

use foreplay_fauna::Plan;
use std::io::Write;

fn main() -> std::io::Result<()> {
    let all: Vec<String> = std::env::args().collect();
    let plan = match all.get(2).map_or("wolf", String::as_str) {
        "lynx" => Plan::lynx(1),
        "bear" => Plan::bear(1),
        "deer" => Plan::deer(1),
        "horse" => Plan::horse(1),
        "camel" => Plan::camel(1),
        "mouse" => Plan::mouse(1),
        "rat" => Plan::rat(1),
        "raccoon" => Plan::raccoon(1),
        _ => Plan::wolf(1),
    };
    let cell = all.get(3).and_then(|c| c.parse().ok()).unwrap_or(0.0025);
    let body = plan.grow(cell);
    let k = plan.skin.size;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&all[1])?);
    out.write_all(&(body.vertices.len() as u32).to_le_bytes())?;
    for v in &body.vertices {
        let row = [v.pos / k, v.normal, v.grain]
            .map(|p| p.to_array())
            .concat();
        let more = [
            v.hair / k,
            f32::from(v.bones[0]),
            v.colour.x,
            v.colour.y,
            v.colour.z,
        ];
        for x in row.into_iter().chain(more) {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    for i in &body.indices {
        out.write_all(&i.to_le_bytes())?;
    }
    out.flush()
}
