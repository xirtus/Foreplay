use foreplay_people::{Person, PersonRecipe};
fn main() {
    let env = |k: &str, d: f32| -> f32 {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let da: f32 = env("DA", 0.00993);
    let db: f32 = env("DB", 0.02308);
    let xw: f32 = env("XW", 0.030);
    let ya: f32 = 0.8371;
    let yb: f32 = 0.8578;
    let mut p = Person::new(&PersonRecipe::woman(12, 1.66, 60.0)).unwrap();
    let h = p.rest_height();
    let yp0 = p.pelvic.pubic_landmark()[0];
    let mut moved = 0;
    for v in p.body.rest_positions.iter_mut() {
        if v[2] < 0.04 || v[1] < ya - 0.004 || v[1] > yb + 0.006 {
            continue;
        }
        let u = ((v[1] - ya) / (yb - ya)).clamp(0.0, 1.0);
        let mut d = da + u * (db - da);
        if v[1] < ya {
            d *= ((v[1] - (ya - 0.004)) / 0.004).clamp(0.0, 1.0);
        }
        if v[1] > yb {
            d *= (1.0 - ((v[1] - yb) / 0.006)).clamp(0.0, 1.0);
        }
        let ax = v[0].abs();
        let wx = if ax < xw {
            0.5 * (1.0 + (std::f32::consts::PI * ax / xw).cos())
        } else {
            0.0
        };
        if wx * d > 0.0 {
            v[2] -= d * wx;
            moved += 1;
        }
    }
    eprintln!("moved {moved}; DA {da} DB {db} xw {xw}");
    p.rebuild_pelvic();
    let [yp, zp] = p.pelvic.pubic_landmark();
    eprintln!("h {h} yp {yp:.5} (was {yp0:.5}) zp {zp:.5}");
    let nx = 121usize;
    for (nm, t, tz) in [
        ("glans", -0.0007f32, 0.07038f32),
        ("introitus", -0.0019, 0.06889),
        ("fourchette", -0.0034, 0.06476),
    ] {
        let y = yp + t * h;
        let j = (0..161)
            .min_by(|&a, &b| {
                (p.pelvic.rest_positions[a * nx + 60][1] - y)
                    .abs()
                    .total_cmp(&(p.pelvic.rest_positions[b * nx + 60][1] - y).abs())
            })
            .unwrap();
        let q = p.pelvic.rest_positions[j * nx + 60];
        println!(
            "{nm:12} y {:.5} z {:.5} target {:.5} dz {:+.2}mm",
            q[1],
            q[2],
            tz,
            (q[2] - tz) * 1000.0
        );
    }
}
