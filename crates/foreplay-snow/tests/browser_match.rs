// SPDX-License-Identifier: MPL-2.0
//! The native core against the browser version's, bit for bit. `browser_match.txt` was printed by
//! `browser_match.mjs` running the page's own WebAssembly; this plays the same session.
use foreplay_snow::{Detail, Snow, v3, volume::Blob};

fn fold(h: u32, x: f32) -> u32 {
    (h ^ x.to_bits()).wrapping_mul(16777619)
}
const SEED: u32 = 2166136261;

struct Play {
    s: Snow,
    log: String,
}
impl Play {
    fn run(&mut self, n: usize) {
        for _ in 0..n {
            self.s.step(1.0 / 60.0);
        }
    }
    fn state(&mut self, act: &str) {
        let s = &mut self.s;
        let mut h = SEED;
        for t in 0..4096 {
            s.f.pack_tile(t);
            h = s.f.staging.iter().fold(h, |h, x| fold(h, *x));
        }
        let mut m = SEED;
        for b in &s.b {
            for p in &b.p {
                m = [p.x.x, p.x.y, p.x.z, b.dx * 0.5, p.v.x, p.v.y, p.v.z, p.dens]
                    .iter()
                    .fold(m, |h, x| fold(h, *x));
            }
        }
        let l = s.ledger();
        let kg = [
            l.total,
            l.total - l.drift,
            l.ground,
            l.loose,
            l.flowing,
            l.built,
            l.held,
            s.f.lost,
        ]
        .map(|x| format!("{:x}", (x as f32).to_bits()))
        .join(" ");
        let mist = s.d.g.iter().filter(|g| g.mist).count();
        self.log += &format!(
            "{act} ground {h:x} flow {} {m:x} loose {} {} {mist} kg {kg}\n",
            s.flowing(),
            s.d.l.len(),
            s.d.g.len() - mist
        );
    }
}

#[test]
fn native_snow_matches_the_browser_bit_for_bit() {
    let mut p = Play {
        s: Snow::new(Detail::BROWSER),
        log: String::new(),
    };
    let one = [0.0, 0.0, 0.0, 1.0];
    p.s.reset(-3.0);
    p.state("fresh");
    for i in 0..12 {
        p.s.stamp_foot(
            (-3.0 + i as f64 * 0.35) as f32,
            (6.0 + (i % 2) as f64 * 0.2) as f32,
            1.4,
            0.31,
            0.115,
            45.0,
            i,
        );
    }
    p.run(10);
    p.state("walk");
    let y = p.s.f.surf(2.0, 5.0);
    let up = |d: f64| (y as f64 + d) as f32;
    let b = p.s.mpm_wake(v3(2.0, y, 5.0), 0.028);
    p.s.mpm_scoop(
        b,
        v3(2.0, y, 5.0),
        v3(0.16, 0.12, 0.14),
        0.3,
        v3(0.4, 2.2, -0.3),
    );
    p.run(12);
    p.state("scoop");
    p.s.cap(
        v3(1.9, up(0.05), 5.0),
        v3(2.1, up(0.05), 5.0),
        0.05,
        v3(0.2, 0.9, 0.0),
        0.6,
    );
    p.run(6);
    p.s.caps.clear();
    let kg = p.s.mpm_take(v3(2.0, up(0.1), 5.0), 0.14, 0.5);
    let ball = &mut p.s.balls[0];
    ball.clear(0.006);
    ball.add(
        &Blob {
            c: v3(0.0, 0.0, 0.0),
            r: v3(0.042, 0.036, 0.04),
            q: one,
            rough: 0.8,
            facets: 0.3,
            seed: 3.0,
        },
        0.014,
        kg,
    );
    ball.add(
        &Blob {
            c: v3(0.02, 0.012, 0.0),
            r: v3(0.034, 0.028, 0.03),
            q: [0.1, 0.2, 0.0, 0.97],
            rough: 0.7,
            facets: 0.3,
            seed: 5.0,
        },
        0.014,
        0.05,
    );
    for k in 0..8 {
        ball.pat(
            v3(
                (1.0 - k as f64 * 0.25) as f32,
                0.3,
                (k as f64 * 0.2 - 0.7) as f32,
            ),
            0.6,
            0.2,
        );
    }
    p.s.ball_mesh(0, None);
    let v = &p.s.balls[0].mesh.v;
    p.log += &format!(
        "ball {:x} {}\n",
        v.iter().fold(SEED, |h, x| fold(h, *x)),
        v.len() / 8
    );
    p.run(1);
    p.state("pack");
    let kg = p.s.ball_take(0);
    p.s.burst(
        v3(0.0, up(1.4), 5.0),
        v3(6.0, -2.0, 1.0),
        kg,
        0.05,
        1.5,
        380.0,
        v3(-1.0, 0.0, 0.0),
    );
    p.run(8);
    p.state("burst");
    let y = p.s.f.surf(-1.5, 2.0) as f64;
    for j in 0..4 {
        for i in 0..5 {
            let c = v3(
                (i as f64 * 0.24 - 2.0) as f32,
                (y + j as f64 * 0.2) as f32,
                2.0,
            );
            p.s.world_add(
                &Blob {
                    c,
                    r: v3(0.2, 0.17, 0.17),
                    q: one,
                    rough: 0.3,
                    facets: 0.0,
                    seed: (i + j * 7) as f32,
                },
                0.08,
                None,
            );
        }
    }
    p.s.world_blast(
        v3(-1.5, (y + 0.4) as f32, 2.1),
        0.16,
        v3(0.0, 0.0, -9.0),
        v3(0.0, 0.0, 1.0),
    );
    p.run(30);
    p.state("wall");
    let y = p.s.f.surf(1.0, 3.0) as f64;
    p.s.plough(
        (1.0, 3.0),
        (1.1, 3.05),
        0.2,
        (y - 0.1) as f32,
        0.5,
        0.3,
        1.0,
        1.0 / 60.0,
    );
    p.s.f.apply_contact(&foreplay_ground::GroundContact {
        flat: 0.7,
        ..foreplay_ground::GroundContact::paw([0.0, 3.0], 0.0, 0.2, 60.0)
    });
    p.s.f
        .deposit(-1.0, 7.0, 5.0, 0.1, 0.1, 0.0, 200.0, 1.0, 0.5);
    p.run(60);
    p.state("settle");
    for (a, b) in p.log.lines().zip(include_str!("browser_match.txt").lines()) {
        assert_eq!(a, b, "native, then browser");
    }
}
