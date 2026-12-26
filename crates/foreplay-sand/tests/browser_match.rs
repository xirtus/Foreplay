// SPDX-License-Identifier: MPL-2.0
//! The same beach, bit for bit, as the browser version: every number of ground, sea, loose sand, flowing
//! sand, walls and lump in hand, after waves, steps, a scoop, building, dripping, digging and a tide.
//! `browser_match.txt` was recorded from the page's own WebAssembly by `browser_match.mjs`.
//!
//! Walls and the lump in hand use the lumps and balls shared with the snow (foreplay-lattice), which
//! are faster and round differently in the last bits. For those, and for anything walls fall onto
//! later, the check is that every amount (cells inside, volume, mass) stays within 0.1 % of the
//! browser's at every stage: `browser_amounts.txt`, taken from the native port while it still
//! matched the page bit for bit.
use foreplay_sand::{Shore, v3};

struct Hash(u32);
impl Hash {
    fn bits(&mut self, i: impl Iterator<Item = u32>) {
        for b in i {
            self.0 = (self.0 ^ b).wrapping_mul(16777619);
        }
    }
    fn f(&mut self, a: &[f32]) {
        self.bits(a.iter().map(|x| x.to_bits()));
    }
}
fn part(f: impl FnOnce(&mut Hash)) -> String {
    let mut h = Hash(2166136261);
    f(&mut h);
    format!("{:08x}", h.0)
}
/// Cells inside, volume and mass of what is built and what is in hand, and the ground's mass.
fn amounts(s: &mut Shore) -> Vec<f64> {
    let inside = |w: &foreplay_sand::volume::World| {
        w.bricks
            .iter()
            .map(|b| b.phi.iter().filter(|p| **p < 0.0).count())
            .sum::<usize>() as f64
    };
    let ball = &s.balls[0];
    vec![
        inside(&s.w),
        inside(&s.dw),
        s.w.volume() as f64,
        s.dw.volume() as f64,
        ball.phi.iter().filter(|p| **p < 0.0).count() as f64,
        ball.volume() as f64,
        ball.mass as f64,
        // ground taken away or added since the start, not the whole beach
        s.f.mass() - FRESH.with(|f| *f.get_or_init(|| s.f.mass())),
        s.total() - FRESH_TOTAL.with(|f| *f.get_or_init(|| s.total())),
    ]
}
fn say(s: &mut Shore, out: &mut Vec<String>, name: &str) {
    AMOUNTS.with(|a| a.borrow_mut().push((name.to_string(), amounts(s))));
    let mut l = vec![name.to_string()];
    l.push(part(|h| (0..4096).for_each(|t| h.f(s.pack_tile(t)))));
    s.sea_export();
    l.push(part(|h| {
        h.f(&s.sea.out_a);
        h.f(&s.sea.out_b);
    }));
    l.push(part(|h| {
        for a in [&s.d.out_g, &s.d.out_w, &s.d.out_m] {
            h.f(a);
        }
        s.d.out_l.iter().for_each(|a| h.f(a));
    }));
    l.push(part(|h| {
        h.f(&s.mp);
        for k in 0..2 {
            if s.mpm_skin(k) > 0 {
                h.f(&s.skin[k].mesh.v);
                h.bits(s.skin[k].mesh.i.iter().copied());
            }
        }
    }));
    l.push(part(|h| {
        for k in 0..2 {
            while s.world_mesh(k) >= 0 {
                h.f(&s.world(k).mesh.v);
                h.bits(s.world(k).mesh.i.iter().copied());
            }
        }
    }));
    l.push(part(|h| {
        s.ball_mesh(0, 0.0);
        h.f(&s.balls[0].mesh.v);
        h.bits(s.balls[0].mesh.i.iter().copied());
    }));
    out.push(l.join(" "));
}
thread_local! {
    static FRESH: std::cell::OnceCell<f64> = const { std::cell::OnceCell::new() };
    static FRESH_TOTAL: std::cell::OnceCell<f64> = const { std::cell::OnceCell::new() };
    static AMOUNTS: std::cell::RefCell<Vec<(String, Vec<f64>)>> = const { std::cell::RefCell::new(vec![]) };
}
fn go(s: &mut Shore, n: usize) {
    for _ in 0..n {
        s.frame(1.0 / 60.0, 4);
    }
}

#[test]
fn same_beach_as_the_browser() {
    let mut o = vec![];
    let mut s = Box::new(Shore::new());
    let s = &mut *s;
    s.reset();
    s.f.as_in_browser = true;
    s.d.as_in_browser = true;
    say(s, &mut o, "fresh");
    s.sea_run(3.0);
    go(s, 60);
    say(s, &mut o, "waves");
    for i in 0..8 {
        // the page computes in 64 bits and hands over 32
        let (x, z) = (
            (-1.0 + i as f64 * 0.3) as f32,
            (1.5 - i as f64 * 0.3) as f32,
        );
        s.stamp_foot(
            x,
            z,
            0.7,
            0.26,
            if i & 1 == 1 { 1.0 } else { -1.0 },
            80.0,
            i,
        );
        s.load_foot(x, z, 0.7, 0.26, 1.0);
        go(s, 6);
    }
    say(s, &mut o, "steps");
    let up = |y: f32, d: f64| (y as f64 + d) as f32;
    {
        let (x, z) = (1.0, 1.5);
        let y = s.surf(x, z);
        let b = s.mpm_wake(x, y, z, 0.024);
        let c = up(y, -0.03);
        s.cap(0.95, c, z, 1.05, c, z, 0.02, 0.0, 0.5, 0.5, 0.02);
        s.mpm_scoop(
            b,
            x,
            up(y, -0.02),
            z,
            0.064,
            0.056,
            0.054,
            0.3,
            0.2,
            0.6,
            0.3,
        );
        go(s, 12);
        say(s, &mut o, "dig");
        s.caps_clear();
        let (kg, _) = s.mpm_take(v3(x, y, z), 0.08, 0.3);
        s.ball_clear(0, 0.0042);
        s.blob(
            0.0, 0.0, 0.0, 0.04, 0.036, 0.038, 0.0, 0.0, 0.0, 1.0, 0.4, 0.1, 3.0,
        );
        s.ball_add(0, 0.01, kg);
        s.ball_pat(0, 0.0, 1.0, 0.0, 0.5, 0.35);
        s.ball_grip(0, -0.03, 0.02, 0.02, 0.03, 0.02, 0.02, 0.008);
        s.ball_scale(0, 1.1);
        go(s, 30);
    }
    say(s, &mut o, "hand");
    let (a, b) = (s.surf(-1.0, 2.0), s.surf(-0.6, 2.0));
    s.solid(
        0,
        -1.0,
        up(a, -0.02),
        2.0,
        0.4,
        0.085,
        0.068,
        0.19,
        6.0,
        0.0022,
        11.0,
    );
    s.world_solid(0.010, -1.0, 0.45);
    s.solid(
        1,
        -0.6,
        up(b, -0.09),
        2.0,
        0.0,
        0.3,
        0.032,
        0.2,
        0.0,
        0.003,
        5.0,
    );
    s.world_solid(0.010, -1.0, 0.45);
    s.solid(
        2,
        -0.6,
        up(b, -0.005),
        2.0,
        0.0,
        0.038,
        0.1,
        0.088,
        0.0,
        0.0,
        1.0,
    );
    s.world_cut(0.004);
    s.world_ball(0, -1.0, up(a, 0.2), 2.0, 0.0, 0.0, 0.0, 1.0, 0.03, 0.5);
    say(s, &mut o, "walls");
    s.ledger_source(0.3);
    for i in 0..70 {
        let y = up(s.surf(-2.0, 2.2), 0.5);
        s.splat((-2.0 + (i % 3) as f64 * 0.003) as f32, y, 2.2, 0.004);
    }
    say(s, &mut o, "drips");
    let y = up(s.surf(-2.6, 1.0), 0.4);
    s.burst(
        -2.6, y, 1.0, 1.0, 0.5, 0.0, 0.4, 0.05, 0.8, 0.5, 0.0, 1.0, 0.0,
    );
    s.splash(-2.6, 0.4, -1.0, 0.3, 1.0, 0.0, 0.05, 0.8, 60, 6);
    s.sea_pour(0.0, 2.6, 0.004);
    let y = up(s.surf(0.4, 1.9), -0.1);
    s.carve_quad(0.4, 1.9, 0.2, 0.1, 0.06, y, 0.006);
    go(s, 40);
    say(s, &mut o, "spade");
    s.sea_set(0.34, 1.0, 1.0, 1);
    go(s, 200);
    say(s, &mut o, "tide");
    go(s, 400);
    say(s, &mut o, "ruin");
    let want: Vec<&str> = include_str!("browser_match.txt").lines().collect();
    println!("       ground   sea      loose    flowing  walls    in hand");
    for (a, b) in o.iter().zip(&want) {
        println!("rust {a}\npage {b}");
    }
    // bit for bit: ground, sea, loose and flowing sand, until fallen walls reach them
    let cols = |l: &str, n: usize| l.split(' ').take(n).collect::<Vec<_>>().join(" ");
    for (a, b) in o.iter().zip(&want) {
        let n = if a.starts_with("ruin") { 1 } else { 5 };
        assert_eq!(cols(a, n), cols(b, n));
    }
    assert_eq!(o.len(), want.len());
    // within 0.1 %: walls, the lump in hand, and everything at the end
    let got = AMOUNTS.with(|a| a.borrow().clone());
    if std::env::var("SAND_WRITE_AMOUNTS").is_ok() {
        let t: String = got
            .iter()
            .map(|(n, v)| {
                format!(
                    "{n} {}\n",
                    v.iter()
                        .map(|x| format!("{x:.9e}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                )
            })
            .collect();
        std::fs::write(
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/browser_amounts.txt"),
            t,
        )
        .unwrap();
        return;
    }
    let want: Vec<(&str, Vec<f64>)> = include_str!("browser_amounts.txt")
        .lines()
        .map(|l| {
            let mut w = l.split(' ');
            (w.next().unwrap(), w.map(|x| x.parse().unwrap()).collect())
        })
        .collect();
    let names = [
        "walls in",
        "drips in",
        "walls m3",
        "drips m3",
        "hand in",
        "hand m3",
        "hand kg",
        "ground moved kg",
        "books kg",
    ];
    for ((stage, a), (s2, b)) in got.iter().zip(&want) {
        assert_eq!(stage, s2);
        for i in 0..names.len() {
            // 0.1 %, and a gram where the browser's own number is near nothing
            let tol = 1e-3 * b[i].abs() + if i >= 6 { 1e-3 } else { 1e-12 };
            println!(
                "{stage:6} {:9} native {:.6e} browser {:.6e}",
                names[i], a[i], b[i]
            );
            assert!(
                (a[i] - b[i]).abs() <= tol,
                "{stage} {}: native {} browser {}",
                names[i],
                a[i],
                b[i]
            );
        }
    }
}
