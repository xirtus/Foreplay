// SPDX-License-Identifier: MPL-2.0
//! The same beach, bit for bit, as the browser version: every number of ground, sea, loose sand, flowing
//! sand, walls and lump in hand, after waves, steps, a scoop, building, dripping, digging and a tide.
//! `browser_match.txt` was recorded from the page's own WebAssembly by `browser_match.mjs`.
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
fn say(s: &mut Shore, out: &mut Vec<String>, name: &str) {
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
    assert_eq!(o, want);
}
