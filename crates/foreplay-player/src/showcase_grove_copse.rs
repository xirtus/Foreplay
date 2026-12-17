// SPDX-License-Identifier: MPL-2.0
//! Course-only maritime pine and fir. Within a whorl, branches share a
//! leader but not their elevation, heading, or droop. The reduced assembly
//! keeps the same vertical zones and replaces side twigs with longer sprays.
use super::*;

pub(super) fn maritime(f: &mut Faces, r: &mut Seed, p: Vec3, h: f32, pine: bool, fine: bool) {
    let wind = vec3(0.78, 0., -0.63);
    let bend = wind
        * h
        * if pine {
            r.range(0.085, 0.158)
        } else {
            r.range(0.03, 0.053)
        };
    let axis = trunk::<6>(f, r, p, h, bend, fine);
    let phase = r.angle();
    let leaf = LEAF | if pine { 0x627f4b } else { 0x41694f };
    let bark = WOOD | 0x936542;
    let n = if fine { 38 } else { 16 };
    for i in 0..n {
        let t = (i as f32 + r.range(0.05, 0.92)) / n as f32;
        let theta = phase + GOLDEN * i as f32 + r.range(-0.33, 0.33);
        let radial = radial(theta);
        let side = UP.cross(radial);
        let dir = radial + wind * if pine { 0.25 } else { 0.075 };
        let len = h
            * r.range(0.78, 1.16)
            * if pine {
                0.224 - 0.137 * t * t
            } else {
                0.21 - 0.155 * t
            };
        let root = axis(if pine {
            0.33 + 0.56 * t
        } else {
            0.18 + 0.73 * t
        });
        let rise = if pine {
            (0.064 + 0.055 * t) * h
        } else {
            len * (0.58 * t - 0.29)
        };
        let curve = r.range(-0.17, 0.18);
        let branch = |u: f32| {
            root + len * u * (dir + side * curve * u) + UP * u * (rise - len * 0.41 * (1. - u))
        };
        let tip = branch(1.);
        let tone = tint(leaf, (0.72 + t * 0.38) * r.range(0.83, 1.22));
        if fine {
            let elbow = branch(0.52);
            stem::<3>(f, root, elbow, h * 0.009, h * 0.005, bark);
            stem::<3>(f, elbow, tip, h * 0.0058, h * 0.0019, bark);
            // Alternating secondary shoots. Their signed twist moves the
            // silhouettes out of the plane even looking straight down.
            for j in 0..6 {
                let sign = if j % 2 == 0 { -1. } else { 1. };
                let u = (j as f32 + r.range(0.65, 1.12)) * 0.135;
                let spread = len * (0.56 - 0.16 * u) + h * 0.018;
                let lift = r.range(-0.66, 0.32) + if pine { 0.37 } else { 0.13 };
                let shoot =
                    (dir * r.range(0.46, 0.91) + side * sign * (0.96 - 0.33 * u) + UP * lift)
                        * spread;
                let cross =
                    (UP * r.range(0.41, 0.75) + side * r.range(-0.53, 0.53) - dir * lift) * spread;
                spray(
                    f,
                    branch(u) - shoot * 0.07,
                    shoot,
                    cross,
                    tint(tone, r.range(0.77, 1.28)),
                    true,
                );
            }
            let leader = tip - elbow;
            spray(
                f,
                elbow,
                leader * 1.55,
                side * (0.41 * len + 0.01 * h),
                tint(tone, 1.16),
                true,
            );
        } else {
            stem::<3>(f, root, tip, h * 0.009, h * 0.003, bark);
            let w = 0.64 * len + 0.019 * h;
            spray(f, root, (tip - root) * 1.29, side * w, tone, true);
            spray(
                f,
                root,
                (tip - root) * 1.14,
                (UP * 0.75 + side * curve) * w,
                tint(tone, 1.12),
                true,
            );
        }
    }
    for k in 0..6 {
        let dir = radial(phase + GOLDEN * k as f32);
        spray(
            f,
            axis(0.82),
            h * (dir * 0.072 + UP * r.range(0.15, 0.26)),
            UP.cross(dir) * h * 0.087,
            tint(leaf, r.range(1.02, 1.23)),
            true,
        );
    }
}

// Thin plantings appear in pockets, not as a second carpet. World-space
// coordinates come from terrain::offset, never reconstructed from the camera.
use foreplay_player::showcase::terrain;

fn herb(f: &mut Faces, r: &mut Seed, p: Vec3, h: f32, tone: u32, spike: bool) {
    let a = r.angle();
    let d = radial(a);
    let wind = vec3(0.15, 0., -0.09);
    let stalk = UP + d * 0.14 + wind;
    let end = p + stalk * h;
    let hue = tint(LEAF | 0x688647, r.range(0.88, 1.24));
    if spike {
        stem::<3>(f, p, end, h * 0.019, h * 0.008, hue);
        for i in 0..7 {
            let t = i as f32 / 7.;
            let axis = radial(a + i as f32 * GOLDEN);
            let q = end - stalk * (h * (1. - t) * 0.32);
            let w = (0.061 - 0.038 * t) * h;
            let side = UP.cross(axis) * w;
            let lip = q + axis * w * 1.91 + UP * (0.109 * h);
            let col = tint(tone, 0.78 + 0.44 * t);
            f([q, lip - side, lip + side], col);
            f([q, lip, lip + 0.64 * side + UP * w], tint(col, 1.11));
        }
    }
    for j in 0..6 {
        let axis = radial(a + j as f32 * GOLDEN);
        let side = UP.cross(axis) * h * r.range(0.018, 0.042);
        let tip = p + (axis * r.range(0.22, 0.68) + UP * r.range(0.34, 0.82) + wind) * h;
        let knee = p.lerp(tip, 0.52) + UP * h * 0.22;
        f([p, knee - side, knee + side], tint(hue, 0.74));
        f([knee - side, knee + side, tip], tint(hue, 1.08));
    }
}

fn sites(game: Game, mut plot: impl FnMut(Vec3, f32, u32, u32)) {
    let mut r = Seed(0x639C_291F);
    let count = match game {
        Game::Adventure => 112,
        Game::Driving => 156,
        Game::Skating => 180,
        Game::Flying => 234,
        Game::Hyper => return,
    };
    for i in 0..count {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let (x, z, size, hue) = match game {
            Game::Adventure => (
                sign * r.range(3.45, 6.95),
                r.range(-16.5, 11.5),
                0.34,
                [0xd98a85, 0xfff3bd, 0x9c89ca],
            ),
            Game::Driving => (
                sign * r.range(13.67, 15.1),
                r.range(-140., 12.),
                0.58,
                [0xb2b7dc, 0xf6df8b, 0xe59f99],
            ),
            Game::Skating => (
                sign * r.range(6.38, 7.34),
                r.range(-53., 4.),
                0.31,
                [0xb08bd6, 0xebadd6, 0xf5df9d],
            ),
            Game::Flying => (
                5. + sign * r.range(13., 36.),
                r.range(-508., 6.),
                1.02,
                [0xe3d8b5, 0xb594eb, 0xb7b47d],
            ),
            Game::Hyper => unreachable!(),
        };
        let color = FLOWER | hue[i % 3];
        let span = if game == Game::Flying {
            2.9
        } else {
            size * 1.4
        };
        for j in 0..if game == Game::Flying { 10 } else { 6 } {
            let dr = r.offset(span);
            let (x, z) = (x + dr.x, z + dr.z * 1.47);
            let valid = match game {
                Game::Adventure => (3.17..7.75).contains(&x.abs()) && z > -17.4,
                Game::Driving => (13.57..15.73).contains(&x.abs()),
                Game::Skating => (6.36..7.42).contains(&x.abs()) && (x - 10.1).hypot(z + 31.) > 3.1,
                Game::Flying => {
                    ((x - 5.).abs() > 11. && (-369. ..-84.).contains(&z))
                        || (z <= -374.
                            && (x - 12.).abs() > 17.
                            && !((-23. ..-5.).contains(&x) && (-422. ..-392.).contains(&z)))
                        || (z >= -80.
                            && x.abs() > 12.
                            && !((-24. ..-11.).contains(&x) && z < -48.)
                            && (x - 20.).hypot(z + 30.) > 7.)
                }
                Game::Hyper => false,
            };
            if !valid {
                continue;
            }
            let y = terrain::offset(game, x, z);
            let normal = terrain::normal(game, x, z);
            if y < -0.93 || normal.y < 0.81 {
                continue;
            }
            let h = size * r.range(0.56, 1.35) * (0.83 + normal.z * 0.22);
            plot(vec3(x, y, z), h, color, r.0 ^ j);
        }
    }
}

/// Windbreaks lie beyond the paved terminal zones and below the skyline.
pub(crate) fn margins(game: Game, mut face: impl FnMut([Vec3; 3], u32)) {
    sites(game, |p, h, tone, seed| {
        let mut r = Seed(seed);
        herb(
            &mut face,
            &mut r,
            p - UP * (h * 0.066),
            h,
            tone,
            seed % 4 == 0,
        );
    });
    if !matches!(game, Game::Flying | Game::Driving) {
        return;
    }
    let mut r = Seed(0xB231AC85);
    let flight = game == Game::Flying;
    for i in 0..if flight { 67 } else { 19 } {
        let (x, z) = if flight {
            let side = if i % 2 == 0 { 1. } else { -1. };
            let z = r.range(-507., -390.);
            let x = 12. + r.range(20., 28.) * side;
            if side < 0. && (-427. ..-386.).contains(&z) {
                continue;
            }
            (x, z)
        } else {
            (r.range(-13., 13.), r.range(-155., -148.))
        };
        let y = terrain::offset(game, x, z);
        if y < -0.66 || terrain::normal(game, x, z).y < 0.88 {
            continue;
        }
        let h = if flight {
            r.range(3., 7.)
        } else {
            r.range(2.2, 4.9)
        };
        maritime(&mut face, &mut r, vec3(x, y, z), h, i % 5 < 2, false);
    }
}

#[test]
fn beds_stay_at_grade_and_clear_pavement() {
    for game in [Game::Adventure, Game::Driving, Game::Skating, Game::Flying] {
        let mut n = 0;
        sites(game, |p, _, _, _| {
            assert_eq!(p.y, terrain::offset(game, p.x, p.z));
            assert!(terrain::normal(game, p.x, p.z).y >= 0.81);
            n += 1;
        });
        assert!(n > 125, "{game:?} {n}");
        let mut tris = 0;
        margins(game, |[a, b, c], _| {
            tris += 1;
            assert!((b - a).cross(c - a).length_squared() > 1e-16);
            for p in [a, b, c] {
                assert!(p.is_finite() && p.y > -1.45);
                assert!(
                    match game {
                        Game::Adventure => p.x.abs() > 2.5,
                        Game::Driving => p.x.abs() > 12. || p.z < -143.,
                        Game::Skating => p.x.abs() > 6.,
                        Game::Flying =>
                            (p.x.abs() > 9. || p.z < -72.)
                                && ((p.x - 12.).abs() > 13. || p.z > -380.),
                        _ => false,
                    },
                    "{game:?} {p:?}"
                );
            }
        });
        eprintln!("{game:?} {n} margin plants {tris} triangles");
        assert!(tris < 48000);
    }
}

pub(super) fn shelf(tris: &[[Vec3; 3]], p: Vec3) -> Option<Vec3> {
    let area = |a: Vec3, b: Vec3| a.x * b.z - a.z * b.x;
    let mut y = f32::NEG_INFINITY;
    for &[a, b, c] in tris {
        let det = area(b - a, c - a);
        if det.abs() < 1e-7 {
            continue;
        }
        let u = area(p - a, c - a) / det;
        let v = area(b - a, p - a) / det;
        if u >= 0. && v >= 0. && u + v <= 1. {
            y = y.max(a.y + u * (b.y - a.y) + v * (c.y - a.y));
        }
    }
    y.is_finite().then_some(p.with_y(y))
}

pub(super) fn rock_roses(
    f: &mut Faces,
    tris: &[[Vec3; 3]],
    p: Vec3,
    a: f32,
    radius: f32,
    near: bool,
) {
    let mut r = Seed(0xcae65417 ^ a.to_bits());
    for i in 0..if near { 16 } else { 7 } {
        let dir = radial(a + GOLDEN * i as f32);
        let candidate = p + dir * radius * r.range(0.31, 0.81);
        if let Some(root) = shelf(tris, candidate).filter(|q| q.y > -0.76) {
            let h = r.range(0.26, 0.53);
            herb(
                f,
                &mut r,
                root - UP * 0.032,
                h,
                FLOWER | 0xec99b2,
                i % 4 == 0,
            );
        }
    }
}

#[test]
fn skerry_height_uses_highest_triangle_and_ignores_vertical_walls() {
    let top = [Vec3::ZERO, Vec3::X, Vec3::Z + UP];
    let ground = top.map(|q| q - Vec3::Y);
    let side = [Vec3::X, UP, Vec3::ZERO];
    let p = vec3(0.25, 9., 0.5);
    assert_eq!(shelf(&[side, top, ground], p), Some(p.with_y(0.5)));
    assert_eq!(shelf(&[top], Vec3::ONE), None);
}
