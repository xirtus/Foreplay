//! A bat ray gliding over sand, wings on their way up. Its outline is measured
//! on photographs from above (iNaturalist, CC0). One unit is the width of its
//! disc; its head points along -x.

use crate::garibaldi::{noise, ripple};
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::leopard::{GRASS, SAND, bottom, ground};
use crate::macaw::tube;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::batray::{self, BALL, LOOK};
use foreplay_fauna::shape::{nets, slope};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const TAIL: u16 = 2;
const SPINE: u16 = 3;
const EYE: u16 = 7;

pub struct Batray {
    pub tris: Vec<Tri>,
}

impl Batray {
    /// `open` shows it without its skin: 1 to the muscles, 2 with its back
    /// opened to the organs and its left wing to the rods.
    pub fn new(cell: f32, open: u8, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        if open > 0 {
            crate::batray_inside::build(&mut tris, open == 2);
        } else {
            Self::skin(&mut tris, cell);
        }
        tube(
            &mut tris,
            SPINE,
            &batray::STING,
            |t| 0.0034 * (1.0 - t) + 0.0003,
            10,
            50,
        );
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let at = LOOK * vec3(1.0, 1.0, side);
            sheet(&mut tris, EYE + 16 * i as u16, 60, 40, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, d)
            });
        }
        bottom(&mut tris, rng);
        Self { tris }
    }

    fn skin(tris: &mut Vec<Tri>, cell: f32) {
        let far = |p: Vec3| batray::far(p, 1.0, 0.0026);
        let skin = nets(
            vec3(-0.02, -0.07, -0.52),
            vec3(0.72, 0.27, 0.52),
            cell,
            &far,
        );
        let own: Vec<Corner> = skin
            .p
            .iter()
            .map(|&p| {
                let n = slope(&far, p, cell * 0.8);
                let c = batray::hide(p, 1.0);
                corner(p, n, c)
            })
            .collect();
        for t in &skin.tris {
            tris.push(Tri {
                c: t.map(|i| own[i]),
                kind: SKIN,
            });
        }
        // The whip, twice as long as the body.
        let whip: Vec<Vec3> = (0..=24).map(|i| batray::whip(i, 24, 1.0)).collect();
        tube(tris, TAIL, &whip, batray::thick, 20, 500);
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through: Vec3::ZERO,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let net = 0.62 + 0.85 * ripple(c.p * 2.2) * smooth(-0.1, 0.8, c.n.y);
        match kind {
            SAND | GRASS => ground(kind, c, fine),
            BONE..=SOFT => {
                let mm = Corner {
                    p: c.p * 700.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &mm);
                make(colour, rough, gloss, n)
            }
            SKIN | TAIL => {
                let q = vec2(c.p.x + 0.5 * c.p.y, c.p.z + 0.86 * c.p.y) * 420.0;
                let near = smooth(0.0016, 0.0003, fine);
                let g = vec3(noise(q), noise(q + 9.0), noise(q + 23.0)) * (0.05 + 0.08 * near);
                let colour = if kind == TAIL {
                    vec3(0.042, 0.034, 0.025)
                } else {
                    c.colour
                };
                make(
                    colour * net * (1.0 + 0.10 * near * noise(q * 0.7)),
                    0.34,
                    0.045,
                    (c.n + g).normalize(),
                )
            }
            SPINE => make(vec3(0.42, 0.36, 0.28), 0.5, 0.03, c.n),
            _ => {
                let colour = batray::iris(c.colour);
                make(colour, 0.06, 0.040, c.n)
            }
        }
    }
}
