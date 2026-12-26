//! The coat of the snowshoe hare, summer, winter and the weeks between, from
//! photographs. Measures are millimetres of the living animal.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::hare::{MM, PUPIL, SKULL};
use crate::plan::{Bone, bone};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

const BLACK: Vec3 = vec3(0.020, 0.016, 0.014);
const SNOW: Vec3 = vec3(0.76, 0.74, 0.70);

impl Skin {
    /// How much of the white coat is through at a place that turns at `when`,
    /// 0 first and 1 last.
    fn moulted(&self, q: Vec3, when: f32, white: f32) -> f32 {
        let patch = noise(q * 11.0, self.seed + 21) * 0.22 + noise(q * 37.0, self.seed + 22) * 0.10;
        let when = (when + patch).clamp(0.06, 0.94);
        smooth(when - 0.06, when + 0.06, white)
    }

    pub(crate) fn hare_at(&self, p: &Place, n: Vec3, white: f32, bones: &[Bone]) -> Spot {
        let at = p.q / MM;
        // Every hair is banded: straw behind a black tip. In the mass they
        // stand in short streaks that lie along the coat.
        let streak = noise(p.q * vec3(95.0, 62.0, 34.0), self.seed + 3) * 0.6
            + noise(p.q * vec3(190.0, 130.0, 80.0), self.seed + 5) * 0.4;
        let [pale, dark] = [smooth(0.05, 0.55, streak), smooth(-0.05, -0.55, streak)];
        let brown = vec3(0.190, 0.142, 0.092).lerp(vec3(0.205, 0.134, 0.074), self.tint);
        let rust = vec3(0.262, 0.158, 0.080);
        let straw = vec3(0.420, 0.315, 0.190);
        let mut c = brown * (1.0 + p.mottle);
        let mut grizzle;
        let mut hair = 15.0;
        // The back turns last, the feet first.
        let mut when = 0.45 + 0.40 * smooth(95.0, 175.0, at.y);
        if p.on == bone::HEAD {
            let m = SKULL.mm(p.q);
            let out = m.x.abs();
            let m = vec3(out, m.y, m.z);
            // The bare bit between the nostrils.
            let leather = m.z > 1.0 && (7.5..14.5).contains(&m.y) && out < 1.1 + 0.20 * (m.y - 7.5);
            if leather {
                return Spot {
                    colour: vec3(0.150, 0.072, 0.058) * (1.0 + 1.5 * p.mottle),
                    hair: 0.0,
                    rough: 0.42,
                };
            }
            hair = 1.8 + 4.4 * smooth(-12.0, -48.0, m.z);
            // Longer over the cheeks and the throat, until it runs into the neck.
            hair += 7.0 * smooth(-46.0, -78.0, m.z) * smooth(36.0, 12.0, m.y);
            hair += 3.0 * smooth(4.0, -10.0, m.y) * smooth(-8.0, -30.0, m.z);
            c = c.lerp(rust, 0.55);
            grizzle = 0.75;
            // Greyer on the cheek behind and under the eye.
            let cheek = smooth(-32.0, -50.0, m.z) * smooth(22.0, 8.0, m.y);
            blend(&mut c, vec3(0.235, 0.180, 0.118), cheek * 0.75);
            // Dark along the crown, and a dusky saddle over the nose.
            let crown = smooth(17.0, 5.0, out) * smooth(34.0, 42.0, m.y);
            blend(&mut c, brown * 0.45, crown * 0.60);
            let saddle = smooth(8.0, 3.0, out + p.w * 2.0)
                * smooth(-15.0, -3.0, m.z)
                * smooth(11.0, 16.0, m.y);
            blend(&mut c, BLACK * 2.4, saddle * 0.62);
            // A pale ring round the black rim of the eye, widest above and behind.
            let d = m - PUPIL;
            let far = vec3(d.x * 0.5, d.y, d.z).length();
            let wide = 11.8 + 1.8 * smooth(-3.0, 6.0, d.y - 0.6 * d.z);
            let ring = smooth(wide + 2.6, wide - 0.4, far + p.w);
            blend(&mut c, vec3(0.500, 0.350, 0.205), ring * 0.86);
            grizzle *= 1.0 - 0.85 * ring;
            hair -= (hair - 1.4) * smooth(wide + 6.0, 9.0, far) * 0.88;
            // Buff nose sides, white lips and chin.
            blend(
                &mut c,
                straw * 1.05,
                smooth(-20.0, -6.0, m.z) * smooth(12.0, 6.0, m.y) * 0.45,
            );
            let lip = smooth(-13.0, -3.0, m.z)
                * smooth(9.0, 5.0, m.y + p.w * 2.0)
                * smooth(12.0, 7.0, out);
            let chin = smooth(-3.0, -10.0, m.y + p.w * 3.0)
                * smooth(-62.0, -40.0, m.z)
                * smooth(15.0, 9.0, out);
            let pale = lip.max(chin);
            blend(&mut c, SNOW * 0.92, pale * 0.90);
            grizzle *= 1.0 - pale;
            // The cleft of the lip.
            blend(
                &mut c,
                vec3(0.10, 0.05, 0.042),
                smooth(0.75, 0.25, out) * smooth(-4.0, 0.0, m.z) * smooth(8.5, 7.0, m.y),
            );
            when =
                0.30 + 0.45 * smooth(20.0, 44.0, m.y) - 0.2 * pale + 0.15 * smooth(10.0, 3.0, out);
        } else if p.on == bone::TAIL {
            // Dusky above and white below.
            let along = self.tail_way(p, bones);
            hair = 17.0 + 5.0 * smooth(0.0, 0.05, along);
            blend(&mut c, BLACK * 2.0, 0.65);
            let below = smooth(0.25, -0.30, n.y - 0.35 * n.z);
            blend(&mut c, SNOW * 0.9, below);
            grizzle = 1.0 - below;
            when = 0.35;
        } else if p.on >= bone::LEGS {
            let hind = at.z < 0.0;
            let low = smooth(60.0, 28.0, at.y);
            let inside = smooth(0.0, 0.7, -n.x * p.q.x.signum());
            blend(&mut c, rust * 0.95, 0.35 + 0.45 * low);
            blend(
                &mut c,
                SNOW * 0.85,
                inside * smooth(16.0, 40.0, at.y) * 0.75,
            );
            grizzle = 1.0 - 0.75 * low.max(inside);
            hair = 23.0 - 15.0 * smooth(80.0, 26.0, at.y);
            // The soles are brushes. Buff to white above.
            let foot = smooth(26.0, 14.0, at.y);
            blend(
                &mut c,
                if hind {
                    vec3(0.440, 0.345, 0.235)
                } else {
                    straw * 1.05
                },
                foot * (0.75 + 0.5 * p.w),
            );
            blend(
                &mut c,
                vec3(0.30, 0.235, 0.155),
                smooth(-0.3, -0.7, n.y) * foot,
            );
            hair += foot * if hind { 3.0 } else { 0.5 };
            // The thigh is paler than the back over it.
            if hind {
                blend(
                    &mut c,
                    vec3(0.270, 0.200, 0.128),
                    smooth(125.0, 95.0, at.y) * (1.0 - low) * 0.45,
                );
            }
            when = 0.08 + 0.42 * smooth(15.0, 90.0, at.y);
        } else {
            // Blackish along the spine, buff down the flank, white below.
            let line = smooth(26.0, 6.0, at.x.abs() + p.w * 8.0) * smooth(112.0, 140.0, at.y);
            blend(&mut c, BLACK * 2.6, line * 0.55);
            let flank = smooth(112.0, 72.0, at.y + p.w * 14.0);
            blend(&mut c, vec3(0.290, 0.200, 0.118), flank * 0.65);
            grizzle = 1.0 - 0.45 * flank;
            let under =
                smooth(-0.15, -0.95, n.y + p.w * 0.45) * smooth(98.0, 66.0, at.y + p.w * 10.0);
            blend(&mut c, SNOW * 0.92, under);
            grizzle *= 1.0 - under;
            // Cinnamon on the breast and in the nape, which the ears shade.
            let breast = smooth(38.0, 74.0, at.z) * (1.0 - under);
            blend(&mut c, rust, breast * 0.70);
            // As deep as the skin lies under the outline of the photographs.
            hair = 27.0 - 7.0 * smooth(40.0, 80.0, at.z);
        }
        blend(&mut c, straw, pale * 0.55 * grizzle);
        blend(&mut c, BLACK, dark * 0.62 * grizzle);
        let turned = self.moulted(p.q, when, white);
        blend(&mut c, SNOW * (1.0 + 0.35 * p.mottle), turned);
        Spot {
            colour: c,
            hair: (hair + turned * (0.18 * hair + 1.2 * smooth(26.0, 14.0, at.y))) * MM,
            rough: 0.66,
        }
    }

    /// Brown behind with a black tip and a white hem along the back edge; thin
    /// skin inside, pink where the light comes through, black round its rim.
    pub(crate) fn hare_ear(&self, across: f32, up: f32, inside: bool, white: f32) -> Spot {
        let edge = across.abs();
        // The half in front is furred brown, the other pale.
        let back = smooth(0.15, -0.35, across);
        let tip = smooth(0.80, 0.93, up);
        let (mut c, mut hair, bare);
        if inside {
            c = vec3(0.500, 0.365, 0.280).lerp(vec3(0.410, 0.315, 0.235), up);
            // Down that thickens towards both edges.
            hair = 1.1 + 1.6 * smooth(0.20, 0.85, edge);
            bare = true;
            // Long pale hair from the front edge over the opening, low down.
            let fringe = smooth(-0.15, 0.95, across) * smooth(0.98, 0.35, up);
            blend(&mut c, vec3(0.44, 0.35, 0.25), fringe);
            hair += 7.0 * fringe * fringe;
            let rim = smooth(0.74, 0.88, edge) * smooth(0.10, 0.35, up);
            blend(
                &mut c,
                BLACK * 1.5,
                rim * (1.0 - fringe) * (0.55 + 0.45 * back),
            );
            blend(&mut c, BLACK * 1.5, smooth(0.86, 0.95, up));
        } else {
            c = vec3(0.165, 0.112, 0.066).lerp(vec3(0.110, 0.084, 0.060), up);
            blend(&mut c, vec3(0.33, 0.26, 0.18), back * 0.45 * (1.0 - up));
            hair = 3.0;
            bare = false;
        }
        let turned = smooth(0.12, 0.30, white - 0.25 * (1.0 - up)) * if bare { 0.55 } else { 1.0 };
        blend(&mut c, SNOW, turned);
        if !inside {
            blend(&mut c, BLACK, tip * 0.92);
        }
        // The white hem, seen from both sides.
        let hem = smooth(0.93, 0.99, edge) * back * smooth(0.08, 0.25, up);
        blend(&mut c, SNOW * 0.95, hem);
        hair += 1.4 * hem;
        Spot {
            colour: c,
            hair: hair * MM * self.size,
            rough: 0.62,
        }
    }
}
