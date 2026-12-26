//! The coat of the American red squirrel in summer and autumn, from
//! photographs. Measures are millimetres of the living animal.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone};
use crate::squirrel::{MM, PUPIL, SKULL};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

const BLACK: Vec3 = vec3(0.016, 0.014, 0.014);
const WHITE: Vec3 = vec3(0.72, 0.69, 0.63);
/// Hands, feet, forelegs and the edge of the ears.
const ORANGE: Vec3 = vec3(0.290, 0.138, 0.046);

impl Skin {
    pub(crate) fn squirrel_at(&self, p: &Place, n: Vec3, bones: &[Bone]) -> Spot {
        let at = p.q / MM;
        // Banded hair: ochre behind a black tip, in short streaks.
        let fine = p.q * if p.on == bone::HEAD { 1.7 } else { 1.0 };
        let streak = noise(fine * vec3(95.0, 62.0, 34.0), self.seed + 3) * 0.6
            + noise(fine * vec3(190.0, 130.0, 80.0), self.seed + 5) * 0.4;
        let [pale, dark] = [smooth(0.05, 0.55, streak), smooth(-0.05, -0.55, streak)];
        let olive = vec3(0.172, 0.108, 0.050).lerp(vec3(0.196, 0.104, 0.040), self.tint);
        let ochre = vec3(0.380, 0.235, 0.100);
        let mut c = olive * (1.0 + p.mottle);
        let mut grizzle;
        let mut hair = 8.0;
        if p.on == bone::HEAD {
            let m = SKULL.mm(p.q);
            let out = m.x.abs();
            let m = vec3(out, m.y, m.z);
            // The bare tip of the nose, dark, narrow on top.
            let half = 2.9 * smooth(13.2, 10.0, m.y) * smooth(4.4, 6.4, m.y);
            if m.z > 0.4 && out < half {
                return Spot {
                    colour: vec3(0.040, 0.024, 0.021) * (1.0 + 1.5 * p.mottle),
                    hair: 0.0,
                    rough: 0.40,
                };
            }
            hair = 1.1 + 2.3 * smooth(-7.0, -27.0, m.z);
            hair += 3.6 * smooth(-28.0, -48.0, m.z) * smooth(17.0, 4.0, m.y);
            hair += 1.5 * smooth(2.0, -7.0, m.y) * smooth(-6.0, -20.0, m.z);
            // Rusty over the snout, darker on the crown.
            blend(
                &mut c,
                vec3(0.262, 0.140, 0.050),
                smooth(-20.0, -6.0, m.z) * 0.50,
            );
            let crown = smooth(12.0, 4.0, out) * smooth(20.0, 25.0, m.y) * smooth(-9.0, -18.0, m.z);
            blend(&mut c, vec3(0.120, 0.058, 0.026), crown * 0.65);
            // A dark stripe down the bridge to the nose.
            let bridge =
                smooth(3.4, 1.4, out + p.w) * smooth(-14.0, -5.0, m.z) * smooth(8.0, 11.0, m.y);
            blend(&mut c, BLACK * 1.4, bridge * 0.92);
            // Grey on the cheek, which runs out into the white of the throat.
            let cheek = smooth(-17.0, -26.0, m.z + p.w * 2.0) * smooth(18.0, 10.0, m.y);
            blend(&mut c, vec3(0.225, 0.190, 0.145), cheek * 0.85);
            // Paler still under the eye, where it is seen from in front.
            let below = smooth(12.0, 5.0, m.y + p.w * 2.0) * smooth(7.0, 12.0, out);
            blend(&mut c, vec3(0.420, 0.370, 0.295), below * 0.70);
            // The ring round the eye: white, broken only at the front corner.
            let d = m - PUPIL;
            let far = vec3(d.x * 0.5, d.y * 1.06, d.z).length();
            let corner = smooth(3.2, 5.4, d.z) * smooth(2.6, 0.8, (d.y - 0.18 * d.z).abs());
            let ring = smooth(8.1, 7.1, far + 0.3 * p.w + 0.35 * corner);
            blend(&mut c, WHITE * 1.05, ring * 0.94);
            grizzle = 0.85 * (1.0 - ring);
            hair -= (hair - 0.8) * smooth(12.5, 7.5, far) * 0.95;
            // Buff sides of the nose, white lips and chin.
            let buff = smooth(-10.0, -3.5, m.z) * smooth(12.5, 8.5, m.y) * smooth(0.8, 2.2, out);
            blend(&mut c, vec3(0.560, 0.410, 0.245), buff * 0.85);
            let lip =
                smooth(7.6, 5.0, m.y + p.w) * smooth(-14.0, -5.0, m.z) * smooth(1.2, 3.0, out)
                    + smooth(5.0, 2.8, m.y + p.w) * smooth(-14.0, -5.0, m.z);
            let lip = lip.min(1.0);
            let chin = smooth(1.6, -3.4, m.y + p.w * 1.6 - 0.10 * m.z.min(0.0) - 5.0);
            let white = lip.max(chin);
            blend(&mut c, WHITE, white * 0.92);
            grizzle *= (1.0 - white) * (1.0 - 0.6 * buff);
            // Dark roots of the whiskers.
            let rows = smooth(0.55, 0.9, (m.y * 2.4).sin()) * smooth(0.4, 0.9, (m.z * 2.1).sin());
            let pad = smooth(-15.0, -12.0, m.z)
                * smooth(-3.0, -6.0, m.z)
                * smooth(9.5, 7.5, m.y)
                * smooth(2.0, 4.0, m.y);
            blend(&mut c, BLACK * 3.0, rows * pad * 0.55);
            blend(
                &mut c,
                vec3(0.11, 0.050, 0.040),
                smooth(0.50, 0.18, out) * smooth(-3.0, 0.0, m.z) * smooth(5.5, 4.4, m.y),
            );
        } else if p.on == bone::TAIL {
            // Rusty along the middle; the hair does the black and the frost.
            let along = self.tail_way(p, bones);
            hair = 9.0 + 18.0 * smooth(0.02, 0.22, along) - 1.5 * smooth(0.85, 1.0, along);
            blend(
                &mut c,
                vec3(0.250, 0.115, 0.040),
                0.85 * smooth(0.0, 0.12, along),
            );
            grizzle = 0.0;
        } else if p.on >= bone::LEGS {
            // Five bones in each foreleg.
            let hind = p.on >= bone::LEGS + 10;
            let low = smooth(34.0, 15.0, at.y);
            let inside = smooth(0.1, 0.8, -n.x * p.q.x.signum());
            // The whole foreleg is orange, the hind one only at its foot.
            blend(
                &mut c,
                ORANGE,
                if hind {
                    0.92 * smooth(20.0, 11.0, at.y)
                } else {
                    0.42 + 0.48 * smooth(56.0, 38.0, at.y)
                },
            );
            blend(&mut c, WHITE, inside * smooth(12.0, 24.0, at.y) * 0.85);
            grizzle = (1.0 - 0.85 * low) * (1.0 - inside) * if hind { 1.0 } else { 0.5 };
            hair = 11.0 - 9.0 * smooth(38.0, 11.0, at.y);
            // Bare dark skin under hands and feet, thin hair on the fingers.
            if at.y < 5.0 && n.y < -0.5 {
                return Spot {
                    colour: vec3(0.060, 0.040, 0.034),
                    hair: 0.0,
                    rough: 0.6,
                };
            }
            hair -= 1.3 * smooth(9.0, 4.0, at.y);
        } else {
            // Redder in a broad band down the back.
            let line = smooth(13.0, 4.0, at.x.abs() + p.w * 4.0) * smooth(56.0, 70.0, at.y);
            blend(&mut c, vec3(0.225, 0.092, 0.028), line * 0.70);
            // White below, with the black stripe of summer along its edge.
            let edge = at.y + p.w * 2.2 - 0.05 * at.z;
            let under = smooth(43.0, 38.5, edge) * smooth(0.45, -0.05, n.y);
            let stripe = smooth(53.0, 48.5, edge)
                * (1.0 - under)
                * smooth(30.0, 20.0, at.z)
                * smooth(-46.0, -26.0, at.z);
            blend(&mut c, BLACK * 1.4, stripe * 0.90);
            let breast = smooth(22.0, 36.0, at.z) * smooth(62.0, 50.0, at.y + p.w * 3.0);
            blend(
                &mut c,
                WHITE,
                under.max(breast * smooth(18.0, 11.0, at.x.abs())),
            );
            grizzle = (1.0 - under) * (1.0 - stripe) * (1.0 - breast);
            hair = 12.5 - 3.0 * smooth(20.0, 38.0, at.z);
        }
        blend(&mut c, ochre, pale * 0.55 * grizzle);
        blend(&mut c, BLACK, dark * 0.55 * grizzle);
        Spot {
            colour: c,
            hair: hair * MM,
            rough: 0.64,
        }
    }

    /// Orange behind and round the edge, thin and dusky inside, with a low
    /// tuft on the tip.
    pub(crate) fn squirrel_ear(&self, across: f32, up: f32, inside: bool) -> Spot {
        let rim = smooth(0.74, 0.94, across.abs()).max(smooth(0.86, 0.97, up));
        let mut c = if inside {
            vec3(0.300, 0.190, 0.135).lerp(vec3(0.225, 0.135, 0.090), up)
        } else {
            vec3(0.250, 0.115, 0.036)
        };
        blend(&mut c, ORANGE * 1.05, rim * 0.80);
        // Hair from the front edge closes the opening low down.
        let fringe = if inside {
            smooth(0.35, 0.80, across) * smooth(0.55, 0.20, up)
        } else {
            0.0
        };
        blend(&mut c, vec3(0.300, 0.205, 0.110), fringe);
        let tuft = smooth(0.80, 0.98, up);
        blend(&mut c, vec3(0.120, 0.052, 0.022), tuft * 0.5);
        let hair = if inside { 0.8 } else { 2.0 } + 3.0 * fringe + 1.0 * rim + 4.0 * tuft;
        Spot {
            colour: c,
            hair: hair * MM * self.size,
            rough: 0.62,
        }
    }
}
