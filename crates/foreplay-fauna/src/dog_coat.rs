//! Coats of the coyote and the first fox. The face is painted by places on the
//! skull, in its millimetres: out, up and ahead of the front teeth.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone};
use crate::wild_coat::{BARE, Place, blend};
use bevy_math::{Vec2, Vec3, vec2, vec3};

pub(crate) const BLACK: Vec3 = vec3(0.022, 0.018, 0.016);

/// How far `m` is from the way through `line`, by its height and place ahead.
pub(crate) fn beside(m: Vec3, from: Vec2, to: Vec2) -> f32 {
    let (q, way) = (vec2(m.z, m.y), to - from);
    let t = ((q - from).dot(way) / way.length_squared()).clamp(0.0, 1.0);
    q.distance(from + way * t)
}

impl Skin {
    /// Black tips of the guard hairs lie in clumps that run down the flank.
    pub(crate) fn tips(&self, q: Vec3) -> f32 {
        let t = noise(q * vec3(30.0, 13.0, 40.0), self.seed + 3) * 0.6
            + noise(q * vec3(70.0, 34.0, 95.0), self.seed + 5) * 0.4;
        smooth(-0.45, 0.55, t)
    }

    /// Pepper and salt in small tufts, -1 to 1.
    pub(crate) fn pepper(&self, q: Vec3) -> f32 {
        noise(q * vec3(300.0, 300.0, 170.0), self.seed + 11)
    }

    /// 1 on the crown, where the head goes over into the neck.
    pub(crate) fn crown(m: Vec3) -> f32 {
        smooth(-340.0, -235.0, m.z) * smooth(70.0, 100.0, m.y)
    }

    /// How long the fur of a dog's face is, but for its lips and nose.
    pub(crate) fn face_hair(&self, p: &Place, m: Vec3) -> f32 {
        self.face_fur(p, m, Self::wolf_lip(m), Self::lip_line(m.z))
    }

    /// The same round lips whose edge is so far off and so broad, at that height.
    pub(crate) fn face_fur(&self, p: &Place, m: Vec3, lip: (f32, f32), line: f32) -> f32 {
        let side = smooth(0.8, 0.1, p.brow);
        let mut hair = 0.0064 - 0.0034 * smooth(-52.0, -14.0, m.z)
            + 0.005 * smooth(-104.0, -160.0, m.z)
            + (0.006 + 0.020 * side) * smooth(-175.0, -255.0, m.z);
        hair += 0.006 * smooth(0.2, -0.3, p.brow) * smooth(-114.0, -170.0, m.z);
        hair += 0.022
            * smooth(-168.0, -205.0, m.z)
            * smooth(50.0, 10.0, m.y).max(smooth(62.0, 88.0, m.x) * smooth(120.0, 90.0, m.y));
        hair += 0.004 * smooth(-172.0, -205.0, m.z) * smooth(60.0, 80.0, m.y);
        // Short round the eyes and along the lips, so that both show.
        let eye = m.distance(vec3(38.0, 66.0, -134.0));
        hair *= 0.55 + 0.45 * smooth(16.0, 34.0, eye);
        let (edge, wide) = lip;
        let (least, by) = if m.y > line {
            (0.50 - 0.35 * smooth(-32.0, -56.0, m.z), 3.0)
        } else {
            (0.25, 7.0)
        };
        hair * (least + (1.0 - least) * smooth(wide * 0.5, wide + by, edge))
    }

    /// The bare edge of the lips, and dots where the whiskers grow.
    pub(crate) fn lips(c: &mut Vec3, p: &Place, m: Vec3) {
        Self::lips_at(c, p, m, Self::wolf_lip(m));
    }

    pub(crate) fn lips_at(c: &mut Vec3, p: &Place, m: Vec3, (edge, wide): (f32, f32)) {
        let wide = wide * 0.85;
        blend(
            c,
            BLACK,
            smooth(wide + 1.4, wide - 1.4, edge + p.w * 2.6) * 0.92,
        );
        let (row, along) = ((m.y - 3.0) / 6.0, (-m.z - 27.0) / 7.5);
        let along = along + 0.5 * row.round();
        let id = row.round() * 7.3 + along.round() * 3.1;
        let off = vec2((id * 5.7).sin() * 1.6, (id * 9.1).sin() * 2.1);
        let dot = vec2((row - row.round()) * 6.0, (along - along.round()) * 7.5) - off;
        if (0.0..=2.0).contains(&row.round()) && (0.0..=5.0).contains(&along.round()) {
            let dark = 0.38 + 0.22 * (id * 2.3).sin();
            blend(c, BLACK, smooth(2.2, 0.6, dot.length()) * dark);
        }
    }

    /// Tawny grey under long black tips, rust on muzzle, ears and legs, pale
    /// below.
    pub(crate) fn coyote_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let m = crate::coyote::SKULL.mm(p.q);
        let bare = Self::dog_nose(p, m, 0.84);
        if let Some(nose) = (p.on == bone::HEAD && bare > 0.0).then(|| Self::leather(p)) {
            return nose;
        }
        let m = vec3(m.x.abs(), m.y, m.z);
        let grey = vec3(0.360, 0.300, 0.225).lerp(vec3(0.300, 0.265, 0.220), self.tint);
        let cream = vec3(0.68, 0.61, 0.51);
        let rust = vec3(0.330, 0.165, 0.070).lerp(vec3(0.270, 0.160, 0.086), self.tint);
        let tips = self.tips(p.q);
        let mut c = grey * (1.0 + p.mottle);
        let mut hair = 0.033;
        let (up, z) = (p.q.y + p.w * 0.014, p.q.z);
        if p.on != bone::HEAD {
            blend(&mut c, cream, smooth(0.62, 0.47, up) * 0.75);
            // Cream behind the shoulder, a dark cape before it.
            let band = (-((z - 0.055 + 0.35 * (up - 0.62)) / 0.045).powi(2)).exp();
            blend(&mut c, cream, band * smooth(0.74, 0.64, up) * 0.35);
            let mut saddle = 0.85 * smooth(0.60, 0.80, up);
            if p.on == bone::NECK || p.on == bone::NAPE {
                saddle = 0.10 + 0.55 * smooth(0.35, -0.65, p.under);
                blend(&mut c, cream, smooth(-0.30, 0.35, p.under) * 0.95);
                // Rust behind the ears, down the side of the neck.
                let behind = smooth(0.36, 0.44, z) * smooth(0.25, -0.35, p.under);
                blend(&mut c, rust, behind * 0.60);
            }
            // The tips hang in ragged rows, one over the next.
            let torn = noise(p.q * vec3(26.0, 9.0, 26.0), self.seed + 17);
            let layer = (p.q.y * 95.0 + 25.0 * z + 2.8 * torn).sin() * 0.5 + 0.5;
            blend(
                &mut c,
                BLACK,
                saddle * (0.04 + 0.48 * tips + 0.46 * layer * layer),
            );
            blend(
                &mut c,
                BLACK,
                (1.0 - saddle) * tips * smooth(0.46, 0.60, up) * 0.22,
            );
            blend(&mut c, cream, smooth(0.47, 0.41, up) * 0.80);
            hair += 0.020 * smooth(-0.10, 0.25, z) * smooth(0.52, 0.66, p.q.y);
            let crown = Self::crown(m);
            blend(
                &mut c,
                grey.lerp(rust, 0.30) * (1.0 + p.mottle),
                crown * 0.8,
            );
            hair += (0.020 - hair) * crown;
        }
        if p.on >= bone::LEGS {
            let front = smooth(-0.01, 0.03, z - bones[p.on].head.z / self.size);
            let leg = cream.lerp(rust, 0.18 + 0.42 * front) * (1.0 + p.mottle);
            blend(&mut c, leg, smooth(0.50, 0.36, p.q.y));
            hair = 0.032 - 0.022 * smooth(0.46, 0.26, p.q.y);
        }
        if p.on == bone::TAIL {
            let t = self.tail_way(p, bones);
            c = grey.lerp(cream, 0.25) * (1.0 + p.mottle);
            blend(&mut c, rust, smooth(0.2, 0.7, t) * 0.25);
            blend(
                &mut c,
                BLACK,
                0.45 * tips + smooth(0.78, 0.90, t + p.w * 0.03),
            );
            hair = 0.056;
        }
        if p.on == bone::HEAD {
            let pepper = self.pepper(p.q);
            let w = p.w * 5.0;
            c = grey.lerp(cream, 0.18) * (1.0 + p.mottle);
            // White along the lips, under the cheek and down the throat.
            let line = 27.0 - 4.0 * smooth(-20.0, -50.0, m.z) + 5.0 * smooth(-50.0, -90.0, m.z)
                - 34.0 * smooth(-120.0, -190.0, m.z);
            let low = smooth(line + 9.0, line - 9.0, m.y + w);
            // Rust over the whole bridge, going out on the forehead.
            let far = smooth(-150.0, -112.0, m.z);
            let bridge = far * smooth(46.0, 28.0, m.x + 0.12 * (m.z + 60.0) + w);
            let dust = rust.lerp(grey, 0.30 * smooth(-40.0, -110.0, m.z));
            blend(&mut c, dust * (1.0 + 0.9 * p.mottle), bridge * 0.88);
            // Between eye and ear the brow is warm too.
            let crown = smooth(-160.0, -205.0, m.z) * smooth(82.0, 100.0, m.y);
            blend(&mut c, rust.lerp(grey, 0.35), crown * 0.65);
            // A pale ring round the eye, broadest above its inner half and below.
            let (z, y) = (m.z + 135.0, m.y - 66.0);
            let ring = vec2(z / 24.0, (y + 1.0) / 17.0).length();
            let ring = smooth(1.35, 0.70, ring + p.w * 0.25);
            blend(&mut c, cream.lerp(rust, 0.66), ring * 0.78);
            // A dusky stroke from the inner corner down along the bridge.
            let tear = beside(m, vec2(-114.0, 57.0), vec2(-88.0, 47.0));
            blend(
                &mut c,
                rust.lerp(BLACK, 0.55),
                smooth(7.0, 1.5, tear + w * 0.3) * 0.50,
            );
            blend(&mut c, cream * 1.05, low * 0.92);
            // Grey under the eye runs down the cheek and ends in a darker edge.
            let cheek = vec2((m.z + 152.0) / 34.0, (m.y - 30.0) / 30.0).length();
            blend(
                &mut c,
                grey.lerp(BLACK, 0.30),
                smooth(1.3, 0.5, cheek + p.w * 0.3) * 0.55,
            );
            let salt = smooth(-70.0, -118.0, m.z) * (1.0 - 0.75 * low) * (1.0 - 0.6 * ring);
            blend(&mut c, BLACK, smooth(0.0, 0.50, pepper) * 0.55 * salt);
            blend(&mut c, cream, smooth(-0.05, -0.55, pepper) * 0.42 * salt);
            Self::lips(&mut c, p, m);
            hair = self.face_hair(p, m) * (0.35 + 0.65 * smooth(0.0, -5.0, bare));
            blend(&mut c, BARE * 0.45, smooth(-2.4, 0.0, bare) * 0.75);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    /// The first fox, left as it is: orange with a white throat and tail tip, black stockings and ears.
    pub(crate) fn fox_cartoon_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let m = crate::fox_cartoon::SKULL.mm(p.q);
        let bare = Self::dog_nose(p, m, 0.80);
        if let Some(nose) = (p.on == bone::HEAD && bare > 0.0).then(|| Self::leather(p)) {
            return nose;
        }
        let m = vec3(m.x.abs(), m.y, m.z);
        let red = vec3(0.440, 0.215, 0.100).lerp(vec3(0.375, 0.185, 0.090), self.tint);
        let gold = vec3(0.560, 0.360, 0.200);
        let white = vec3(0.70, 0.66, 0.60);
        let tips = self.tips(p.q);
        let mut c = red * (1.0 + p.mottle);
        let mut hair = 0.036;
        let (up, z) = (p.q.y + p.w * 0.014, p.q.z);
        if p.on != bone::HEAD {
            // Gold on the flank, frosted over rump and thigh.
            let flank = smooth(0.70, 0.56, up) * smooth(0.17, 0.08, z) * smooth(-0.26, -0.12, z);
            blend(&mut c, gold, flank * 0.80);
            let frost = smooth(0.10, -0.12, z) * smooth(0.50, 0.62, up);
            blend(&mut c, white, frost * (0.10 + 0.35 * tips));
            blend(&mut c, BLACK, frost * smooth(0.6, 0.1, tips) * 0.18);
            blend(&mut c, white, smooth(0.47, 0.42, up) * 0.55);
            if matches!(p.on, bone::NECK | bone::NAPE | bone::CHEST) {
                blend(
                    &mut c,
                    vec3(0.580, 0.340, 0.160),
                    smooth(0.20, 0.34, z) * 0.55,
                );
                // The white bib, from the throat down between the forelegs.
                let bib = smooth(0.28, 0.70, p.under + p.w * 0.12) * smooth(0.22, 0.32, z);
                blend(&mut c, white, bib * 0.96);
                hair += 0.012 * smooth(0.18, 0.36, z);
                hair += (0.020 - hair) * Self::crown(m);
            }
        }
        if p.on >= bone::LEGS {
            c = red * vec3(0.92, 0.85, 0.80) * (1.0 + p.mottle);
            // Black in front, rust left behind the hock and inside.
            let front = smooth(-0.045, 0.0, z - bones[p.on].tail.z / self.size);
            let front = front.max(smooth(0.14, 0.08, p.q.y));
            let sock = smooth(0.42, 0.24, p.q.y + p.w * 0.05);
            blend(&mut c, BLACK, sock * (0.55 + 0.45 * front) * 0.97);
            hair = 0.034 - 0.024 * smooth(0.46, 0.26, p.q.y);
        }
        if p.on == bone::TAIL {
            let t = self.tail_way(p, bones);
            c = red.lerp(gold, 0.25) * (1.0 + p.mottle);
            blend(&mut c, BLACK, tips * 0.38 * smooth(0.05, 0.35, t));
            blend(&mut c, white, smooth(0.76, 0.84, t + p.w * 0.04));
            hair = 0.075;
        }
        if p.on == bone::HEAD {
            let pepper = self.pepper(p.q);
            let w = p.w * 4.0;
            c = red * (1.0 + p.mottle);
            // Frosted between the brows and on the crown, brightest on the
            // bridge and before the ear.
            let top = smooth(-110.0, -150.0, m.z) * smooth(70.0, 84.0, m.y);
            blend(&mut c, gold, top * smooth(-0.1, -0.5, pepper) * 0.60);
            blend(&mut c, BLACK, top * smooth(0.1, 0.5, pepper) * 0.18);
            // Buff on the brows, the temples and the fringe of the cheeks, and
            // a deeper red beside the nose and round the eye.
            let brow = vec3(m.x - 40.0, (m.y - 96.0) * 1.3, (m.z + 150.0) * 0.8).length();
            blend(
                &mut c,
                gold.lerp(white, 0.25),
                smooth(26.0, 10.0, brow + w) * 0.45,
            );
            blend(
                &mut c,
                gold.lerp(white, 0.12),
                smooth(66.0, 100.0, m.x + 2.0 * w) * 0.62,
            );
            let side = beside(m, vec2(-128.0, 48.0), vec2(-60.0, 34.0));
            blend(
                &mut c,
                vec3(0.330, 0.125, 0.042),
                smooth(20.0, 6.0, side + w) * smooth(8.0, 18.0, m.x) * 0.55,
            );
            // White lips, chin and cheeks, with a fairly clean edge.
            let line = 13.0
                + 5.0 * smooth(-36.0, -12.0, m.z)
                + 9.0 * smooth(-30.0, -80.0, m.z)
                + 10.0 * smooth(-100.0, -165.0, m.z)
                - 12.0 * smooth(-190.0, -230.0, m.z);
            let low = smooth(line + 4.5, line - 4.5, m.y + w);
            // Brown along the ridge of the muzzle.
            let ridge = smooth(16.0, 5.0, m.x + w) * smooth(-112.0, -80.0, m.z);
            blend(&mut c, vec3(0.250, 0.135, 0.070), ridge * 0.40);
            // The dark stroke from the inner corner of the eye to the whiskers.
            let tear = beside(m, vec2(-110.0, 55.0), vec2(-66.0, 26.0));
            let tear = smooth(9.0, 2.0, tear + w * 0.5) * smooth(14.0, 20.0, m.x);
            blend(&mut c, vec3(0.105, 0.050, 0.026), tear * 0.55);
            // Paler round the eye.
            let ring = vec2((m.z + 135.0) / 23.0, (m.y - 66.0) / 16.0).length();
            blend(
                &mut c,
                gold,
                smooth(1.3, 0.7, ring + p.w * 0.25) * 0.55 * (1.0 - tear),
            );
            blend(&mut c, white, low * 0.96);
            Self::lips(&mut c, p, m);
            hair = self.face_hair(p, m) * (0.35 + 0.65 * smooth(0.0, -5.0, bare));
            blend(&mut c, BARE * 0.45, smooth(-2.4, 0.0, bare) * 0.75);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.64,
        }
    }
}
