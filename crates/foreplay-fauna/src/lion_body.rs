//! The bare bodies of lioness and lion: bones, and muscle on them, in real
//! millimetres. The coat, seven millimetres of it, and his mane grow on top.
//!
//! Measured: wild females are 171 cm from nose to the root of the tail, 92 cm
//! at the shoulder and 108 cm round the chest at 148 kg, and males 200, 112
//! and 122 cm at 209 kg (`MacFarlane` 2014, central Kalahari); without a full
//! stomach they weigh 124 and 188 kg in the Kruger park (Smuts). The upper arm
//! is 25 to 28 cm long, the forearm 26 to 28, thigh and shin 30, and arm,
//! forearm, thigh and shin of a lion of 133 kg weigh 7.5, 2.4, 10.9 and 2.4 kg
//! (Cuff, Goswami and Hutchinson 2017, scans). Collars of lions were 52 to 82
//! cm round. Where the outline runs is read off a photograph from the side.
//! How thick each muscle lies in it is judged by eye and held to the weights.

use crate::lynx::{self, legs_on, smoothed};
use crate::paws::{On, Row};
use crate::plan::bone::*;
use On::{Mid, Side};

/// A cat's body in real millimetres.
#[derive(Clone, Copy)]
pub(crate) struct Bare {
    /// How much larger it is than it is written down here.
    pub grown: f32,
    /// How long its legs are under the elbow, against that.
    pub leg: f32,
    /// The height of its elbow and its knee.
    pub elbow: f32,
    /// How much longer its hind legs are than written down here.
    pub hips: f32,
    /// How much higher it carries its head, in millimetres.
    pub carried: f32,
    /// How much longer it is from nose to tail.
    pub long: f32,
    /// How much thicker its trunk and its neck are than that makes them.
    pub stout: [f32; 2],
    /// The spine over the hips, behind the ribs, between the shoulders and in
    /// the middle of the neck, and the root of the tail.
    pub spine: [[f32; 3]; 4],
    pub rump: [f32; 3],
    /// Where the back of the head is carried, up and ahead.
    pub poll: [f32; 2],
    pub fore: [[f32; 3]; 6],
    pub hind: [[f32; 3]; 5],
    pub trunk: &'static [Row],
    /// How much thicker its legs are than those of a lynx, at every joint from
    /// the top of the shoulder blade and from the hip down.
    pub thick: [[f32; 6]; 2],
    /// Breadth of the paws.
    pub paws: [f32; 2],
}

#[rustfmt::skip]
const TRUNK: &[Row] = &[
    // The rib cage, deep and narrow, and the belly drawn up behind it.
    (Mid(CHEST), [0.0, 690.0, 500.0], [0.0, 680.0, 440.0], 78.0, 128.0, 0.72, 18.0),
    (Mid(CHEST), [0.0, 680.0, 440.0], [0.0, 668.0, 340.0], 128.0, 180.0, 0.62, 18.0),
    (Mid(CHEST), [0.0, 668.0, 340.0], [0.0, 658.0, 225.0], 180.0, 198.0, 0.60, 18.0),
    (Mid(CHEST), [0.0, 658.0, 225.0], [0.0, 658.0, 100.0], 198.0, 200.0, 0.63, 18.0),
    (Mid(CHEST), [0.0, 658.0, 100.0], [0.0, 662.0, -20.0], 200.0, 198.0, 0.65, 18.0),
    (Mid(LOIN), [0.0, 662.0, -20.0], [0.0, 673.0, -130.0], 198.0, 187.0, 0.66, 18.0),
    (Mid(LOIN), [0.0, 673.0, -130.0], [0.0, 693.0, -240.0], 187.0, 168.0, 0.68, 18.0),
    (Mid(LOIN), [0.0, 693.0, -240.0], [0.0, 722.0, -346.0], 168.0, 140.0, 0.74, 18.0),
    (Mid(PELVIS), [0.0, 722.0, -346.0], [0.0, 740.0, -430.0], 140.0, 126.0, 0.86, 18.0),
    (Mid(PELVIS), [0.0, 740.0, -430.0], [0.0, 744.0, -510.0], 126.0, 108.0, 1.00, 18.0),
    (Mid(PELVIS), [0.0, 744.0, -510.0], [0.0, 730.0, -595.0], 108.0, 78.0, 1.08, 18.0),
    // The long muscles beside the spine.
    (Side(CHEST), [36.0, 805.0, 270.0], [46.0, 806.0, 20.0], 32.0, 46.0, 1.00, 48.0),
    (Side(LOIN), [46.0, 806.0, 20.0], [50.0, 812.0, -390.0], 46.0, 48.0, 1.00, 48.0),
    // The neck: deeper than broad, and flat on both sides.
    (Mid(CHEST), [0.0, 745.0, 440.0], [0.0, 780.0, 530.0], 140.0, 124.0, 0.62, 36.0),
    (Mid(NECK), [0.0, 780.0, 530.0], [0.0, 818.0, 620.0], 124.0, 109.0, 0.64, 24.0),
    (Mid(NAPE), [0.0, 818.0, 620.0], [0.0, 850.0, 705.0], 109.0, 100.0, 0.70, 24.0),
    // From the withers along the top of the neck.
    (Mid(CHEST), [0.0, 822.0, 130.0], [0.0, 850.0, 350.0], 22.0, 44.0, 0.70, 60.0),
    (Mid(CHEST), [0.0, 850.0, 350.0], [0.0, 890.0, 500.0], 44.0, 42.0, 0.60, 60.0),
    (Mid(NAPE), [0.0, 890.0, 500.0], [0.0, 908.0, 640.0], 42.0, 38.0, 0.70, 50.0),
    // The seat bones, and the big muscles that run down from them.
    (On::Hind(1), [50.0, 700.0, -566.0], [90.0, 530.0, -460.0], 60.0, 64.0, 0.72, 80.0),
    // The breast between the points of the shoulders.
    (Mid(CHEST), [0.0, 640.0, 440.0], [0.0, 655.0, 535.0], 88.0, 52.0, 0.90, 50.0),
];

/// Below the shoulder height that is measured lies the blade, and the length
/// of each leg bone is measured; how they are bent is that of a standing cat.
pub(crate) const LIONESS: Bare = Bare {
    grown: 1.0,
    leg: 1.0,
    elbow: 440.0,
    hips: 1.0,
    carried: 0.0,
    long: 1.0,
    stout: [1.0, 1.0],
    spine: [
        [0.0, 800.0, -330.0],
        [0.0, 780.0, 10.0],
        [0.0, 760.0, 400.0],
        [0.0, 815.0, 575.0],
    ],
    rump: [0.0, 765.0, -585.0],
    poll: [890.0, 740.0],
    fore: [
        [55.0, 870.0, 325.0],
        [100.0, 655.0, 445.0],
        [108.0, 440.0, 275.0],
        [102.0, 165.0, 312.0],
        [100.0, 55.0, 342.0],
        [100.0, 0.0, 452.0],
    ],
    hind: [
        [85.0, 690.0, -490.0],
        [115.0, 455.0, -300.0],
        [103.0, 235.0, -505.0],
        [100.0, 55.0, -450.0],
        [100.0, 0.0, -335.0],
    ],
    trunk: TRUNK,
    thick: [[2.0, 2.2, 2.65, 3.0, 2.8, 2.8], [2.25, 2.3, 2.6, 2.9, 2.8, 2.8]],
    paws: [140.0, 124.0],
};

/// The same body grown to his size, thicker in the neck.
pub(crate) const LION: Bare = Bare {
    grown: 1.18,
    stout: [0.96, 1.10],
    ..LIONESS
};

/// The others are the lioness's body at their own size: a cat of twice the
/// weight is the same cat grown (Cuff and others 2016 weighed the muscles of
/// nine kinds). Size and legs are set by the length from nose to tail and the
/// height of the shoulder.
pub(crate) const PUMA: Bare = Bare {
    grown: 0.77,
    leg: 1.0,
    // No other cat has hind legs as long against its forelegs.
    hips: 1.06,
    carried: 70.0,
    stout: [0.98, 0.96],
    ..LIONESS
};
pub(crate) const LEOPARD: Bare = Bare {
    grown: 0.77,
    leg: 0.93,
    carried: 35.0,
    stout: [0.98, 1.05],
    ..LIONESS
};
pub(crate) const TIGER: Bare = Bare {
    grown: 1.14,
    leg: 0.93,
    carried: 40.0,
    stout: [1.0, 1.08],
    ..LIONESS
};
/// A bobcat is a small lynx on shorter legs and with smaller paws.
#[rustfmt::skip]
pub(crate) const BOBCAT: Bare = Bare {
    grown: 0.94,
    leg: 0.88,
    elbow: 237.0,
    hips: 1.04,
    carried: 0.0,
    long: 1.0,
    stout: [1.0, 1.0],
    spine: [[0.0, 440.0, -185.0], [0.0, 425.0, 10.0], [0.0, 415.0, 200.0], [0.0, 487.0, 226.0]],
    rump: [0.0, 430.0, -266.0],
    poll: [560.0, 252.0],
    fore: lynx::FORE,
    hind: lynx::HIND,
    trunk: lynx::BARE,
    thick: [[1.0; 6]; 2],
    paws: [56.0, 52.0],
};

/// The trunk of a lynx at two thirds of its size, hung lower between the
/// shoulders: the bones of a house cat are 0.62 to 0.68 as long as a lynx's.
#[rustfmt::skip]
const HOUSE_TRUNK: &[Row] = &[
    (Mid(CHEST), [0.0, 224.0, 133.0], [0.0, 220.0, 122.0], 30.0, 45.0, 0.62, 5.3),
    (Mid(CHEST), [0.0, 220.0, 122.0], [0.0, 214.7, 99.8], 45.0, 55.9, 0.58, 5.3),
    (Mid(CHEST), [0.0, 214.7, 99.8], [0.0, 210.7, 66.5], 55.9, 57.9, 0.62, 5.3),
    (Mid(CHEST), [0.0, 210.7, 66.5], [0.0, 208.7, 36.6], 57.9, 57.2, 0.68, 5.3),
    (Mid(CHEST), [0.0, 208.7, 36.6], [0.0, 211.4, 6.7], 57.2, 53.9, 0.73, 5.3),
    (Mid(LOIN), [0.0, 211.4, 6.7], [0.0, 217.4, -23.3], 53.9, 49.2, 0.74, 5.3),
    (Mid(LOIN), [0.0, 217.4, -23.3], [0.0, 225.3, -53.2], 49.2, 43.9, 0.74, 5.3),
    (Mid(LOIN), [0.0, 225.3, -53.2], [0.0, 234.0, -86.5], 43.9, 38.6, 0.77, 5.3),
    (Mid(LOIN), [0.0, 234.0, -86.5], [0.0, 239.3, -119.7], 38.6, 33.9, 0.86, 5.3),
    (Mid(PELVIS), [0.0, 239.3, -119.7], [0.0, 236.0, -149.6], 33.9, 27.3, 1.00, 5.3),
    (Mid(PELVIS), [0.0, 236.0, -149.6], [0.0, 231.3, -176.2], 27.3, 18.6, 1.10, 5.3),
    (Mid(LOIN), [0.0, 184.8, 0.0], [0.0, 174.1, -49.9], 16.0, 15.3, 1.10, 17.3),
    (Mid(LOIN), [0.0, 174.1, -49.9], [0.0, 180.8, -93.1], 15.3, 14.6, 1.30, 17.3),
    (Side(CHEST), [11.3, 254.6, 73.2], [14.6, 249.3, 6.7], 8.6, 12.6, 1.00, 14.6),
    (Side(LOIN), [14.6, 249.3, 6.7], [16.0, 254.6, -116.4], 12.6, 14.0, 1.00, 14.6),
    (Mid(CHEST), [0.0, 231.3, 117.0], [0.0, 252.6, 139.7], 37.0, 31.9, 0.72, 10.6),
    (Mid(NECK), [0.0, 252.6, 139.7], [0.0, 285.9, 151.6], 31.9, 25.9, 0.90, 6.7),
    (Mid(NAPE), [0.0, 285.9, 151.6], [0.0, 333.7, 156.9], 25.9, 23.9, 0.96, 6.7),
    (Mid(CHEST), [0.0, 257.9, 101.1], [0.0, 292.5, 129.0], 13.3, 14.0, 0.60, 20.0),
    (Mid(NAPE), [0.0, 292.5, 129.0], [0.0, 327.1, 137.0], 14.0, 13.3, 0.70, 16.0),
];

/// A tomcat. Upper arm 104, forearm 101, thigh 113, shin 117 and hip bone 87
/// millimetres long, 27 centimetres at the shoulder: means of twenty living
/// house cats (doi 10.3390/vetsci11110522). How the joints are bent follows
/// from the two together. Its trunk is a lynx's.
#[rustfmt::skip]
pub(crate) const HOUSE: Bare = Bare {
    grown: 1.0,
    leg: 1.0,
    elbow: 146.0,
    hips: 1.0,
    carried: 0.0,
    long: 1.0,
    stout: [1.11, 1.14],
    spine: [[0.0, 252.6, -123.0], [0.0, 242.6, 6.7], [0.0, 236.0, 133.0], [0.0, 283.9, 150.3]],
    rump: [0.0, 245.9, -176.9],
    poll: [338.0, 167.6],
    fore: [[21.0, 280.0, 112.0], [34.0, 212.0, 152.0], [37.0, 146.0, 72.0], [36.0, 48.0, 96.0], [36.0, 15.0, 108.0], [36.0, 0.0, 147.0]],
    hind: [[30.0, 256.0, -160.0], [38.0, 160.0, -100.0], [34.0, 80.0, -185.0], [33.0, 14.0, -150.0], [33.0, 0.0, -109.0]],
    trunk: HOUSE_TRUNK,
    thick: [[0.70; 6], [0.69; 6]],
    paws: [33.0, 30.0],
};

impl Bare {
    /// Longer or shorter legs under the same trunk.
    fn stood(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let bent = self.elbow;
        let low = if y < bent { y * self.leg } else { y - bent * (1.0 - self.leg) };
        let behind = (z / -300.0).clamp(0.0, 1.0);
        let ahead = if y > 700.0 { ((z - 400.0) / 340.0).clamp(0.0, 1.0) } else { 0.0 };
        [x, low * (1.0 + (self.hips - 1.0) * behind) + self.carried * ahead, z * self.long - 0.35 * self.carried * ahead]
    }

    /// Where the back of the head is, up and ahead.
    pub(crate) fn nape(&self, mm: f32) -> [f32; 2] {
        let [_, y, z] = self.at([0.0, self.poll[0], self.poll[1]], mm);
        [y, z]
    }

    /// A place on it as the animal is drawn, at so much to the millimetre.
    pub(crate) fn at(&self, p: [f32; 3], mm: f32) -> [f32; 3] {
        self.stood(p).map(|x| x * self.grown * mm)
    }

    pub(crate) fn rows(&self, mm: f32) -> Vec<Row> {
        let [trunk, neck] = self.stout;
        let mut rows: Vec<Row> = self
            .trunk
            .iter()
            .filter(|r| matches!(r.0, Mid(on) | Side(on) if on != TAIL) || self.thick[0][0] > 1.0)
            .map(|&(on, a, b, ra, rb, wide, soft)| {
                let k = if matches!(on, Mid(NECK | NAPE)) || matches!(on, Mid(CHEST)) && a[1] > 700.0 && a[2] > 400.0 { neck } else { trunk };
                (on, a, b, ra * k, rb * k, wide, soft)
            })
            .collect();
        rows.extend(legs_on(&self.fore, &self.hind, [&self.thick[0], &self.thick[1]]));
        for r in &mut rows {
            (r.1, r.2) = (self.stood(r.1), self.stood(r.2));
        }
        // Pieces of two centimetres run on into each other without a ring.
        smoothed(&rows, mm * self.grown, 0.019 / (mm * self.grown))
    }
}
