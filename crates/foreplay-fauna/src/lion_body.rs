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
    (On::Hind(1), [50.0, 700.0, -560.0], [90.0, 530.0, -528.0], 60.0, 64.0, 0.72, 80.0),
    // Behind thigh and shin those muscles run out only at the heel's tendon,
    // and the flank goes over into the thigh without an edge.
    (On::Hind(1), [90.0, 545.0, -540.0], [108.0, 420.0, -520.0], 58.0, 54.0, 0.62, 70.0),
    (On::Hind(2), [108.0, 420.0, -520.0], [104.0, 300.0, -558.0], 54.0, 34.0, 0.60, 50.0),
    (Side(LOIN), [62.0, 640.0, -290.0], [94.0, 500.0, -385.0], 74.0, 50.0, 0.60, 90.0),
    // The breast between the points of the shoulders.
    (Mid(CHEST), [0.0, 640.0, 400.0], [0.0, 675.0, 485.0], 88.0, 62.0, 0.90, 50.0),
];

/// A tiger's trunk is deeper than a lion's and no broader: read off photographs
/// from the side, 30 hundredths of its length from nose to tail.
#[rustfmt::skip]
const TIGER_TRUNK: &[Row] = &[
    // The rib cage, deep and narrow, and the belly drawn up behind it.
    (Mid(CHEST), [0.0, 683.0, 500.0], [0.0, 660.8, 440.0], 85.0, 147.2, 0.64, 18.0),
    (Mid(CHEST), [0.0, 660.8, 440.0], [0.0, 641.0, 340.0], 147.2, 207.0, 0.54, 18.0),
    (Mid(CHEST), [0.0, 641.0, 340.0], [0.0, 628.3, 225.0], 207.0, 227.7, 0.52, 18.0),
    (Mid(CHEST), [0.0, 628.3, 225.0], [0.0, 628.0, 100.0], 227.7, 230.0, 0.55, 18.0),
    (Mid(CHEST), [0.0, 628.0, 100.0], [0.0, 632.3, -20.0], 230.0, 227.7, 0.57, 18.0),
    (Mid(LOIN), [0.0, 632.3, -20.0], [0.0, 645.0, -130.0], 227.7, 215.0, 0.57, 18.0),
    (Mid(LOIN), [0.0, 645.0, -130.0], [0.0, 667.8, -240.0], 215.0, 193.2, 0.59, 18.0),
    (Mid(LOIN), [0.0, 667.8, -240.0], [0.0, 703.7, -346.0], 193.2, 158.3, 0.65, 18.0),
    (Mid(PELVIS), [0.0, 703.7, -346.0], [0.0, 731.5, -430.0], 158.3, 134.5, 0.78, 18.0),
    (Mid(PELVIS), [0.0, 731.5, -430.0], [0.0, 743.2, -510.0], 134.5, 108.8, 0.96, 18.0),
    (Mid(PELVIS), [0.0, 743.2, -510.0], [0.0, 730.0, -595.0], 108.8, 78.0, 1.08, 18.0),
    // The long muscles beside the spine.
    (Side(CHEST), [36.0, 805.0, 270.0], [46.0, 806.0, 20.0], 32.0, 46.0, 1.00, 48.0),
    (Side(LOIN), [46.0, 806.0, 20.0], [50.0, 812.0, -390.0], 46.0, 48.0, 1.00, 48.0),
    // The neck: deeper than broad, and flat on both sides.
    (Mid(CHEST), [0.0, 745.0, 440.0], [0.0, 780.0, 530.0], 140.0, 124.0, 0.62, 36.0),
    (Mid(NECK), [0.0, 780.0, 530.0], [0.0, 818.0, 620.0], 124.0, 109.0, 0.64, 24.0),
    (Mid(NAPE), [0.0, 818.0, 620.0], [0.0, 850.0, 705.0], 109.0, 100.0, 0.70, 24.0),
    // From the withers along the top of the neck.
    (Mid(CHEST), [0.0, 822.0, 130.0], [0.0, 866.0, 340.0], 22.0, 46.0, 0.70, 60.0),
    (Mid(CHEST), [0.0, 866.0, 340.0], [0.0, 886.0, 500.0], 46.0, 42.0, 0.60, 60.0),
    (Mid(NAPE), [0.0, 890.0, 500.0], [0.0, 908.0, 640.0], 42.0, 38.0, 0.70, 50.0),
    // The seat bones, and the big muscles that run down from them.
    (On::Hind(1), [50.0, 700.0, -568.0], [90.0, 530.0, -556.0], 64.0, 68.0, 0.72, 80.0),
    // Behind thigh and shin those muscles run out only at the heel's tendon,
    // and the flank goes over into the thigh without an edge.
    (On::Hind(1), [90.0, 545.0, -562.0], [108.0, 420.0, -546.0], 60.0, 56.0, 0.62, 70.0),
    (On::Hind(2), [108.0, 420.0, -546.0], [104.0, 300.0, -574.0], 56.0, 34.0, 0.60, 50.0),
    (Side(LOIN), [62.0, 640.0, -290.0], [94.0, 500.0, -385.0], 74.0, 50.0, 0.60, 90.0),
    // The breast between the points of the shoulders.
    (Mid(CHEST), [0.0, 640.0, 400.0], [0.0, 675.0, 485.0], 88.0, 62.0, 0.90, 50.0),
    // It hangs deep between the forelegs, and the strap of the neck runs over
    // the shoulder, so that no ball stands out there.
    (Mid(CHEST), [0.0, 545.0, 380.0], [0.0, 610.0, 470.0], 92.0, 84.0, 1.05, 60.0),
    (Side(CHEST), [62.0, 800.0, 560.0], [92.0, 640.0, 415.0], 62.0, 58.0, 0.70, 70.0),
];

/// Below the shoulder height that is measured lies the blade, and the length
/// of each leg bone is measured; how they are bent is read off the skeleton in
/// "Der Löwe", plate 3 (Ellenberger, Baum and Dittrich, about 1900).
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
        [108.0, 430.0, 318.0],
        [102.0, 165.0, 345.0],
        [100.0, 55.0, 372.0],
        [100.0, 0.0, 482.0],
    ],
    hind: [
        [85.0, 735.0, -480.0],
        [115.0, 458.0, -400.0],
        [103.0, 220.0, -575.0],
        [100.0, 50.0, -505.0],
        [100.0, 0.0, -390.0],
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
    trunk: TIGER_TRUNK,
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

/// The trunk of a house cat, station by station along a photograph from the
/// side, less its coat: the back rises to the hips and falls to the tail.
#[rustfmt::skip]
const HOUSE_TRUNK: &[Row] = &[
    (Mid(CHEST), [0.0, 226.0, 124.0], [0.0, 218.0, 110.0], 34.0, 52.0, 0.63, 6.0),
    (Mid(CHEST), [0.0, 218.0, 110.0], [0.0, 213.0, 90.0], 52.0, 63.0, 0.59, 6.0),
    (Mid(CHEST), [0.0, 213.0, 90.0], [0.0, 215.0, 60.0], 63.0, 65.0, 0.60, 6.0),
    (Mid(CHEST), [0.0, 215.0, 60.0], [0.0, 219.0, 29.0], 65.0, 66.0, 0.65, 6.0),
    (Mid(CHEST), [0.0, 219.0, 29.0], [0.0, 222.0, -10.0], 66.0, 67.0, 0.70, 6.0),
    (Mid(LOIN), [0.0, 222.0, -10.0], [0.0, 227.0, -53.0], 67.0, 65.0, 0.75, 6.0),
    (Mid(LOIN), [0.0, 227.0, -53.0], [0.0, 234.0, -90.0], 65.0, 60.0, 0.80, 6.0),
    (Mid(LOIN), [0.0, 234.0, -90.0], [0.0, 241.0, -118.0], 60.0, 53.0, 0.84, 6.0),
    (Mid(PELVIS), [0.0, 241.0, -118.0], [0.0, 244.0, -145.0], 53.0, 46.0, 0.89, 6.0),
    (Mid(PELVIS), [0.0, 244.0, -145.0], [0.0, 243.0, -167.0], 46.0, 39.0, 0.96, 6.0),
    (Mid(PELVIS), [0.0, 243.0, -167.0], [0.0, 240.0, -186.0], 39.0, 27.0, 1.04, 6.0),
    // The loose skin under the belly, and the flank before the thigh.
    (Mid(LOIN), [0.0, 170.0, -5.0], [0.0, 164.0, -55.0], 15.0, 17.0, 1.20, 18.0),
    (Mid(LOIN), [0.0, 164.0, -55.0], [0.0, 182.0, -98.0], 17.0, 15.0, 1.30, 18.0),
    (Side(LOIN), [20.0, 230.0, -40.0], [27.0, 222.0, -100.0], 26.0, 30.0, 0.70, 40.0),
    // The long muscles beside the spine.
    (Side(CHEST), [11.0, 266.0, 75.0], [14.0, 271.0, 5.0], 9.0, 12.0, 1.00, 16.0),
    (Side(LOIN), [14.0, 271.0, 5.0], [15.0, 280.0, -115.0], 12.0, 12.0, 1.00, 16.0),
    // The neck runs forward out of the shoulders.
    (Mid(CHEST), [0.0, 238.0, 112.0], [0.0, 262.0, 142.0], 46.0, 38.0, 0.78, 14.0),
    (Mid(NECK), [0.0, 262.0, 142.0], [0.0, 290.0, 168.0], 38.0, 33.0, 0.86, 9.0),
    (Mid(NAPE), [0.0, 290.0, 168.0], [0.0, 316.0, 188.0], 33.0, 30.0, 0.94, 9.0),
    // The breast under it.
    (Mid(CHEST), [0.0, 200.0, 98.0], [0.0, 230.0, 122.0], 32.0, 31.0, 0.92, 22.0),
    (Mid(NECK), [0.0, 230.0, 122.0], [0.0, 256.0, 154.0], 31.0, 31.0, 0.95, 22.0),
    (Mid(NAPE), [0.0, 256.0, 154.0], [0.0, 283.0, 180.0], 31.0, 21.0, 0.95, 9.0),
    // The muscles that run from the seat bones down behind thigh and shin.
    (On::Hind(1), [25.0, 236.0, -174.0], [32.0, 180.0, -153.0], 25.0, 29.0, 0.66, 26.0),
    (On::Hind(1), [32.0, 180.0, -153.0], [35.0, 144.0, -152.0], 29.0, 21.0, 0.58, 26.0),
    (On::Hind(2), [35.0, 144.0, -152.0], [34.0, 114.0, -161.0], 21.0, 10.0, 0.58, 16.0),
    // Skin and flesh fill the corners before the thigh and round the shoulder.
    (Side(LOIN), [24.0, 212.0, -74.0], [33.0, 172.0, -96.0], 25.0, 20.0, 0.62, 34.0),
    (Side(CHEST), [20.0, 250.0, 78.0], [26.0, 204.0, 100.0], 24.0, 27.0, 0.62, 34.0),
    (Side(CHEST), [18.0, 246.0, 122.0], [24.0, 206.0, 124.0], 20.0, 24.0, 0.70, 34.0),
    // From the withers up the nape.
    (Mid(CHEST), [0.0, 264.0, 78.0], [0.0, 294.0, 128.0], 13.0, 17.0, 0.80, 26.0),
    (Mid(NAPE), [0.0, 294.0, 128.0], [0.0, 322.0, 162.0], 17.0, 16.0, 0.90, 22.0),
];

/// A tomcat. Upper arm 104, forearm 101, thigh 113, shin 117 and hip bone 87
/// millimetres long, 27 centimetres at the shoulder: means of twenty living
/// house cats (doi 10.3390/vetsci11110522). How the joints are bent follows
/// from the two together.
#[rustfmt::skip]
pub(crate) const HOUSE: Bare = Bare {
    grown: 1.0,
    leg: 1.0,
    elbow: 140.0,
    hips: 1.0,
    carried: 0.0,
    long: 1.0,
    stout: [1.0, 1.0],
    spine: [[0.0, 276.0, -118.0], [0.0, 270.0, 6.0], [0.0, 262.0, 122.0], [0.0, 292.0, 160.0]],
    rump: [0.0, 262.0, -180.0],
    poll: [326.0, 196.0],
    fore: [[21.0, 266.0, 96.0], [33.0, 214.0, 135.0], [36.0, 140.0, 62.0], [35.0, 40.0, 75.0], [35.0, 13.0, 86.0], [35.0, 0.0, 124.0]],
    hind: [[30.0, 258.0, -160.0], [38.0, 162.0, -100.0], [34.0, 80.0, -185.0], [33.0, 14.0, -150.0], [33.0, 0.0, -109.0]],
    trunk: HOUSE_TRUNK,
    thick: [[0.70; 6], [0.69; 6]],
    paws: [36.0, 33.0],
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
        // The lynx's rows hold its legs too, and those are laid anew below.
        let legs = self.trunk.iter().any(|r| matches!(r.0, On::Fore(_)));
        let mut rows: Vec<Row> = self
            .trunk
            .iter()
            .filter(|r| matches!(r.0, Mid(on) | Side(on) if on != TAIL) || !legs)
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

/// The edges of the muscles that show through a short coat, their bellies and
/// the hollows between them: how far they stand out and how wide they are, in
/// millimetres. The lines are read off "Der Löwe", plates 1 and 2 (Ellenberger,
/// Baum and Dittrich, about 1900, out of copyright), in points of plate 2. How
/// far each stands out is judged by eye from the shading of the living animal.
#[rustfmt::skip]
const PLATE: &[(&[[f32; 2]], f32, f32)] = &[
    // The spine of the shoulder blade, and the muscles before and behind it.
    (&[[598.0, 365.0], [580.0, 400.0], [560.0, 450.0], [545.0, 480.0]], 6.0, 14.0),
    (&[[495.0, 410.0], [530.0, 455.0]], 5.0, 20.0),
    (&[[600.0, 440.0], [590.0, 500.0], [578.0, 550.0]], 5.0, 18.0),
    // Before them the long muscle from the head to the arm.
    (&[[450.0, 290.0], [475.0, 350.0], [530.0, 420.0]], -3.0, 12.0),
    (&[[478.0, 390.0], [500.0, 490.0], [545.0, 610.0], [558.0, 720.0]], -5.0, 12.0),
    // Both heads of the triceps, and the grooves round them.
    (&[[640.0, 480.0], [655.0, 560.0], [665.0, 640.0]], 6.0, 20.0),
    (&[[575.0, 590.0], [620.0, 640.0], [670.0, 695.0]], 7.0, 26.0),
    (&[[555.0, 600.0], [585.0, 555.0], [612.0, 440.0]], -4.0, 11.0),
    (&[[590.0, 560.0], [622.0, 600.0], [645.0, 660.0]], -4.0, 10.0),
    (&[[550.0, 640.0], [600.0, 700.0], [660.0, 725.0]], -5.0, 14.0),
    (&[[645.0, 400.0], [668.0, 490.0], [688.0, 580.0], [694.0, 650.0]], -7.0, 30.0),
    // The forearm.
    (&[[590.0, 740.0], [592.0, 830.0]], 4.0, 14.0),
    (&[[622.0, 740.0], [612.0, 850.0], [605.0, 930.0]], -4.0, 8.0),
    // The lower edge of the broad muscle of the back.
    (&[[1070.0, 435.0], [980.0, 480.0], [820.0, 545.0], [720.0, 610.0]], -2.5, 18.0),
    // Under the long muscles of the loin, and the hollow of the flank.
    (&[[1000.0, 402.0], [1200.0, 402.0]], -4.0, 20.0),
    (&[[1200.0, 440.0], [1205.0, 520.0], [1150.0, 590.0]], -7.0, 45.0),
    // The fold from the belly to the knee.
    (&[[1110.0, 600.0], [1200.0, 612.0], [1250.0, 655.0], [1275.0, 700.0]], 3.0, 20.0),
    // The strap down the front of the thigh, and the hollow behind the hip.
    (&[[1235.0, 370.0], [1235.0, 480.0], [1255.0, 640.0]], 5.0, 20.0),
    (&[[1290.0, 400.0], [1310.0, 470.0]], -5.0, 30.0),
    (&[[1300.0, 520.0], [1300.0, 620.0]], 5.0, 28.0),
    // The joint of the hip, the biceps behind it, and the grooves round that.
    (&[[1355.0, 430.0]], 5.0, 25.0),
    (&[[1365.0, 440.0], [1345.0, 540.0], [1325.0, 640.0], [1330.0, 700.0]], -5.0, 16.0),
    (&[[1432.0, 475.0], [1380.0, 510.0], [1350.0, 520.0]], -4.0, 12.0),
    (&[[1400.0, 560.0], [1370.0, 680.0], [1370.0, 760.0]], 5.0, 28.0),
    (&[[1440.0, 500.0], [1432.0, 640.0], [1425.0, 740.0]], -5.0, 12.0),
    // Before the tendon of the heel.
    (&[[1405.0, 850.0], [1430.0, 900.0]], -6.0, 12.0),
];

/// The muscles of a tiger as they stand out under shorn skin, drawn after a
/// layered muscle study from the side, in points of that picture, 3.57 mm high
/// and about 4 mm long each. Each is a belly along a line, so wide at every
/// point of it, that stands out so many millimetres; where two meet there is a
/// groove. The picture says how the muscles look; it is shorter in the body
/// than a real tiger, so lengths stay those of the bones.
#[rustfmt::skip]
const TIGER_PLATE: &[(&[[f32; 3]], f32)] = &[
    // The straps of the neck, from the head to the arm and to the blade.
    (&[[858.0, 95.0, 8.0], [868.0, 125.0, 9.0], [882.0, 160.0, 9.0], [905.0, 195.0, 9.0], [925.0, 218.0, 7.0]], 9.0),
    (&[[878.0, 88.0, 10.0], [895.0, 105.0, 11.0], [912.0, 128.0, 6.0]], 6.0),
    (&[[880.0, 115.0, 8.0], [895.0, 140.0, 9.0], [905.0, 150.0, 7.0]], 6.0),
    // Before the spine of the blade, over it, and behind it.
    (&[[905.0, 155.0, 8.0], [912.0, 180.0, 8.0], [925.0, 205.0, 5.0]], 7.0),
    (&[[940.0, 88.0, 8.0], [945.0, 100.0, 8.0], [935.0, 110.0, 5.0]], 5.0),
    (&[[940.0, 118.0, 8.0], [930.0, 135.0, 10.0], [918.0, 160.0, 7.0], [922.0, 185.0, 4.0]], 9.0),
    // Both heads of the triceps, down to the point of the elbow.
    (&[[952.0, 118.0, 5.0], [953.0, 145.0, 10.0], [960.0, 175.0, 9.0], [968.0, 205.0, 5.0]], 11.0),
    (&[[930.0, 180.0, 7.0], [945.0, 192.0, 11.0], [965.0, 208.0, 6.0]], 12.0),
    // The forearm.
    (&[[941.0, 210.0, 5.0], [943.0, 235.0, 6.0], [946.0, 275.0, 3.0]], 6.0),
    (&[[955.0, 212.0, 5.0], [957.0, 240.0, 5.0], [955.0, 280.0, 3.0]], 6.0),
    (&[[967.0, 222.0, 5.0], [968.0, 250.0, 5.0], [965.0, 285.0, 3.0]], 6.0),
    // The broad muscle of the back, the points of the saw muscle on the ribs,
    // the belly and the breast.
    (&[[975.0, 180.0, 8.0], [985.0, 150.0, 18.0], [1005.0, 125.0, 20.0], [1035.0, 108.0, 10.0]], 7.0),
    (&[[1012.0, 162.0, 5.0], [1022.0, 183.0, 5.0]], 5.0),
    (&[[1025.0, 153.0, 5.0], [1036.0, 176.0, 5.0]], 5.0),
    (&[[1039.0, 145.0, 5.0], [1050.0, 167.0, 5.0]], 5.0),
    (&[[1052.0, 136.0, 5.0], [1063.0, 157.0, 5.0]], 5.0),
    (&[[1005.0, 198.0, 12.0], [1045.0, 190.0, 14.0], [1080.0, 160.0, 16.0], [1085.0, 125.0, 10.0]], 5.0),
    (&[[975.0, 196.0, 8.0], [1000.0, 205.0, 10.0]], 4.0),
    // The loin, and the fold from the belly to the knee.
    (&[[1045.0, 100.0, 9.0], [1100.0, 99.0, 8.0]], 4.0),
    (&[[1078.0, 184.0, 6.0], [1110.0, 180.0, 8.0], [1133.0, 200.0, 8.0]], 4.5),
    // The strap down the front of the thigh, the rump, the great extensor.
    (&[[1114.0, 100.0, 5.0], [1120.0, 130.0, 8.0], [1124.0, 165.0, 8.0], [1132.0, 195.0, 6.0]], 9.0),
    (&[[1125.0, 100.0, 6.0], [1145.0, 112.0, 12.0], [1158.0, 135.0, 8.0]], 8.0),
    (&[[1143.0, 155.0, 9.0], [1146.0, 185.0, 10.0], [1146.0, 210.0, 8.0]], 8.0),
    // The biceps of the thigh, and the muscle behind it.
    (&[[1175.0, 115.0, 6.0], [1172.0, 145.0, 12.0], [1170.0, 180.0, 14.0], [1172.0, 215.0, 10.0]], 10.0),
    (&[[1188.0, 130.0, 5.0], [1192.0, 160.0, 6.0], [1190.0, 200.0, 6.0]], 7.0),
    // Calf and shin.
    (&[[1180.0, 215.0, 8.0], [1192.0, 235.0, 8.0], [1208.0, 258.0, 3.0]], 9.0),
    (&[[1160.0, 225.0, 6.0], [1178.0, 248.0, 6.0], [1196.0, 272.0, 3.0]], 6.0),
];

/// Where a point of that picture lies on her, up and ahead. The leg it shows is
/// stretched back, ours stands: from the knee down it is brought under her.
fn on_tiger([x, y]: [f32; 2]) -> [f32; 2] {
    let up = (335.0 - y) * 3.57;
    let ahead = if x < 972.0 { 318.0 + (972.0 - x) * 3.13 } else { 318.0 - (x - 972.0) * 4.07 };
    let back = if x > 1100.0 { -55.0 + 180.0 * ((480.0 - up) / 230.0).clamp(0.0, 1.0) } else { 0.0 };
    let back = back * ((620.0 - up) / 140.0).clamp(0.0, 1.0);
    [up, ahead + back]
}

impl Bare {
    /// The big cat of that name, and how many times larger it is than its
    /// skin is drawn (`Kind::size`).
    fn of(name: &str) -> Option<(Self, f32)> {
        Some(match name {
            "lion" => (LION, 1.60),
            "lioness" => (LIONESS, 1.22),
            "tiger" => (TIGER, 1.36),
            "leopard" => (LEOPARD, 0.95),
            "mountain lion" => (PUMA, 1.0),
            _ => return None,
        })
    }

    /// What shows through its skin, in the metres that is drawn in.
    pub(crate) fn ridges(name: &str) -> Option<Vec<crate::ridge::Ridge>> {
        if name == "tiger" {
            return Some(Vec::new());
        }
        let (bare, size) = Self::of(name)?;
        let mm = 0.001 / size;
        // The plate laid over her by the shoulder, the ground and the root of
        // the tail.
        let on = |&[x, y]: &[f32; 2]| {
            let (up, z) = ((1103.0 - y) * 1.121, 445.0 - (x - 525.0) * 1.121);
            let [_, y, z] = bare.at([0.0, up, z], mm);
            [y, z]
        };
        let line = |&(line, high, wide): &(&[[f32; 2]], f32, f32)| (line.iter().map(on).collect(), high * bare.grown / size, wide * bare.grown * mm);
        Some(PLATE.iter().map(line).collect())
    }

    /// The bellies of its muscles from the side: height, place ahead and half
    /// breadth along each, in the metres its skin is drawn in, and how far it
    /// stands out there in millimetres.
    pub(crate) fn bellies(name: &str) -> Vec<crate::ridge::Belly> {
        let Some((bare, size)) = Self::of(name).filter(|_| name == "tiger") else {
            return Vec::new();
        };
        let mm = 0.001 / size;
        let on = |&[x, y, wide]: &[f32; 3]| {
            let [up, z] = on_tiger([x, y]);
            let [_, y, z] = bare.at([0.0, up, z], mm);
            [y, z, wide * 3.8 * bare.grown * mm]
        };
        TIGER_PLATE.iter().map(|&(line, high)| (line.iter().map(on).collect(), high * bare.grown / size)).collect()
    }
}
