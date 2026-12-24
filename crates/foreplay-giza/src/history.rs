// SPDX-License-Identifier: MPL-2.0
//! What stood, what lay under sand and where the water ran, year by year. Years are counted without
//! a break: 1 BC is 0, 2560 BC is -2559. Dates of the Old Kingdom are good to about fifty years.

/// The slider goes from here to there.
pub const FIRST: f32 = -2620.0;
pub const LAST: f32 = 2026.0;

/// When the great works began and were done.
pub const KHUFU: [f32; 2] = [-2585.0, -2560.0];
pub const KHAFRE: [f32; 2] = [-2555.0, -2532.0];
pub const SPHINX: [f32; 2] = [-2546.0, -2532.0];
pub const MENKAURE: [f32; 2] = [-2528.0, -2508.0];
/// The earthquake of 8 August 1303 loosened the casing; Cairo was built from it for a century.
pub const QUAKE: f32 = 1303.0;
pub const QUARRIED: [f32; 2] = [1304.0, 1420.0];
/// The nose of the Sphinx was broken off, by al-Maqrizi's account.
pub const NOSE: f32 = 1378.0;
/// The last flood: the High Dam at Aswan began to hold the river back in 1964.
pub const LAST_FLOOD: f32 = 1964.0;

/// How the sand stood in one year. Between two of these it gathers slowly or is dug away fast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sand {
    pub year: f32,
    /// Height of the sand in the hollow of the Sphinx above its floor, metres.
    pub sphinx: f32,
    /// How much of the sand that the wind can bring lies among the tombs, 0 to 1.
    pub tombs: f32,
}

const fn s(year: f32, sphinx: f32, tombs: f32) -> Sand {
    Sand { year, sphinx, tombs }
}

/// Dug free by Thutmose IV, again under the Romans, and for good from 1925 to 1936; Caviglia (1817)
/// and Mariette (1858) saw their trenches fill again. Depths between are ours.
pub const SANDS: &[Sand] = &[
    s(-2620.0, 0.0, 0.05),
    s(-2500.0, 0.0, 0.04),
    s(-2180.0, 1.0, 0.18),
    s(-1900.0, 6.5, 0.55),
    s(-1402.0, 11.5, 0.80),
    s(-1400.0, 0.3, 0.62),
    s(-1000.0, 2.0, 0.70),
    s(-600.0, 3.0, 0.72),
    s(48.0, 7.0, 0.85),
    s(55.0, 0.4, 0.78),
    s(300.0, 1.5, 0.82),
    s(700.0, 9.5, 0.95),
    s(1816.0, 12.2, 1.0),
    s(1818.0, 7.0, 0.97),
    s(1857.0, 11.8, 1.0),
    s(1859.0, 9.0, 0.88),
    s(1900.0, 9.5, 0.75),
    s(1925.0, 8.5, 0.45),
    s(1936.0, 0.0, 0.18),
    s(2026.0, 0.0, 0.10),
];

/// Place between the neighbours in a list of years: the first of the two and how far on, 0 to 1.
fn between(year: f32, of: impl Fn(usize) -> f32, n: usize) -> (usize, f32) {
    let k = (1..n).find(|&k| year < of(k)).unwrap_or(n - 1) - 1;
    (k, ((year - of(k)) / (of(k + 1) - of(k)).max(1e-3)).clamp(0.0, 1.0))
}

pub fn sand(year: f32) -> Sand {
    let (k, t) = between(year, |k| SANDS[k].year, SANDS.len());
    let (a, b) = (SANDS[k], SANDS[k + 1]);
    Sand { year, sphinx: a.sphinx + (b.sphinx - a.sphinx) * t, tombs: a.tombs + (b.tombs - a.tombs) * t }
}

/// Height of a pyramid's top course while it is laid: as much stone every year.
pub fn grown([from, to]: [f32; 2], year: f32) -> f32 {
    let t = ((year - from) / (to - from)).clamp(0.0, 1.0);
    // volume up to height h of 1: 1 - (1 - h)^3
    1.0 - (1.0 - t).cbrt()
}

/// The year in which a course at height `h` (0 to 1) is laid.
pub fn laid([from, to]: [f32; 2], h: f32) -> f32 {
    from + (to - from) * (1.0 - (1.0 - h.clamp(0.0, 1.0)).powi(3))
}

/// The river and its plain, metres above the pavement of the Great Pyramid (60 m above the sea).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct River {
    /// Top of the silt. The plain rose by about a metre in a thousand years.
    pub plain: f32,
    /// Level of the river at its lowest, and at the height of the flood.
    pub low: f32,
    pub high: f32,
    /// Half the width of the arm of the Nile that ran past Giza; it silted up before the Greeks came.
    pub arm: f32,
    /// How far east of the Great Pyramid the river itself runs. It went on wandering east.
    pub bed: f32,
}

pub fn river(year: f32) -> River {
    let t = (year + 2560.0) / 1000.0;
    // the arm of Khufu (Sheisha and others, 2022): full in the Fourth Dynasty, low from the Middle
    // Kingdom on, gone with the last of the pharaohs
    let arm = [[-2620.0, 1.0], [-2200.0, 0.85], [-1800.0, 0.55], [-1300.0, 0.50], [-600.0, 0.22], [-250.0, 0.0], [2026.0, 0.0]];
    let (k, f) = between(year, |k| arm[k][0], arm.len());
    let flood = if year < LAST_FLOOD { 1.0 } else { (1.0 - (year - LAST_FLOOD) / 4.0).max(0.0) };
    let plain = -45.6 + 0.92 * t;
    River { plain, low: plain - 5.5, high: plain - 5.5 + 7.1 * flood, arm: 95.0 * (arm[k][1] + (arm[k + 1][1] - arm[k][1]) * f), bed: 4200.0 + 880.0 * t }
}

/// How high the flood stands at a season (radians after the spring equinox): it comes in July, is
/// highest in the middle of September, and has run off the fields by November. 0 to 1.
pub fn flood(season: f32) -> f32 {
    let d = season.to_degrees().rem_euclid(360.0);
    let (rise, fall) = (((d - 92.0) / 62.0).clamp(0.0, 1.0), ((232.0 - d) / 50.0).clamp(0.0, 1.0));
    let e = |t: f32| t * t * (3.0 - 2.0 * t);
    e(rise) * e(fall)
}

/// How far the crops have come: 0 bare, 1 full green, 2 ripe; below 0 stubble and cracked earth.
pub fn crops(season: f32) -> f32 {
    let d = season.to_degrees().rem_euclid(360.0);
    match d {
        d if d < 40.0 => 1.2 + 0.8 * d / 40.0,
        d if d < 92.0 => -(((d - 40.0) / 30.0).min(1.0)),
        d if d < 225.0 => 0.0,
        d if d < 290.0 => (d - 225.0) / 65.0,
        d => 1.0 + 0.2 * (d - 290.0) / 70.0,
    }
}

/// One line for the page.
#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub year: f32,
    pub title: &'static str,
    pub text: &'static str,
}

const fn e(year: f32, title: &'static str, text: &'static str) -> Event {
    Event { year, title, text }
}

pub const EVENTS: &[Event] = &[
    e(-2620.0, "Bare rock", "A shelf of limestone over the valley. An arm of the Nile runs right below it."),
    e(-2585.0, "Khufu builds", "The first of about 2.3 million blocks. Boats bring white limestone from Tura, over the river, on the arm of the Nile."),
    e(-2559.0, "The Great Pyramid is done", "146.6 metres, white and smooth. Nothing higher is built for 3,800 years."),
    e(-2546.0, "Khafre and the Sphinx", "The second pyramid grows, and the Sphinx is cut out of the rock beside its causeway."),
    e(-2508.0, "Menkaure's pyramid", "The smallest of the three, its lower courses in red granite from Aswan, 800 kilometres up the river."),
    e(-2180.0, "The Old Kingdom falls", "The floods fail and nobody keeps the sand away any more. The first tombs go under."),
    e(-1900.0, "Under sand", "The Sphinx stands in sand up to its chest."),
    e(-1400.0, "A dream", "Prince Thutmose sleeps in the shade of the Sphinx. It promises him the throne if he digs it free, and he does."),
    e(-600.0, "Already ancient", "Scribes of Sais repair the Sphinx. For them the pyramids are as old as Rome is for us."),
    e(55.0, "The Romans dig", "They clear the Sphinx once more, and build a stairway down to it."),
    e(700.0, "Forgotten", "Sand up to the neck of the Sphinx. Of the tombs, a few roofs show."),
    e(1303.0, "The earthquake", "The white casing cracks loose. For a hundred years Cairo builds its mosques and bridges from it."),
    e(1378.0, "The nose", "A man called Sa'im al-Dahr breaks it off, because farmers bring the Sphinx gifts for a good flood."),
    e(1818.0, "Caviglia digs", "He frees the chest of the Sphinx with 160 workers. The wind fills his trench again."),
    e(1859.0, "Mariette digs", "Temples and tombs come out of the sand, and go under again."),
    e(1936.0, "Free", "After eleven years of digging the Sphinx stands clear down to its paws, for the first time since Rome."),
    e(1964.0, "The last flood", "The dam at Aswan holds the river back. The water never again comes to the foot of the pyramids."),
    e(2026.0, "Today", "Every stone of the three pyramids that is left. The city that fills the valley today is left out here."),
];

/// The last thing that happened by a year.
pub fn event(year: f32) -> usize {
    EVENTS.iter().rposition(|e| e.year <= year + 0.5).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_all_happens_in_order() {
        assert!(SANDS.windows(2).all(|w| w[0].year < w[1].year) && EVENTS.windows(2).all(|w| w[0].year < w[1].year));
        assert!(sand(1400.0).sphinx > 9.0 && sand(-1399.0).sphinx < 1.0 && sand(2000.0).sphinx < 0.1);
        // half of the stone lies in the lowest fifth
        assert!((grown(KHUFU, -2572.5) - 0.206).abs() < 0.01);
        assert!((laid(KHUFU, grown(KHUFU, -2570.0)) + 2570.0).abs() < 0.01);
        let (then, now) = (river(-2560.0), river(2026.0));
        assert!(then.arm > 90.0 && now.arm < 1e-3 && now.plain > then.plain + 4.0 && now.high < now.plain && then.high > then.plain);
        assert!(flood(165.0_f32.to_radians()) > 0.95 && flood(0.3) == 0.0 && flood(5.0) == 0.0);
        assert!(crops(5.0) > 0.9 && crops(0.6) > 1.8 && crops(2.9) == 0.0);
        assert_eq!(EVENTS[event(1350.0)].year, 1303.0);
    }
}
