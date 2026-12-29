//! What the people in the game wear: real sewn clothes (`foreplay_people::Attire`), each person
//! their own.
//!
//! Hanging an outfit takes some ten seconds, so that is done once on a worker thread and kept in
//! a file. Until it hangs, people wear the same colours painted on ([`painted`]).

use super::drive::parts::{folder, keep};
use super::hockey_kit::{FOXES, GUEST, uniform};
use super::people::{Clothed, Fitting};
use crate::settings::Clothes;
use foreplay_people::attire::Attire;
use foreplay_people::{tailored, Outfit};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::Instant;

/// Who wears what, and the colours to paint on until it hangs: above, below and shoes.
type Wears = (&'static str, &'static str, [[f32; 3]; 3]);

/// Everyone in bright colours, no two next to each other the same (`Clothes::Colorful`).
const COLORFUL: [Wears; 47] = [
    ("Mateo", "slim jeans (colour=0.018 0.170 0.620), fitted t-shirt (colour=0.013 0.530 0.580), runners (colour=0.950 0.240 0.004)", [[0.013, 0.530, 0.580], [0.018, 0.170, 0.620], [0.950, 0.240, 0.004]]),
    ("Selene", "plum leggings (colour=0.170 0.040 0.530), long sleeve top (colour=0.860 0.006 0.250), canvas high tops (colour=0.900 0.700 0.015)", [[0.860, 0.006, 0.250], [0.170, 0.040, 0.530], [0.900, 0.700, 0.015]]),
    ("Thalia", "sun dress (colour=0.950 0.240 0.004; second=0.900 0.700 0.015; length=0.45), ballet flats (colour=0.860 0.006 0.250)", [[0.950, 0.240, 0.004], [0.950, 0.240, 0.004], [0.860, 0.006, 0.250]]),
    ("Imani", "fitted capris (colour=0.013 0.530 0.580), stretch t-shirt (colour=0.900 0.700 0.015), court sneakers (colour=0.860 0.006 0.250)", [[0.900, 0.700, 0.015], [0.013, 0.530, 0.580], [0.860, 0.006, 0.250]]),
    ("Leander", "fitted dress pants (colour=0.018 0.170 0.620), fitted dress shirt (colour=0.950 0.085 0.075), loafers (colour=0.900 0.700 0.015)", [[0.950, 0.085, 0.075], [0.018, 0.170, 0.620], [0.900, 0.700, 0.015]]),
    ("Vesna", "skater skirt (colour=0.860 0.006 0.250; length=0.3), baby tee (colour=0.170 0.040 0.530), combat boots (colour=0.013 0.530 0.580)", [[0.170, 0.040, 0.530], [0.860, 0.006, 0.250], [0.013, 0.530, 0.580]]),
    ("Kenji", "slim cords (colour=0.170 0.040 0.530), fitted t-shirt (colour=0.290 0.760 0.010), runners (colour=0.018 0.170 0.620)", [[0.290, 0.760, 0.010], [0.170, 0.040, 0.530], [0.018, 0.170, 0.620]]),
    ("Tunde", "slim cords (colour=0.860 0.006 0.250), fitted hawaiian shirt (colour=0.013 0.530 0.580; second=0.860 0.006 0.250), canvas high tops (colour=0.290 0.760 0.010)", [[0.013, 0.530, 0.580], [0.860, 0.006, 0.250], [0.290, 0.760, 0.010]]),
    ("Signe", "denim shorts (colour=0.013 0.530 0.580), blouse (colour=0.950 0.085 0.075), canvas high tops (colour=0.170 0.040 0.530)", [[0.950, 0.085, 0.075], [0.013, 0.530, 0.580], [0.170, 0.040, 0.530]]),
    ("Arjun", "shorts (colour=0.170 0.040 0.530), fitted t-shirt (colour=0.950 0.085 0.075), runners (colour=0.290 0.760 0.010)", [[0.950, 0.085, 0.075], [0.170, 0.040, 0.530], [0.290, 0.760, 0.010]]),
    ("Zuri", "shorts (colour=0.860 0.006 0.250), fitted t-shirt (colour=0.900 0.700 0.015), runners (colour=0.013 0.530 0.580)", [[0.900, 0.700, 0.015], [0.860, 0.006, 0.250], [0.013, 0.530, 0.580]]),
    ("Lachlan", "shorts (colour=0.018 0.170 0.620), fitted t-shirt (colour=0.950 0.240 0.004), runners (colour=0.900 0.700 0.015)", [[0.950, 0.240, 0.004], [0.018, 0.170, 0.620], [0.900, 0.700, 0.015]]),
    ("Noelani", "denim shorts (colour=0.018 0.170 0.620), fitted t-shirt (colour=0.860 0.006 0.250), skate shoes (colour=0.900 0.700 0.015)", [[0.860, 0.006, 0.250], [0.018, 0.170, 0.620], [0.900, 0.700, 0.015]]),
    ("Casper", "slim cords (colour=0.013 0.530 0.580), hoodie (colour=0.170 0.040 0.530), skate shoes (colour=0.950 0.240 0.004)", [[0.170, 0.040, 0.530], [0.013, 0.530, 0.580], [0.950, 0.240, 0.004]]),
    ("Haru", "jeans (colour=0.950 0.085 0.075), boxy t-shirt (colour=0.013 0.530 0.580), court sneakers (colour=0.170 0.040 0.530)", [[0.013, 0.530, 0.580], [0.950, 0.085, 0.075], [0.170, 0.040, 0.530]]),
    ("Keola", "cords (colour=0.018 0.170 0.620), t-shirt (colour=0.900 0.700 0.015), hockey skates (colour=0.860 0.006 0.250)", [[0.900, 0.700, 0.015], [0.018, 0.170, 0.620], [0.860, 0.006, 0.250]]),
    ("Nia", "cords (colour=0.170 0.040 0.530), t-shirt (colour=0.950 0.240 0.004), hockey skates (colour=0.013 0.530 0.580)", [[0.950, 0.240, 0.004], [0.170, 0.040, 0.530], [0.013, 0.530, 0.580]]),
    ("Jabari", "cords (colour=0.013 0.530 0.580), t-shirt (colour=0.860 0.006 0.250), hockey skates (colour=0.900 0.700 0.015)", [[0.860, 0.006, 0.250], [0.013, 0.530, 0.580], [0.900, 0.700, 0.015]]),
    ("Paloma", "capris (colour=0.018 0.170 0.620), blouse (colour=0.900 0.700 0.015), ballet flats (colour=0.860 0.006 0.250)", [[0.900, 0.700, 0.015], [0.018, 0.170, 0.620], [0.860, 0.006, 0.250]]),
    ("Soren", "slim jeans (colour=0.013 0.530 0.580), fitted t-shirt (colour=0.950 0.085 0.075), runners (colour=0.900 0.700 0.015)", [[0.950, 0.085, 0.075], [0.013, 0.530, 0.580], [0.900, 0.700, 0.015]]),
    ("Noor", "slim cords (colour=0.170 0.040 0.530), fitted t-shirt (colour=0.290 0.760 0.010), canvas high tops (colour=0.950 0.240 0.004)", [[0.290, 0.760, 0.010], [0.170, 0.040, 0.530], [0.950, 0.240, 0.004]]),
    (ON_SKATES, "jeans (colour=0.018 0.170 0.620), t-shirt (colour=0.013 0.530 0.580), hockey skates (colour=0.950 0.240 0.004)", [[0.013, 0.530, 0.580], [0.018, 0.170, 0.620], [0.950, 0.240, 0.004]]),
    (FIGHTERS[0], "slim cords (colour=0.013 0.530 0.580), fitted t-shirt (colour=0.860 0.006 0.250), combat boots (colour=0.170 0.040 0.530)", [[0.860, 0.006, 0.250], [0.013, 0.530, 0.580], [0.170, 0.040, 0.530]]),
    (FIGHTERS[1], "slim jeans (colour=0.170 0.040 0.530), fitted t-shirt (colour=0.950 0.240 0.004), work boots (colour=0.900 0.700 0.015)", [[0.950, 0.240, 0.004], [0.170, 0.040, 0.530], [0.900, 0.700, 0.015]]),
    (FIGHTERS[2], "slim cords (colour=0.018 0.170 0.620), boxy t-shirt (colour=0.290 0.760 0.010), combat boots (colour=0.860 0.006 0.250)", [[0.290, 0.760, 0.010], [0.018, 0.170, 0.620], [0.860, 0.006, 0.250]]),
    ("Marisol", "denim shorts (colour=0.170 0.040 0.530), tank top (colour=0.900 0.700 0.015), canvas high tops (colour=0.013 0.530 0.580)", [[0.900, 0.700, 0.015], [0.170, 0.040, 0.530], [0.013, 0.530, 0.580]]),
    ("Nikolai", "slim jeans (colour=0.018 0.170 0.620), fitted t-shirt (colour=0.900 0.700 0.015), work boots (colour=0.950 0.240 0.004)", [[0.900, 0.700, 0.015], [0.018, 0.170, 0.620], [0.950, 0.240, 0.004]]),
    ("Hyejin", "capris (colour=0.950 0.085 0.075), baby tee (colour=0.013 0.530 0.580), ballet flats (colour=0.900 0.700 0.015)", [[0.013, 0.530, 0.580], [0.950, 0.085, 0.075], [0.900, 0.700, 0.015]]),
    ("Kwaku", "fitted dress pants (colour=0.013 0.530 0.580), fitted dress shirt (colour=0.950 0.240 0.004), loafers (colour=0.170 0.040 0.530)", [[0.950, 0.240, 0.004], [0.013, 0.530, 0.580], [0.170, 0.040, 0.530]]),
    ("Colette", "capris (colour=0.170 0.040 0.530), blouse (colour=0.290 0.760 0.010), loafers (colour=0.950 0.085 0.075)", [[0.290, 0.760, 0.010], [0.170, 0.040, 0.530], [0.950, 0.085, 0.075]]),
    ("Farhad", "cords (colour=0.950 0.240 0.004), boxy t-shirt (colour=0.018 0.170 0.620), court sneakers (colour=0.290 0.760 0.010)", [[0.018, 0.170, 0.620], [0.950, 0.240, 0.004], [0.290, 0.760, 0.010]]),
    ("Malia", "cords (colour=0.013 0.530 0.580), boxy t-shirt (colour=0.950 0.085 0.075), runners (colour=0.170 0.040 0.530)", [[0.950, 0.085, 0.075], [0.013, 0.530, 0.580], [0.170, 0.040, 0.530]]),
    ("Anton", "fitted dress pants (colour=0.170 0.040 0.530), fitted dress shirt (colour=0.013 0.530 0.580), chelsea boots (colour=0.950 0.240 0.004)", [[0.013, 0.530, 0.580], [0.170, 0.040, 0.530], [0.950, 0.240, 0.004]]),
    ("Nazanin", "denim shorts (colour=0.950 0.240 0.004), tank top (colour=0.013 0.530 0.580), canvas high tops (colour=0.900 0.700 0.015)", [[0.013, 0.530, 0.580], [0.950, 0.240, 0.004], [0.900, 0.700, 0.015]]),
    ("Kamal", "bootcut jeans (colour=0.018 0.170 0.620), t-shirt (colour=0.950 0.240 0.004), work boots (colour=0.900 0.700 0.015)", [[0.950, 0.240, 0.004], [0.018, 0.170, 0.620], [0.900, 0.700, 0.015]]),
    ("Klara", "capris (colour=0.290 0.760 0.010), boxy t-shirt (colour=0.170 0.040 0.530), runners (colour=0.950 0.240 0.004)", [[0.170, 0.040, 0.530], [0.290, 0.760, 0.010], [0.950, 0.240, 0.004]]),
    ("Reza", "shorts (colour=0.013 0.530 0.580), fitted t-shirt (colour=0.900 0.700 0.015), runners (colour=0.860 0.006 0.250)", [[0.900, 0.700, 0.015], [0.013, 0.530, 0.580], [0.860, 0.006, 0.250]]),
    ("Navid", "fitted dress pants (colour=0.170 0.040 0.530), fitted dress shirt (colour=0.900 0.700 0.015), loafers (colour=0.013 0.530 0.580)", [[0.900, 0.700, 0.015], [0.170, 0.040, 0.530], [0.013, 0.530, 0.580]]),
    ("Casimir", "fitted dress pants (colour=0.018 0.170 0.620), fitted dress shirt (colour=0.170 0.040 0.530), loafers (colour=0.950 0.240 0.004)", [[0.170, 0.040, 0.530], [0.018, 0.170, 0.620], [0.950, 0.240, 0.004]]),
    ("Roya", "capris (colour=0.860 0.006 0.250), blouse (colour=0.013 0.530 0.580), ballet flats (colour=0.900 0.700 0.015)", [[0.013, 0.530, 0.580], [0.860, 0.006, 0.250], [0.900, 0.700, 0.015]]),
    ("Altan", "cords (colour=0.900 0.700 0.015), t-shirt (colour=0.018 0.170 0.620), work boots (colour=0.950 0.085 0.075)", [[0.018, 0.170, 0.620], [0.900, 0.700, 0.015], [0.950, 0.085, 0.075]]),
    ("Sorcha", "jeans (colour=0.170 0.040 0.530), baby tee (colour=0.950 0.240 0.004), skate shoes (colour=0.290 0.760 0.010)", [[0.950, 0.240, 0.004], [0.170, 0.040, 0.530], [0.290, 0.760, 0.010]]),
    ("Yusuf", "slim cords (colour=0.018 0.170 0.620), fitted dress shirt (colour=0.950 0.085 0.075), chelsea boots (colour=0.900 0.700 0.015)", [[0.950, 0.085, 0.075], [0.018, 0.170, 0.620], [0.900, 0.700, 0.015]]),
    ("Jelani", "shorts (colour=0.950 0.085 0.075), muscle tank (colour=0.900 0.700 0.015), runners (colour=0.018 0.170 0.620)", [[0.900, 0.700, 0.015], [0.950, 0.085, 0.075], [0.018, 0.170, 0.620]]),
    ("Zofia", "denim shorts (colour=0.860 0.006 0.250), boxy t-shirt (colour=0.290 0.760 0.010), court sneakers (colour=0.170 0.040 0.530)", [[0.290, 0.760, 0.010], [0.860, 0.006, 0.250], [0.170, 0.040, 0.530]]),
    ("Andre", "slim jeans (colour=0.013 0.530 0.580), fitted t-shirt (colour=0.170 0.040 0.530), combat boots (colour=0.290 0.760 0.010)", [[0.170, 0.040, 0.530], [0.013, 0.530, 0.580], [0.290, 0.760, 0.010]]),
    ("Makena", "capris (colour=0.950 0.240 0.004), blouse (colour=0.018 0.170 0.620), ballet flats (colour=0.013 0.530 0.580)", [[0.018, 0.170, 0.620], [0.950, 0.240, 0.004], [0.013, 0.530, 0.580]]),
];

/// The quieter set (`Clothes::Dark`).
const DARK: [Wears; 47] = [
    ("Mateo", "slim jeans (colour=0.030 0.038 0.060), black t-shirt, skate shoes", [[0.022, 0.022, 0.024], [0.030, 0.038, 0.060], [0.03, 0.03, 0.03]]),
    ("Selene", "black leggings (colour=0.022 0.023 0.028), long sleeve top (colour=0.010 0.105 0.115), canvas high tops", [[0.010, 0.105, 0.115], [0.022, 0.023, 0.028], [0.014, 0.014, 0.016]]),
    ("Thalia", "sun dress (colour=0.120 0.012 0.030; second=0.120 0.012 0.030; length=0.45), ballet flats", [[0.120, 0.012, 0.030], [0.120, 0.012, 0.030], [0.02, 0.02, 0.02]]),
    ("Imani", "fitted capris (colour=0.035 0.037 0.045), stretch t-shirt (colour=0.62 0.10 0.075), court sneakers", [[0.62, 0.10, 0.075], [0.035, 0.037, 0.045], [0.70, 0.69, 0.66]]),
    ("Leander", "fitted dress pants (colour=0.030 0.032 0.040), fitted dress shirt (colour=0.11 0.17 0.26), loafers", [[0.11, 0.17, 0.26], [0.030, 0.032, 0.040], [0.03, 0.015, 0.01]]),
    ("Vesna", "skater skirt (colour=0.020 0.020 0.024; length=0.3), baby tee (colour=0.20 0.075 0.30), combat boots", [[0.20, 0.075, 0.30], [0.020, 0.020, 0.024], [0.015, 0.015, 0.015]]),
    ("Kenji", "slim cords (colour=0.040 0.046 0.040), fitted t-shirt (colour=0.055 0.060 0.070), runners", [[0.055, 0.060, 0.070], [0.040, 0.046, 0.040], [0.05, 0.05, 0.06]]),
    ("Tunde", "slim cords (colour=0.035 0.030 0.034), fitted hawaiian shirt, canvas high tops", [[0.02, 0.06, 0.09], [0.035, 0.030, 0.034], [0.014, 0.014, 0.016]]),
    ("Signe", "denim shorts, blouse (colour=0.46 0.24 0.045), canvas high tops", [[0.46, 0.24, 0.045], [0.05, 0.08, 0.15], [0.014, 0.014, 0.016]]),
    ("Arjun", "shorts (colour=0.012 0.016 0.035), fitted t-shirt (colour=0.40 0.030 0.028), runners", [[0.40, 0.030, 0.028], [0.012, 0.016, 0.035], [0.10, 0.15, 0.19]]),
    ("Zuri", "shorts (colour=0.016 0.016 0.018), fitted t-shirt (colour=0.030 0.16 0.24), runners", [[0.030, 0.16, 0.24], [0.016, 0.016, 0.018], [0.10, 0.15, 0.19]]),
    ("Lachlan", "shorts (colour=0.030 0.040 0.030), fitted t-shirt (colour=0.50 0.32 0.040), runners", [[0.50, 0.32, 0.040], [0.030, 0.040, 0.030], [0.10, 0.15, 0.19]]),
    ("Noelani", "denim shorts, fitted t-shirt (colour=0.42 0.10 0.16), skate shoes", [[0.42, 0.10, 0.16], [0.05, 0.08, 0.15], [0.03, 0.03, 0.03]]),
    ("Casper", "slim cords (colour=0.060 0.045 0.028), hoodie (colour=0.055 0.095 0.075), skate shoes", [[0.055, 0.095, 0.075], [0.060, 0.045, 0.028], [0.03, 0.03, 0.03]]),
    ("Haru", "jeans (colour=0.050 0.085 0.165), boxy t-shirt (colour=0.050 0.105 0.115), court sneakers", [[0.050, 0.105, 0.115], [0.050, 0.085, 0.165], [0.70, 0.69, 0.66]]),
    ("Keola", "cords (colour=0.060 0.045 0.028), t-shirt (colour=0.050 0.105 0.115), hockey skates", [[0.050, 0.105, 0.115], [0.060, 0.045, 0.028], [0.020, 0.021, 0.024]]),
    ("Nia", "cords (colour=0.034 0.036 0.044), t-shirt (colour=0.42 0.10 0.16), hockey skates", [[0.42, 0.10, 0.16], [0.034, 0.036, 0.044], [0.020, 0.021, 0.024]]),
    ("Jabari", "cords (colour=0.040 0.046 0.040), t-shirt (colour=0.50 0.32 0.040), hockey skates", [[0.50, 0.32, 0.040], [0.040, 0.046, 0.040], [0.020, 0.021, 0.024]]),
    (ON_SKATES, "jeans (colour=0.030 0.038 0.060), black t-shirt, hockey skates", [[0.022, 0.022, 0.024], [0.030, 0.038, 0.060], [0.020, 0.021, 0.024]]),
    ("Paloma", "slim cords (colour=0.020 0.018 0.022), fisherman sweater (colour=0.20 0.055 0.040), loafers", [[0.20, 0.055, 0.040], [0.020, 0.018, 0.022], [0.03, 0.015, 0.01]]),
    ("Soren", "slim cords (colour=0.050 0.034 0.022), fitted t-shirt (colour=0.12 0.19 0.29), chelsea boots", [[0.12, 0.19, 0.29], [0.050, 0.034, 0.022], [0.03, 0.02, 0.012]]),
    ("Noor", "slim jeans (colour=0.022 0.024 0.030), fitted t-shirt (colour=0.36 0.30 0.20), canvas high tops", [[0.36, 0.30, 0.20], [0.022, 0.024, 0.030], [0.014, 0.014, 0.016]]),
    (FIGHTERS[0], "slim cords (colour=0.030 0.032 0.030), black t-shirt, combat boots", [[0.022, 0.022, 0.024], [0.030, 0.032, 0.030], [0.015, 0.015, 0.015]]),
    (FIGHTERS[1], "slim jeans (colour=0.030 0.038 0.060), fitted t-shirt (colour=0.060 0.075 0.050), work boots", [[0.060, 0.075, 0.050], [0.030, 0.038, 0.060], [0.05, 0.03, 0.02]]),
    (FIGHTERS[2], "slim cords (colour=0.024 0.024 0.028), boxy t-shirt (colour=0.16 0.020 0.025), combat boots", [[0.16, 0.020, 0.025], [0.024, 0.024, 0.028], [0.015, 0.015, 0.015]]),
    ("Marisol", "denim shorts (colour=0.050 0.080 0.150), tank top (colour=0.300 0.050 0.070), canvas high tops (colour=0.014 0.014 0.016)", [[0.300, 0.050, 0.070], [0.050, 0.080, 0.150], [0.014, 0.014, 0.016]]),
    ("Nikolai", "slim jeans (colour=0.030 0.038 0.060), fitted t-shirt (colour=0.080 0.070 0.055), work boots (colour=0.050 0.030 0.020)", [[0.080, 0.070, 0.055], [0.030, 0.038, 0.060], [0.050, 0.030, 0.020]]),
    ("Hyejin", "capris (colour=0.030 0.030 0.034), baby tee (colour=0.300 0.280 0.260), ballet flats (colour=0.020 0.020 0.020)", [[0.300, 0.280, 0.260], [0.030, 0.030, 0.034], [0.020, 0.020, 0.020]]),
    ("Kwaku", "fitted dress pants (colour=0.040 0.036 0.032), fitted dress shirt (colour=0.420 0.400 0.360), loafers (colour=0.030 0.015 0.010)", [[0.420, 0.400, 0.360], [0.040, 0.036, 0.032], [0.030, 0.015, 0.010]]),
    ("Colette", "capris (colour=0.026 0.028 0.036), blouse (colour=0.090 0.130 0.110), loafers (colour=0.030 0.015 0.010)", [[0.090, 0.130, 0.110], [0.026, 0.028, 0.036], [0.030, 0.015, 0.010]]),
    ("Farhad", "cords (colour=0.050 0.040 0.030), boxy t-shirt (colour=0.100 0.140 0.200), court sneakers (colour=0.700 0.690 0.660)", [[0.100, 0.140, 0.200], [0.050, 0.040, 0.030], [0.700, 0.690, 0.660]]),
    ("Malia", "cords (colour=0.022 0.024 0.030), boxy t-shirt (colour=0.240 0.090 0.200), runners (colour=0.050 0.050 0.060)", [[0.240, 0.090, 0.200], [0.022, 0.024, 0.030], [0.050, 0.050, 0.060]]),
    ("Anton", "fitted dress pants (colour=0.034 0.036 0.042), fitted dress shirt (colour=0.180 0.080 0.060), chelsea boots (colour=0.030 0.020 0.012)", [[0.180, 0.080, 0.060], [0.034, 0.036, 0.042], [0.030, 0.020, 0.012]]),
    ("Nazanin", "denim shorts (colour=0.050 0.080 0.150), tank top (colour=0.050 0.170 0.160), canvas high tops (colour=0.030 0.024 0.020)", [[0.050, 0.170, 0.160], [0.050, 0.080, 0.150], [0.030, 0.024, 0.020]]),
    ("Kamal", "bootcut jeans (colour=0.030 0.038 0.060), t-shirt (colour=0.120 0.080 0.050), work boots (colour=0.030 0.024 0.020)", [[0.120, 0.080, 0.050], [0.030, 0.038, 0.060], [0.030, 0.024, 0.020]]),
    ("Klara", "capris (colour=0.040 0.044 0.036), boxy t-shirt (colour=0.300 0.110 0.040), runners (colour=0.030 0.024 0.020)", [[0.300, 0.110, 0.040], [0.040, 0.044, 0.036], [0.030, 0.024, 0.020]]),
    ("Reza", "shorts (colour=0.020 0.022 0.028), fitted t-shirt (colour=0.420 0.360 0.240), runners (colour=0.030 0.024 0.020)", [[0.420, 0.360, 0.240], [0.020, 0.022, 0.028], [0.030, 0.024, 0.020]]),
    ("Navid", "fitted dress pants (colour=0.036 0.032 0.030), fitted dress shirt (colour=0.260 0.270 0.290), loafers (colour=0.030 0.024 0.020)", [[0.260, 0.270, 0.290], [0.036, 0.032, 0.030], [0.030, 0.024, 0.020]]),
    ("Casimir", "fitted dress pants (colour=0.018 0.018 0.020), fitted dress shirt (colour=0.032 0.032 0.036), loafers (colour=0.030 0.024 0.020)", [[0.032, 0.032, 0.036], [0.018, 0.018, 0.020], [0.030, 0.024, 0.020]]),
    ("Roya", "capris (colour=0.060 0.045 0.034), blouse (colour=0.360 0.090 0.110), ballet flats (colour=0.030 0.024 0.020)", [[0.360, 0.090, 0.110], [0.060, 0.045, 0.034], [0.030, 0.024, 0.020]]),
    ("Altan", "cords (colour=0.050 0.080 0.150), t-shirt (colour=0.070 0.100 0.160), work boots (colour=0.030 0.024 0.020)", [[0.070, 0.100, 0.160], [0.050, 0.080, 0.150], [0.030, 0.024, 0.020]]),
    ("Sorcha", "jeans (colour=0.030 0.038 0.060), baby tee (colour=0.170 0.070 0.220), skate shoes (colour=0.030 0.024 0.020)", [[0.170, 0.070, 0.220], [0.030, 0.038, 0.060], [0.030, 0.024, 0.020]]),
    ("Yusuf", "slim cords (colour=0.040 0.044 0.036), fitted dress shirt (colour=0.090 0.120 0.180), chelsea boots (colour=0.030 0.024 0.020)", [[0.090, 0.120, 0.180], [0.040, 0.044, 0.036], [0.030, 0.024, 0.020]]),
    ("Jelani", "shorts (colour=0.020 0.022 0.028), muscle tank (colour=0.460 0.050 0.040), runners (colour=0.030 0.024 0.020)", [[0.460, 0.050, 0.040], [0.020, 0.022, 0.028], [0.030, 0.024, 0.020]]),
    ("Zofia", "denim shorts (colour=0.036 0.032 0.030), boxy t-shirt (colour=0.520 0.500 0.450), court sneakers (colour=0.030 0.024 0.020)", [[0.520, 0.500, 0.450], [0.036, 0.032, 0.030], [0.030, 0.024, 0.020]]),
    ("Andre", "slim jeans (colour=0.018 0.018 0.020), fitted t-shirt (colour=0.060 0.070 0.060), combat boots (colour=0.030 0.024 0.020)", [[0.060, 0.070, 0.060], [0.018, 0.018, 0.020], [0.030, 0.024, 0.020]]),
    ("Makena", "capris (colour=0.060 0.045 0.034), blouse (colour=0.050 0.200 0.090), ballet flats (colour=0.030 0.024 0.020)", [[0.050, 0.200, 0.090], [0.060, 0.045, 0.034], [0.030, 0.024, 0.020]]),
];

/// The player's own clothes, but skates for shoes.
pub const ON_SKATES: &str = "on skates";
/// The player's kit, in a hockey team.
pub const IN_KIT: &str = "in a team";

/// What fighters wear, for many of them each.
pub const FIGHTERS: [&str; 3] = ["first fighter", "second fighter", "third fighter"];

/// The set people wear now, a [`Clothes`].
static CHOSEN: AtomicU8 = AtomicU8::new(Clothes::Colorful as u8);

/// Which set everyone wears from now on. [`keep_dressed`] changes them.
pub fn choose(set: Clothes) {
    CHOSEN.store(set as u8, Relaxed);
}

pub(super) fn chosen() -> Clothes {
    if CHOSEN.load(Relaxed) == Clothes::Dark as u8 { Clothes::Dark } else { Clothes::Colorful }
}

/// How coarse the cloth is cut, metres.
const EDGE: f32 = 0.028;

/// What `name` wears of a set, and its colours: a team has its kit, whatever others choose.
fn worn(set: Clothes, name: &str) -> Option<(String, [[f32; 3]; 3])> {
    if name == IN_KIT {
        return Some((FOXES.outfit(GUEST, false), FOXES.colours()));
    }
    if let Some(kit) = uniform(name) {
        return Some(kit);
    }
    match set {
        Clothes::Colorful => &COLORFUL,
        Clothes::Dark => &DARK,
    }
    .iter()
    .find(|w| w.0 == name)
    .map(|w| (w.1.to_string(), w.2))
}

/// Paints the colours of their clothes on `o`.
pub fn painted(name: &str, o: &mut Outfit) {
    painted_in(chosen(), name, o);
}

pub(super) fn painted_in(set: Clothes, name: &str, o: &mut Outfit) {
    if let Some((_, [top, bottom, shoes])) = worn(set, name) {
        (o.top, o.bottom, o.shoes) = (top, bottom, shoes);
    }
}

/// The opt-out is useful for measuring the cost of garment simulation.
pub(super) fn sewn() -> bool {
    !std::env::var("FP_SEWN").is_ok_and(|v| v == "0")
}

/// The clothes of `name`, cut for `of`: out of the file, or hung now, for as long as they are
/// `wanted`. `who` names the file: of all that begin so, only the newest of each set is kept.
pub fn clothes(name: &str, who: &str, of: &Fitting, wanted: &dyn Fn() -> bool) -> Option<Clothed> {
    // `FP_SEWN=0`: everybody keeps the clothes that are painted on, to see what the real ones cost.
    if !sewn() {
        return None;
    }
    clothes_in(chosen(), name, who, of, wanted).map(|(clothes, _)| clothes)
}

/// The launch may request the player's clothes before the renderer has
/// applied the matching global settings. Keep the recipe and key together.
pub(super) fn clothes_in(set: Clothes, name: &str, who: &str, of: &Fitting, wanted: &dyn Fn() -> bool) -> Option<(Clothed, &'static str)> {
    outfit_for(set, name, who, of, wanted, Pass::Direct)
}

fn outfit_for(set: Clothes, name: &str, who: &str, of: &Fitting, wanted: &dyn Fn() -> bool, pass: Pass) -> Option<(Clothed, &'static str)> {
    hung_from(&worn(set, name)?.0, &format!("{who}-{set:?}"), of, wanted, pass)
}

/// Any outfit, in the words of [`tailored::Outfit::parse`], as [`clothes`] does it. `kind` names the file.
pub fn hung(outfit: &str, kind: &str, of: &Fitting, wanted: &dyn Fn() -> bool) -> Option<Clothed> {
    hung_from(outfit, kind, of, wanted, Pass::Direct).map(|(clothes, _)| clothes)
}

// The first outfit must never queue behind a simulated crowd in another
// live session. Serialize NPC fits separately from player fits. Two sessions
// writing the same cache file must always agree on its slot.
fn fitting_slot(kind: &str) -> &'static Mutex<()> {
    static PLAYER_FIT: Mutex<()> = Mutex::new(());
    static HANGING: Mutex<()> = Mutex::new(());
    if kind.strip_prefix(super::people::PLAYER).is_some_and(|s| s.starts_with('-')) {
        &PLAYER_FIT
    } else {
        &HANGING
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// Single garment, including the player's initial outfit.
    Direct,
    /// Never wait for a sewing slot.
    Cached,
    /// Already checked outside the lock. Check again with the slot held.
    Missing,
}

fn hung_from(outfit: &str, kind: &str, of: &Fitting, wanted: &dyn Fn() -> bool, pass: Pass) -> Option<(Clothed, &'static str)> {
    if !wanted() { return None; }
    let outfit = tailored::Outfit::parse(outfit).ok()?;
    // Tests leave nothing behind.
    let dir = folder().filter(|_| !cfg!(test));
    let file_prefix = format!("clothes-{kind}-");
    let file = dir.as_ref().map(|d| d.join(format!("{file_prefix}{:016x}.bin", Attire::key(&of.person, &outfit, EDGE, false))));
    let read = || file.as_ref().and_then(|f| std::fs::read(f).ok()).and_then(|b| Attire::from_bytes(&b, &of.person, &outfit));
    if pass != Pass::Missing && let Some(a) = read() {
        return Some((of.put_on(a)?, "hit"));
    }
    if pass == Pass::Cached {
        return None;
    }
    let guard = fitting_slot(kind).lock().unwrap_or_else(|e| e.into_inner());
    if !wanted() { return None; }
    // Another fitting may have completed while this one waited.
    if let Some(a) = read() {
        drop(guard);
        return Some((of.put_on(a)?, "hit"));
    }
    foreplay_drape::use_threads(1);
    let from = Instant::now();
    let a = Attire::new(&of.person, &outfit, EDGE, false, wanted).ok()??;
    crate::load_log::note(&format!("[clothes] {file_prefix} hung in {:.1} s", from.elapsed().as_secs_f32()));
    if let (Some(d), Some(f)) = (&dir, &file)
        && let Err(e) = keep(d, &file_prefix, f, &a.to_bytes())
    {
        eprintln!("clothes: {file_prefix} not kept in {}: {e}", f.display());
    }
    drop(guard);
    Some((of.put_on(a)?, "cooked"))
}

/// Dresses everybody of `who` (what `put` knows them by, their name, the name of their file, their
/// body), and again whenever another set is chosen, until they are no longer `wanted` or `put`
/// says no. For a worker thread.
pub fn keep_dressed<T: Copy>(who: &[(T, &str, String, Fitting)], wanted: &dyn Fn() -> bool, put: impl FnMut(T, Clothed) -> bool) {
    keep_dressed_with(who, wanted, put, || true);
}

/// Run the crowd's hair upgrades once, after cached clothes but before slow
/// fittings. They also run with FP_SEWN=0 and with an entirely warm cache.
pub(super) fn keep_dressed_with<T: Copy>(
    who: &[(T, &str, String, Fitting)],
    wanted: &dyn Fn() -> bool,
    mut put: impl FnMut(T, Clothed) -> bool,
    after_hits: impl FnOnce() -> bool,
) {
    let mut once = Some(after_hits);
    while wanted() {
        let set = chosen();
        let active = || wanted() && chosen() == set;
        let result = dress_group(
            if sewn() { who } else { &[] },
            &active,
            |(_, name, file, of), pass| outfit_for(set, name, file, of, &active, pass).map(|(c, _)| c),
            |(id, ..), c| put(*id, c),
            || once.take().is_none_or(|run| run()),
        );
        match result {
            Group::Closed => return,
            Group::Changed => continue,
            Group::Done => {}
        }
        // Pictures wait for this to end.
        if std::env::var_os("FP_WAIT_MODELS").is_some() {
            return;
        }
        while chosen() == set {
            if !wanted() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Group {
    Done,
    Changed,
    Closed,
}

// Retain the exact actor and file for each miss. Only hold one decoded outfit
// at a time, delivering each before reading the next. A palette change may
// interrupt either a cache read or the solver, so check again before sending.
fn dress_group<T, C>(
    who: &[T],
    active: &dyn Fn() -> bool,
    mut load: impl FnMut(&T, Pass) -> Option<C>,
    mut put: impl FnMut(&T, C) -> bool,
    after_hits: impl FnOnce() -> bool,
) -> Group {
    let mut missing = Vec::new();
    for actor in who {
        if !active() { return Group::Changed; }
        let ready = load(actor, Pass::Cached);
        if !active() { return Group::Changed; }
        if let Some(clothes) = ready {
            if !put(actor, clothes) { return Group::Closed; }
        } else {
            missing.push(actor);
        }
    }
    if !active() { return Group::Changed; }
    if !after_hits() { return Group::Closed; }
    for actor in missing {
        if !active() { return Group::Changed; }
        let ready = load(actor, Pass::Missing);
        if !active() { return Group::Changed; }
        if let Some(clothes) = ready && !put(actor, clothes) { return Group::Closed; }
    }
    if active() { Group::Done } else { Group::Changed }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::band::PLAYERS;
    use crate::play::people::{PLAYER, STORY, TOWN};
    use crate::play::pitch::{FOOTBALLERS, HACKERS, ROLLERS, SKATERS};

    #[test]
    fn cached_wardrobes_pass_misses_and_keep_their_owner() {
        let sent = std::cell::RefCell::new(Vec::new());
        let result = dress_group(
            &[14, 11, 22, 17],
            &|| true,
            |&id, pass| match pass {
                Pass::Cached => (id % 2 == 1).then_some(id * 10),
                Pass::Missing => {
                    assert!(sent.borrow().starts_with(&[11, 17, -1]));
                    Some(id * 10)
                }
                Pass::Direct => unreachable!(),
            },
            |&id, clothes| {
                assert_eq!(clothes, id * 10);
                sent.borrow_mut().push(id);
                true
            },
            || { sent.borrow_mut().push(-1); true },
        );
        assert_eq!(result, Group::Done);
        assert_eq!(sent.into_inner(), [11, 17, -1, 14, 22]);
    }

    #[test]
    fn hair_still_arrives_with_warm_or_disabled_clothes() {
        for group in [&[1, 2][..], &[]] {
            let mut upgraded = false;
            let result = dress_group(
                group, &|| true,
                |&id, pass| { assert_eq!(pass, Pass::Cached); Some(id) },
                |&id, c| { assert_eq!(id, c); true },
                || { upgraded = true; true },
            );
            assert_eq!(result, Group::Done);
            assert!(upgraded);
        }
    }

    #[test]
    fn wardrobe_change_cancels_old_cache_and_fit_results() {
        for change in [Pass::Cached, Pass::Missing] {
            let active = std::cell::Cell::new(true);
            let result = dress_group(
                &[1, 2], &|| active.get(),
                |_, pass| {
                    if pass != change { return None; }
                    active.set(false);
                    Some(())
                },
                |_, _| panic!("stale outfit delivered"), || true,
            );
            assert_eq!(result, Group::Changed);
        }
        let result = dress_group(
            &[1, 2], &|| true, |&id, _| Some(id),
            |_, id| { assert_eq!(id, 1); false },
            || panic!("receiver already closed"),
        );
        assert_eq!(result, Group::Closed);
    }

    #[test]
    fn player_fitting_never_queues_behind_the_crowd() {
        let player = fitting_slot(&format!("{PLAYER}-Colorful"));
        assert!(std::ptr::eq(player, fitting_slot(&format!("{PLAYER}-Dark"))));
        for name in TOWN.iter().chain(&STORY) {
            assert!(!std::ptr::eq(player, fitting_slot(&format!("{name}-Colorful"))));
        }
    }

    #[test]
    fn everyone_has_clothes_of_their_own() {
        for set in [Clothes::Colorful, Clothes::Dark] {
            let mut seen = std::collections::HashSet::new();
            for name in TOWN.iter().chain(&STORY).chain([&PLAYER]).chain(&FIGHTERS).chain(&FOOTBALLERS).chain(&HACKERS).chain(&SKATERS).chain(&ROLLERS).chain([&ON_SKATES, &IN_KIT]).chain(PLAYERS.iter().map(|p| &p.0)) {
                let (text, _) = worn(set, name).unwrap_or_else(|| panic!("{name} has nothing to wear"));
                let o = tailored::Outfit::parse(&text).unwrap();
                assert_eq!(o.to_string().split(", ").count(), text.split(", ").count(), "{name}: a piece is not in the closet");
                assert!(seen.insert(o.to_string()), "{name} wears what somebody else has on");
            }
        }
    }

    #[test]
    fn colorful_is_what_people_wear() {
        assert_eq!(crate::settings::GraphicsSettings::default().clothes, Clothes::Colorful);
        for (name, _, colours) in &COLORFUL {
            for [r, g, b] in colours {
                let (most, least) = (r.max(*g).max(*b), r.min(*g).min(*b));
                assert!(most > 0.5 && least < 0.1 * most, "{name} wears something dull");
            }
        }
    }

    #[test]
    fn another_choice_changes_their_clothes() {
        let mut p = crate::play::people::GamePerson::named_in("Thalia", 50, |_| {}).unwrap();
        let mut tops = Vec::new();
        keep_dressed(&[((), "Thalia", "test".into(), p.fitting())], &|| true, |(), c| {
            p.change_into(c);
            let laid = p.lay(&Attire::stands(&p.person), bevy_math::Vec3::Y * 1.5, bevy_math::Quat::IDENTITY).unwrap();
            tops.push(p.wears(laid, 0.0, bevy_math::Mat4::IDENTITY)[0].mesh.vertices[0].color);
            choose(Clothes::Dark);
            tops.len() < 2
        });
        choose(Clothes::Colorful);
        assert!(tops[0] != tops[1], "{tops:?}");
    }

    /// Nobody's back comes through their clothes in the deep crouch of hockey: long sleeves on
    /// the ice, t-shirts on the street.
    #[test]
    fn skaters_stay_inside_their_clothes() {
        stay_inside([
            ("Viggo", "cords, fisherman sweater, hockey skates".into()),
            ("Elke", "jeans, nordic sweater, hockey skates".into()),
            ("Tomas", "cords, hoodie, hockey skates".into()),
        ]);
    }

    #[test]
    fn rollers_stay_inside_their_clothes() {
        stay_inside(ROLLERS.map(|n| (n, worn(Clothes::Colorful, n).unwrap().0)));
    }

    fn stay_inside(team: [(&'static str, String); 3]) {
        use bevy_math::{Vec2, Vec3};
        use std::collections::HashSet;
        use foreplay_motion::ball::{Ball, Goal, Make};
        use foreplay_motion::hockey::{Rink, Shinny, Skater};
        use foreplay_people::playing::Athlete;
        let all: Vec<_> = std::thread::scope(|s| {
            let one = |name: &'static str, wears: String| {
                let p = crate::play::people::GamePerson::named_in(name, 50, |o| painted(name, o)).unwrap().fitting().person;
                let o = tailored::Outfit::parse(&wears).unwrap();
                let a = Attire::new(&p, &o, EDGE, false, &|| true).unwrap().unwrap();
                (name, Athlete::new(&p).unwrap(), a, p)
            };
            let made: Vec<_> = team.into_iter().map(|(n, w)| s.spawn(move || one(n, w))).collect();
            made.into_iter().map(|m| m.join().unwrap()).collect()
        });
        let (half, corner) = (Vec2::new(7.0, 12.0), 3.5);
        let goals = vec![Goal::hockey(Vec3::Z * 9.4, std::f32::consts::PI), Goal::hockey(Vec3::NEG_Z * 9.4, 0.0)];
        let players = all.iter().enumerate().map(|(i, a)| Skater::new(a.1.build().clone(), Vec3::new(3.0 * i as f32 - 3.0, 0.0, 0.0), 0.0, 0.8, i as u32)).collect();
        let mut g = Shinny::new(players, Ball::of(Make::PUCK, Vec3::new(0.0, Make::PUCK_HIGH, 2.0)), goals, Rink { middle: Vec3::ZERO, half, corner }, 5);
        for (k, (name, mut me, mut attire, p)) in all.into_iter().enumerate() {
            let rest = p.rest_skin();
            let hidden: std::collections::HashSet<u32> = attire.hidden().iter().copied().collect();
            let floor = rest.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            let high = rest.iter().map(|p| p[1]).fold(f32::MIN, f32::max) - floor;
            // The trunk between the waist and the armpits.
            let seen: Vec<usize> = (0..rest.len()).filter(|i| !hidden.contains(&(*i as u32)) && (0.54..0.74).contains(&((rest[*i][1] - floor) / high)) && rest[*i][0].abs() < 0.2).collect();
            let (mut most, mut looks) = (0, 0);
            for i in 0..60 * 12 {
                g.step(1.0 / 60.0);
                let mats = p.bone_matrices(&me.pose_on_ice(&g.now[k])).unwrap();
                let mut skin = p.skin(&mats);
                attire.step(&mats, &mut skin, 1.0 / 60.0);
                if i % 45 != 0 {
                    continue;
                }
                let sewn = attire.draws();
                // Where a piece ends: skin next to a waistband, a hem or the opening of a sleeve is
                // beside that piece, not through it.
                let ends: Vec<HashSet<u32>> = sewn[..2].iter().map(|d| {
                    let mut sides = std::collections::HashMap::new();
                    for t in d.tris.iter() {
                        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                            *sides.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                        }
                    }
                    sides.into_iter().filter(|s| s.1 == 1).flat_map(|((a, b), _)| [a, b]).collect()
                }).collect();
                // Cloth well under other cloth is not drawn, and then nothing can come through it.
                let drawn: Vec<HashSet<u32>> = sewn[..2].iter().map(|d| d.tris.iter().flatten().copied().collect()).collect();
                let out = seen.iter().filter(|j| {
                    let s = Vec3::from(skin[**j]);
                    sewn[..2].iter().zip(&ends).zip(&drawn).any(|((d, ends), drawn)| {
                        let Some((k, c)) = d.at.iter().enumerate().filter(|(k, _)| drawn.contains(&(*k as u32))).min_by(|a, b| a.1.distance_squared(s).total_cmp(&b.1.distance_squared(s))) else { return false };
                        c.distance(s) < 0.05 && (s - *c).dot(d.normals[k]) > 0.003 && !ends.contains(&(k as u32))
                    })
                });
                most = most.max(out.count());
                looks += 1;
            }
            println!("{name}: {} points of the trunk are drawn, at most {most} of them come out in {looks} looks", seen.len());
            assert!(most < 12, "{name}: {most}");
        }
    }

    /// Put on in a game: covered skin is no longer drawn, the clothes go where the body goes, and
    /// half way between two places it is half way between two poses.
    #[test]
    fn clothes_go_where_the_body_goes() {
        use bevy_math::{Mat4, Quat, Vec3};
        use foreplay_anatomy::pose::affine_point;
        let mut p = crate::play::people::GamePerson::named_in("Thalia", 50, |o| painted("Thalia", o)).unwrap();
        let pose = Attire::stands(&p.person);
        let bare = p.fitting().person.mesh(&p.person.rest_skin()).indices.len();
        let c = clothes("Thalia", "test", &p.fitting(), &|| true).unwrap();
        p.change_into(c);
        assert!(p.is_clothed());
        let laid = p.lay(&pose, Vec3::Y * 1.5, Quat::IDENTITY).unwrap();
        let there = Mat4::from_rotation_translation(Quat::from_rotation_y(1.1), Vec3::new(4.0, 0.5, -3.0));
        let moved = laid.moved(there);
        let mut half = moved.clone();
        half.come_from(&laid, 0.5);
        for (m, k) in [(&moved, 1.0), (&half, 0.5)] {
            let bones = m.mats.iter().zip(&laid.mats).map(|(m, l)| (affine_point(m, [0.1, 1.2, 0.0]), affine_point(l, [0.1, 1.2, 0.0])));
            for (now, from) in bones.chain(m.skin.iter().copied().zip(laid.skin.iter().copied())) {
                let from = Vec3::from(from);
                assert!(Vec3::from(now).distance(from.lerp(there.transform_point3(from), k)) < 1e-3);
            }
        }
        let here = p.wears(laid.clone(), 0.0, Mat4::IDENTITY);
        let gone = p.wears(moved, 0.0, Mat4::IDENTITY);
        let skin = here.len() - 3;
        // from afar fewer triangles cover the same: seen from the front, every spot that had cloth has it
        p.from = 60.0;
        let light = p.wears(laid, 0.0, Mat4::IDENTITY);
        let cover = |draws: &[crate::play::DynDraw]| {
            let mut on = std::collections::HashSet::new();
            for m in draws.iter().map(|d| &d.mesh) {
                for t in m.indices.chunks_exact(3) {
                    let c = [0, 1, 2].map(|k| Vec3::from(m.vertices[t[k] as usize].pos));
                    for (u, v) in (0..=8).flat_map(|i| (0..=8 - i).map(move |k| (i as f32 / 8.0, k as f32 / 8.0))) {
                        let q = (c[0] + (c[1] - c[0]) * u + (c[2] - c[0]) * v) / 0.02;
                        on.insert((q.x.floor() as i32, q.y.floor() as i32));
                    }
                }
            }
            on
        };
        let (many, few) = [&here, &light].map(|d| d[..skin].iter().map(|d| d.mesh.indices.len() / 3).sum::<usize>()).into();
        let (whole, thin) = (cover(&here[..skin]), cover(&light[..skin]));
        let lost = whole.difference(&thin).count() as f32 / whole.len() as f32;
        println!("{few} of {many} triangles, {lost:.3} of the cloth not covered");
        assert!(few * 5 < many * 2 && lost < 0.02, "{few} of {many}, {lost}");
        assert!(skin >= 3 && here[skin].mesh.indices.len() < bare * 9 / 10, "{skin} {bare}");
        for (a, b) in here[..skin].iter().zip(&gone) {
            for (v, w) in a.mesh.vertices.iter().zip(&b.mesh.vertices).step_by(50) {
                let far = there.transform_point3(v.pos.into()).distance(w.pos.into());
                assert!(far < 0.03, "{far} m off");
            }
        }
    }
}
