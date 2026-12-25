// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Finds real head shapes with ideal proportions and prints their numbers for
//! the "genny" cast (`src/face_ideal_cast.rs`), then measures the finished cast.
//!
//! `cargo run --release -p foreplay-persona --example ideal_faces`

use bevy_math::Vec3;
use foreplay_people::ScanFaces;
use foreplay_people::basis::Basis;
use foreplay_persona::face_cast::{all_cast, cast_person};
use foreplay_persona::face_ideal::{FaceSizes, IDEAL_MAN, IDEAL_WOMAN, SIZE_NAMES, ideal_face, rarity};

/// Who to start from: name, seed, sex, how much each group of scans counts
/// (Middle Eastern, Asian, white, black), own variety, body mass index, and how
/// much of what sets their own sizes apart from the ideal stays. Averages are
/// mild, so the last number leans further toward the groups (1 = not).
type Start = (&'static str, u64, f32, [f32; 4], f32, f32, f32, f32);

const PEOPLE: [Start; 100] = [
    ("Thalia", 11, 0.0, [0.3, 0.0, 1.0, 0.0], 0.8, 18.5, 0.12, 1.0),
    ("Selene", 23, 0.0, [0.3, 1.0, 0.3, 0.0], 0.8, 18.5, 0.12, 1.0),
    ("Imani", 5, 0.0, [0.2, 0.0, 0.2, 1.0], 0.8, 18.5, 0.12, 1.0),
    ("Leander", 7, 1.0, [0.4, 0.0, 1.0, 0.0], 0.8, 20.5, 0.12, 1.0),
    ("Cyrus", 31, 1.0, [1.0, 0.0, 0.4, 0.0], 0.8, 20.5, 0.12, 1.0),
    ("Kenji", 14, 1.0, [0.1, 1.0, 0.3, 0.0], 0.8, 20.5, 0.12, 1.0),
    ("Noor", 41, 0.0, [1.0, 0.0, 0.0, 0.0], 1.0, 18.5, 0.3, 1.6),
    ("Zuri", 52, 0.0, [0.0, 0.0, 0.0, 1.0], 1.0, 18.5, 0.45, 1.6),
    ("Hana", 63, 0.0, [0.0, 1.0, 0.0, 0.0], 1.0, 18.5, 0.45, 1.6),
    ("Signe", 74, 0.0, [0.0, 0.0, 1.0, 0.0], 1.0, 18.0, 0.3, 1.6),
    ("Paloma", 85, 0.0, [0.6, 0.1, 0.4, 0.5], 1.0, 19.5, 0.3, 1.6),
    ("Vesna", 96, 0.0, [0.2, 0.0, 1.0, 0.0], 1.0, 20.0, 0.3, 1.6),
    ("Tunde", 17, 1.0, [0.0, 0.0, 0.0, 1.0], 1.0, 21.0, 0.4, 1.6),
    ("Mateo", 28, 1.0, [0.7, 0.3, 0.4, 0.2], 1.0, 20.5, 0.3, 1.6),
    ("Soren", 39, 1.0, [0.0, 0.0, 1.0, 0.0], 1.0, 21.0, 0.3, 1.6),
    ("Arjun", 50, 1.0, [1.0, 0.6, 0.0, 0.2], 1.0, 20.5, 0.3, 1.6),
    ("Haru", 61, 1.0, [0.0, 1.0, 0.0, 0.0], 1.0, 20.0, 0.45, 1.6),
    ("Viggo", 72, 1.0, [0.2, 0.0, 1.0, 0.0], 1.0, 21.5, 0.3, 1.6),
    // Characters: see [`APART`].
    ("Barnaby", 3101, 1.0, [1.0, 0.0, 0.5, 0.0], 0.9, 47.0, 0.6, 1.4),
    ("Dolores", 3102, 0.0, [0.2, 0.0, 1.0, 0.0], 0.9, 45.0, 0.6, 1.4),
    ("Quillon", 3103, 1.0, [0.0, 0.0, 1.0, 0.0], 0.9, 17.5, 0.6, 1.4),
    ("Odell", 3104, 1.0, [0.0, 0.0, 0.0, 1.0], 0.9, 43.0, 0.6, 1.4),
    ("Carlotta", 3105, 0.0, [1.0, 0.0, 0.2, 0.2], 0.9, 20.0, 0.6, 1.4),
    ("Tavita", 3106, 1.0, [0.0, 1.0, 0.0, 0.5], 0.9, 42.0, 0.6, 1.4),
    ("Tuyet", 3107, 0.0, [0.0, 1.4, 0.0, 0.0], 0.9, 17.5, 0.6, 1.4),
    ("Stig", 3108, 1.0, [0.0, 0.0, 1.0, 0.0], 0.9, 27.0, 0.6, 1.4),
    ("Mabel", 3109, 0.0, [0.0, 0.0, 0.0, 1.0], 0.9, 40.0, 0.6, 1.4),
    ("Rufus", 3110, 1.0, [0.0, 0.0, 1.0, 0.2], 0.9, 42.0, 0.6, 1.4),
    ("Ximena", 3111, 0.0, [0.3, 1.0, 0.2, 0.2], 0.9, 25.0, 0.6, 1.4),
    ("Emeka", 3112, 1.0, [0.0, 0.0, 0.0, 1.3], 0.9, 18.0, 0.6, 1.4),
    ("Perpetua", 3113, 0.0, [0.3, 0.0, 1.0, 0.0], 0.9, 17.0, 0.6, 1.4),
    ("Zoltan", 3114, 1.0, [0.8, 0.0, 0.7, 0.0], 0.9, 23.0, 0.6, 1.4),
    ("Josune", 3115, 0.0, [0.2, 0.0, 1.0, 0.1], 0.9, 32.0, 0.6, 1.4),
    ("Adoma", 3116, 0.0, [0.0, 0.0, 0.0, 1.2], 0.9, 20.0, 0.6, 1.4),
    ("Ravindra", 3117, 1.0, [1.0, 0.4, 0.0, 0.2], 0.9, 30.0, 0.6, 1.4),
    ("Gudrun", 3118, 0.0, [0.0, 0.0, 1.0, 0.0], 0.9, 50.0, 0.6, 1.4),
    ("Bolat", 3119, 1.0, [0.0, 1.4, 0.2, 0.0], 0.9, 28.0, 0.6, 1.4),
    ("Sunniva", 3120, 0.0, [0.0, 0.2, 1.0, 0.0], 0.9, 28.0, 0.6, 1.4),
    // Chosen from 800 for what mixes of the people above them could not reach.
    ("Omar", 1529, 1.0, [1.0, 0.0, 0.0, 0.0], 0.93, 35.2, 0.98, 1.6),
    ("Aiko", 1700, 0.0, [0.0, 1.0, 0.0, 0.0], 0.91, 26.3, 0.95, 1.8),
    ("Kwabena", 1063, 1.0, [0.0, 0.0, 0.0, 1.0], 0.96, 28.3, 0.95, 1.0),
    ("Samira", 1456, 0.0, [1.0, 0.0, 0.0, 0.0], 1.07, 35.0, 0.89, 1.6),
    ("Anders", 1099, 1.0, [0.7, 0.0, 1.0, 0.0], 0.93, 35.6, 0.98, 1.2),
    ("Amina", 1016, 0.0, [0.0, 0.0, 0.0, 1.0], 0.96, 35.8, 0.87, 1.7),
    ("Ruben", 1575, 1.0, [0.0, 0.8, 1.0, 0.0], 0.93, 17.7, 0.95, 1.8),
    ("Karim", 1789, 1.0, [1.0, 0.0, 0.0, 0.0], 1.01, 23.7, 0.85, 1.8),
    ("Takumi", 1771, 1.0, [0.0, 2.0, 0.0, 0.0], 1.05, 27.3, 0.96, 1.7),
    ("Abena", 1350, 0.0, [0.0, 0.0, 0.0, 1.0], 0.99, 21.8, 0.98, 1.8),
    ("Callum", 1677, 1.0, [0.0, 0.0, 1.0, 0.7], 1.02, 33.7, 0.81, 1.5),
    ("Nia", 1200, 0.0, [0.0, 0.0, 0.0, 1.0], 0.89, 39.4, 0.73, 1.3),
    ("Dariush", 1029, 1.0, [1.0, 1.0, 0.0, 0.0], 1.0, 33.9, 0.97, 1.1),
    ("Ingrid", 1302, 0.0, [0.0, 0.4, 1.0, 0.0], 1.01, 28.3, 0.83, 1.5),
    ("Yasmin", 1656, 0.0, [1.7, 0.0, 0.0, 0.0], 1.07, 39.7, 0.7, 1.5),
    ("Chidi", 1307, 1.0, [0.0, 0.6, 0.0, 1.0], 1.0, 22.5, 0.94, 1.1),
    ("Linh", 1670, 0.0, [0.0, 1.0, 0.0, 0.0], 0.93, 27.4, 0.92, 1.3),
    ("Solveig", 1112, 0.0, [0.0, 0.0, 1.0, 0.0], 1.1, 23.9, 0.7, 1.0),
    ("Ayo", 1550, 0.0, [0.0, 0.0, 0.0, 1.0], 1.01, 22.5, 0.96, 1.8),
    ("Minh", 1035, 1.0, [0.0, 1.0, 0.0, 0.0], 0.97, 27.3, 0.7, 1.7),
    ("Bao", 1297, 1.0, [0.0, 1.8, 0.0, 0.0], 1.04, 34.4, 0.88, 1.3),
    ("Jiro", 1309, 1.0, [0.0, 1.5, 0.0, 0.0], 1.07, 21.4, 0.91, 1.7),
    ("Thandi", 1066, 0.0, [0.0, 0.0, 0.0, 1.0], 1.06, 33.2, 0.69, 1.4),
    ("Desmond", 1253, 1.0, [0.0, 0.6, 0.0, 1.0], 1.07, 21.1, 0.95, 1.2),
    ("Idris", 1435, 1.0, [1.0, 0.0, 0.0, 0.0], 1.05, 26.7, 0.93, 1.3),
    ("Eshe", 1158, 0.0, [0.0, 0.6, 0.0, 1.0], 1.1, 18.9, 0.63, 1.3),
    ("Samir", 1263, 1.0, [1.0, 0.0, 0.0, 0.0], 1.06, 21.6, 0.9, 1.5),
    ("Dmitri", 1203, 1.0, [0.0, 0.0, 1.0, 0.0], 0.92, 28.7, 0.97, 1.4),
    ("Erik", 1365, 1.0, [0.0, 0.0, 1.0, 0.0], 0.92, 36.8, 0.94, 1.1),
    ("Shirin", 1010, 0.0, [1.0, 0.0, 0.0, 0.8], 1.1, 30.7, 0.89, 1.6),
    ("Oksana", 1476, 0.0, [0.0, 0.8, 1.0, 0.0], 1.06, 30.3, 0.83, 1.8),
    ("Jabari", 1003, 1.0, [0.0, 0.0, 0.0, 1.0], 1.07, 18.7, 0.69, 1.7),
    ("Sora", 1102, 0.0, [0.0, 1.0, 0.0, 0.0], 0.94, 18.3, 0.77, 1.6),
    ("Daichi", 1649, 1.0, [0.0, 1.0, 0.7, 0.0], 0.94, 35.6, 0.93, 1.2),
    ("Malik", 1457, 1.0, [0.0, 0.0, 0.0, 1.0], 1.02, 36.1, 0.82, 1.5),
    ("Farah", 1602, 0.0, [1.0, 0.0, 0.0, 0.0], 1.09, 17.2, 0.85, 1.4),
    ("Florian", 1177, 1.0, [0.0, 0.0, 1.0, 0.0], 0.92, 20.3, 0.94, 1.1),
    ("Fiona", 1340, 0.0, [0.0, 0.0, 1.5, 0.0], 1.05, 17.9, 0.68, 1.4),
    ("Rohan", 1629, 1.0, [1.0, 0.0, 0.0, 0.0], 1.05, 36.3, 0.99, 1.6),
    ("Walburga", 1558, 0.0, [0.0, 0.0, 1.0, 0.0], 1.07, 27.1, 0.95, 1.1),
    ("Obi", 1045, 1.0, [0.0, 0.0, 0.0, 1.0], 1.03, 27.4, 1.0, 1.5),
    ("Rosalind", 1198, 0.0, [0.0, 0.0, 1.0, 0.5], 1.02, 17.5, 0.91, 1.8),
    ("Kai", 1371, 1.0, [0.0, 1.0, 0.0, 0.0], 1.07, 23.7, 0.76, 1.8),
    ("Livia", 1056, 0.0, [0.0, 0.8, 1.0, 0.0], 1.08, 32.1, 0.64, 1.2),
    ("Sekou", 1103, 1.0, [0.0, 0.0, 0.0, 1.0], 1.08, 30.1, 0.75, 1.3),
    ("Gustav", 1301, 1.0, [0.0, 0.0, 1.0, 0.0], 1.1, 21.6, 0.99, 1.5),
    ("Mai", 1190, 0.0, [0.0, 1.0, 0.4, 0.0], 1.08, 21.3, 0.77, 1.4),
    ("Tala", 1414, 0.0, [0.0, 1.0, 0.0, 0.4], 1.07, 21.5, 0.79, 1.4),
    ("Kalani", 1194, 0.0, [0.0, 1.0, 0.0, 0.0], 1.08, 18.4, 0.99, 1.3),
    ("Vikram", 1449, 1.0, [1.0, 0.0, 0.0, 0.0], 1.06, 23.8, 0.81, 1.4),
    ("Wanjiru", 1568, 0.0, [0.0, 0.0, 0.5, 1.0], 1.0, 22.7, 0.99, 1.4),
    ("Themba", 1259, 1.0, [0.0, 0.0, 0.0, 1.0], 0.96, 29.5, 0.8, 1.4),
    ("Zola", 1727, 1.0, [0.0, 0.0, 0.0, 1.0], 1.09, 17.6, 0.67, 1.7),
    ("Henrik", 1663, 1.0, [0.0, 0.0, 1.0, 0.0], 1.09, 30.1, 0.76, 1.2),
    ("Ivo", 1753, 1.0, [0.0, 0.0, 1.0, 0.0], 1.0, 30.9, 0.96, 1.4),
    ("Lorcan", 1125, 1.0, [0.0, 0.0, 1.0, 0.0], 1.06, 19.2, 0.97, 1.8),
    ("Tariq", 1017, 1.0, [1.0, 0.0, 0.0, 0.0], 1.03, 23.0, 0.8, 1.6),
    ("Xiu", 1574, 0.0, [0.0, 1.0, 0.0, 0.0], 1.09, 23.9, 0.93, 1.1),
    ("Nina", 1710, 0.0, [0.0, 0.0, 1.0, 0.0], 0.98, 17.8, 0.91, 1.2),
    ("Tenzin", 1101, 1.0, [0.0, 1.0, 0.0, 0.0], 1.07, 22.5, 0.76, 1.1),
    ("Levon", 1113, 1.0, [1.0, 0.0, 0.0, 0.0], 1.07, 19.4, 0.96, 1.3),
    ("Marcus", 1359, 1.0, [0.0, 0.0, 0.0, 1.0], 1.02, 29.0, 0.87, 1.5),
];

/// Millimetres (or degrees) that make somebody unlike everybody else, on top
/// of their own sizes.
const APART: [(&str, &[(&str, f32)]); 82] = [
    ("Barnaby", &[("nose width", 7.0), ("eye opening", -1.5), ("brow to eye", -1.0), ("mouth width", 4.0), ("nose to lip", 3.0)]),
    ("Dolores", &[("nose length", -4.0), ("mouth width", -6.0), ("eye opening", 1.0), ("lip height", 2.0)]),
    ("Quillon", &[("between eyes", 5.0), ("eye opening", 3.5), ("face width", -7.0), ("jaw corners", -8.0), ("nose width", -3.0), ("nose to chin", 6.0), ("mouth width", 5.0)]),
    ("Odell", &[("between eyes", 4.0), ("nose width", 7.0), ("lip height", 4.0), ("mouth width", 6.0), ("eye opening", 1.0)]),
    ("Carlotta", &[("nose length", 8.0), ("nose width", 2.0), ("mouth width", 7.0), ("face width", -4.0), ("between eyes", -1.5), ("lip height", 3.0)]),
    ("Tavita", &[("nose width", 9.0), ("jaw corners", 9.0), ("jaw middle", 7.0), ("lip height", 4.0), ("mouth width", 5.0)]),
    ("Tuyet", &[("between eyes", 5.0), ("eye opening", 3.0), ("nose to chin", -5.0), ("chin width", -5.0), ("jaw corners", -6.0), ("lip height", 4.0), ("nose length", 3.0)]),
    ("Stig", &[("nose length", 7.0), ("nose width", 6.0), ("nose to chin", 7.0), ("jaw corners", 6.0), ("chin width", 6.0), ("eye opening", -2.0), ("brow to eye", -2.0)]),
    ("Mabel", &[("nose width", 6.0), ("face width", 5.0), ("mouth width", 6.0), ("lip height", 3.0), ("eye opening", -1.0)]),
    ("Rufus", &[("nose length", -5.0), ("nose width", 4.0), ("nose to chin", -4.0), ("chin width", -4.0), ("eye opening", 1.5), ("mouth width", -3.0)]),
    ("Ximena", &[("jaw corners", 4.0), ("jaw middle", 2.0), ("nose width", 3.0), ("nose length", 4.0), ("lip height", 4.0), ("chin width", 0.0)]),
    ("Emeka", &[("face width", -6.0), ("jaw corners", -7.0), ("nose to chin", 6.0), ("lip height", 6.0), ("eye tilt", 4.0), ("between eyes", 3.0)]),
    ("Perpetua", &[("nose length", 6.0), ("nose to chin", 6.0), ("chin width", -4.0), ("eye opening", 1.0), ("lip height", -4.0), ("face width", -3.0)]),
    ("Zoltan", &[("nose length", 11.0), ("nose width", 2.0), ("between eyes", -4.0), ("face width", -6.0), ("brow to eye", 1.0), ("nose to chin", 4.0)]),
    ("Josune", &[("face width", 7.0), ("jaw corners", 7.0), ("nose width", 4.0), ("between eyes", 3.0), ("lip height", 4.0), ("mouth width", -3.0), ("nose length", -3.0)]),
    ("Adoma", &[("between eyes", 5.0), ("eye opening", 3.0), ("eye tilt", 3.0), ("nose to chin", -4.0), ("chin width", -6.0), ("lip height", 6.0), ("jaw corners", -8.0)]),
    ("Ravindra", &[("between eyes", -3.0), ("nose width", 6.0), ("nose length", 4.0), ("eye opening", 3.0), ("chin width", -5.0), ("nose to chin", -4.0), ("mouth width", -3.0)]),
    ("Gudrun", &[("nose length", 4.0), ("nose width", 3.0), ("face width", 6.0), ("eye opening", -1.5), ("mouth width", 4.0), ("lip height", -2.0), ("jaw corners", 5.0)]),
    ("Bolat", &[("nose to chin", -6.0), ("nose length", -5.0), ("face width", 9.0), ("jaw corners", 11.0), ("jaw middle", 8.0), ("nose width", 3.0), ("between eyes", 4.0)]),
    ("Sunniva", &[("mouth width", -7.0), ("nose width", -3.0), ("nose length", -5.0), ("across eyes", -4.0), ("between eyes", 2.0), ("face width", 6.0), ("lip height", 1.0)]),
    ("Omar", &[("mouth width", 7.3), ("lip height", 5.5), ("between eyes", -3.4)]),
    ("Aiko", &[("nose to chin", -6.6), ("nose width", -4.0), ("chin width", -4.7)]),
    ("Kwabena", &[("nose to chin", -4.6), ("nose width", -4.1), ("lip height", -3.7)]),
    ("Samira", &[("nose length", -5.1), ("eye tilt", -3.6), ("jaw corners", -9.3)]),
    ("Anders", &[("nose to chin", -6.4), ("nose width", -4.1), ("nose length", -3.9)]),
    ("Amina", &[("jaw corners", -7.9), ("nose width", 5.8), ("face width", -6.5)]),
    ("Ruben", &[("chin width", 5.1), ("eye tilt", -3.1), ("face width", -6.8)]),
    ("Karim", &[("eye opening", -1.2), ("nose length", 6.2), ("nose width", 5.5)]),
    ("Takumi", &[("eye tilt", 3.1), ("mouth width", 7.5), ("nose width", -3.3)]),
    ("Abena", &[("chin width", -4.8), ("nose width", 6.5), ("eye opening", -1.6)]),
    ("Callum", &[("nose length", 8.2), ("jaw corners", -10.4), ("eye opening", 2.4)]),
    ("Nia", &[("mouth width", -4.7), ("eye opening", 3.3), ("nose to chin", -5.6)]),
    ("Dariush", &[("between eyes", -3.8), ("eye tilt", 3.9), ("jaw corners", -8.2)]),
    ("Ingrid", &[("lip height", -3.5), ("face width", -6.7), ("between eyes", -3.8)]),
    ("Yasmin", &[("nose width", 5.7), ("jaw corners", 7.7), ("eye tilt", 3.7)]),
    ("Chidi", &[("nose to chin", 6.2), ("lip height", 5.3), ("jaw corners", -9.6)]),
    ("Linh", &[("eye tilt", 3.6), ("mouth width", 6.7), ("eye opening", -1.4)]),
    ("Solveig", &[("face width", 8.0), ("nose length", 6.8), ("nose width", -4.2)]),
    ("Ayo", &[("chin width", -6.2), ("eye opening", 3.2), ("eye tilt", 3.8)]),
    ("Minh", &[("nose to chin", -6.0), ("jaw corners", -7.8), ("chin width", 5.8)]),
    ("Bao", &[("lip height", -3.0), ("eye tilt", 4.3), ("between eyes", 5.4)]),
    ("Jiro", &[("face width", -6.7), ("between eyes", 5.4), ("jaw corners", -9.8)]),
    ("Thandi", &[("nose length", 8.7), ("eye tilt", -3.7), ("chin width", -5.6)]),
    ("Desmond", &[("nose length", 8.4), ("eye opening", 2.4), ("lip height", -3.4)]),
    ("Idris", &[("eye opening", -1.6), ("nose width", -3.3), ("mouth width", -6.4)]),
    ("Eshe", &[("nose length", 7.3), ("eye opening", -1.3), ("mouth width", -4.8)]),
    ("Samir", &[("face width", -6.6), ("eye tilt", 3.3), ("chin width", -4.7)]),
    ("Dmitri", &[("nose to chin", -5.5), ("eye opening", 2.3), ("chin width", 4.5)]),
    ("Erik", &[("jaw corners", -8.9), ("nose length", 8.4), ("face width", -6.1)]),
    ("Shirin", &[("mouth width", -5.0), ("nose width", 5.4), ("jaw corners", 8.1)]),
    ("Oksana", &[("between eyes", -2.8), ("nose length", -5.3), ("jaw corners", -10.7)]),
    ("Jabari", &[("nose to chin", -6.1), ("lip height", -3.6), ("face width", -8.4)]),
    ("Sora", &[("jaw corners", -8.5), ("mouth width", 7.2), ("between eyes", 4.0)]),
    ("Daichi", &[("face width", -7.5), ("eye opening", -1.5), ("nose length", -5.0)]),
    ("Malik", &[("face width", -7.9), ("nose width", 7.1), ("eye opening", 2.9)]),
    ("Farah", &[("jaw corners", -8.1), ("nose width", 5.4), ("nose length", -5.2)]),
    ("Florian", &[("nose to chin", 5.5), ("chin width", 4.7), ("between eyes", 5.4)]),
    ("Fiona", &[("eye tilt", -3.4), ("nose width", 6.0), ("eye opening", 2.8)]),
    ("Rohan", &[("nose length", 8.7), ("nose to chin", -5.6), ("eye opening", 2.3)]),
    ("Walburga", &[("chin width", -6.3), ("nose length", 8.4), ("eye tilt", 3.5)]),
    ("Obi", &[("mouth width", -5.9), ("jaw corners", -8.8), ("nose to chin", -4.7)]),
    ("Rosalind", &[("mouth width", -5.3), ("lip height", -3.6), ("eye opening", -1.6)]),
    ("Kai", &[("chin width", 6.4), ("jaw corners", 8.6), ("lip height", 5.8)]),
    ("Livia", &[("chin width", -4.5), ("nose to chin", -4.8), ("nose width", -4.3)]),
    ("Sekou", &[("chin width", -6.3), ("eye opening", 3.3), ("jaw corners", 8.6)]),
    ("Gustav", &[("nose to chin", 6.3), ("lip height", 4.9), ("between eyes", -3.6)]),
    ("Mai", &[("mouth width", 6.6), ("jaw corners", -8.1), ("eye opening", -1.3)]),
    ("Tala", &[("nose length", -4.7), ("jaw corners", -9.1), ("face width", 8.5)]),
    ("Kalani", &[("chin width", -5.3), ("face width", -7.4), ("nose width", -4.3)]),
    ("Vikram", &[("nose length", -4.1), ("mouth width", 5.8), ("eye tilt", 4.0)]),
    ("Wanjiru", &[("between eyes", 5.2), ("chin width", -6.3), ("nose length", -5.4)]),
    ("Themba", &[("eye tilt", -4.2), ("face width", 7.9), ("between eyes", -3.2)]),
    ("Zola", &[("nose length", -4.5), ("mouth width", -5.4), ("between eyes", -3.8)]),
    ("Henrik", &[("jaw corners", -7.6), ("nose length", 6.4), ("eye tilt", -4.2)]),
    ("Ivo", &[("nose length", -4.2), ("eye opening", 3.1), ("jaw corners", -9.6)]),
    ("Lorcan", &[("nose to chin", -6.4), ("between eyes", 4.2), ("face width", -7.3)]),
    ("Tariq", &[("nose length", 7.0), ("nose width", -3.1), ("between eyes", -3.0)]),
    ("Xiu", &[("lip height", 5.8), ("chin width", -5.8), ("eye opening", 2.5)]),
    ("Nina", &[("mouth width", -5.1), ("eye tilt", -3.5), ("lip height", -3.2)]),
    ("Tenzin", &[("mouth width", -4.8), ("eye opening", -1.3), ("face width", 7.7)]),
    ("Levon", &[("eye opening", 2.9), ("chin width", 6.3), ("nose to chin", -5.1)]),
    ("Marcus", &[("eye opening", 2.8), ("jaw corners", 7.2), ("chin width", -5.7)]),
];

fn main() {
    let (b, scan) = (Basis::builtin(), ScanFaces::builtin());
    let mean_cm: Vec<Vec3> = b.base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
    let line = |name: &str, s: &FaceSizes| {
        println!("// {name:15}{}", s.0.iter().map(|v| format!("{v:7.1}")).collect::<String>());
    };
    println!("// {}", SIZE_NAMES.join(", "));
    line("ideal woman", &IDEAL_WOMAN);
    line("ideal man", &IDEAL_MAN);
    let skin = |face: &[f32]| {
        let mut v = b.base.clone();
        scan.add_into(&mut v, face, 1.0);
        v.into_iter().map(Vec3::from).collect::<Vec<Vec3>>()
    };
    line("average woman", &FaceSizes::of(&mean_cm, &skin(&scan.average(0.0, [1.0; 4]))));
    line("average man", &FaceSizes::of(&mean_cm, &skin(&scan.average(1.0, [1.0; 4]))));
    for (name, seed, sex, groups, variety, bmi, apart, lean) in PEOPLE {
        let mut start = scan.average(sex, groups);
        for (s, all) in start.iter_mut().zip(scan.average(sex, [1.0; 4])) {
            *s += (lean - 1.0) * (*s - all);
        }
        scan.set_weight(&mut start, bmi);
        scan.vary(&mut start, seed, variety);
        let own = FaceSizes::of(&mean_cm, &skin(&start));
        let ideal = if sex > 0.5 { IDEAL_MAN } else { IDEAL_WOMAN };
        let mut goal = ideal.toward(own, apart);
        for (size, more) in APART.iter().filter(|a| a.0 == name).flat_map(|a| a.1) {
            goal.0[SIZE_NAMES.iter().position(|n| n == size).expect("a size")] += more;
        }
        let c = ideal_face(&start, &goal);
        line(name, &FaceSizes::of(&mean_cm, &skin(&c)));
        println!("// {name}: {:.2} as unusual as a real person", rarity(&c, sex));
        println!("{}", c.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(", "));
    }
    println!("// the cast");
    for c in all_cast() {
        let p = cast_person(c).expect("cast");
        // Back from our head size to the scans'.
        let k = if c.man { 1.0 / 1.03 } else { 1.0 / 1.055 };
        let skin: Vec<Vec3> = p.body.rest_positions.iter().map(|&q| Vec3::from(q) * k).collect();
        line(c.name, &FaceSizes::of(&mean_cm, &skin));
    }
}
