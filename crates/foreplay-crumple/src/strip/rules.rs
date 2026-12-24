// SPDX-License-Identifier: MPL-2.0
//! What a mechanic knows about parts by their names: which page of the parts book they are on, how
//! soon they come off, and what they sit on. A car that does it differently gets a line in `odd`.

use super::Hold;

mod rail;

/// One line: any of these words, the page of the book, and its turn. Low turns come off first.
type Line = (&'static [&'static str], u8, f32);

/// The pages of the parts book.
pub(super) const PAGES: &[(u8, &str)] = &[
    (10, "Engine"),
    (11, "Boiler"),
    (12, "Steam and water pipes"),
    (13, "Cylinders"),
    (14, "Rods and valve gear"),
    (16, "Cooling"),
    (17, "Intake and exhaust"),
    (23, "Fuel"),
    (30, "Gearbox and shafts"),
    (31, "Driver's cab"),
    (42, "Wheels and tyres"),
    (43, "Wheels and axles"),
    (44, "Bogie"),
    (45, "Steering"),
    (47, "Brakes"),
    (48, "Suspension"),
    (49, "Buffers and couplings"),
    (50, "Running plates"),
    (51, "Frame and floor"),
    (52, "Bumpers"),
    (53, "Front body"),
    (55, "Dash and controls"),
    (56, "Glass"),
    (61, "Body shell"),
    (62, "Tank and coal"),
    (63, "Carriage body"),
    (64, "Rear body"),
    (67, "Doors"),
    (71, "Seats"),
    (72, "Furniture"),
    (73, "Panels and ceilings"),
    (75, "Trim"),
    (76, "Cabin lining"),
    (81, "Lamps"),
    (82, "Electrical"),
    (90, "Equipment"),
];

/// Read from the top; the first line with a match wins. Words match whole.
const USUAL: &[Line] = &[
    // what comes off a door while it still hangs
    (&["door glass", "vent glass", "door casing", "door pull", "door handle", "door belt strip", "door mirror"], 67, 4.0),
    (&["fuel door", "fuel flap", "fuel cap", "filler cap"], 23, 3.0),
    (&["door", "door frame", "door leaf", "entry door", "door beam", "door window frame", "door upright", "door post cover"], 67, 5.0),
    (&["mirror"], 67, 4.0),
    // wheels
    (&["wheel nuts", "wheel cover", "hub cap", "wheel trim", "wheel badge", "wheel cap"], 42, 1.0),
    (&["steering wheel", "horn ring", "horn button"], 45, 5.6),
    (&["spare wheel", "spare tyre", "spare"], 42, 2.2),
    (&["wheel house", "wheelhouse", "wheel tub", "wheelhouses"], 61, 16.0),
    (&["wheel arch liner", "arch liner", "wing liner"], 53, 6.8),
    (&["tyre", "wheel", "wheel hub", "spokes", "knock off"], 42, 2.0),
    // electrics, disconnected before anything else
    (&["battery cover"], 82, 0.0),
    (&["battery", "batteries"], 82, 0.1),
    (&["battery pack", "pack"], 82, 12.8),
    (&["fuse box", "coil", "wiring", "loom", "horn", "horns", "siren box"], 82, 8.0),
    // lamps and bright work
    (&["fog lamp glass", "side marker", "headlamp", "headlamps", "lamp", "lamps", "beacon", "beacons", "light bar", "turn signal", "fog lamp", "lens", "reflector"], 81, 3.0),
    (&["bumper beam", "bumper foam", "bumper bracket", "bumper iron"], 52, 7.2),
    (&["bumper", "over rider", "overrider", "valance", "roll pan"], 52, 3.0),
    (&["plate", "badge", "emblem", "letters", "seal", "moulding", "bright line", "bright strip", "bright bar", "strip", "stripe", "grille", "louvre", "vent"], 75, 3.0),
    (&["wipers", "wiper"], 75, 2.6),
    // lids
    (&["hood", "bonnet", "hood frame", "bonnet frame", "front lid", "front lid frame", "hood hinge"], 53, 5.2),
    (&["boot lid frame", "tailgate frame", "engine lid frame", "drop gate frame", "boot lid", "trunk lid", "tailgate", "engine lid", "drop gate", "hatch", "decklid", "engine cover"], 64, 5.2),
    // cabin
    (&["seat wall", "seat box"], 61, 16.2),
    (&["seat", "bench", "bench cushion", "cushion", "headrest", "seat back"], 71, 5.4),
    (&["parcel shelf", "scuttle box", "cowl box"], 61, 16.1),
    (&["console", "gear lever", "gear knob", "hand brake", "pedals", "shift rod"], 55, 5.5),
    (&["steering column"], 45, 5.75),
    (&["dash", "dials", "cluster", "glove lid", "radio", "dash veneer"], 55, 5.7),
    (&["heater box", "heater"], 55, 8.6),
    (&["headlining", "carpet", "mat", "sun visor", "sun visors", "casing", "mirror inside", "cabin mirror", "lining"], 76, 5.8),
    (&["belt buckle", "belt buckles", "front belt", "rear belt"], 71, 5.6),
    // glass and bolted wings
    (&["windscreen", "rear window", "quarter glass", "quarter glass frame", "glass", "skylight", "window"], 56, 6.0),
    (&["front wing", "wing", "nose panel", "front fender", "fender", "mudguard"], 53, 7.0),
    // under the hood
    (&["radiator support"], 53, 16.3),
    (&["radiator", "cooling fans", "radiator hoses", "hoses", "washer tank", "condenser", "expansion tank"], 16, 8.0),
    (&["air box", "air cleaner", "intake", "air horns"], 17, 8.2),
    (&["belts", "fan belt", "belt", "cooling fan", "fan"], 16, 8.8),
    (&["brake booster", "master cylinder"], 47, 8.7),
    (&["alternator", "generator", "starter", "distributor", "spark leads", "cooling compressor", "steering pump", "water pump"], 82, 9.0),
    (&["inlet manifold", "carburettor", "carburettors", "exhaust manifold", "turbo"], 17, 9.4),
    (&["exhaust", "exhaust pipe", "silencer", "catalyst", "tail pipe", "downpipe", "stack", "heat exchanger"], 17, 10.0),
    (&["drive shaft", "half shaft", "prop shaft", "propeller shaft"], 30, 10.5),
    (&["rocker cover", "oil filler", "push rod tubes", "cam cover", "fan housing", "crank pulley"], 10, 10.8),
    (&["cylinder head", "cylinders", "sump", "oil pan"], 10, 10.9),
    (&["gearbox crossmember", "engine crossmember", "engine cradle", "rear cradle", "subframe", "cradle"], 51, 13.5),
    (&["gearbox", "transfer case", "transaxle"], 30, 11.0),
    (&["engine block", "engine", "motor", "drive unit"], 10, 11.5),
    (&["fuel tank"], 23, 11.8),
    // running gear
    (&["brake caliper", "caliper", "brake disc", "brake", "brake chamber", "brake drum"], 47, 12.0),
    (&["steering rack", "steering box", "tie rod", "tie rods", "drag link"], 45, 12.2),
    (&["damper", "spring", "anti-roll bar", "lower arm", "upper arm", "lateral links", "trailing arms", "leaf spring", "spring clamps", "spring block"], 48, 12.4),
    (&["upright", "knuckle", "steering knuckle", "hub gears", "axle", "torsion tube", "torsion tubes"], 48, 12.6),
    // the shell, drilled apart from the outside in
    (&["axle crossmember"], 51, 18.0),
    (&["body side", "quarter panel", "tail panel", "roof", "cab side", "cab back", "scuttle panel", "bedside", "side panel", "roof panel", "front panel"], 61, 15.0),
    (&["roof rail", "roof bow", "header", "post", "pillar", "waist rail", "drip rail", "rear hoop"], 61, 16.0),
    (&["bulkhead", "apron", "inner wing", "tail wall", "upper rail"], 61, 16.4),
    (&["floor", "floor crossmember", "bed floor", "cross sill"], 51, 17.0),
    (&["sill", "rocker", "frame rail", "front rail", "rear rail", "crossmember", "rail foot", "torque box", "frame", "chassis"], 51, 18.0),
];

/// Cars that do it their own way: read before the usual lines.
/// The second drawing of a car ("poplin-v2") does it like the first unless it has a line of its own.
fn odd(car: &str) -> &'static [Line] {
    match (its_own(car), car.strip_suffix("-v2")) {
        ([], Some(first)) => its_own(first),
        (own, _) => own,
    }
}

fn its_own(car: &str) -> &'static [Line] {
    match car {
        // the engine is reached from inside the cab
        "gauze" => &[(&["engine cover"], 76, 5.0)],
        // a motor-driven pump and an air spring at each wheel; steered through two cables, no shaft
        "cashmere" => &[
            (&["steering wheel spokes"], 45, 5.5),
            (&["steering cable"], 45, 5.8),
            (&["tyre valve"], 42, 1.9),
            (&["level pump", "level pump lines", "air reservoir", "upper bushes"], 48, 12.3),
            (&["charger"], 82, 8.0),
        ],
        "moire" => rail::ENGINE,
        "damask" => rail::STOCK,
        _ => &[],
    }
}

/// How a part is held where its name says more than its weight, and how many of them at most.
pub(super) fn hold(car: &str, name: &str) -> Option<(Hold, usize)> {
    let p = plain(name);
    let (own, shed): (&[rail::Held], &[rail::Held]) = match car {
        "moire" => (rail::HOLDS, &[]),
        "damask" => (rail::STOCK_HOLDS, rail::HOLDS),
        _ => (&[], &[]),
    };
    own.iter().chain(shed).find(|l| l.0.iter().any(|w| p.ends_with(&format!(" {w} ")))).map(|l| (l.1, l.2))
}

/// `name` with a blank around each word, and its side and numbers gone.
pub(super) fn plain(name: &str) -> String {
    let mut out = String::from(" ");
    for w in name.split_whitespace().filter(|w| !matches!(*w, "left" | "right") && w.parse::<u32>().is_err()) {
        out.push_str(w);
        out.push(' ');
    }
    out
}

/// Page and turn of a part, when its name says so. The longest words that end the name win over
/// words in the middle of it, so that a "door glass" is glass and not a door.
pub(super) fn look(car: &str, name: &str) -> Option<(u8, f32)> {
    let p = plain(name);
    let hit = |lines: &[Line]| {
        lines.iter().find(|l| l.0.iter().any(|w| p.ends_with(&format!(" {w} ")))).or_else(|| lines.iter().find(|l| l.0.iter().any(|w| p.contains(&format!(" {w} "))))).map(|l| (l.1, l.2))
    };
    // carriages and tenders run on the same bogies as the engine
    let shed: &[Line] = if car == "damask" { rail::ENGINE } else { &[] };
    hit(odd(car)).or_else(|| hit(shed)).or_else(|| hit(USUAL))
}

/// Inside a solid lump: what sits on what. The first name found in the same lump is the host.
pub(super) const SITS: &[(&[&str], &[&str])] = &[
    (&["whitewall", "tyre letters", "tyre band"], &["tyre"]),
    (&["wheel nuts", "wheel cover", "hub cap", "wheel cap", "wheel trim", "tyre"], &["wheel"]),
    (&["steering wheel", "horn ring", "horn button"], &["steering wheel", "steering column"]),
    (&["wheel"], &["wheel hub", "brake disc", "brake", "hub gears", "upright", "knuckle", "axle"]),
    (&["wheel hub"], &["brake disc", "brake", "knuckle", "axle"]),
    (&["caliper", "brake disc", "brake chamber", "brake"], &["upright", "steering knuckle", "knuckle", "hub gears", "axle"]),
    (&["spark leads", "rocker cover"], &["cylinder head"]),
    (&["exhaust manifold", "inlet manifold", "push rod tubes"], &["cylinder head", "engine block"]),
    (&["air cleaner"], &["carburettor", "inlet manifold", "engine block"]),
    (&["carburettor"], &["inlet manifold", "engine block"]),
    (&["cylinder head"], &["cylinders", "engine block"]),
    (&["fan"], &["fan housing", "engine block"]),
    (&["headrest"], &["seat back"]),
    (&["seat back", "bench back"], &["seat cushion", "bench cushion", "seat runners", "bench frame"]),
    (&["seat cushion", "bench cushion"], &["seat runners", "bench frame", "seat frame"]),
];

/// Things on hinges: open is often enough, they need not come off.
pub(super) fn opens(name: &str) -> bool {
    let p = plain(name);
    let p = p.strip_suffix("frame ").filter(|q| !q.ends_with(" door ")).unwrap_or(&p);
    ["hood", "bonnet", "lid", "door", "tailgate", "gate", "hatch", "leaf", "canopy", "flap"].iter().any(|w| p.ends_with(&format!(" {w} ")))
        && !["fuel", "glove", "ash"].iter().any(|w| p.contains(&format!(" {w} ")))
}

/// The way a parts book writes it: the thing first, then where it goes, then the side.
pub(super) fn label(name: &str) -> String {
    let (mut words, mut number, mut side) = (vec![], String::new(), "");
    for w in name.split_whitespace() {
        match w {
            "left" => side = ", LH",
            "right" => side = ", RH",
            _ if w.parse::<u32>().is_ok() => number = format!(", No. {w}"),
            _ => words.push(w.to_uppercase()),
        }
    }
    let thing = words.pop().unwrap_or_default();
    let place = if words.is_empty() { String::new() } else { format!(", {}", words.join(" ")) };
    format!("{thing}{place}{number}{side}")
}
