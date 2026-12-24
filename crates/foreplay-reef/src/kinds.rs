// SPDX-License-Identifier: MPL-2.0
//! Rocks and corals of the sea on the shelf of `foreplay_bouquet`.
//!
//! A reef rock comes with the corals that settled on it, as parts of its own, so they go wherever
//! it is moved. Their share is a dial.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use bevy_math::{Quat, Vec3};
use foreplay_bouquet::{
    Ask, Card, Family, Grown, Habits, Kind, Lod, Part, Seat, Setting, Settings, Shelf, Skin,
};
use foreplay_quarry::kinds::{foot_grid, foot_radius, lod};
use foreplay_quarry::noise::Rng;

use crate::{
    ColdForm, ColdSpec, Coral, CoralSpec, Form, Piece, ReefSpec, SettleSpec, cold_rock, coral,
    reef_rock, settle,
};

/// The look that reads the vertices. Its code is `ReefAt::kind`.
const LOOK: &str = "reef";

/// Put every rock and coral of the sea on a shelf.
pub fn stock(shelf: &mut Shelf) {
    for f in Form::ALL {
        shelf.add(ReefKind::new(f));
    }
    for f in ColdForm::ALL {
        shelf.add(ColdKind::new(f));
    }
    for c in Coral::ALL {
        shelf.add(CoralKind::new(c));
    }
}

fn card(id: &str, name: &str, family: Family, words: &str) -> Card {
    Card {
        id: id.into(),
        name: name.into(),
        family,
        words: words.into(),
    }
}

/// Width, height and depth of one of its own, of usual proportions `usual` by the dials.
fn size_of(all: &[Setting], ask: &Ask<'_>, usual: Vec3) -> Vec3 {
    let of = |key| ask.settings.number(all, key);
    let mut r = Rng::new(ask.seed ^ 0x517E);
    let mut own = |by: f32| 1.0 + by * r.s();
    let wide = of("size");
    let shape = usual / usual.x;
    let size = wide * shape * Vec3::new(own(0.08), of("tall") * own(0.15), own(0.12));
    // the least that can still be cooked
    size.max(Vec3::splat((size.max_element() / 11.0).max(0.1)))
}

fn size_dials(usual: Vec3, range: [f32; 2]) -> [Setting; 2] {
    [
        Setting::dial("size", "Size", "how wide it is", range, usual.x, "m").front(),
        Setting::dial("tall", "Height", "low or tall", [0.6, 1.8], 1.0, "times").front(),
    ]
}

fn grown(piece: Piece, skin: Skin, mut more: Vec<Part>) -> Grown {
    let mut parts = vec![Part::once(piece.lods.iter().map(lod).collect(), skin)];
    parts.append(&mut more);
    // rubble may touch the ground only here and there
    let foot = foot_radius(&piece.footprint).max(0.3 * piece.reach);
    let mut g = Grown::of(parts, foot);
    g.foot_grid = Some(Arc::new(foot_grid(&piece.footprint)));
    g.native = Some(Arc::new(piece));
    g
}

// ---------------------------------------------------------------- reef rocks

struct ReefKind {
    card: Card,
    form: Form,
    usual: Vec3,
    settings: Vec<Setting>,
}

/// Which corals settle, in the order of [`Coral::ALL`].
const GARDENS: [(&str, &str, [f32; 10]); 5] = [
    ("mixed", "All kinds", [1.0; 10]),
    (
        "branches",
        "Branches and tables",
        [2.0, 1.6, 0.1, 0.0, 0.1, 0.8, 0.5, 0.0, 0.0, 0.0],
    ),
    (
        "domes",
        "Round domes",
        [0.1, 0.0, 2.0, 0.0, 2.0, 0.3, 0.6, 0.0, 0.0, 0.1],
    ),
    (
        "fans",
        "Fans and plumes",
        [0.1, 0.0, 0.2, 2.5, 0.2, 0.0, 0.0, 2.5, 0.3, 0.1],
    ),
    (
        "sponges",
        "Sponges",
        [0.0, 0.0, 0.2, 0.2, 0.1, 0.1, 0.0, 0.2, 3.0, 2.0],
    ),
];
const GARDEN_NAMES: [(&str, &str); 5] = [
    (GARDENS[0].0, GARDENS[0].1),
    (GARDENS[1].0, GARDENS[1].1),
    (GARDENS[2].0, GARDENS[2].1),
    (GARDENS[3].0, GARDENS[3].1),
    (GARDENS[4].0, GARDENS[4].1),
];

impl ReefKind {
    fn new(form: Form) -> Self {
        let (id, name, words, usual) = match form {
            Form::Block => (
                "sea.reef_block",
                "Reef rock",
                "coral bommie head stone",
                Vec3::new(3.2, 2.3, 2.8),
            ),
            Form::Ledge => (
                "sea.reef_ledge",
                "Reef ledge",
                "coral shelf overhang drop wall stone rock",
                Vec3::new(5.0, 2.8, 2.4),
            ),
            Form::Arch => (
                "sea.reef_arch",
                "Reef arch",
                "coral swim through tunnel gate stone rock",
                Vec3::new(5.0, 3.6, 2.4),
            ),
            Form::Rubble => (
                "sea.reef_rubble",
                "Coral rubble",
                "broken cobbles stones rock sand",
                Vec3::new(2.4, 0.4, 1.9),
            ),
        };
        let mut settings = size_dials(usual, [0.5, 20.0]).to_vec();
        if form != Form::Rubble {
            settings.extend([
                Setting::dial(
                    "corals",
                    "Corals",
                    "bare rock or a thick coral garden",
                    [0.0, 1.0],
                    0.4,
                    "",
                )
                .front(),
                Setting::choice(
                    "garden",
                    "Which corals",
                    "what grows on it",
                    &GARDEN_NAMES,
                    "mixed",
                )
                .front(),
                Setting::dial(
                    "coral_size",
                    "Coral size",
                    "young corals or large old ones",
                    [0.2, 1.5],
                    0.8,
                    "",
                ),
                Setting::colour("coral_colour", "Coral colour", "one colour for all of them"),
                Setting::dial(
                    "undercut",
                    "Undercut",
                    "how far the sea has eaten in under it",
                    [0.0, 1.0],
                    0.65,
                    "",
                ),
                Setting::dial("holes", "Holes", "pockets to hide in", [0.0, 3.0], 1.0, ""),
                Setting::dial("knobs", "Knobs", "smooth or knobbly", [0.0, 3.0], 1.0, ""),
            ]);
        }
        settings.push(Setting::colour(
            "colour",
            "Rock colour",
            "any colour you like",
        ));
        Self {
            card: card(id, name, Family::Sea, words),
            form,
            usual,
            settings,
        }
    }
}

impl Kind for ReefKind {
    fn card(&self) -> &Card {
        &self.card
    }

    fn settings(&self) -> &[Setting] {
        &self.settings
    }

    fn habits(&self, settings: &Settings) -> Habits {
        let size = settings.number(&self.settings, "size");
        Habits {
            slope: [0.0, 55.0],
            depth: [1.0, 60.0],
            spacing: 1.25 * size,
            size: [0.55, 1.3],
            tilt: 0.35,
            turn: match self.form {
                Form::Ledge => foreplay_bouquet::Turn::Downhill,
                _ => foreplay_bouquet::Turn::Any,
            },
            clump: 0.45,
            variants: 3,
            rank: if self.form == Form::Rubble { 15 } else { 25 },
            ..Habits::default()
        }
    }

    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let mut spec = ReefSpec::new(
            self.form,
            size_of(&self.settings, ask, self.usual),
            ask.seed,
        );
        let of = |key| ask.settings.number(&self.settings, key);
        let mut corals = Vec::new();
        if ask.draft {
            spec.cells = 56;
        }
        if self.form != Form::Rubble {
            let mut r = Rng::new(ask.seed ^ 0xF0F0);
            spec.undercut = (of("undercut") + 0.12 * r.s()).clamp(0.0, 1.0);
            spec.holes = of("holes");
            spec.growth = of("knobs");
        }
        let rock = reef_rock(&spec)?;
        if self.form != Form::Rubble && of("corals") > 0.0 {
            let garden = ask.settings.choice(&self.settings, "garden");
            let garden = GARDENS
                .iter()
                .find(|g| g.0 == garden)
                .unwrap_or(&GARDENS[0]);
            let on = SettleSpec {
                seed: ask.seed,
                // the first ones count the most
                thick: 12.0 * of("corals").powf(1.5),
                largest: of("coral_size"),
                kinds: garden.2,
                ..SettleSpec::default()
            };
            corals = garden_parts(&rock, &on, ask.draft)?;
        }
        Ok(grown(
            rock,
            Skin::new(LOOK, spec.form.code()).dyed("colour"),
            corals,
        ))
    }

    fn warm_up(&self) {
        if self.form == Form::Rubble {
            return;
        }
        for c in Coral::ALL {
            for i in 0..colonies(c) {
                for draft in [true, false] {
                    // what goes wrong here is told by `grow`
                    let _ = colony(c, i, draft);
                }
            }
        }
    }
}

impl Form {
    /// Number of its rock in the look.
    const fn code(self) -> u32 {
        match self {
            Self::Rubble => 1,
            _ => 0,
        }
    }
}

/// The corals on a rock: one part for each colony that was grown, seated wherever it settled.
fn garden_parts(rock: &Piece, on: &SettleSpec, draft: bool) -> Result<Vec<Part>, String> {
    let mut by: BTreeMap<(u32, u32), Vec<Seat>> = BTreeMap::new();
    for s in settle(rock, on) {
        let seats = by.entry((s.coral as u32, s.pick % colonies(s.coral)));
        seats
            .or_default()
            .push(seat(s.at, s.turn, s.scale, s.pick, s.tint));
    }
    let wanted: Vec<(Coral, u32)> = by
        .keys()
        .filter_map(|(c, i)| Some((*Coral::ALL.iter().find(|k| **k as u32 == *c)?, *i)))
        .collect();
    let lods: Vec<_> = std::thread::scope(|scope| {
        let work: Vec<_> = wanted
            .iter()
            .map(|(c, i)| scope.spawn(move || colony(*c, *i, draft)))
            .collect();
        work.into_iter().map(|w| w.join()).collect()
    });
    let mut parts = Vec::new();
    for (((c, _), lods), seats) in wanted.iter().zip(lods).zip(by.into_values()) {
        let lods = lods.map_err(|_| "a coral could not be grown".to_string())??;
        parts.push(Part {
            seats,
            ..Part::once((*lods).clone(), skin(*c, "coral_colour"))
        });
    }
    Ok(parts)
}

fn seat(at: Vec3, turn: Quat, scale: f32, pick: u32, tint: f32) -> Seat {
    let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| turn * a * scale);
    let row = |k: usize| [x[k], y[k], z[k], at[k]];
    Seat {
        m: [row(0), row(1), row(2)],
        seed: pick,
        tint: tint - 1.0,
    }
}

/// How many different ones of a kind settle. The slow ones to grow are flat, and a turn hides them.
const fn colonies(c: Coral) -> u32 {
    match c {
        Coral::Table | Coral::Plate | Coral::TubeSponge => 1,
        _ => 2,
    }
}

type Shared = Arc<Vec<Lod>>;

/// A colony of usual size, grown once and kept.
fn colony(c: Coral, pick: u32, draft: bool) -> Result<Shared, String> {
    type Kept = Mutex<BTreeMap<(u32, u32, bool), Arc<OnceLock<Result<Shared, String>>>>>;
    static KEPT: Kept = Mutex::new(BTreeMap::new());
    let slot = {
        let mut kept = KEPT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(kept.entry((c as u32, pick, draft)).or_default())
    };
    let grow = || {
        let mut spec = CoralSpec::new(c, c.usual_size(), 11 + u64::from(pick));
        if draft {
            draft_coral(&mut spec);
        }
        Ok(Arc::new(coral(&spec)?.lods.iter().map(lod).collect()))
    };
    slot.get_or_init(grow).clone()
}

fn draft_coral(spec: &mut CoralSpec) {
    spec.cells = match spec.coral {
        Coral::Table | Coral::Plate => 96,
        _ => 64,
    };
    spec.triangles = [6000, 2400, 900, 200];
}

fn skin(c: Coral, dye: &'static str) -> Skin {
    let mut skin = Skin::new(LOOK, c as u32).dyed(dye);
    if c.sways() {
        skin.sway = 0.06;
        skin.glow = 0.3;
    }
    skin
}

// ---------------------------------------------------------------- cold rocks

struct ColdKind {
    card: Card,
    form: ColdForm,
    usual: Vec3,
    settings: Vec<Setting>,
}

impl ColdKind {
    fn new(form: ColdForm) -> Self {
        let (id, name, words, usual) = match form {
            ColdForm::Boulder => (
                "sea.cold_boulder",
                "Sea boulder",
                "granite round rock stone kelp",
                Vec3::new(1.8, 1.2, 1.6),
            ),
            ColdForm::Block => (
                "sea.cold_block",
                "Sea block",
                "granite broken rock stone kelp",
                Vec3::new(2.2, 1.4, 1.8),
            ),
            ColdForm::Pile => (
                "sea.cold_pile",
                "Pile of sea boulders",
                "granite heap den rock stone kelp",
                Vec3::new(3.0, 1.6, 2.6),
            ),
            ColdForm::Pinnacle => (
                "sea.cold_pinnacle",
                "Sea pinnacle",
                "granite tower rock stone kelp",
                Vec3::new(2.6, 5.0, 2.6),
            ),
        };
        let mut settings = size_dials(usual, [0.4, 15.0]).to_vec();
        settings.push(Setting::colour("colour", "Colour", "any colour you like"));
        Self {
            card: card(id, name, Family::Sea, words),
            form,
            usual,
            settings,
        }
    }
}

impl Kind for ColdKind {
    fn card(&self) -> &Card {
        &self.card
    }

    fn settings(&self) -> &[Setting] {
        &self.settings
    }

    fn habits(&self, settings: &Settings) -> Habits {
        Habits {
            slope: [0.0, 55.0],
            depth: [0.0, 60.0],
            spacing: 1.2 * settings.number(&self.settings, "size"),
            size: [0.45, 1.35],
            tilt: 0.4,
            clump: 0.55,
            variants: 3,
            rank: 24,
            ..Habits::default()
        }
    }

    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let size = size_of(&self.settings, ask, self.usual);
        let mut spec = ColdSpec::new(self.form, size, ask.seed);
        if ask.draft {
            spec.cells = 48;
        }
        let rock = cold_rock(&spec)?;
        let skin = Skin::new(LOOK, rock.kind).dyed("colour");
        Ok(grown(rock, skin, Vec::new()))
    }
}

// ---------------------------------------------------------------- corals

struct CoralKind {
    card: Card,
    coral: Coral,
    settings: Vec<Setting>,
}

impl CoralKind {
    fn new(coral: Coral) -> Self {
        let (id, name, words) = match coral {
            Coral::Staghorn => ("sea.staghorn", "Staghorn coral", "branches antler"),
            Coral::Table => ("sea.table_coral", "Table coral", "flat plate acropora"),
            Coral::Brain => ("sea.brain_coral", "Brain coral", "dome round maze"),
            Coral::SeaFan => ("sea.sea_fan", "Sea fan", "coral net gorgonian purple"),
            Coral::Boulder => ("sea.boulder_coral", "Boulder coral", "dome lumps round"),
            Coral::Plate => ("sea.plate_coral", "Plate coral", "leaf lettuce tiers"),
            Coral::Pillar => ("sea.pillar_coral", "Pillar coral", "fingers column"),
            Coral::Plume => ("sea.sea_plume", "Sea plume", "coral feather soft"),
            Coral::TubeSponge => ("sea.tube_sponge", "Tube sponge", "coral pipes yellow"),
            Coral::BarrelSponge => ("sea.barrel_sponge", "Barrel sponge", "coral vase tub"),
        };
        let mut settings = size_dials(coral.usual_size(), [0.15, 4.0]).to_vec();
        settings.push(Setting::colour("colour", "Colour", "any colour you like"));
        Self {
            card: card(id, name, Family::Sea, &format!("{words} reef")),
            coral,
            settings,
        }
    }
}

impl Kind for CoralKind {
    fn card(&self) -> &Card {
        &self.card
    }

    fn settings(&self) -> &[Setting] {
        &self.settings
    }

    fn habits(&self, settings: &Settings) -> Habits {
        Habits {
            slope: [0.0, 60.0],
            depth: [0.8, 45.0],
            spacing: 1.2 * settings.number(&self.settings, "size"),
            size: [0.4, 1.25],
            tilt: 0.4,
            clump: 0.6,
            variants: 3,
            rank: 10,
            ..Habits::default()
        }
    }

    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let size = size_of(&self.settings, ask, self.coral.usual_size());
        let size = size.min(Vec3::splat(8.0));
        let mut spec = CoralSpec::new(self.coral, size, ask.seed);
        if ask.draft {
            draft_coral(&mut spec);
        }
        Ok(grown(coral(&spec)?, skin(self.coral, "colour"), Vec::new()))
    }
}

#[cfg(test)]
mod tests {
    use foreplay_bouquet::{SettingKind, Value};

    use super::*;

    fn shelf() -> Shelf {
        let mut shelf = Shelf::default();
        stock(&mut shelf);
        shelf
    }

    fn draft<'a>(settings: &'a Settings) -> Ask<'a> {
        Ask {
            draft: true,
            ..Ask::new(settings, 5)
        }
    }

    #[test]
    fn everything_grows_at_both_ends_of_its_dials() {
        let shelf = shelf();
        assert_eq!(shelf.iter().count(), 18);
        let ends = |k: &dyn Kind| {
            for high in [false, true] {
                let mut turned = Settings::default();
                for s in k.settings() {
                    if let SettingKind::Dial(d) = s.kind {
                        let end = if high { d.highest } else { d.lowest };
                        turned.set(s, &Value::Number(end));
                    }
                }
                let g = k.grow(&draft(&turned));
                let g = g.unwrap_or_else(|e| panic!("{} {high}: {e}", k.card().id));
                let ok = g.foot > 0.0 && g.height > 0.0 && g.reach.is_finite();
                assert!(ok, "{} {high}: {g:?}", k.card().id);
            }
        };
        std::thread::scope(|s| {
            for k in shelf.iter() {
                s.spawn(move || ends(&**k));
            }
        });
    }

    #[test]
    fn a_reef_rock_brings_its_corals() {
        let shelf = shelf();
        let k = shelf.get("sea.reef_block").unwrap();
        let mut s = Settings::default();
        let seats = |s: &Settings| -> usize {
            let g = k.grow(&draft(s)).unwrap();
            g.parts[1..].iter().map(|p| p.seats.len()).sum()
        };
        let usual = seats(&s);
        let of = |key| k.settings().iter().find(|s| s.key == key).unwrap();
        s.set(of("corals"), &Value::Number(1.0));
        let many = seats(&s);
        s.set(of("garden"), &Value::Choice("fans".into()));
        assert!(seats(&s) > 0);
        s.set(of("corals"), &Value::Number(0.0));
        println!("{usual} corals, {many} at most");
        assert!(usual > 10 && many > usual * 3 / 2 && seats(&s) == 0);
    }
}
