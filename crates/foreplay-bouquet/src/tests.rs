// SPDX-License-Identifier: MPL-2.0
use super::*;
use bevy_math::Vec2;

const SET: &[Setting] = &[
    Setting::dial(
        "length",
        "Length",
        "how long the leaves get",
        [0.1, 2.0],
        0.5,
        "m",
    )
    .front(),
    Setting::count("ropes", "Ropes", "how many ropes it has", [1, 40], 11),
    Setting::choice(
        "stone",
        "Stone",
        "what it is made of",
        &[("granite", "Granite"), ("slate", "Slate")],
        "granite",
    ),
    Setting::colour("colour", "Colour", "any colour you like"),
];

#[test]
fn settings_hold_only_what_was_turned_and_only_what_can_be() {
    let mut s = Settings::default();
    s.set(&SET[0], &Value::Number(9.0));
    s.set(&SET[1], &Value::Number(3.4));
    s.set(&SET[3], &Value::Colour(Some([0.2, 0.0, 1.0])));
    assert_eq!(s.number(SET, "length"), 2.0);
    assert_eq!(s.number(SET, "ropes"), 3.0);
    assert_eq!(s.choice(SET, "stone"), "granite");
    s.set(&SET[0], &Value::Number(0.5));
    assert_eq!(s.0.len(), 2, "a usual value is not kept");
    // a colour does not ask for a new shape
    let mut bare = s.clone();
    bare.set(&SET[3], &Value::Colour(None));
    assert_eq!(s.shape_only(SET), bare);
    // a setting from an old plan that now means something else
    s.0.insert("stone".into(), Value::Choice("marble".into()));
    assert_eq!(s.choice(SET, "stone"), "granite");
}

#[test]
fn a_plan_survives_being_saved() {
    let mut plan = Plan::default();
    let stroke = Stroke {
        points: vec![Vec2::ZERO, Vec2::new(10.0, 0.0)],
        radius: 2.0,
        amount: 1.0,
        erase: false,
    };
    let a = plan.add(
        "Boulders",
        Shape::Painted(vec![stroke]),
        vec![Pick::new("rock.granite")],
    );
    let b = plan.add(
        "Road",
        Shape::Line {
            points: vec![Vec2::ZERO, Vec2::ONE],
            width: 6.0,
        },
        vec![],
    );
    assert_ne!(a, b);
    let patch = plan.get_mut(a).unwrap();
    patch.mix[0].settings.set(&SET[0], &Value::Number(1.5));
    patch.rules.size_follows.push(Follow {
        what: FollowWhat::Height,
        from_to: [0.0, 50.0],
        factor: [1.0, 0.4],
    });
    patch.edits.insert(
        u64::MAX - 5,
        Edit {
            yaw: Some(90.0),
            ..Edit::default()
        },
    );
    let text = serde_json::to_string(&plan).unwrap();
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), plan);
    // only what is said is needed
    let short = r#"{"patches":[{"id":1,"name":"x","seed":4,"shape":{"spots":[{"at":[1.0,2.0]}]},"mix":[{"kind":"a"}]}]}"#;
    assert_eq!(
        serde_json::from_str::<Plan>(short).unwrap().patches[0].rules,
        Rules::default()
    );
}

#[test]
fn drawn_ground_knows_its_edge() {
    let line = |a: Vec2, b: Vec2, radius, erase| Stroke {
        points: vec![a, b],
        radius,
        amount: 1.0,
        erase,
    };
    let s = Shape::Painted(vec![
        line(Vec2::ZERO, Vec2::new(10.0, 0.0), 2.0, false),
        line(Vec2::new(5.0, -5.0), Vec2::new(5.0, 5.0), 1.0, true),
    ]);
    assert!((s.edge(Vec2::new(2.0, 0.0)) + 2.0).abs() < 1e-5);
    assert!(
        (s.edge(Vec2::new(5.0, 0.0)) - 1.0).abs() < 1e-5,
        "rubbed out"
    );
    assert_eq!(s.bounds(), Some([Vec2::splat(-2.0), Vec2::new(12.0, 2.0)]));

    let square = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
        .map(Vec2::from)
        .to_vec();
    let o = Shape::Outline {
        points: square,
        strokes: vec![],
    };
    assert_eq!(o.edge(Vec2::splat(2.0)), -2.0);
    assert_eq!(o.edge(Vec2::new(6.0, 2.0)), 2.0);

    // a curve goes through the points it was drawn with
    let pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 12.0]]
        .map(Vec2::from)
        .to_vec();
    let l = Shape::Line {
        points: pts.clone(),
        width: 1.0,
    };
    let c = l.curve(0.5);
    for p in &pts {
        assert!(c.iter().any(|q| q.distance(*p) < 1e-3), "{p} is missed");
        assert!(l.edge(*p) < -0.499);
    }
    assert!(c.windows(2).all(|w| w[0].distance(w[1]) < 0.8));
    assert_eq!(Shape::Spots(vec![]).bounds(), None);
}

struct Thing(Card);
impl Kind for Thing {
    fn card(&self) -> &Card {
        &self.0
    }
    fn settings(&self) -> &[Setting] {
        SET
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits::default()
    }
    fn grow(&self, _: &Ask<'_>) -> Result<Grown, String> {
        Ok(Grown::default())
    }
}

#[test]
fn the_shelf_finds_things_by_the_start_of_a_word() {
    let mut shelf = Shelf::default();
    let thing = |id: &str, name: &str, family, words: &str| {
        Thing(Card {
            id: id.into(),
            name: name.into(),
            family,
            words: words.into(),
        })
    };
    shelf.add(thing("a", "Granite", Family::Rocks, "boulder stone"));
    shelf.add(thing("b", "Boulder coral", Family::Sea, "reef"));
    shelf.add(thing("c", "Oak", Family::Trees, "leaf"));
    let ids = |t: &str| {
        shelf
            .find(t)
            .iter()
            .map(|k| k.card().id.clone())
            .collect::<String>()
    };
    assert_eq!(ids("bou"), "ba", "a name comes before a word");
    assert_eq!(ids("STONE gran"), "a");
    assert_eq!(ids("sea"), "b");
    assert_eq!(ids(""), "abc");
    assert_eq!(
        shelf.families(),
        [Family::Rocks, Family::Trees, Family::Sea]
    );
}
