// SPDX-License-Identifier: MPL-2.0
//! Mirrors WBP_PlayerStats_AttributeButtons::Try spend attribute point,
//! AC_PS_LevelManager::Try Spend Attribute Points and the normalized
//! AC_CH_Attribute_Manager_Base::Add Attribute Value By Attribute Points.
use super::*;

#[derive(Debug, Deserialize)]
pub(super) struct Profile {
    schema: String,
    limit: u32,
    pub(super) labels: Labels,
    curves: BTreeMap<String, [[f64; 2]; 2]>,
    #[serde(skip)]
    pub spent: BTreeMap<String, u32>,
}
impl Profile {
    pub fn load(archive: &Path, hero: &Hero, survival: &Survival) -> Result<Self, String> {
        let d: Self =
            serde_json::from_str(&read(archive, "profile.json")?).map_err(|e| e.to_string())?;
        if d.schema != "foreplay.hyper_profile/1"
            || !(1..=10000).contains(&d.limit)
            || d.curves.is_empty()
            || d.curves.iter().any(|(k, &[a, [t, v]])| {
                k != "Weight" && survival.meter(k).is_none()
                    || a != [0., 0.]
                    || t != 1.
                    || !(0.001..=10000.).contains(&v)
            })
            || d.labels.is_empty()
            || d.labels.keys().any(|k| !hero.levels.contains_key(k))
        {
            return Err("invalid profile contract".into());
        }
        Ok(d)
    }
    fn value(&self, key: &str, n: u32) -> f64 {
        self.curves[key][1][1] * f64::from(n) / f64::from(self.limit)
    }
}
impl PlayState {
    pub fn available_points(&self) -> [u32; 3] {
        let mut points = self.earned_points();
        points[0] = points[0].saturating_sub(self.profile.spent.values().sum());
        points
    }
    pub fn attribute_values(&self, id: &str) -> Option<(f64, f64)> {
        if id == "Weight" {
            Some((
                self.hero.bag.current_weight(&self.book.catalog),
                self.hero.bag.max_weight,
            ))
        } else {
            self.survival.meter(id)
        }
    }
    pub(super) fn spend_attribute(&mut self, id: &str, n: u32) -> Result<(), String> {
        if !self.profile.curves.contains_key(id) || n == 0 || n > self.available_points()[0] {
            return Err("No attribute point available".into());
        }
        let old = self.profile.spent.get(id).copied().unwrap_or_default();
        let next = old
            .checked_add(n)
            .filter(|v| *v <= self.profile.limit)
            .ok_or("Attribute limit")?;
        let gain = self.profile.value(id, next) - self.profile.value(id, old);
        if id == "Weight" {
            self.hero.bag.max_weight += gain;
        } else {
            self.survival.increase_max(id, gain)?;
        }
        self.profile.spent.insert(id.to_string(), next);
        Ok(())
    }
    pub(super) fn profile_choices(&self, skills: bool) -> Vec<String> {
        if !skills {
            return self.profile.curves.keys().cloned().collect();
        }
        let mut tracks = self.profile.labels.keys().cloned().collect::<Vec<_>>();
        tracks.sort_by_key(|k| {
            (
                k != &self.progression.character,
                std::cmp::Reverse(self.hero.levels[k]),
                &self.profile.labels[k],
            )
        });
        tracks
    }
    pub(super) fn profile_row(&self, id: &str, skills: bool) -> (String, String) {
        if skills {
            let (level, xp, next) = self.shown_progress(id);
            let progress = next.map_or_else(
                || "MAX".into(),
                |threshold| format!("{xp:.1}/{threshold:.0} XP"),
            );
            return (
                self.profile.labels[id].clone(),
                if level == self.hero.levels[id] {
                    format!("Lv {level}  {progress}")
                } else {
                    format!("Lv {level} → Lv {}  {progress}", self.hero.levels[id])
                },
            );
        }
        let (v, limit) = self.attribute_values(id).expect("matched attribute");
        let n = self.profile.spent.get(id).copied().unwrap_or(0);
        let extra = if n == self.profile.limit {
            "MAX".into()
        } else {
            format!(
                "+{:.0}",
                self.profile.value(id, n + 1) - self.profile.value(id, n)
            )
        };
        (id.into(), format!("{v:.0}/{limit:.0}  {extra}"))
    }
}

#[test]
#[ignore = "requires local Hyper"]
fn earn_spend_and_restore_each_attribute() {
    use crate::hyper::Project;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&path).unwrap();
    let w = p.instantiate(p.resolve("LI_Levels").unwrap()).unwrap();
    let key = PlayInput {
        profile: true,
        ..Default::default()
    };
    for slot in 1..=9 {
        let mut s = PlayState::load(&path, &w.scene).unwrap();
        let pos = s
            .objects
            .iter()
            .find(|o| matches!(&o.kind,Kind::Experience(k,_) if k==&s.progression.character))
            .unwrap()
            .pos;
        let spend = PlayInput {
            selected: Some(slot),
            ..Default::default()
        };
        s.step(pos, key);
        let id = s.choices()[slot as usize - 1].clone();
        s.step(pos, spend);
        assert!(s.profile.spent.is_empty());
        s.step(pos, key);
        s.step(
            pos,
            PlayInput {
                use_object: true,
                ..Default::default()
            },
        );
        assert_eq!(s.available_points(), [1; 3]);
        let (current, max) = s.attribute_values(&id).unwrap();
        s.step(pos, key);
        s.step(pos, spend);
        assert_eq!(s.available_points(), [0, 1, 1]);
        s.step(pos, spend);
        let (value, increased) = s.attribute_values(&id).unwrap();
        assert_eq!(increased, max + 5.);
        // Normal meter regeneration continues on subsequent ticks. The
        // fastest track restores 30 units/s, capped at 0.25 per tick.
        assert!((current - value).abs() <= 0.25, "{id} {current} -> {value}");
        s = snapshot::roundtrip(&s, "LI_Levels");
        assert_eq!(s.attribute_values(&id), Some((value, increased)));
        s.step(
            pos,
            PlayInput {
                alternate: true,
                ..Default::default()
            },
        );
        assert_eq!(s.rows()[0].0, "Skills");
        assert_eq!(s.choices().len(), 28);
        assert_eq!(s.choices()[0], s.progression.character);
        assert!(s.rows()[1].1.contains("Lv 2"));
        s.step(pos, spend);
        assert_eq!(s.available_points(), [0, 1, 1]);
    }
}

/// The mounted examples provide the XP amount, not a complete action model.
/// Practice completes through the same local/guest claim path as XP pads.
#[derive(Debug, Deserialize)]
pub(super) struct Practice {
    schema: String,
    actors: BTreeSet<String>,
    skill: String,
    xp: f64,
    period: f64,
    change: f64,
    radius: f32,
    offset: f32,
    #[serde(skip)]
    nodes: BTreeSet<NodeId>,
    #[serde(skip)]
    pads: Vec<Vec3>,
}
impl Practice {
    pub fn load(archive: &Path, hero: &Hero) -> Result<Self, String> {
        let d: Self =
            serde_json::from_str(&read(archive, "practice.json")?).map_err(|e| e.to_string())?;
        if d.schema != "foreplay.hyper_practice/1"
            || !(0.01..=10.).contains(&d.period)
            || d.change >= 0.
            || !(0.01..=10.).contains(&d.radius)
            || d.xp <= 0.
            || !hero.levels.contains_key(&d.skill)
        {
            return Err("invalid training overlay".into());
        }
        Ok(d)
    }
    pub fn bind(
        &mut self,
        key: Option<&String>,
        node: NodeId,
        pos: Vec3,
        cls: &str,
    ) -> Result<Option<Kind>, String> {
        if cls == "BP_InteractionPad_Attributes_ContinuousDamage_C" {
            self.pads.push(pos + Vec3::Y * self.offset);
        }
        if cls != "BP_DestroyThisActor_C" {
            return Ok(None);
        }
        if !key.is_some_and(|k| self.actors.contains(k)) {
            return Err("unknown training actor".into());
        }
        self.nodes.insert(node);
        Ok(Some(Kind::Experience(self.skill.clone(), self.xp)))
    }
    pub fn interval(&self) -> u32 {
        (120. * self.period).round() as u32
    }
    pub fn pulse(&self, feet: Vec3, counter: &mut u32) -> f64 {
        if self
            .pads
            .iter()
            .any(|p| p.distance_squared(feet + Vec3::Y) < self.radius * self.radius)
        {
            *counter += 1;
            if *counter >= self.interval() {
                *counter = 0;
                return self.change;
            }
        } else {
            *counter = 0;
        }
        0.
    }
}
impl PlayState {
    pub fn practice_completed(&self, node: NodeId) -> bool {
        self.practice.nodes.contains(&node) && self.taken(node)
    }
    pub(super) fn practice_target(&self, node: NodeId) -> bool {
        self.practice.nodes.contains(&node)
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn periodic_pad_restores_its_partial_interval_and_practice_rejects_duplicates() {
    use crate::hyper::Project;
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&path).unwrap();
    let level = |name: &str| {
        let w = p.instantiate(p.resolve(name).unwrap()).unwrap();
        PlayState::load(&path, &w.scene).unwrap()
    };
    let mut s = level("LI_Attributes");
    assert_eq!(s.practice.pads.len(), 1);
    let pos = s.practice.pads[0] - Vec3::Y;
    for _ in 0..11 {
        s.step(pos, PlayInput::default());
    }
    let before = s.attribute_values("Health").unwrap().0;
    s = snapshot::roundtrip(&s, "LI_Attributes");
    s.step(pos, PlayInput::default());
    assert!((before - s.attribute_values("Health").unwrap().0 - 1.).abs() < 0.01);
    s.step(pos + Vec3::X * 5., PlayInput::default());
    assert_eq!(s.pad_ticks, 0);
    let mut s = level("LI_Levels");
    let targets = s.practice.nodes.clone();
    assert_eq!(targets.len(), 6);
    for node in targets {
        let pos = s.objects.iter().find(|o| o.node == node).unwrap().pos;
        s.step(
            pos,
            PlayInput {
                use_object: true,
                ..Default::default()
            },
        );
        assert!(s.practice_completed(node));
        let before = s.hero.clone();
        s.award_pickup(node).unwrap();
        assert_eq!(before, s.hero);
    }
    assert_eq!(s.hero.xp[&s.practice.skill], 90.);
    assert_eq!(s.hero.levels[&s.practice.skill], 2);
    assert_eq!(s.available_points(), [0; 3]);
    snapshot::roundtrip(&s, "LI_Levels");
}
