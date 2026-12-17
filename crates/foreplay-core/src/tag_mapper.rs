// SPDX-License-Identifier: MPL-2.0
//! Ordered category routing above the canonical gameplay tag registry.
//! Mirrors Get Category From Tag / Tag To Row Handle Explicit (AC_GS_TagMapper),
//! Get Relationship Status Between Actors (BFL_Actor_Identifier) and Get
//! Closest Actor From Array (BFL_Generic). See the mounted Hyper tag study.
use crate::experience::{GameplayTag, GameplayTagContainer};
use crate::gameplay_query::{QueryError, Registry};
use bevy_math::Vec3;
use std::collections::BTreeMap;

#[derive(Debug)]
pub struct TagMapper<T> {
    names: Registry,
    categories: Vec<(GameplayTag, BTreeMap<GameplayTag, T>)>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum MapError {
    Tag(QueryError),
    DuplicateCategory,
    MissingCategory,
    DuplicateKey,
}
impl From<QueryError> for MapError {
    fn from(e: QueryError) -> Self {
        Self::Tag(e)
    }
}

impl<T> TagMapper<T> {
    pub fn new(names: Registry, order: &[&str]) -> Result<Self, MapError> {
        let mut categories = Vec::with_capacity(order.len());
        for key in order {
            let cat = names.resolve(key)?;
            if categories.iter().any(|(c, _)| c == cat) {
                return Err(MapError::DuplicateCategory);
            }
            categories.push((cat.clone(), BTreeMap::new()));
        }
        Ok(Self { names, categories })
    }
    pub fn registry(&self) -> &Registry {
        &self.names
    }
    pub fn categories(&self) -> impl Iterator<Item = (&str, usize)> {
        self.categories.iter().map(|(k, m)| (k.as_str(), m.len()))
    }
    /// The same key may identify rows in different categories. Explicit
    /// categories need not be ancestors of the key, e.g. a recipe for an item.
    pub fn insert(&mut self, category: &str, tag: &str, row: T) -> Result<(), MapError> {
        let category = self.names.resolve(category)?;
        let tag = self.names.resolve(tag)?;
        let (_, rows) = self
            .categories
            .iter_mut()
            .find(|(c, _)| c == category)
            .ok_or(MapError::MissingCategory)?;
        match rows.entry(tag.clone()) {
            std::collections::btree_map::Entry::Occupied(_) => Err(MapError::DuplicateKey),
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(row);
                Ok(())
            }
        }
    }
    /// Automatic routing takes the first matching category in initialization
    /// order. Missing exact rows never silently fall through to another table.
    pub fn lookup(&self, tag: &str, category: Option<&str>) -> Option<&T> {
        let tag = self.names.resolve(tag).ok()?;
        let category = category.map(|s| self.names.resolve(s)).transpose().ok()?;
        self.categories
            .iter()
            .find(|(k, _)| category.map_or_else(|| tag.matches(k), |c| k == c))?
            .1
            .get(tag)
    }
    pub fn facts<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<GameplayTagContainer, QueryError> {
        let mut result = GameplayTagContainer::new();
        for name in names {
            result.insert(self.names.resolve(name)?.clone());
        }
        Ok(result)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Affiliations {
    pub own: GameplayTagContainer,
    pub friendly: GameplayTagContainer,
    pub opposed: GameplayTagContainer,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relationship {
    Friendly,
    Opposed,
    Neutral,
}
impl Affiliations {
    /// Directional. Identity components must exist on both sides. A missing
    /// component should be represented separately from an empty membership.
    pub fn toward(&self, other: &Self) -> Relationship {
        let common = |set: &GameplayTagContainer| other.own.iter().any(|t| set.has_tag_exact(t));
        if common(&self.own) || common(&self.friendly) {
            Relationship::Friendly
        } else if common(&self.opposed) {
            Relationship::Opposed
        } else {
            Relationship::Neutral
        }
    }
}

/// First candidate wins ties. Compare squared distances before one final root.
pub fn nearest<T>(
    origin: Vec3,
    candidates: impl IntoIterator<Item = (T, Vec3)>,
) -> Option<(T, f32)> {
    let mut best = None;
    let mut min = f32::INFINITY;
    for (item, point) in candidates {
        let d = point.distance_squared(origin);
        if d < min {
            min = d;
            best = Some(item);
        }
    }
    best.map(|item| (item, min.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn names() -> Registry {
        Registry::new(
            &[
                "Goods.Tools.Hammer",
                "Goods.Toolshed",
                "Recipes",
                "Teams.Dock.North",
                "Teams.Hill",
            ],
            &[("Former", "ToolAlias"), ("ToolAlias", "Goods.Tools.Hammer")],
        )
        .unwrap()
    }
    #[test]
    fn directed_category_precedence_and_explicit_cross_table_rows() {
        let mut m = TagMapper::new(names(), &["Goods", "Goods.Tools", "Recipes"]).unwrap();
        m.insert("Goods.Tools", "Former", 2).unwrap();
        assert_eq!(m.lookup("Former", None), None);
        m.insert("Goods", "ToolAlias", 1).unwrap();
        m.insert("Recipes", "Former", 3).unwrap();
        assert_eq!(m.lookup("former", None), Some(&1));
        assert_eq!(
            m.lookup("Goods.Tools.Hammer", Some("goods.tools")),
            Some(&2)
        );
        assert_eq!(m.lookup("Former", Some("Recipes")), Some(&3));
        assert_eq!(m.insert("Goods", "Former", 4), Err(MapError::DuplicateKey));
        assert_eq!(m.lookup("Former", None), Some(&1));
        assert_eq!(m.lookup("Goods", None), None);
        assert_eq!(m.lookup("Goods.Toolshed", Some("Unknown")), None);
        assert_eq!(
            m.insert("Teams", "Former", 1),
            Err(MapError::MissingCategory)
        );
        assert!(matches!(
            TagMapper::<()>::new(names(), &["Goods", "GOODS"]),
            Err(MapError::DuplicateCategory)
        ));
        assert!(TagMapper::<()>::new(names(), &["bad..name"]).is_err());
        let mut nested = TagMapper::new(names(), &["Goods.Tools", "Goods"]).unwrap();
        nested.insert("Goods", "Goods.Toolshed", 1).unwrap();
        assert_eq!(nested.lookup("Goods.Toolshed", None), Some(&1));
    }
    #[test]
    fn affinity_is_directional_and_uses_exact_membership() {
        let m = TagMapper::<()>::new(names(), &[]).unwrap();
        let mut a = Affiliations {
            own: m.facts(["Teams.Dock"]).unwrap(),
            ..Default::default()
        };
        let b = Affiliations {
            own: m.facts(["teams.dock.north"]).unwrap(),
            ..Default::default()
        };
        assert_eq!(a.toward(&b), Relationship::Neutral);
        a.opposed = b.own.clone();
        assert_eq!(a.toward(&b), Relationship::Opposed);
        assert_eq!(b.toward(&a), Relationship::Neutral);
        a.friendly = b.own.clone();
        assert_eq!(a.toward(&b), Relationship::Friendly);
        assert_eq!(b.toward(&b), Relationship::Friendly);
        assert!(m.facts(["Teams.Hill", "Teams.Unknown"]).is_err());
    }
    #[test]
    fn closest_valid_first_and_empty() {
        assert_eq!(
            nearest(
                Vec3::ZERO,
                [
                    (5, Vec3::NAN),
                    (4, Vec3::splat(4.)),
                    (3, Vec3::new(0., 3., 4.)),
                    (2, Vec3::X * 5.)
                ]
            ),
            Some((3, 5.))
        );
        assert_eq!(nearest::<u32>(Vec3::ZERO, []), None);
        assert_eq!(nearest(Vec3::NAN, [(4, Vec3::ZERO)]), None);
    }
}
