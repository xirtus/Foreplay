// SPDX-License-Identifier: MPL-2.0
//! Hierarchical gameplay facts, transition events and gated objective listeners.
//!
//! Mirrors the predicate semantics of FGameplayTagQueryExpression and
//! FQueryEvaluator (GameplayTagContainer.h/.cpp). The separation of objective
//! listeners from persistent quest prerequisites follows the Hyper GDS Core
//! QuestManager, EventTrigger and TagMapper feature audit in
//! docs/ports/hyper-gamedev-suite/01_feature_audit.md, domains 5 and 12.
//! This implementation consumes engine GameplayTag values. It neither loads
//! Blueprint bytecode nor assumes that any particular quest is installed.

use crate::experience::{GameplayTag, GameplayTagContainer};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryError {
    Malformed(String),
    Unknown(String),
    RedirectConflict(String),
    RedirectCycle(String),
    DuplicateRoute(u32),
    UnknownRoute(u32),
    QueryLimit,
    ZeroGoal,
}

/// Every declared ancestor is addressable even without its own config line.
/// Spaces inside names are significant. Lookups fold ASCII case only.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    canonical: Vec<GameplayTag>,
    parent: Vec<Option<usize>>,
    ids: BTreeMap<String, usize>,
}

fn name_key(s: &str) -> Result<String, QueryError> {
    if s.chars().any(char::is_control)
        || s.split('.')
            .any(|part| part.is_empty() || part.trim() != part)
    {
        return Err(QueryError::Malformed(s.into()));
    }
    Ok(s.to_ascii_lowercase())
}

impl Registry {
    /// Validate the complete registry before play. Redirects are exact-name
    /// aliases. A target must eventually name a registered tag or ancestor.
    pub fn new(names: &[&str], redirects: &[(&str, &str)]) -> Result<Self, QueryError> {
        let mut result = Self::default();
        for &name in names {
            let key = name_key(name)?;
            let mut parent = None;
            for stop in key.match_indices('.').map(|(i, _)| i).chain([key.len()]) {
                let id = *result.ids.entry(key[..stop].to_owned()).or_insert_with(|| {
                    let index = result.canonical.len();
                    result.canonical.push(GameplayTag::new(&name[..stop]));
                    result.parent.push(parent);
                    index
                });
                parent = Some(id);
            }
            // The authored spelling is the common query path.
            result
                .ids
                .insert(name.to_owned(), parent.expect("validated tag"));
        }
        let mut links = BTreeMap::new();
        for &(source, dest) in redirects {
            let from = name_key(source)?;
            let to = name_key(dest)?;
            if result.ids.contains_key(&from)
                || links
                    .insert(from.clone(), to.clone())
                    .is_some_and(|old| old != to)
            {
                return Err(QueryError::RedirectConflict(source.to_owned()));
            }
        }
        for start in links.keys() {
            if result.ids.contains_key(start) {
                continue;
            }
            let mut chain = BTreeSet::new();
            let mut key = start;
            let id = loop {
                if let Some(&id) = result.ids.get(key) {
                    break id;
                }
                if !chain.insert(key) {
                    return Err(QueryError::RedirectCycle(key.clone()));
                }
                key = links
                    .get(key)
                    .ok_or_else(|| QueryError::Unknown(key.clone()))?;
            };
            for alias in chain {
                result.ids.insert(alias.clone(), id);
            }
        }
        for &(source, _) in redirects {
            result
                .ids
                .insert(source.into(), result.ids[&source.to_ascii_lowercase()]);
        }
        Ok(result)
    }

    fn id(&self, name: &str) -> Result<usize, QueryError> {
        self.ids
            .get(name)
            .or_else(|| self.ids.get(&name.to_ascii_lowercase()))
            .copied()
            .ok_or_else(|| QueryError::Unknown(name.to_owned()))
    }

    pub fn resolve(&self, name: &str) -> Result<&GameplayTag, QueryError> {
        Ok(&self.canonical[self.id(name)?])
    }

    /// Count unique names including implicit ancestors and excluding aliases.
    pub fn len(&self) -> usize {
        self.canonical.len()
    }
    pub fn is_empty(&self) -> bool {
        self.canonical.is_empty()
    }
}

/// All and None of an empty set are true. Any of an empty set is false.
/// Has matches an exact fact or a descendant at a dot boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Query<T = GameplayTag> {
    Has(T),
    Exact(T),
    All(Vec<Query<T>>),
    Any(Vec<Query<T>>),
    None(Vec<Query<T>>),
}
impl Query {
    fn resolve(
        &self,
        r: &Registry,
        depth: u8,
        remaining: &mut usize,
    ) -> Result<Query<usize>, QueryError> {
        if depth > 32 || *remaining == 0 {
            return Err(QueryError::QueryLimit);
        }
        *remaining -= 1;
        let mut children = |xs: &[Query]| {
            xs.iter()
                .map(|x| x.resolve(r, depth + 1, remaining))
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(match self {
            Self::Has(t) => Query::Has(r.id(t.as_str())?),
            Self::Exact(t) => Query::Exact(r.id(t.as_str())?),
            Self::All(xs) => Query::All(children(xs)?),
            Self::Any(xs) => Query::Any(children(xs)?),
            Self::None(xs) => Query::None(children(xs)?),
        })
    }
}

const EXACT: u8 = 2;
const MATCH: u8 = 1;
impl Query<usize> {
    fn matches(&self, facts: &[u8]) -> bool {
        match self {
            Self::Has(i) => facts[*i] & MATCH != 0,
            Self::Exact(i) => facts[*i] & EXACT != 0,
            Self::All(xs) => xs.iter().all(|x| x.matches(facts)),
            Self::Any(xs) => xs.iter().any(|x| x.matches(facts)),
            Self::None(xs) => !xs.iter().any(|x| x.matches(facts)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Route {
    pub id: u32,
    pub condition: Query,
    pub opened: Option<GameplayTag>,
    pub closed: Option<GameplayTag>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition<'a> {
    pub id: u32,
    pub open: bool,
    pub event: Option<&'a GameplayTag>,
}

#[derive(Debug)]
struct Gate {
    id: u32,
    test: Query<usize>,
    events: [Option<usize>; 2],
    open: bool,
}

/// A route's transition fires only when its condition changes. A listener
/// receives each matching pulse while the route is open, including repeats.
/// Output is deliberately not fed back into the input inside a transaction.
#[derive(Debug)]
pub struct Router {
    registry: Registry,
    gates: Vec<Gate>,
    current: Vec<u8>,
    staged: Vec<u8>,
    changed: Vec<usize>,
    listeners: BTreeSet<(usize, usize, usize)>,
}

impl Router {
    /// Baseline is the empty fact set. Construction emits no transitions.
    pub fn new(registry: Registry, mut routes: Vec<Route>) -> Result<Self, QueryError> {
        routes.sort_by_key(|r| r.id);
        let current = vec![0; registry.len()];
        let mut gates = Vec::with_capacity(routes.len());
        for route in routes {
            if gates.last().is_some_and(|g: &Gate| g.id == route.id) {
                return Err(QueryError::DuplicateRoute(route.id));
            }
            let test = route.condition.resolve(&registry, 0, &mut 4096)?;
            let event =
                |t: Option<GameplayTag>| t.map(|name| registry.id(name.as_str())).transpose();
            gates.push(Gate {
                id: route.id,
                open: test.matches(&current),
                test,
                events: [event(route.closed)?, event(route.opened)?],
            });
        }
        Ok(Self {
            registry,
            changed: Vec::with_capacity(gates.len()),
            gates,
            staged: current.clone(),
            current,
            listeners: BTreeSet::new(),
        })
    }

    fn index(&self, id: u32) -> Result<usize, QueryError> {
        self.gates
            .binary_search_by_key(&id, |g| g.id)
            .map_err(|_| QueryError::UnknownRoute(id))
    }
    pub fn is_open(&self, id: u32) -> Result<bool, QueryError> {
        Ok(self.gates[self.index(id)?].open)
    }

    /// Replace all facts atomically. No transient unlock during a simultaneous
    /// item removal and arrival. Bad inputs leave active routes intact and
    /// expose no stale events. Reuses both buffers for known authored names.
    pub fn replace(&mut self, facts: &GameplayTagContainer) -> Result<usize, QueryError> {
        self.changed.clear();
        self.staged.fill(0);
        for fact in facts.iter() {
            let k = self.registry.id(fact.as_str())?;
            self.staged[k] = MATCH | EXACT;
            let mut parent = self.registry.parent[k];
            while let Some(i) = parent {
                if self.staged[i] & MATCH != 0 {
                    break;
                }
                self.staged[i] |= MATCH;
                parent = self.registry.parent[i];
            }
        }
        if self.staged != self.current {
            std::mem::swap(&mut self.staged, &mut self.current);
            for (i, g) in self.gates.iter_mut().enumerate() {
                let open = g.test.matches(&self.current);
                if open != g.open {
                    g.open = open;
                    self.changed.push(i);
                }
            }
        }
        Ok(self.changed.len())
    }

    /// Stable route-ID order for the most recent snapshot only.
    pub fn transitions(&self) -> impl Iterator<Item = Transition<'_>> {
        self.changed.iter().map(|&i| {
            let g = &self.gates[i];
            Transition {
                id: g.id,
                open: g.open,
                event: g.events[usize::from(g.open)].map(|k| &self.registry.canonical[k]),
            }
        })
    }

    /// Bind a transient source tag to an objective event. The same binding
    /// registered twice still fires once. Ancestors catch child events.
    pub fn listen(&mut self, route: u32, source: &str, action: &str) -> Result<bool, QueryError> {
        let binding = (
            self.index(route)?,
            self.registry.id(source)?,
            self.registry.id(action)?,
        );
        Ok(self.listeners.insert(binding))
    }

    pub fn notify(
        &self,
        source: &str,
        mut emit: impl FnMut(u32, &GameplayTag),
    ) -> Result<(), QueryError> {
        let start = self.registry.id(source)?;
        for &(i, filter, action) in &self.listeners {
            let gate = &self.gates[i];
            if !gate.open {
                continue;
            }
            let mut at = Some(start);
            while let Some(node) = at {
                if node == filter {
                    emit(gate.id, &self.registry.canonical[action]);
                    break;
                }
                at = self.registry.parent[node];
            }
        }
        Ok(())
    }
}

/// A single counter attached to an active quest stage. The event selects the
/// objective kind. Some kinds additionally constrain the exact source.
/// Only the target accepts descendants. See the paired pin evidence in
/// docs/ports/hyper-gamedev-suite/quest-evidence.json.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objective {
    route: u32,
    event: GameplayTag,
    target: GameplayTag,
    source: Option<GameplayTag>,
    goal: u32,
    count: u32,
}

impl Objective {
    /// Validate syntax here. The supplied router resolves aliases on use.
    pub fn new(
        route: u32,
        event: &str,
        target: &str,
        source: Option<&str>,
        goal: u32,
    ) -> Result<Self, QueryError> {
        if goal == 0 {
            return Err(QueryError::ZeroGoal);
        }
        for name in [Some(event), Some(target), source].into_iter().flatten() {
            name_key(name)?;
        }
        Ok(Self {
            route,
            event: event.into(),
            target: target.into(),
            source: source.map(Into::into),
            goal,
            count: 0,
        })
    }

    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn goal(&self) -> u32 {
        self.goal
    }
    pub fn complete(&self) -> bool {
        self.count == self.goal
    }
}

/// A successful actor component or inventory row lookup. Missing lookups
/// produce no pulse. Borrowed containers avoid copying or merging item tags.
#[derive(Clone, Copy, Debug)]
pub struct Pulse<'a> {
    event: &'a str,
    source: Option<&'a str>,
    primary: Option<&'a str>,
    tags: &'a GameplayTagContainer,
    amount: u32,
}

impl<'a> Pulse<'a> {
    pub fn actor(event: &'a str, source: Option<&'a str>, tags: &'a GameplayTagContainer) -> Self {
        Self {
            event,
            source,
            primary: None,
            tags,
            amount: 1,
        }
    }

    pub fn item(
        event: &'a str,
        source: Option<&'a str>,
        primary: &'a str,
        tags: &'a GameplayTagContainer,
        amount: u32,
    ) -> Self {
        Self {
            event,
            source,
            primary: Some(primary),
            tags,
            amount,
        }
    }
}

impl Router {
    /// Apply a pulse once, even if multiple item attributes match. The local
    /// counter policy caps at the goal. Return the actual increment, with
    /// zero for closed, completed or nonmatching objectives. Invalid tags
    /// leave progress untouched. Networking and stage transitions are external.
    pub fn progress(&self, objective: &mut Objective, pulse: Pulse<'_>) -> Result<u32, QueryError> {
        let registry = &self.registry;
        let active = self.is_open(objective.route)?;
        let event = registry.id(objective.event.as_str())? == registry.id(pulse.event)?;
        let source = pulse.source.map(|name| registry.id(name)).transpose()?;
        let allowed = match &objective.source {
            Some(tag) => source == Some(registry.id(tag.as_str())?),
            None => true,
        };
        let target = registry.id(objective.target.as_str())?;
        let mut matches = false;
        for name in pulse
            .primary
            .into_iter()
            .chain(pulse.tags.iter().map(GameplayTag::as_str))
        {
            let mut at = Some(registry.id(name)?);
            while let Some(node) = at {
                if node == target {
                    matches = true;
                    break;
                }
                at = registry.parent[node];
            }
        }
        if active && event && allowed && matches {
            let delta = pulse.amount.min(objective.goal - objective.count);
            objective.count += delta;
            return Ok(delta);
        }
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GameplayTagContainer as Facts;
    use Query::{All, Any, Exact, Has, None as Absent};
    fn route(id: u32, condition: Query) -> Route {
        Route {
            id,
            condition,
            opened: None,
            closed: None,
        }
    }
    #[test]
    fn harbor_deliveries_union_tags_and_count_the_stack_once() {
        let registry = Registry::new(
            &[
                "Stage.Dock",
                "Cargo.Citrus",
                "Cargo.Grain",
                "Produce",
                "From.Port",
                "From.Port.Store",
                "Deliver",
                "Visit",
            ],
            &[("Oranges", "Cargo.Citrus")],
        )
        .unwrap();
        let mut router = Router::new(registry, vec![route(3, Has("Stage".into()))]).unwrap();
        let mut cargo = Objective::new(3, "Deliver", "Cargo", Some("From.Port"), 7).unwrap();
        let tags = Facts::from_strs(&["Cargo.Grain", "Oranges"]);
        let stack = Pulse::item("Deliver", Some("From.Port"), "Cargo.Citrus", &tags, 3);
        assert_eq!(router.progress(&mut cargo, stack), Ok(0));
        router.replace(&Facts::from_strs(&["Stage.Dock"])).unwrap();
        assert_eq!(
            router.progress(
                &mut cargo,
                Pulse::item("Deliver", Some("From.Port.Store"), "Oranges", &tags, 1)
            ),
            Ok(0)
        );
        assert_eq!(
            router.progress(&mut cargo, Pulse::actor("Visit", Some("From.Port"), &tags)),
            Ok(0)
        );
        assert_eq!(router.progress(&mut cargo, stack), Ok(3));
        assert!(
            router
                .progress(
                    &mut cargo,
                    Pulse::item(
                        "Deliver",
                        Some("From.Port"),
                        "Oranges",
                        &Facts::from_strs(&["Unknown"]),
                        2
                    )
                )
                .is_err()
        );
        assert_eq!(cargo.count(), 3);
        assert_eq!(
            router.progress(
                &mut cargo,
                Pulse::item("Deliver", Some("From.Port"), "Produce", &tags, u32::MAX)
            ),
            Ok(4)
        );
        assert_eq!(cargo.count(), cargo.goal());
        assert!(cargo.complete());
        assert_eq!(router.progress(&mut cargo, stack), Ok(0));
        let mut visit = Objective::new(3, "Visit", "From", None, 1).unwrap();
        assert_eq!(
            router.progress(
                &mut visit,
                Pulse::actor("Visit", None, &Facts::from_strs(&["From.Port"]))
            ),
            Ok(1)
        );
        assert_eq!(
            Objective::new(3, "Visit", "From", None, 0),
            Err(QueryError::ZeroGoal)
        );
    }
    #[test]
    fn quest_updates_require_permission_but_repeat_while_open() {
        let r = Registry::new(
            &[
                "Quest.Ferry",
                "Bag.Pass.Amber",
                "Map.Pier",
                "Weather.Gale",
                "Ability.Signal",
                "Ability.Signaller",
                "Seen.Dock",
                "Collect.Parcel",
                "Event Triggers.Update Objective",
                "Travel.Enable",
                "Travel.Disable",
            ],
            &[("Card", "Ticket"), ("Ticket", "Bag.Pass.Amber")],
        )
        .unwrap();
        let mut entry = route(
            1,
            All(vec![
                Exact("Quest.Ferry".into()),
                Any(vec![Has("Bag.Pass".into()), Has("Map.Pier".into())]),
                Absent(vec![Has("Weather".into())]),
            ]),
        );
        entry.opened = Some("Travel.Enable".into());
        entry.closed = Some("Travel.Disable".into());
        let mut router = Router::new(r, vec![entry]).unwrap();
        for source in ["Ability.Signal", "Seen", "Collect"] {
            assert!(
                router
                    .listen(1, source, "Event Triggers.Update Objective")
                    .unwrap()
            );
        }
        assert!(
            !router
                .listen(1, "SEEN", "Event Triggers.Update Objective")
                .unwrap()
        );
        router.notify("Ability.Signal", |_, _| panic!()).unwrap();
        let on = Facts::from_strs(&["Quest.Ferry", "Card"]);
        assert_eq!(router.replace(&on), Ok(1));
        assert_eq!(
            router.transitions().next().unwrap().event.unwrap().as_str(),
            "Travel.Enable"
        );
        assert_eq!(
            router.replace(&Facts::from_strs(&["Quest.Ferry", "Map.Pier"])),
            Ok(0)
        );
        let mut calls = 0;
        for source in [
            "Seen.Dock",
            "Collect.Parcel",
            "Ability.Signal",
            "Ability.Signal",
            "Ability.Signaller",
        ] {
            router
                .notify(source, |id, action| {
                    assert_eq!(id, 1);
                    assert_eq!(action.as_str(), "Event Triggers.Update Objective");
                    calls += 1;
                })
                .unwrap();
        }
        assert_eq!(calls, 4);
        assert_eq!(
            router.replace(&Facts::from_strs(&["Quest.Ferry", "Card", "Weather.Gale"])),
            Ok(1)
        );
        assert_eq!(
            router.transitions().next().unwrap().event.unwrap().as_str(),
            "Travel.Disable"
        );
        router.notify("Collect.Parcel", |_, _| panic!()).unwrap();
    }
    #[test]
    fn snapshot_is_atomic_and_transitions_are_ordered() {
        let r = Registry::new(&["Town.Pier"], &[]).unwrap();
        assert_eq!(r.len(), 2);
        assert!(!r.is_empty());
        assert_eq!(r.resolve("town").unwrap().as_str(), "Town");
        let mut router = Router::new(
            r,
            vec![
                route(8, Has("Town".into())),
                route(3, Exact("Town".into())),
                route(5, Absent(vec![Has("Town.Pier".into())])),
            ],
        )
        .unwrap();
        assert_eq!(router.replace(&Facts::from_strs(&["Town.Pier"])), Ok(2));
        assert_eq!(
            router
                .transitions()
                .map(|t| (t.id, t.open))
                .collect::<Vec<_>>(),
            vec![(5, false), (8, true)]
        );
        assert!(
            router
                .replace(&Facts::from_strs(&["Town", "Unknown"]))
                .is_err()
        );
        assert_eq!(router.transitions().count(), 0);
        assert_eq!(router.is_open(3), Ok(false));
        assert_eq!(router.is_open(5), Ok(false));
        assert_eq!(router.is_open(8), Ok(true));
        assert_eq!(
            router.replace(&Facts::from_strs(&["Town", "Town.Pier"])),
            Ok(1)
        );
        assert_eq!(router.is_open(3), Ok(true));
    }
    #[test]
    fn broken_redirects_and_queries_are_rejected() {
        assert!(Registry::new(&["Town..Pier"], &[]).is_err());
        assert!(matches!(
            Registry::new(&[], &[("a", "b"), ("B", "A")]),
            Err(QueryError::RedirectCycle(_))
        ));
        assert!(matches!(
            Registry::new(&["a.b"], &[("a", "a.b")]),
            Err(QueryError::RedirectConflict(_))
        ));
        assert!(matches!(
            Registry::new(&[], &[("a", "b")]),
            Err(QueryError::Unknown(_))
        ));
        for query in [
            All(vec![Any(vec![]); 4096]),
            (0..33).fold(All(vec![]), |q, _| Absent(vec![q])),
        ] {
            assert!(matches!(
                Router::new(Registry::default(), vec![route(1, query)]),
                Err(QueryError::QueryLimit)
            ));
        }
        assert!(matches!(
            Router::new(
                Registry::default(),
                vec![route(1, All(vec![])), route(1, Any(vec![]))]
            ),
            Err(QueryError::DuplicateRoute(1))
        ));
    }
}
