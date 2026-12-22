// SPDX-License-Identifier: MPL-2.0
//! Optional mounted classification. Mirrors F_TagMapper_Info row lookup and
//! AC_Actor_Identifier facts. Generation and graph checks live in ue_hyper_tags.py.
use super::*;
use foreplay_core::{
    experience::{GameplayTag, GameplayTagContainer},
    gameplay_query::Registry,
    tag_mapper::{Affiliations, Relationship, TagMapper, nearest},
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MappedRow {
    pub table: u32,
    pub key: String,
    pub label: Option<String>,
    pub icon: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    tag: String,
    key: String,
    label: Option<String>,
    icon: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Category {
    category: String,
    table: u32,
    rows: Vec<Record>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActorRecord {
    guid: Option<String>,
    tag: Option<String>,
    groups: [Vec<String>; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    schema: String,
    source: String,
    tags: Vec<String>,
    aliases: Vec<(String, String)>,
    unresolved: Vec<String>,
    categories: Vec<Category>,
    maps: BTreeMap<String, u32>,
    actors: Vec<ActorRecord>,
    player: ActorRecord,
}

#[derive(Debug)]
struct Identity {
    tag: Option<GameplayTag>,
    group: Affiliations,
}

#[derive(Debug)]
pub struct MountedTags {
    mapper: TagMapper<MappedRow>,
    item_tags: BTreeMap<String, String>,
    actors: BTreeMap<String, Identity>,
    player: Identity,
    aliases: BTreeMap<String, u32>,
    unresolved: Vec<String>,
}

impl MountedTags {
    pub fn categories(&self) -> impl Iterator<Item = (&str, usize)> {
        self.mapper.categories()
    }
    pub fn registry(&self) -> &Registry {
        self.mapper.registry()
    }
    pub fn unresolved_redirects(&self) -> &[String] {
        &self.unresolved
    }
    pub fn lookup(&self, tag: &str, category: Option<&str>) -> Option<&MappedRow> {
        self.mapper.lookup(tag, category)
    }
    pub fn map_aliases(&self) -> impl Iterator<Item = (&str, u32)> {
        self.aliases.iter().map(|(k, v)| (k.as_str(), *v))
    }
    pub(super) fn resolve_map(&self, name: &str) -> Option<u32> {
        self.map_aliases()
            .find_map(|(k, id)| k.eq_ignore_ascii_case(name).then_some(id))
    }
    pub fn item_tag(&self, item_id: &str) -> Option<&str> {
        self.item_tags.get(item_id).map(String::as_str)
    }
    pub(super) fn annotate(&self, source: &Actor, properties: &mut Fields) {
        if let Some(tag) = source.pickup.as_ref().and_then(|p| self.item_tag(&p.id)) {
            properties.insert("gameplay_tag".into(), string(tag));
        }
        if let Some(actor) = self.actors.get(&source.guid) {
            if let Some(tag) = &actor.tag {
                properties.insert("actor_identity".into(), string(tag.as_str()));
            }
            properties.insert(
                "own_affiliations".into(),
                IrValue::Array(actor.group.own.iter().map(|t| string(t.as_str())).collect()),
            );
        }
    }
}

fn valid_hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit()) && s.bytes().any(|b| b != b'0')
}

pub(super) fn load(archive: &Path, project: &Project) -> Result<Option<MountedTags>, String> {
    let path = archive.join("tag-mapper.json");
    if !path.try_exists().map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let source: Export = serde_json::from_slice(&bounded(&path, 1 << 20)?)
        .map_err(|e| format!("Invalid mounted tag map: {e}"))?;
    decode(source, project).map(Some)
}

fn decode(source: Export, project: &Project) -> Result<MountedTags, String> {
    let Export {
        schema,
        source,
        tags,
        aliases,
        unresolved,
        categories,
        maps,
        actors,
        player,
    } = source;
    if schema != "foreplay.tag_mapper/1"
        || source != project.data.property_sha256
        || tags.is_empty()
        || tags.len() > 8192
        || aliases.len() > 256
        || unresolved.len() > 256
        || categories.is_empty()
        || categories.len() > 64
        || actors.len() > 4096
        || tags
            .iter()
            .chain(aliases.iter().flat_map(|(a, b)| [a, b]))
            .chain(&unresolved)
            .any(|v| {
                v.len() > 256
                    || !v.is_ascii()
                    || v.split('.').count() > 24
                    || v.contains(['"', '\'', ','])
            })
    {
        return Err("Unsupported mounted tag vocabulary".into());
    }
    let names = tags.iter().map(String::as_str).collect::<Vec<_>>();
    let redirects = aliases
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect::<Vec<_>>();
    let registry = Registry::new(&names, &redirects).map_err(|e| format!("Tag registry: {e:?}"))?;
    if unresolved.iter().any(|a| registry.resolve(a).is_ok()) {
        return Err("Unresolved redirect shadows a tag".into());
    }
    let order = categories
        .iter()
        .map(|c| c.category.as_str())
        .collect::<Vec<_>>();
    let mut mapper =
        TagMapper::new(registry, &order).map_err(|e| format!("Tag categories: {e:?}"))?;
    let mut keys = BTreeSet::new();
    let mut item_tags = BTreeMap::new();
    for c in categories {
        if c.table == 0 {
            return Err("Invalid table".into());
        }
        for r in c.rows {
            if !valid_hex(&r.key, 24)
                || !keys.insert((c.table, r.key.clone()))
                || r.icon == Some(0)
                || r.label
                    .as_ref()
                    .is_some_and(|s| s.len() > 512 || s.chars().any(char::is_control))
            {
                return Err("Invalid tag row".into());
            }
            if c.category.eq_ignore_ascii_case("Items") {
                item_tags.insert(r.key.clone(), r.tag.clone());
            }
            mapper
                .insert(
                    &c.category,
                    &r.tag,
                    MappedRow {
                        table: c.table,
                        key: r.key,
                        label: r.label,
                        icon: r.icon,
                    },
                )
                .map_err(|e| format!("Tag row: {e:?}"))?;
        }
    }
    let mut spellings = BTreeSet::new();
    for (name, id) in &maps {
        if name.is_empty()
            || name.len() > 128
            || !spellings.insert(name.to_ascii_lowercase())
            || project.resolve(name).is_ok()
            || !project.lookup.contains_key(id)
        {
            return Err("Unknown or conflicting map alias".into());
        }
    }
    let identity = |record: ActorRecord| -> Result<Identity, String> {
        let facts = |tags: &[String]| -> Result<GameplayTagContainer, String> {
            mapper
                .facts(tags.iter().map(String::as_str))
                .map_err(|e| format!("Affiliation: {e:?}"))
        };
        let [own, friendly, opposed] = record.groups;
        let tag = record
            .tag
            .as_deref()
            .map(|t| mapper.registry().resolve(t).cloned())
            .transpose()
            .map_err(|e| format!("Actor identifier: {e:?}"))?;
        Ok(Identity {
            tag,
            group: Affiliations {
                own: facts(&own)?,
                friendly: facts(&friendly)?,
                opposed: facts(&opposed)?,
            },
        })
    };
    if player.guid.is_some() {
        return Err("Unexpected player template GUID".into());
    }
    let player = identity(player)?;
    let mut bound = BTreeMap::new();
    for mut record in actors {
        let guid = record.guid.take().ok_or("Missing actor GUID")?;
        if !valid_hex(&guid, 32) || bound.insert(guid, identity(record)?).is_some() {
            return Err("Duplicate or invalid actor identifier".into());
        }
    }
    // Reject references that no longer identify one source actor. Its streamed
    // placements may legitimately repeat in the expanded world.
    let mut found = BTreeSet::new();
    for a in project.data.maps.iter().flat_map(|m| &m.actors) {
        if bound.contains_key(&a.guid) && !found.insert(&a.guid) {
            return Err("Ambiguous actor identifier".into());
        }
    }
    if found.len() != bound.len() {
        return Err("Missing mounted actor".into());
    }
    Ok(MountedTags {
        mapper,
        actors: bound,
        item_tags,
        player,
        aliases: maps,
        unresolved,
    })
}

/// A placement address independent of transient IrScene node allocation.
/// Source GUID alone is ambiguous for repeated level instances.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, Deserialize)]
pub struct ActorPath {
    pub root: u32,
    pub chain: Vec<String>,
}

#[derive(Debug)]
pub struct ActorMatch {
    pub node: NodeId,
    pub path: ActorPath,
    pub distance: f32,
    pub relationship: Relationship,
}

impl Project {
    pub fn tags(&self) -> Option<&MountedTags> {
        self.tags.as_ref()
    }

    /// Search the instantiated IR, including nested levels. Actor tags and
    /// team membership accept ancestors. The player's relationship is exact.
    pub fn nearest_identity(
        &self,
        world: &World,
        origin: Vec3,
        tag: &str,
    ) -> Result<Option<ActorMatch>, String> {
        let tags = self.tags().ok_or("No mounted tag map")?;
        let query = tags
            .registry()
            .resolve(tag)
            .map_err(|e| format!("Identity query: {e:?}"))?;
        if !origin.is_finite() {
            return Err("Invalid identity search origin".into());
        }
        let candidates = world.scene.nodes.values().filter_map(|n| {
            let actor = tags.actors.get(text(n, "guid")?)?;
            if !actor.tag.as_ref().is_some_and(|t| t.matches(query))
                && !actor.group.own.has_tag(query)
            {
                return None;
            }
            let IrValue::Vec3(p) = n.properties.get("position")? else {
                return None;
            };
            Some(((n.id, actor), Vec3::from_array(*p)))
        });
        let Some(((node, actor), distance)) = nearest(origin, candidates) else {
            return Ok(None);
        };
        Ok(Some(ActorMatch {
            node,
            path: world.actor_path(node)?,
            distance,
            relationship: tags.player.group.toward(&actor.group),
        }))
    }
}

impl World {
    pub fn actor_path(&self, node: NodeId) -> Result<ActorPath, String> {
        let mut chain = Vec::new();
        let mut current = node;
        for depth in 0..(2 * MAX_DEPTH) {
            let n = self
                .scene
                .nodes
                .get(&current)
                .ok_or("Unknown identity node")?;
            if depth % 2 == 0 {
                let guid = text(n, "guid")
                    .filter(|s| valid_hex(s, 32))
                    .ok_or("Invalid source GUID")?;
                chain.push(guid.to_owned());
            } else if n.parent.is_none() {
                chain.reverse();
                return Ok(ActorPath {
                    root: num(n, "map_id")?,
                    chain,
                });
            }
            current = n.parent.ok_or("Missing identity parent")?;
        }
        Err("Cyclic identity parent".into())
    }
    pub fn resolve_actor(&self, path: &ActorPath) -> Result<NodeId, String> {
        let guid = path.chain.last().ok_or("Empty actor path")?;
        let mut result = None;
        for n in self.scene.nodes.values() {
            if text(n, "guid") != Some(guid) || self.actor_path(n.id)? != *path {
                continue;
            }
            if result.replace(n.id).is_some() {
                return Err("Ambiguous actor placement".into());
            }
        }
        result.ok_or_else(|| "Missing actor placement".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_source_actor_uses_instance_guid_chain() -> Result<(), String> {
        let mut world = World {
            scene: IrScene::new("town"),
            counts: Counts::default(),
        };
        let root = add(
            &mut world.scene,
            None,
            "root",
            "Node3D",
            "mounted_level",
            fields([("map_id", id(2))]),
        )?;
        let mut actors = vec![];
        for seed in [11, 12] {
            let guid = format!("{seed:032X}");
            let outer = add(
                &mut world.scene,
                Some(root),
                "instance",
                "Node3D",
                "mounted_actor",
                fields([("guid", string(&guid))]),
            )?;
            let level = add(
                &mut world.scene,
                Some(outer),
                "inside",
                "Node3D",
                "mounted_level",
                fields([("map_id", id(3))]),
            )?;
            let actor = add(
                &mut world.scene,
                Some(level),
                "actor",
                "Node3D",
                "mounted_actor",
                fields([("guid", string(&"C".repeat(32)))]),
            )?;
            actors.push(actor);
        }
        let a = world.actor_path(actors[0])?;
        let mut b = world.actor_path(actors[1])?;
        assert_ne!(a, b);
        assert_eq!(a.chain.last(), b.chain.last());
        assert_eq!(world.resolve_actor(&a)?, actors[0]);
        assert_eq!(world.resolve_actor(&b)?, actors[1]);
        b.root = 17;
        assert!(world.resolve_actor(&b).is_err());
        world.scene.nodes.get_mut(&root).unwrap().parent = Some(actors[0]);
        assert!(world.actor_path(actors[0]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the private Hyper tag map"]
    fn mounted_aliases_rows_and_identity() -> Result<(), String> {
        let dir = std::env::var_os("FOREPLAY_HYPER_ARCHIVE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../port_mounts/port-archives/hyper-gamedev-suite")
            });
        let p = Project::mount(&dir)?;
        let tags = p.tags().ok_or("missing mapper")?;
        assert_eq!(tags.registry().len(), 2542);
        assert_eq!(tags.categories().count(), 10);
        assert_eq!(tags.categories().map(|(_, n)| n).sum::<usize>(), 397);
        assert_eq!(tags.unresolved_redirects().len(), 2);
        let bytes = bounded(&dir.join("tag-mapper.json"), 1 << 20)?;
        let read = || serde_json::from_slice::<Export>(&bytes).unwrap();
        let profile = read();
        assert_eq!(profile.aliases.len(), 15);
        for (alias, dest) in &profile.aliases {
            assert_eq!(
                tags.registry()
                    .resolve(&alias.to_ascii_lowercase())
                    .unwrap(),
                tags.registry().resolve(dest).unwrap()
            );
        }
        for unresolved in tags.unresolved_redirects() {
            assert!(tags.registry().resolve(unresolved).is_err());
        }
        let mut keys = BTreeMap::<&str, usize>::new();
        let mut icons = 0;
        for c in &profile.categories {
            for row in &c.rows {
                let actual = tags.lookup(&row.tag, Some(&c.category)).unwrap();
                assert_eq!((actual.table, &actual.key), (c.table, &row.key));
                if let Some(id) = actual.icon {
                    assert!(dir.join(format!("scene/widgets/{id}.fpt")).is_file());
                    icons += 1;
                }
                *keys.entry(row.tag.as_str()).or_default() += 1;
            }
        }
        assert_eq!(icons, 184);
        assert_eq!(keys.values().filter(|&&count| count > 1).count(), 98);
        let multi = keys
            .iter()
            .find(|(k, n)| k.starts_with("Items.Equipment.") && **n >= 3)
            .unwrap()
            .0;
        let item = tags.lookup(multi, None).unwrap();
        assert_eq!(item.table, tags.lookup(multi, Some("items")).unwrap().table);
        assert_ne!(
            item.table,
            tags.lookup(multi, Some("Items.Equipment")).unwrap().table
        );
        assert_ne!(
            item.table,
            tags.lookup(multi, Some("Recipe")).unwrap().table
        );
        assert!(tags.lookup("Items.Equipment", None).is_none());
        assert_eq!(tags.map_aliases().count(), 2);
        for (alias, id) in tags.map_aliases() {
            assert_eq!(p.resolve(&alias.to_ascii_uppercase())?, id);
        }
        let world = p.instantiate(p.showcase)?;
        let mut classified = 0;
        for actor in world.scene.nodes.values() {
            if let Some(tag) = text(actor, "gameplay_tag") {
                let item = tags.lookup(tag, Some("Items")).unwrap();
                assert_eq!(text(actor, "item_id"), Some(item.key.as_str()));
                classified += 1;
            }
        }
        assert!(classified > 0);
        assert!(
            world
                .scene
                .nodes
                .values()
                .any(|n| text(n, "playable_map").is_some_and(|v| p.resolve(v) == Ok(p.showcase)))
        );
        let mut count = 0;
        for a in profile.actors.iter().filter(|a| a.tag.is_some()) {
            let tag = a.tag.as_deref().unwrap();
            let hit = p
                .nearest_identity(&world, Vec3::ZERO, tag)?
                .ok_or("identity missing from Showcase")?;
            let node = &world.scene.nodes[&hit.node];
            assert_eq!(text(node, "actor_identity"), Some(tag));
            assert_eq!(text(node, "guid"), a.guid.as_deref());
            assert_eq!(world.resolve_actor(&hit.path)?, hit.node);
            let IrValue::Vec3(x) = node.properties["position"] else {
                unreachable!()
            };
            let parent = tag.rsplit_once('.').unwrap().0;
            assert_eq!(
                p.nearest_identity(&world, x.into(), parent)?
                    .unwrap()
                    .distance,
                0.
            );
            count += 1;
        }
        assert_eq!(count, 4);
        let team = p.instantiate(p.resolve("LI_TeamAffiliation")?)?;
        let member = profile
            .actors
            .iter()
            .find(|a| !a.groups[0].is_empty() && profile.player.groups[0].contains(&a.groups[0][0]))
            .unwrap();
        assert_eq!(
            p.nearest_identity(&team, Vec3::ZERO, &member.groups[0][0])?
                .unwrap()
                .relationship,
            Relationship::Friendly
        );
        assert!(p.nearest_identity(&team, Vec3::ZERO, "unknown").is_err());
        assert!(p.nearest_identity(&team, Vec3::NAN, "Items").is_err());
        let base = Project::decode(&bounded(&dir.join("scene/world.json"), 128 << 20)?)?;
        let mut stale = read();
        stale.source.clear();
        assert!(decode(stale, &base).is_err());
        let mut orphan = read();
        orphan.actors[0].guid = Some("F".repeat(32));
        assert!(decode(orphan, &base).is_err());
        let mut conflict = read();
        conflict.maps.insert("showcase".into(), p.menu);
        assert!(decode(conflict, &base).is_err());
        Ok(())
    }
}
