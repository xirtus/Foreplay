// SPDX-License-Identifier: MPL-2.0
//! Mirrors PDA_Rarity::Get Rarity Info (848, exact MatchesTag) and the five
//! F_Rarity records (846). Unset is distinct from Common. Cosmetic only.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rarity {
    Common,
    Uncommon,
    Rare,
    Epic,
    Legendary,
}
impl Rarity {
    pub const ALL: [Self; 5] = [
        Self::Common,
        Self::Uncommon,
        Self::Rare,
        Self::Epic,
        Self::Legendary,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Common => "Common",
            Self::Uncommon => "Uncommon",
            Self::Rare => "Rare",
            Self::Epic => "Epic",
            Self::Legendary => "Legendary",
        }
    }
    pub fn from_tag(tag: &str) -> Option<Self> {
        let name = tag.strip_prefix("Rarity.")?;
        Self::ALL.into_iter().find(|tier| tier.label() == name)
    }
    pub fn linear(self) -> [f32; 3] {
        match self {
            Self::Common => [0.7; 3],
            Self::Uncommon => [0.12, 0.82, 0.22],
            Self::Rare => [0.05, 0.42, 1.],
            Self::Epic => [0.62, 0.15, 1.],
            Self::Legendary => [1., 0.617333, 0.002798],
        }
    }
    pub fn srgb(self) -> [u8; 3] {
        self.linear().map(|v| {
            let encoded = if v <= 0.0031308 {
                12.92 * v
            } else {
                1.055 * v.powf(1. / 2.4) - 0.055
            };
            (encoded * 255.).round() as u8
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Overlay {
    schema: String,
    items: Vec<Entry>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    id: String,
    tag: String,
}

#[derive(Debug, Default)]
pub(super) struct Palette(BTreeMap<String, Rarity>);
impl Palette {
    pub(super) fn load(archive: &Path, book: &Workshop) -> Result<Self, String> {
        match archive.join("rarity.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Ok(m) if m.is_file() && m.len() <= 65536 => (),
            _ => return Err("Expected a local rarity.json file of at most 64 KiB".into()),
        }
        Self::parse(&read(archive, "rarity.json")?, book)
    }
    fn parse(raw: &str, book: &Workshop) -> Result<Self, String> {
        let overlay: Overlay =
            serde_json::from_str(raw).map_err(|e| format!("rarity.json: {e}"))?;
        if overlay.schema != "foreplay.hyper_rarity/1" || overlay.items.len() > book.items.len() {
            return Err("Invalid rarity overlay".into());
        }
        let mut out = Self::default();
        for entry in overlay.items {
            let tier = Rarity::from_tag(&entry.tag).ok_or("Unknown rarity tag")?;
            if !book.items.contains_key(&entry.id) || out.0.insert(entry.id, tier).is_some() {
                return Err("Unknown or duplicate rarity item".into());
            }
        }
        Ok(out)
    }
}

impl PlayState {
    /// Display metadata never influences price, loot, capacity or state hashes.
    pub fn rarity(&self, id: &str) -> Option<Rarity> {
        self.rarity.0.get(id).copied()
    }
    /// When the bag is open, entries align with rows(), including the header.
    pub fn rarity_rows(&self) -> Vec<Option<Rarity>> {
        if self.menu != Menu::Bag {
            return Vec::new();
        }
        std::iter::once(None)
            .chain(
                self.choices()
                    .into_iter()
                    .skip(self.cursor / 9 * 9)
                    .take(9)
                    .map(|id| self.rarity(&id)),
            )
            .collect()
    }
}

#[test]
fn exact_palette() {
    for (tier, expected) in Rarity::ALL.into_iter().zip([
        [218, 218, 218],
        [97, 234, 129],
        [63, 173, 255],
        [206, 108, 255],
        [255, 206, 9],
    ]) {
        assert_eq!(
            Rarity::from_tag(&format!("Rarity.{}", tier.label())),
            Some(tier)
        );
        assert_eq!(tier.srgb(), expected, "{tier:?}");
    }
    for name in [
        "None",
        "Rarity.None",
        "rare",
        "Rarity.Rare.Special",
        "Rarity",
    ] {
        assert_eq!(Rarity::from_tag(name), None);
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_rarity_is_optional_and_cosmetic() -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let mut s = PlayState::load(&dir, &p.instantiate(p.resolve("LI_Vendors")?)?.scene)?;
    let item = s
        .bindings
        .labels
        .iter()
        .find_map(|(k, v)| (v == "Watering_Can").then(|| k.clone()))
        .unwrap();
    let sample = |id: &str, tag: &str| serde_json::json!({"id":id,"tag":tag});
    let recipe = |items: Vec<serde_json::Value>| {
        serde_json::json!({"schema":"foreplay.hyper_rarity/1","items":items}).to_string()
    };
    let valid = sample(&item, "Rarity.Rare");
    for entries in [
        vec![valid.clone(), valid.clone()],
        vec![sample("missing", "Rarity.Epic")],
        vec![sample(&item, "Rarity.Rare.Subtype")],
    ] {
        assert!(Palette::parse(&recipe(entries), &s.book).is_err());
    }
    s.hero.bag.add_item(&item, 1, &s.book.catalog).unwrap();
    s.menu(Menu::Bag);
    let digest = s.digest();
    let price = s.unit_price(&item, false);
    let scratch = std::env::temp_dir().join(format!(
        "foreplay-rarity-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&scratch).unwrap();
    s.rarity = Palette::load(&scratch, &s.book)?;
    assert!(s.book.items.keys().all(|k| s.rarity(k).is_none()));
    assert_eq!(s.rarity_rows(), [None, None]);
    let file = scratch.join("rarity.json");
    std::fs::write(&file, recipe(vec![valid])).unwrap();
    s.rarity = Palette::load(&scratch, &s.book)?;
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_dir(&scratch).unwrap();
    assert_eq!(s.rarity(&item), Some(Rarity::Rare));
    assert_eq!(s.rarity_rows(), [None, Some(Rarity::Rare)]);
    assert_eq!(s.rarity_rows().len(), s.rows().len());
    assert_eq!(s.digest(), digest);
    assert_eq!(s.unit_price(&item, false), price);
    Ok(())
}
