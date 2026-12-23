// SPDX-License-Identifier: MPL-2.0
//! Mirrors UTextRenderComponent (TextRenderComponent.cpp). Supplement
//! legacy world text with resolved FText and inherited component transforms.
//! Only display data crosses this optional mount, before IR construction.
use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Overlay {
    schema: String,
    property_sha256: String,
    entries: Vec<Group>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Group {
    owner: u32,
    actor: u32,
    signs: Vec<serde_json::Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Label {
    text: String,
    size: f32,
    alignment: String,
    vertical: String,
    reach: f32,
    chain: Vec<Local>,
}
impl Label {
    fn validate(self) -> Result<(), String> {
        if self.text.trim().is_empty()
            || self.text.len() > 2048
            || self.text.contains('\0')
            || !(0.001..=100000.).contains(&self.size)
            || !(0.0..=1_000_000.).contains(&self.reach)
            || !matches!(
                self.alignment.as_str(),
                "EHTA_Left" | "EHTA_Center" | "EHTA_Right"
            )
            || !matches!(
                self.vertical.as_str(),
                "EVRTA_TextBottom" | "EVRTA_TextCenter" | "EVRTA_TextTop" | "EVRTA_QuadTop"
            )
            || self.chain.is_empty()
            || self.chain.len() > 128
            || self.chain.iter().any(|s| s.absolute > 7)
        {
            return Err("Invalid sign component".into());
        }
        Frame::ID.follow(&self.chain)?;
        Ok(())
    }
}

pub(super) fn apply(archive: &Path, project: &mut Project) -> Result<(), String> {
    let file = archive.join("scene/signs.json");
    match file.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.to_string()),
        Ok(meta) if !meta.is_file() => return Err("Invalid sign overlay path".into()),
        _ => (),
    }
    let bytes = bounded(&file, 8 << 20)?;
    let layer: Overlay =
        serde_json::from_slice(&bytes).map_err(|e| format!("Sign overlay: {e}"))?;
    if layer.schema != "foreplay.hyper_signs/1"
        || layer.property_sha256 != project.data.property_sha256
        || layer.entries.is_empty()
        || layer.entries.len() > 4096
    {
        return Err("Wrong sign overlay source".into());
    }
    let mut index = BTreeMap::new();
    let mut total = 0;
    for mut group in layer.entries {
        let key = (group.owner, group.actor);
        total += group.signs.len();
        if total > 4096 || group.signs.len() > 128 || index.contains_key(&key) {
            return Err("Duplicate sign actor or display budget exceeded".into());
        }
        for v in &mut group.signs {
            serde_json::from_value::<Label>(v.clone())
                .map_err(|e| format!("Mounted sign: {e}"))?
                .validate()?;
            if let Some(text) = v.get("text").and_then(serde_json::Value::as_str) {
                let sanitized = crate::fernbank_brand::sanitize_oxide_sign(text);
                if let Some(slot) = v.get_mut("text") {
                    *slot = serde_json::Value::String(sanitized);
                }
            }
        }
        index.insert(key, group.signs);
    }
    for map in &mut project.data.maps {
        for actor in &mut map.actors {
            let Some(signs) = index.remove(&(actor.owner, actor.id)) else {
                if actor.fields.get("RenderedSigns").is_some() {
                    return Err("Missing sign replacement".into());
                }
                continue;
            };
            let fields = actor.fields.as_object_mut().ok_or("Missing text fields")?;
            fields.remove("RenderedSigns");
            if !signs.is_empty() {
                fields.insert("RenderedSigns".into(), serde_json::Value::Array(signs));
            }
        }
    }
    if !index.is_empty() {
        return Err("Unresolved sign address".into());
    }
    Ok(())
}

#[test]
fn reject_invalid_reach_and_transform() {
    let label = || Label {
        text: "Garden".into(),
        size: 16.,
        alignment: "EHTA_Center".into(),
        vertical: "EVRTA_TextBottom".into(),
        reach: 10.,
        chain: vec![Local {
            trs: [[0.; 3], [0.; 3], [1.; 3]],
            absolute: 0,
        }],
    };
    label().validate().unwrap();
    let mut old = label();
    old.reach = f32::NAN;
    assert!(old.validate().is_err());
    let mut old = label();
    old.chain[0].absolute = 8;
    assert!(old.validate().is_err());
}
