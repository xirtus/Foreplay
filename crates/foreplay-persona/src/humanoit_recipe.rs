// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, you can obtain one at https://mozilla.org/MPL/2.0/.

//! Editable fields of the Humanoit v3 Epic recipe. Matches its 29ef3b4d
//! proportions, face catalog, neck fit and Hair Studio control definitions.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::to_raw_value};

use super::{HumanoitProjectError, PROJECT_LIMIT, RawFields, raw_object_field};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum HumanoitBodyControl {
    Arm,
    Chest,
    HeadWidth,
    Hip,
    Shoulder,
    Thigh,
    Waist,
}

impl HumanoitBodyControl {
    const ALL: [Self; 7] = [
        Self::Arm,
        Self::Chest,
        Self::HeadWidth,
        Self::Hip,
        Self::Shoulder,
        Self::Thigh,
        Self::Waist,
    ];
    fn field(self) -> (&'static str, f64, f64) {
        match self {
            Self::Arm => ("arm", -20.0, 25.0),
            Self::Chest => ("chest", -24.0, 28.0),
            Self::HeadWidth => ("headWidth", -15.0, 20.0),
            Self::Hip => ("hip", -22.0, 32.0),
            Self::Shoulder => ("shoulder", -22.0, 18.0),
            Self::Thigh => ("thigh", -22.0, 30.0),
            Self::Waist => ("waist", -30.0, 30.0),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum HumanoitFaceControl {
    CheekVolume,
    ChinLength,
    EyeSpace,
    JawWidth,
    NoseWidth,
}

impl HumanoitFaceControl {
    const ALL: [Self; 5] = [
        Self::CheekVolume,
        Self::ChinLength,
        Self::EyeSpace,
        Self::JawWidth,
        Self::NoseWidth,
    ];
    fn field(self) -> &'static str {
        match self {
            Self::CheekVolume => "cheekVolume",
            Self::ChinLength => "chinLength",
            Self::EyeSpace => "eyeSpace",
            Self::JawWidth => "jawWidth",
            Self::NoseWidth => "noseWidth",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HumanoitGroomPreset {
    Silk,
    Bob,
    Waves,
    Coils,
    Tail,
    Braid,
    Cascade,
}

impl HumanoitGroomPreset {
    fn recipe(self) -> Result<RawFields, HumanoitProjectError> {
        let cascade = self == Self::Cascade;
        let hold = match self {
            Self::Cascade => 41,
            Self::Braid => 60,
            Self::Tail => 55,
            _ => 20,
        };
        let defaults = json!({
            "cut":self, "coverage":100, "renderMode":"hybrid",
            "density":if cascade {8000} else {12000}, "width":if cascade {132} else {100},
            "length":100, "volume":0, "part":0, "curl":0, "clump":35,
            "frizz":if cascade {7} else {14}, "gloss":if cascade {36} else {45},
            "roots":32, "tips":15, "stiffness":53, "damping":16, "friction":100,
            "wind":0, "hold":hold, "edits":[], "zones":{}
        });
        serde_json::from_str(&defaults.to_string()).map_err(json_error)
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct HumanoitNeckFitEdits {
    /// Millimeters relative to the current fitted character.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub length: Option<f64>,
    /// Percent relative to the local neck span.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct HumanoitHairEdits {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    /// Creates a new Studio groom only when no existing groom is present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<HumanoitGroomPreset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub density: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub length: Option<f64>,
}

/// Numbers use the original Humanoit units. Missing fields retain the source.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct HumanoitRecipeEdits {
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub body: BTreeMap<HumanoitBodyControl, f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub face: BTreeMap<HumanoitFaceControl, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neck_fit: Option<HumanoitNeckFitEdits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hair: Option<HumanoitHairEdits>,
}

impl HumanoitRecipeEdits {
    /// Read the explicitly stored editable subset without filling unsaved defaults.
    pub fn from_project(document: &Value) -> Self {
        let body = HumanoitBodyControl::ALL
            .into_iter()
            .filter_map(|control| {
                let value = document["detail"]["proportions"][control.field().0].as_f64()?;
                Some((control, value))
            })
            .collect();
        let face = HumanoitFaceControl::ALL
            .into_iter()
            .filter_map(|control| {
                let value = document["head"]["values"][control.field()].as_f64()?;
                Some((control, value))
            })
            .collect();
        let head = &document["head"]["neckFit"];
        let neck_fit = head.is_object().then(|| HumanoitNeckFitEdits {
            length: head["length"].as_f64(),
            width: head["width"].as_f64(),
        });
        let look = &document["look"];
        let groom = &look["groom"];
        let hair = look.is_object().then(|| HumanoitHairEdits {
            visible: look["showHair"].as_bool(),
            color: look["hairColor"].as_str().map(str::to_owned),
            preset: serde_json::from_value(groom["cut"].clone()).ok(),
            density: groom["density"]
                .as_u64()
                .and_then(|value| value.try_into().ok()),
            length: groom["length"].as_f64(),
        });
        Self {
            body,
            face,
            neck_fit,
            hair,
        }
    }
}

pub(super) fn rewrite(
    bytes: &[u8],
    edits: &HumanoitRecipeEdits,
) -> Result<Vec<u8>, HumanoitProjectError> {
    let mut document: RawFields = serde_json::from_slice(bytes).map_err(json_error)?;
    let version = document
        .get("version")
        .and_then(|raw| serde_json::from_str::<f64>(raw.get()).ok());
    let engine = document
        .get("engine")
        .and_then(|raw| serde_json::from_str::<String>(raw.get()).ok());
    if version != Some(3.0) || engine.as_deref() != Some("epic") {
        return Err(invalid("recipe edits require a Humanoit v3 Epic project"));
    }
    if !edits.body.is_empty() {
        let mut detail = object(&document, "detail")?;
        let mut proportions = object(&detail, "proportions")?;
        if proportions.is_empty() && !detail.contains_key("proportionVersion") {
            put(&mut detail, "proportionVersion", &2)?;
        }
        for (&control, &value) in &edits.body {
            let (field, min, max) = control.field();
            number(&mut proportions, field, value, min, max)?;
        }
        put(&mut detail, "proportions", &proportions)?;
        put(&mut document, "detail", &detail)?;
    }
    if !edits.face.is_empty() || edits.neck_fit.is_some() {
        let mut head = object(&document, "head")?;
        if !edits.face.is_empty() {
            let mut values = object(&head, "values")?;
            for (&control, &value) in &edits.face {
                number(&mut values, control.field(), value, -100.0, 100.0)?;
            }
            put(&mut head, "values", &values)?;
        }
        if let Some(fit) = &edits.neck_fit {
            let mut values = object(&head, "neckFit")?;
            if let Some(length) = fit.length {
                number(&mut values, "length", length, -32.0, 20.0)?;
            }
            if let Some(width) = fit.width {
                number(&mut values, "width", width, -18.0, 18.0)?;
            }
            put(&mut head, "neckFit", &values)?;
        }
        put(&mut document, "head", &head)?;
    }
    if let Some(hair) = &edits.hair {
        apply_hair(&mut document, hair)?;
    }
    let output = serde_json::to_vec(&document).map_err(json_error)?;
    if output.len() as u64 > PROJECT_LIMIT {
        return Err(HumanoitProjectError::Size("project.json".into()));
    }
    Ok(output)
}

fn apply_hair(
    document: &mut RawFields,
    edits: &HumanoitHairEdits,
) -> Result<(), HumanoitProjectError> {
    let mut look = object(document, "look")?;
    if let Some(visible) = edits.visible {
        put(&mut look, "showHair", &visible)?;
    }
    if let Some(color) = &edits.color {
        if color.len() != 7
            || !color.starts_with('#')
            || !color.as_bytes()[1..].iter().all(u8::is_ascii_hexdigit)
        {
            return Err(invalid("hairColor must use #RRGGBB"));
        }
        put(&mut look, "hairColor", color)?;
    }
    if edits.preset.is_some() || edits.density.is_some() || edits.length.is_some() {
        let mut groom = match look.get("groom").map(|raw| raw.get()) {
            None | Some("null") => RawFields::new(),
            Some(raw) => serde_json::from_str(raw).map_err(json_error)?,
        };
        if let Some(preset) = edits.preset {
            if !groom.is_empty() {
                return Err(invalid(
                    "a groom preset cannot replace an existing authored groom",
                ));
            }
            groom = preset.recipe()?;
            put(&mut look, "hair", "studio")?;
        }
        let cut = groom.get("cut").map(|cut| cut.get()).unwrap_or_default();
        if !serde_json::from_str::<String>(cut).is_ok_and(|name| name == "custom")
            && serde_json::from_str::<HumanoitGroomPreset>(cut).is_err()
        {
            return Err(invalid(
                "hair length or density requires a supported Studio groom",
            ));
        }
        if let Some(length) = edits.length {
            number(&mut groom, "length", length, 35.0, 160.0)?;
        }
        if let Some(density) = edits.density {
            if !(1..=20_000).contains(&density) {
                return Err(invalid("hair density must be in 1..=20000"));
            }
            put(&mut groom, "density", &density)?;
        }
        put(&mut look, "groom", &groom)?;
    }
    put(document, "look", &look)
}

fn object(fields: &RawFields, key: &str) -> Result<RawFields, HumanoitProjectError> {
    raw_object_field(fields, key).map_err(json_error)
}

fn put<T: Serialize + ?Sized>(
    fields: &mut RawFields,
    key: &str,
    value: &T,
) -> Result<(), HumanoitProjectError> {
    fields.insert(key.into(), to_raw_value(value).map_err(json_error)?);
    Ok(())
}

fn number(
    fields: &mut RawFields,
    key: &str,
    value: f64,
    min: f64,
    max: f64,
) -> Result<(), HumanoitProjectError> {
    if !(min..=max).contains(&value) {
        return Err(invalid(format!("{key} must be in {min}..={max}")));
    }
    put(fields, key, &value)
}

fn json_error(source: serde_json::Error) -> HumanoitProjectError {
    HumanoitProjectError::Json {
        member: "project.json".into(),
        source,
    }
}

fn invalid(message: impl Into<String>) -> HumanoitProjectError {
    HumanoitProjectError::Invalid(message.into())
}
