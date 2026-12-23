//! Stable scene control names for authored GLB morph targets.

#[derive(Clone, Debug, PartialEq)]
pub struct CharacterControl {
    pub label: String,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

pub fn authored_morph_control(name: &str, default: f32) -> (String, CharacterControl) {
    let (group, label, minimum) = if let Some(label) = name.strip_prefix("Body preset - ") {
        ("body/preset", label, 0.0)
    } else if let Some(label) = name.strip_prefix("Body - ") {
        ("body/identity", label, -1.0)
    } else if let Some(label) = name.strip_prefix("Face - ") {
        ("face", label, -1.0)
    } else if let Some(label) = name.strip_prefix("Fit - ") {
        ("body/fit", label, 0.0)
    } else {
        ("face", name, 0.0)
    };
    let slug = label
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    let slug = if slug.is_empty() { "morph" } else { &slug };
    (
        format!("{group}/{slug}"),
        CharacterControl {
            label: label.into(),
            default,
            min: default.min(minimum),
            max: default.max(1.0),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_names_distinguish_signed_identity_from_one_way_presets() {
        let (identity, control) = authored_morph_control("Body - MHR body 01", 0.0);
        assert_eq!(identity, "body/identity/mhr_body_01");
        assert_eq!((control.min, control.max), (-1.0, 1.0));
        let (preset, control) = authored_morph_control("Body preset - Larger", 0.25);
        assert_eq!(preset, "body/preset/larger");
        assert_eq!(
            (control.min, control.default, control.max),
            (0.0, 0.25, 1.0)
        );
    }
}
