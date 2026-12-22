// SPDX-License-Identifier: GPL-3.0-only
//! Shared vector glyphs for the two Worldcraft presentations.
//! Private-use code points never leave this UI layer. See assets/lucide-LICENSE.
use egui::epaint::text::{FontData, FontFamily, FontInsert, FontPriority, InsertFontFamily};

include!("icon_table.rs");

/// Install before the first egui pass. Leave host text and emoji fonts in place.
pub fn install_icons(ctx: &egui::Context) {
    ctx.add_font(FontInsert::new(
        "Worldcraft Icons",
        FontData::from_static(include_bytes!("../../assets/worldcraft.ttf")),
        [FontFamily::Proportional, FontFamily::Monospace]
            .into_iter()
            .map(|family| InsertFontFamily {
                family,
                priority: FontPriority::Lowest,
            })
            .collect(),
    ));
}

pub fn icon(name: &str) -> &'static str {
    match GLYPHS.binary_search_by_key(&name, |(key, _)| *key) {
        Ok(i) => GLYPHS[i].1,
        Err(_) => {
            debug_assert!(false, "Unknown Worldcraft symbol {name}");
            "?"
        }
    }
}

#[test]
fn every_symbol_is_unique_and_present_in_both_editor_font_families() {
    use egui::FontId;

    let ctx = egui::Context::default();
    install_icons(&ctx);
    let _ = crate::worldcraft::run_test_ui(&ctx, egui::RawInput::default(), |ui| {
        ui.fonts_mut(|fonts| {
            let mut used = std::collections::BTreeSet::new();
            for &(key, symbol) in GLYPHS {
                assert_eq!(icon(key), symbol, "check sort order for {key}");
                assert!(used.insert(symbol), "{key} shares a code point");
                for font in [FontId::proportional(16.0), FontId::monospace(16.0)] {
                    assert!(fonts.has_glyphs(&font, symbol), "missing glyph for {key}");
                }
            }
        });
    });
}
