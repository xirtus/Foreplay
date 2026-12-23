// SPDX-License-Identifier: MPL-2.0
//! The programs for the graphics card must read and check without a card.
#![cfg(feature = "play")]

#[test]
fn programs_are_sound() {
    for (name, text) in foreplay_metro::draw::programs() {
        let m = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
        let caps = naga::valid::Capabilities::CUBE_ARRAY_TEXTURES | naga::valid::Capabilities::MULTISAMPLED_SHADING | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps).validate(&m).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
    }
}
