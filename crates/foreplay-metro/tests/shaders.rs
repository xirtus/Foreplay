// SPDX-License-Identifier: MPL-2.0
//! The programs for the graphics card must read and check without a card.
#![cfg(feature = "play")]

#[test]
fn programs_are_sound() {
    use foreplay_metro::draw::{Cut, programs};
    // tables in one part each, and cut for a card that takes little at once
    let cuts = [Cut::new([64, 16, 4], 1 << 31), Cut::new([200 << 20, 500 << 20, 280 << 20], 1 << 27)];
    for (name, text) in cuts.iter().flat_map(programs) {
        let m = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
        let caps = naga::valid::Capabilities::CUBE_ARRAY_TEXTURES | naga::valid::Capabilities::MULTISAMPLED_SHADING | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps).validate(&m).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
    }
}
