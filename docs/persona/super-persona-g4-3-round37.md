# G4-3 round 37: final logical texture-key resolver

Status: **round-37 implementation + tests (no G4 re-audit)**. Adds the missing
final logical-key resolver for `MhpkgLookSpec` in the new
`super_persona::look_import` module. This addresses only the G4-3 clause; it
does not claim G4-1/G4-2/G4-4 or a G4 gate pass.

## Exact final logical key lists

The resolver always emits these 20 keys, in canonical (fixture and constant)
order, independent of what the look happens to contain:

**Face (9):**

`Basecolor`, `Basecolor_Animated_CM1`, `Basecolor_Animated_CM2`,
`Basecolor_Animated_CM3`, `Cavity`, `Normal`, `Normal_Animated_WM1`,
`Normal_Animated_WM2`, `Normal_Animated_WM3`

**Body (11):**

`Body_Basecolor`, `Body_Cavity`, `Body_Normal`, `Body_Underwear_Basecolor`,
`Body_Underwear_Mask`, `Body_Underwear_Normal`, `Chest_Basecolor`,
`Chest_Cavity`, `Chest_Normal`, `Chest_Underwear_Basecolor`,
`Chest_Underwear_Normal`

Exported constants: `FACE_LOGICAL_TEXTURE_KEYS` (9) and
`BODY_LOGICAL_TEXTURE_KEYS` (11). In the real MC Tina look these equal exactly
the keys of `synthesized_face_textures_info` (9) and
`high_res_body_textures_info` (11); the test asserts both the exact literal
lists and that equality.

## API

```rust
pub fn resolve_look_texture_keys(
    look: &MhpkgLookSpec,
    plan: &MhpkgCharacterPlan,
) -> LookTextureKeyResolution;
```

`LookTextureKeyResolution`:

- `overrides_enabled: bool`
- `face: Vec<LookFinalTextureKey>` — exactly 9 entries
- `body: Vec<LookFinalTextureKey>` — exactly 11 entries
- `warnings: Vec<String>`
- `unsupported_parameters: Vec<LookUnsupportedTextureParameter>`
- helpers `face_keys()`, `body_keys()`, `entry(side, logical_key)`

`LookFinalTextureKey` has `side`, `logical_key`, the documented runtime MID
`runtime_parameter` (table below), `vt_parameter: LookVtParameter`
(`Absent` / `Supported(String)` / `Unsupported(String)`), and `source`:

- `LookFinalTextureSource::ExplicitOverride { path }`
- `LookFinalTextureSource::HighResolution { info: TextureInfo }`
- `LookFinalTextureSource::UnresolvedHighResolution`

`LookUnsupportedTextureParameter { side, logical_key, parameter, reason }`
records the one known unsupported VT parameter.

## Resolution precedence

1. **Enabled explicit override is final.** If
   `skin_settings.texture_material_overrides.enable_texture_overrides` is true
   and the side's `texture_overrides` map has a non-empty trimmed path for the
   logical key, `source = ExplicitOverride { path }`. This wins over stored
   high-res metadata. A path that does not match a plan asset stays the final
   override but produces the existing
   `unresolved look texture override {side}.{key}: '{path}' ...` warning (MC
   Tina's `Body_Underwear_Mask` → `/Engine/EngineResources/Black.Black`).
2. Otherwise, if `has_high_resolution_textures` is true and the stored info
   map has the key, `source = HighResolution { info }` (the transient texture
   is generated at editor load; no concrete UTexture2D path is stored in the
   authored payload).
3. Otherwise `source = UnresolvedHighResolution` with an explicit warning
   `"unresolved look texture slot {side}.{key}: no final explicit override and
   no stored high-resolution payload; kept explicit (no grey placeholder)"`.
   The resolver never emits a grey placeholder path or substitutes a fallback
   texture. With overrides disabled, all non-override slots use their high-res
   metadata; with high-res absent, 15 slots (20 minus 5 overrides) are
   explicit unresolved for the real look.

## Runtime parameter names (documented reflection table)

Face: `Basecolor`→`Basecolor` (`Basecolor VT`), `Basecolor_Animated_CM1/2/3`→
`Basecolor Animated Delta cm1/2/3`, `Cavity`→`Cavity` (`Cavity VT`),
`Normal`→`Normal` (`Normal VT`), `Normal_Animated_WM1/2/3`→
`Normal Animated Delta wm1/2/3`.

Body: `Body_Basecolor`→`Basecolor` (`Basecolor VT`), `Body_Cavity`→`Cavity`
(`Cavity VT`), `Body_Normal`→`Normal` (`Normal VT`),
`Body_Underwear_Basecolor`→`Underwear_Body_BaseColor`,
`Body_Underwear_Mask`→`Underwear_Mask`,
`Body_Underwear_Normal`→`Underwear_Body_Normal`,
`Chest_Basecolor`→`Color_CHEST`, `Chest_Cavity`→`Cavity_Chest`
(**VT unsupported**), `Chest_Normal`→`Normal_CHEST`,
`Chest_Underwear_Basecolor`→`Underwear_Chest_BaseColor`,
`Chest_Underwear_Normal`→`Underwear_Chest_Normal`.

`Chest_Cavity` emits the supported `Cavity_Chest` runtime parameter, but its
documented VT variant `Cavity_Chest VT` is explicitly
`LookVtParameter::Unsupported("Cavity_Chest VT")` and is listed once in
`unsupported_parameters` with logical key `Chest_Cavity` and the reason that
the runtime `MI_Skin_Head_UI_LOD0` parameter table has `Cavity_Chest` but no
`Cavity_Chest VT` entry. It is never guessed or treated as a normal VT name.

## Naming data provenance

The exact 9/11 key lists come from the captured MC Tina look fixture
(`port_mounts/persona-mc-tina-look.json`, `synthesized_face_textures_info` /
`high_res_body_textures_info`) and the runtime-parameter/VT map comes from
`docs/persona/mhpkg-material-contract.md` §3.1's documented
`GetFaceTextureParameterName` / `GetBodyTextureParameterName` tables and the
80-name material parameter reflection. No naming data was missing. The
resolver embeds the table and does not read textures or execute the host.

## Tests

New `crates/super-persona/tests/look_texture_keys.rs` (3 tests):

1. `logical_texture_key_catalog_is_exactly_nine_face_and_eleven_body_keys` —
   always runs; asserts the exact 9-face and 11-body literal lists, total 20
   unique keys.
2. `real_mc_tina_look_emits_exact_final_keys_overrides_and_unsupported_vt` —
   loads the local look JSON and inspection plan; asserts emitted face/body
   keys equal constants and fixture info keys; asserts the exact runtime
   parameter names for all 20 entries; asserts the five explicit overrides are
   final (2 face + 3 body), the other 7+8 entries are HighResolution; asserts
   the Body_Underwear_Mask plan warning; asserts exactly one unsupported
   parameter `Cavity_Chest VT` with supported `Cavity_Chest` runtime parameter,
   and VT classification for Basecolor/Animated/Unsupported.
3. `disabled_overrides_and_missing_high_res_slots_are_explicit_not_placeholders`
   — overrides disabled → all 20 fall back to HighResolution; removing stored
   high-res info for Cavity / Body_Underwear_Normal → explicit
   `UnresolvedHighResolution` plus warnings; an enabled override (Basecolor)
   still wins with its high-res info removed; a missing plan override path is
   still final with a warning; `has_high_resolution_textures=false` yields 15
   explicit unresolved slots (20 − 5 overrides), never a placeholder path.

Fixture tests print a skip and return when local `port_mounts` fixtures are
absent, matching the existing gated fixture tests. Run for this round:
`CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -q -p
super-persona --test look_texture_keys` → **3 passed**.

## Limits / what remains

- This is a resolver and evidence structure only. It does not load or decode
  texture bytes, assign transient UTexture2D objects, compile material layers,
  or render a final board; G4-1/G4-2/G4-4 remain.
- The real MC Tina transient textures for non-overridden high-res slots are not
  materialized in the saved look; the resolver records their stored info and
  explicit status rather than claiming a concrete texture path.
- `Cavity_Chest VT` is only reported unsupported here; no fallback naming is
  invented and no material is modified.
- No G4 audit receipt was updated; the round-36 G4 receipt still records
  G4-3 FAIL until re-audited.
