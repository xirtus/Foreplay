# Super Persona release dependency-license audit

**Generated, do not edit by hand.** Regenerate with:

```sh
python3 -B scripts/audit_super_persona_dependency_licenses.py --write
python3 -B scripts/audit_super_persona_dependency_licenses.py --check
```

This is a license-expression inventory and engineering alert, not legal advice or a compatibility opinion.

- `Cargo.lock` SHA-256: `87c7fc71924bc7b74df21eb3b356e1429d0df7fb6267b650178f292c7991c922`
- Input command: `cargo metadata --locked --offline --all-features --format-version 1`
- Resolved packages: **626**; workspace members: **31**; third-party: **595**
- CycloneDX SBOM: [`super-persona-release-sbom.cdx.json`](super-persona-release-sbom.cdx.json)
- Machine-readable audit: [`super-persona-release-dependency-audit.json`](super-persona-release-dependency-audit.json)

## Result summary

| Check | Count / result |
| --- | --- |
| Missing package license fields | 0 |
| Unparseable license expressions | 0 |
| Unknown license IDs/exceptions | 0 |
| Workspace crate license fields outside MPL-2.0 / GPL-3.0-only | 0 |
| Cargo.lock vs cargo metadata name@version mismatches | 0 |
| GPL-3.0-only workspace crates reachable from MPL runtime roots | 0 |
| Third-party packages with strong-copyleft alternative | 1 |
| Third-party packages with LGPL alternative | 2 |
| Third-party packages with font/special licence review | 1 |
| Legacy-slash expressions normalized to OR | 5 expression rows |

No hard issue was found by the checks above. Review findings below are still open.

## Scope closures

A package is in a scope when it is reachable from that workspace member in the resolved `cargo metadata` graph. The `workspace` row is all 620 resolved packages, not just direct product dependencies.

| Scope | Packages | Workspace members | Third-party |
| --- | ---: | ---: | ---: |
| `workspace` | 626 | 31 | 595 |
| `super-persona` | 250 | 4 | 246 |
| `foreplay-persona` | 212 | 3 | 209 |
| `foreplay-player` | 519 | 24 | 495 |
| `foreplay-editor` | 624 | 30 | 594 |

### Runtime-root direction checks

MPL runtime roots checked: `super-persona`, `foreplay-persona`, `foreplay-player`.

| Root scope | Packages | No preferred option (third-party) | Font/special review | Strong-copyleft alternative | LGPL alternative | GPL workspace crates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `super-persona` | 250 | 0 | 0 | 1 | 1 | 0 |
| `foreplay-persona` | 212 | 0 | 0 | 1 | 1 | 0 |
| `foreplay-player` | 519 | 1 | 1 | 1 | 2 | 0 |

- `super-persona` has no third-party package without a preferred code-license option in this grouping.
- `foreplay-persona` has no third-party package without a preferred code-license option in this grouping.
- `foreplay-player` third-party packages without a preferred code-license option: `epaint_default_fonts`. Review before relying on this grouping.
  Font/special-license review items in `foreplay-player`: `epaint_default_fonts`. `epaint_default_fonts` combines MIT/Apache with OFL-1.1 and Ubuntu-font-1.0; this is a notice-review item, not a compatibility conclusion.

## Flagged third-party packages

| Package | License expression | Scopes | Flags | Preferred option(s) |
| --- | --- | --- | --- | --- |
| `alsa` 0.11.0 | `Apache-2.0/MIT` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `bitflags` 1.3.2 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `cgl` 0.3.2 | `MIT / Apache-2.0` | foreplay-editor, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `core_detect` 1.0.0 | `MIT/Apache-2.0` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `coreaudio-rs` 0.14.2 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `downcast-rs` 1.2.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `epaint_default_fonts` 0.36.2 | `(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0` | foreplay-editor, foreplay-player, workspace | no_preferred_code_license_option, font_or_special_license_review | — |
| `fnv` 1.0.7 | `Apache-2.0 / MIT` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `foreign-types` 0.5.0 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `foreign-types-macros` 0.2.4 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `foreign-types-shared` 0.3.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `gilrs` 0.11.2 | `Apache-2.0/MIT` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `gilrs-core` 0.6.8 | `Apache-2.0/MIT` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `guillotiere` 0.7.0 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `khronos-egl` 6.0.0 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `matrixmultiply` 0.3.11 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `plain` 0.2.3 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `pollster` 1.0.1 | `Apache-2.0/MIT` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `proc-macro2-diagnostics` 0.10.1 | `MIT/Apache-2.0` | foreplay-editor, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `quick-error` 1.2.3 | `MIT/Apache-2.0` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `quick-error` 2.0.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `r-efi` 5.3.0 | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | foreplay-editor, foreplay-player, workspace | lgpl_alternative | Apache-2.0, MIT |
| `r-efi` 6.0.0 | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | lgpl_alternative | Apache-2.0, MIT |
| `rangemap` 1.8.0 | `MIT/Apache-2.0` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `rawpointer` 0.2.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `rustc-hash` 1.1.0 | `Apache-2.0/MIT` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `rusty-fork` 0.3.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `same-file` 1.0.6 | `Unlicense/MIT` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | MIT, Unlicense |
| `scoped-tls` 1.0.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `self_cell` 1.3.0 | `Apache-2.0 OR GPL-2.0-only` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | strong_copyleft_alternative | Apache-2.0 |
| `type-map` 0.5.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `vec_map` 0.8.2 | `MIT/Apache-2.0` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `version_check` 0.9.5 | `MIT/Apache-2.0` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `wait-timeout` 0.2.1 | `MIT/Apache-2.0` | foreplay-editor, foreplay-persona, foreplay-player, super-persona, workspace | legacy_slash_normalized_to_or | Apache-2.0, MIT |
| `walkdir` 2.5.0 | `Unlicense/MIT` | foreplay-editor, foreplay-player, workspace | legacy_slash_normalized_to_or | MIT, Unlicense |

- `self_cell` offers `Apache-2.0 OR GPL-2.0-only`; Apache-2.0 is the preferred choice recorded by this audit. Do not rely on the GPL-2.0-only branch for a GPL-3.0-only product without review (GPL-2.0-only alone is not the same license as GPL-3.0-only).
- `r-efi` offers `MIT OR Apache-2.0 OR LGPL-2.1-or-later`; choose the MIT/Apache-2.0 branch and record the choice in notices. It is a target-conditional dependency; all-target metadata includes it.
- `epaint_default_fonts` contains font licences OFL-1.1 and Ubuntu-font-1.0 in addition to MIT/Apache-2.0. Review the font notices/conditions before distribution; it is in the player/editor scope. This audit does not determine compatibility.

## License ID inventory

| License ID | Packages containing the ID | Group |
| --- | ---: | --- |
| `MIT` | 514 | permissive_style |
| `Apache-2.0` | 431 | permissive_style |
| `MPL-2.0` | 38 | weak_copyleft |
| `Zlib` | 29 | permissive_style |
| `Unicode-3.0` | 19 | permissive_style |
| `BSD-3-Clause` | 9 | permissive_style |
| `ISC` | 9 | permissive_style |
| `GPL-3.0-only` | 7 | strong_copyleft |
| `Unlicense` | 7 | permissive_style |
| `BSD-2-Clause` | 4 | permissive_style |
| `MIT-0` | 3 | permissive_style |
| `BSL-1.0` | 2 | permissive_style |
| `CC0-1.0` | 2 | permissive_style |
| `LGPL-2.1-or-later` | 2 | weak_copyleft |
| `0BSD` | 1 | permissive_style |
| `CDLA-Permissive-2.0` | 1 | permissive_style |
| `GPL-2.0-only` | 1 | strong_copyleft |
| `OFL-1.1` | 1 | font_and_special_review |
| `Ubuntu-font-1.0` | 1 | font_and_special_review |

The count is package occurrences anywhere in an OR expression, not a selected licence. `GPL-3.0-only` is the project's own editor/tool crate license; the third-party strong-copyleft alternative is `self_cell` (Apache-2.0 path preferred).

### All license expressions

| Expression | Packages | Preferred option available | Notes |
| --- | ---: | --- | --- |
| `MIT OR Apache-2.0` | 272 | yes | — |
| `MIT` | 109 | yes | — |
| `Apache-2.0 OR MIT` | 51 | yes | — |
| `MPL-2.0` | 38 | yes | — |
| `Apache-2.0` | 26 | yes | — |
| `MIT/Apache-2.0` | 22 | yes | legacy slash normalized to OR; legacy_slash_normalized_to_or |
| `Unicode-3.0` | 18 | yes | — |
| `Zlib OR Apache-2.0 OR MIT` | 18 | yes | — |
| `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | 7 | yes | — |
| `GPL-3.0-only` | 7 | no | no_preferred_code_license_option, strong_copyleft_alternative; workspace crate(s) only |
| `MIT OR Apache-2.0 OR Zlib` | 6 | yes | — |
| `Apache-2.0/MIT` | 5 | yes | legacy slash normalized to OR; legacy_slash_normalized_to_or |
| `ISC` | 5 | yes | — |
| `Unlicense OR MIT` | 5 | yes | — |
| `BSD-3-Clause` | 4 | yes | — |
| `Zlib` | 3 | yes | — |
| `BSD-2-Clause OR Apache-2.0 OR MIT` | 2 | yes | — |
| `BSD-3-Clause OR Apache-2.0` | 2 | yes | — |
| `BSD-3-Clause OR MIT OR Apache-2.0` | 2 | yes | — |
| `BSL-1.0` | 2 | yes | — |
| `CC0-1.0 OR MIT-0 OR Apache-2.0` | 2 | yes | — |
| `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | 2 | yes | lgpl_alternative |
| `MIT OR Zlib OR Apache-2.0` | 2 | yes | — |
| `Unlicense/MIT` | 2 | yes | legacy slash normalized to OR; legacy_slash_normalized_to_or |
| `(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0` | 1 | no | no_preferred_code_license_option, font_or_special_license_review |
| `(MIT OR Apache-2.0) AND Unicode-3.0` | 1 | yes | — |
| `0BSD OR MIT OR Apache-2.0` | 1 | yes | — |
| `Apache-2.0 / MIT` | 1 | yes | legacy slash normalized to OR; legacy_slash_normalized_to_or |
| `Apache-2.0 AND ISC` | 1 | yes | — |
| `Apache-2.0 AND MIT` | 1 | yes | — |
| `Apache-2.0 OR GPL-2.0-only` | 1 | yes | strong_copyleft_alternative |
| `Apache-2.0 OR ISC OR MIT` | 1 | yes | — |
| `BSD-2-Clause` | 1 | yes | — |
| `BSD-2-Clause OR MIT OR Apache-2.0` | 1 | yes | — |
| `CDLA-Permissive-2.0` | 1 | yes | — |
| `ISC AND (Apache-2.0 OR ISC)` | 1 | yes | — |
| `ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0)` | 1 | yes | — |
| `MIT / Apache-2.0` | 1 | yes | legacy slash normalized to OR; legacy_slash_normalized_to_or |

## Scope and limitations

- The audit uses all-target, all-features `cargo metadata` resolution from the locked workspace. It includes target-conditional crates for non-host targets. It does not filter to a final installer package or a platform, and it does not replace a release-specific dependency set.
- It audits package-level `package.license` expressions only. It does not read every crate's LICENSE files, bundled assets, vendored source, build-script downloads, or file-level copyright headers, and it does not produce the full required third-party notice text bundle.
- Grouping names (`permissive_style`, etc.) are engineering flags. They are not a legal opinion of GPL/MPL compatibility or notice sufficiency. Owner/legal review remains required, especially for GPL/MPL Larger Work wording, LGPL/GPL-2.0 alternatives, font licences, and the own-vs-third-party notice list.
- License choices recorded as `preferred_license_choice` are a suggestion for notice collection; confirm them with the copyright/license holder and preserve required notices.

## Reproduce and check

```sh
cargo metadata --locked --offline --all-features --format-version 1 > /tmp/foreplay-metadata.json
python3 -B scripts/audit_super_persona_dependency_licenses.py --write
python3 -B scripts/audit_super_persona_dependency_licenses.py --check
python3 -B scripts/test_audit_super_persona_dependency_licenses.py
```
