# super-persona

`super-persona` is the typed Super Persona project/CLI foundation: versioned
character-document and package inspection, revisions, commands, provenance and
render/export snapshots over the clean-room `foreplay-persona` stack. It is a
runtime library, not the GPL-only release product.

## License

This crate is licensed under **MPL-2.0**. The full license text is in
[`LICENSE`](LICENSE) in this crate and in the repository-level
[`LICENSES/MPL-2.0.txt`](../../LICENSES/MPL-2.0.txt). Source files with an SPDX
header use the same license. Do not relicense this crate to GPL-3.0-only while
the MPL-2.0 `foreplay-player` crate still imports it; see
`docs/persona/super-persona-release-clearance.md` for the dependency-boundary
discussion.

The repository-level [`LICENSE`](../../LICENSE) and [`NOTICE`](../../NOTICE)
give the licence scope map and third-party attribution. Those documents, this
README, and the presence of the license text are **not** a legal clearance:
the Super Persona release still has open owner/legal decisions recorded in
`docs/persona/super-persona-release-clearance.md` and its asset allowlist.

## Asset use

This crate embeds no reference-character assets. Do not add MetaHuman/Fab,
MC Tina, Halloween, Humanoit, Tripo or other local study bytes to this crate or
its test fixtures. The release-clearance allowlist and verifier in
`docs/persona/super-persona-release-allowlist.json` and
`scripts/verify_super_persona_release_clearance.py` are the engineering gate.
