# Persona / Super Persona branding and trademark scrub

**Status:** 2026-12-20. Product-facing copy uses our own names — **Foreplay
Persona**, **Super Persona**, and **Foreplay Engine**. Third-party product
names are cited only where the law or factual provenance requires it.

The policy is already stated in [super-persona.md § Release clearance,
replacement assets and our own branding](super-persona.md#release-clearance-replacement-assets-and-our-own-branding).
This note records the inventory, the vocabulary, the edits, the intentionally
preserved identifiers, and the repeatable gate.

## Replacement vocabulary

| Avoid as product copy | Use instead |
| --- | --- |
| Unreal Engine, Unreal Editor, Unreal | commercial DCC host / commercial DCC application / commercial software reference |
| MetaHuman, MetaHuman Creator | commercial character authoring tool / reference character format / commercial software reference |
| MetaHuman DNA | reference-character DNA |
| MetaHuman DCC folder, Creator DCC export, Creator ZIP | commercial DCC package / commercial DCC export / DCC ZIP |
| MetaHuman-compatible import | reference-character-compatible import |
| MetaHuman parity | reference-character parity |
| UE5 MetaHuman | the reference character format |
| Blueprint graph (in our own product copy) | visual-script graph / node graph |
| `MetaHumanCharacter` (in prose) | the reference character class, or root character-class package |

Use these when a capability or a format needs a name without borrowing the
vendor's mark. Never use a third-party name as our product name, headline, UI
label, badge, or marketing claim, and never imply endorsement, sponsorship,
certification, or partnership.

## Inventory

Scope: `crates/foreplay-persona`, `crates/super-persona`, `docs/persona`,
`scripts`, plus the persona Studio under `crates/foreplay-editor/src`.

```sh
rg -il -i 'unreal|metahuman' crates/foreplay-persona crates/super-persona \
  docs/persona scripts crates/foreplay-editor/src/persona_studio.rs \
  crates/foreplay-editor/src/persona_studio/source_intake.rs

# count every remaining line, including preserved identifiers and citations
rg -i -c 'unreal|metahuman' crates/foreplay-persona crates/super-persona \
  docs/persona scripts
```

At the time of the scrub the requested core scope had 217 matching lines in
`crates/foreplay-persona`, 232 in `docs/persona`, and 6 in
`crates/super-persona`. Immediately after the copy edit (and before this
policy note, which necessarily quotes the terms, was added) the counts were
169, 212, and 5. Counts move as evidence and tests are added, so use the `rg`
command as the authority. Almost all remaining matches are actual API names,
serialized class values, fixture paths, or factual provenance in research
notes (see below). `scripts` was inventoried but deliberately left alone: its
matches are an installed-vendor probe contract (see [Scripts and
probes](#scripts-and-probes)).

## What changed

### Product docs

- [README.md](README.md) — neutral description of the crate, Super Persona's
  program scope, module overview (`mhpkg`, `mhpkg_look`), evidence links, and
  runtime-design prose; added a pointer to this policy. The Humanoit/Halloween
  measurements and MIT OpenRigLogic credit are preserved as sourced evidence.
- [super-persona.md](super-persona.md) — neutral product definition, import
  scope, non-goals, player dependency row, capability wording, release
  criteria, user-added scope heading, and the “what cannot be claimed”
  example. The source-rights table, legal/provenance citations, license
  links, and the explicit branding-policy paragraph are preserved (names
  there are now typeset as code where they refer to marks).
- [metahuman-native-preview.md](metahuman-native-preview.md) — neutral title
  (“Native reference-character preview”), export instructions, material
  notes, and fixture prose. The historical filename, command names, env
  vars, and links to the vendor's documentation URL are preserved.
- [super-persona-gap-audit.md](super-persona-gap-audit.md) — replaced the
  stale quoted Studio string with the current neutral preview message.
- Research records under `docs/persona/` (`mhpkg-*.md`, `halloween-reference.md`,
  `overhaul.md`, `integration-megawave.md`, `face-library.md`,
  `cast-body-rig-and-gnm.md`, `release-evidence.md`, …) were **not**
  rewritten: they record measured source class names, asset paths, and
  vendor-host observations that are factual provenance. The UAsset class
  names quoted there (`MetaHumanCharacter`, `MetaHumanWardrobeItem`, …) and
  the `Fab` / Epic notices are source facts, not our branding.

### Crate metadata and docs

- `crates/foreplay-persona/Cargo.toml` — package description now says
  “character stack with reference-format DNA Gen2 v5 … clean-room REA
  ingestion”.
- `crates/super-persona/Cargo.toml` — “reference-character package stack”.
- `crates/foreplay-persona/src`: neutral module docs in `lib.rs`, `rea_ingest.rs`,
  `mhpkg.rs`, `mhpkg_plan.rs`, `mhpkg_look.rs`, `mhpkg_material.rs`,
  `metahuman_dcc.rs`, `metahuman_dcc/skin.rs`, `rig_eval.rs`, `body_mhr.rs`,
  `custom_mesh_conform.rs`, `dna_codec.rs`, and `dna_v28.rs`.
- `crates/super-persona/src/lib.rs` — crate docs say “reference-character
  `.mhpkg` inspection/plan”.
- `crates/foreplay-persona/examples/inspect_mhpkg.rs` and
  `inspect_mhpkg_plan.rs` — neutral doc lines; the plan summary prints
  “root character-class packages” instead of a vendor class name.

### User-visible strings

- `rea_ingest.rs` — extraction step and note text (“commercial-software runtime
  code”, “commercial reference runtime C++ or visual-script graphs”); doc
  comments on the retained API types.
- `mhpkg_plan.rs` — root-package warnings (“no root character-class package is
  present…”).
- `mhpkg_look.rs` — two `MhpkgLookError` messages now say “reference-character
  look-settings JSON/schema”.
- `metahuman_dcc.rs` — “DCC ZIP” error/limit strings, commercial-DCC doc
  comments, the two authored-assembly hints (now “commercial character
  authoring tool”), and the emitted GLB generator label
  “Persona commercial DCC preview”.
- `crates/foreplay-editor/src/persona_studio.rs` — source picker label
  (“commercial DCC package”), and the REA source label “Reference character
  DNA” (the enum variant is unchanged).
- `crates/foreplay-editor/src/persona_studio/source_intake.rs` — neutral
  extension hint, metadata row (“commercial software reference 5.8”), DCC
  preview labels, and DNA-export error text; matching tests updated. The
  ignored test description now also uses neutral wording.

### CLI compatibility alias

`super-persona create-character` now accepts `reference-character` as a
product-facing origin name, mapping to the existing
`CharacterSourceOrigin::MetaHuman` variant. The serialized value stays
`"metahuman"` so existing `.persona.json` documents keep parsing;
`metahuman` remains accepted as a legacy token. See
`crates/super-persona/src/character.rs` and
`crates/super-persona/src/bin/super-persona.rs`.

## Deliberately preserved — do not rename

These are real API, wire, format, or filesystem contracts. Renaming them would
break callers, saved documents, fixtures, or an installed-vendor probe.

| Preserved | Why |
| --- | --- |
| Module `metahuman_dcc` (and `metahuman_dcc::skin`) | Public Rust module path; internal note added in docs. |
| `ingest_metahuman_dna_bytes`, `audit_metahuman_dna_parity`, `MetaHumanParityScorecard`, `ReaSourceKind::UeMetaHumanDna` | Public Rust APIs and `Serialize`/`Deserialize` variant names. |
| `foreplay-core::metahuman_contextual` import paths | Public dependency path used by the persona stack. |
| `CharacterSourceOrigin::MetaHuman` → `"metahuman"` | Persisted `.persona.json` enum token; `reference-character` CLI alias added, legacy token kept. |
| `MetaHumanCharacter`, `MetaHumanWardrobeItem`, `MetaHumanCollection`, `MetaHumanInstance`, `FMetaHumanCharacter*`, `*MetaHumanPalette*`, `MetaHuman_*` asset names, `/Game/MetaHumans/...`, `/MetaHumanCharacter/...`, `/Script/MetaHumanCharacter*` | Reflected/serialized class and package names read from source artifacts. Changing them would break parsing. |
| `.mhpkg`, `.dna`, `MHPKG_LOOK_SCHEMA` (`foreplay.mhpkg-look/1`), `SUPER_PERSONA_PROJECT_SCHEMA` | On-disk format and schema identifiers. |
| Example `import_metahuman_dcc`; test name `native_metahuman_dcc_previews_and_saves_facial_targets`; env vars `FOREPLAY_METAHUMAN_DCC_FIXTURE` and `FOREPLAY_METAHUMAN_DCC_OUTPUT` | Reproduction commands and CI-facing test contract. |
| `scripts/ue_persona_*.py`, `scripts/ue_export_persona_dna.py`, `scripts/ue_persona_*_src/`, and the `unreal` Python API calls inside them (`unreal.load_asset`, `unreal.Exporter`, `UnrealEditor-Cmd`, …) | These run against the installed commercial host; the vendor API names cannot be localized. They are not shipped UI or product copy. |
| Document filename `metahuman-native-preview.md`, links to `mhpkg-ue-reference.md` | Existing links and citations; retitled prose is enough. Renaming would break references. |
| `docs/persona/super-persona.md` source-rights table, EULA/license links, OpenRigLogic MIT notice, `EpicGames/OpenRigLogic` layout references, and measurement studies | Legal attribution and factual provenance must stay accurate. They are descriptive citation, not product naming. |
| `port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` and similar fixture paths | On-disk user-supplied fixture names. |

## Policy and checklist for future UI / CLI / docs

1. **Name the product first.** Use Foreplay Persona, Super Persona, or Foreplay
   Engine. Do not put a vendor name in a title, heading, button, badge, toast,
   CLI help line, or package description.
2. **Prefer the neutral vocabulary.** “commercial software reference”,
   “reference character format”, “commercial DCC package”, “commercial DCC
   host”, “commercial character authoring tool”.
3. **Do not imply endorsement.** No vendor logos, no “official”, no
   “powered by”, no parity claim that reads as certification. “Compatible
   with” is a factual compatibility statement only when an import test and
   receipt exist for the named version/format.
4. **Keep legal notice.** MIT/Apache notices, license text, attribution, and
   source URLs stay. Cite a mark as a mark (inline code or quotation) only
   where accuracy requires it. Cite the actual source instead of paraphrasing
   it into a vendor product name.
5. **Preserve compatibility before renaming.** If a string is serialized,
   parsed, a public symbol, a file extension, a fixture path, or an installed
   host's API, keep it and add a comment or doc note. Add a neutral alias when
   that is cheap; do not silently migrate saved files.
6. **Don't launder provenance.** Research notes and evidence studies can keep
   observed class names, asset paths, and vendor-host measurements — they are
   evidence. New prose that merely describes our capability should be neutral.
7. **Run the gate before committing.**

```sh
python3 scripts/check_persona_branding.py
# or: python3 scripts/check_persona_branding.py --list   # show scanned files
```

The gate scans only curated product copy (`docs/persona/README.md`,
`super-persona.md`, `metahuman-native-preview.md`, both crate package
descriptions, and Rust `//!`/`///` doc comments in the persona crates, their
examples, and the persona Studio). It ignores inline code spans, fenced code
blocks, and URLs, so API names and citation URLs pass. For a new factual
provenance line in scanned prose, add a `branding-allow` HTML comment with a
short reason (for example `<!-- branding-allow: source-rights citation -->`).
Do not add `branding-allow` to hide marketing copy. The gate intentionally
does not scan research studies, legal records, test fixtures, or
`scripts/ue_*` probes: use the `rg` inventory above when touching them, and
review changes by hand.

Finally, run the package checks for strings touched here:

```sh
cargo test --locked -q -p foreplay-persona --lib rea_ingest
cargo test --locked -q -p super-persona
# when the editor strings change:
cargo test --locked -q -p foreplay-editor --lib persona_studio
```

## Scripts and probes

`scripts/ue_*.py`, `scripts/ue_persona_*`, their `*_src` projects, and
`scripts/persona_*` probe helpers were inventoried but not renamed or edited.
They call the installed commercial host's Python/C++ reflection APIs and
operate on its on-disk formats by exact identifier. Product copy lives in the
docs and the Studio; those probe names are not shipped UI. If a probe becomes
a user-facing tool, put its help text through this policy without renaming
its host API calls.
