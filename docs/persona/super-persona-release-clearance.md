# Super Persona GPL-3.0-only release clearance

**Status:** engineering clearance inventory and proposal, not legal advice. A qualified
open-source/licensing lawyer should review the final distribution.
**Snapshot:** 2026-12-20, working tree on `gemini-wip-2026-12-17` at
`91bbef3eb2801a25c83372c7dd6dba5454c0a246` (plus unrelated uncommitted work).
**Companion data:** [`super-persona-release-clearance.json`](super-persona-release-clearance.json).
**Scope:** Super Persona / `foreplay-persona` / `super-persona` and the assets and
system boundaries they depend on. Branding of product-facing strings is handled by
the separate branding workstream; this report only records the wording risk.

> **Not legal advice.** “Verified” below means observed in this checkout with the named
> evidence. “Recommendation” is an engineering proposal, not a legal opinion.

> **Post-audit update — Matsynth baseline.** The workspace pin is now Matsynth
> `daf0bd23dbc0ae10b444f85f3fe440f231559944` (upstream main, MPL-2.0); the
> earlier audit below was made against `c78940f` and is retained as historical
> evidence. The new checkout `/Users/xmacbookm5/Projects/matsynth-checkout`
> passes its upstream test suite (21 tests) and has 120 presets. See
> [matsynth-baseline.md](matsynth-baseline.md) for commands, timings, integration
> verification and the remaining skin module gap. This does not broaden the
> clearance claims below.

> **Round 10 clearance update (2026-12-20 evening).** Added the top-level
> `LICENSE` scope map, `NOTICE`, full license texts under `LICENSES/`, per-crate
> MPL text for `super-persona` (with a README) and `foreplay-persona`, the
> initial asset allowlist, and a reproducible verifier. The preview packager now
> rejects an embedded starter that is not on the allowlist unless the explicit
> local-only `--allow-uncleared-starter` flag is used. These are engineering
> records, not a legal clearance. Exact files, commands and still-open P0 items
> are in §7.1 below.

> **Dependency audit (round 10b; SBOM refreshed 2026-12-21).** Added the reproducible
> dependency-license audit and CycloneDX SBOM for the actual locked workspace
> (626 packages at all features): see §7.2. It flags no missing/unparseable/unknown
> license fields; it records the `self_cell`, `r-efi` and `epaint_default_fonts`
> review directions and leaves owner/legal decisions open.

## 0. Bottom line

1. **Keep the runtime MPL-2.0 and license the product as GPL-3.0-only.** The new
   `super-persona` crate is currently `MPL-2.0`. More importantly,
   `foreplay-player` (also `MPL-2.0`) depends on `super-persona` and imports
   `CharacterDocument` from it. Changing `super-persona` to `GPL-3.0-only` without
   first removing that dependency would put a GPL crate inside an MPL runtime crate and
   break the repository's own licensing boundary. The clean option now is a
   **GPL-3.0-only product distribution built on MPL-2.0 runtime crates**. If the
   `super-persona` crate itself must be GPL-3.0-only, first move the player-facing
   document types into an MPL crate (or a new MPL document crate) and drop the player's
   dependency on `super-persona`; then the new, project-owned crate can be GPL-3.0-only.
   Existing runtime crates should not be relicensed.
2. **Only two asset payloads are actually embedded in the Persona crate paths that
   were inspected:** the MHR-derived `bust.pfb` (Apache-2.0, allowed with notices) and
   the original `surface-reference.jpg` (project-owned per its local record; the
   provenance record should be strengthened). No MC Tina, Halloween, MHC_NR,
   skotukeda6, Humanoit character, Tripo or extracted-array bytes were found in the
   source trees (which are themselves untracked at this snapshot). Those reference
   assets live under the git-ignored `port_mounts/` or outside the repository.
3. **That is not yet a clearance.** At the original audit snapshot the top-level
   license/notice text and allowlist were missing. Round 10 has added those records
   and an engineering gate (§7.1), but `crates/foreplay-persona`,
   `crates/super-persona` and `docs/persona` are still untracked; the existing
   license-boundary test still does not inspect external dependency licenses or
   assets; the `PersonaCookedPack` authenticity gate is still self-asserted metadata;
   the allowlist has conditional assets and does not cover every documented asset;
   and the packager can still be told to skip its allowlist for a local preview.
   A frozen commit, owner/legal decisions and clean-bundle evidence are still release
   blockers.
4. **Asset replacement is mostly not done yet.** Use the MHR v1.2.2 Apache-2.0 body
   basis and project-owned original geometry/skin. For skin, Matsynth is MPL-2.0 at a
   pinned commit (`c78940f`), but it currently has only bark/ground/rock/masonry
   generators and albedo/normal/roughness/height output. It has no skin engine, pores,
   SSS/thickness, flow/anisotropy or SRMF-style channels. Section 5 gives a concrete
   skin work plan.

---

## 1. What was checked, and how

Verified in the working tree:

- [`AGENTS.md`](../../AGENTS.md) §1 licensing boundary and the two-track asset rules;
  [`README.md`](../../README.md) licensing section.
- Root [`Cargo.toml`](../../Cargo.toml) (workspace members, dependencies including the
  `matsynth` git pin), [`Cargo.lock`](../../Cargo.lock), and every
  `crates/*/Cargo.toml` license field.
- [`crates/foreplay-persona/Cargo.toml`](../../crates/foreplay-persona/Cargo.toml),
  [`crates/super-persona/Cargo.toml`](../../crates/super-persona/Cargo.toml),
  [`crates/foreplay-player/Cargo.toml`](../../crates/foreplay-player/Cargo.toml),
  [`crates/foreplay-editor/Cargo.toml`](../../crates/foreplay-editor/Cargo.toml),
  and the `foreplay-assets` Persona cooked-pack gate.
- Crate source/data references to MetaHuman/Fab/Humanoit/MHR/MC Tina, `port_mounts`,
  `include_bytes!`, and shipped data. The non-Rust files under the two Persona crates
  and under `crates/foreplay-render/data/persona` were listed and hashed.
- All readable files in `docs/persona` (41 Markdown files at this snapshot), including
  `super-persona.md` §7, `super-persona-gap-audit.md`,
  `mhpkg-mc-tina.md`, `halloween-reference.md`, `mhpkg-texture-findings.md`,
  `mhpkg-material-contract.md`, `mhr-native-starter.md`, `mhr-studio-shorts.md`,
  `face-library.md`, `release-evidence.md`, `overhaul.md` and the preview/import docs.
- Local references only for identification: `/Users/xmacbookm5/Projects/persona/`,
  `/Users/xmacbookm5/Projects/rustgames/fab/` and the local Matsynth Cargo checkout at
  `~/.cargo/git/checkouts/matsynth-5b0ba13f12d3fd38/c78940f/` (the workspace dependency
  is `matsynth` git rev `c78940fd5c66393eabd5c7a420be85875c32163f`). The
  `/Users/xmacbookm5/Projects/matsynth` folder contains only an unrelated HTML file; it
  is not the crate.
- **Expanded study inventory (same-day follow-up):** every folder under
  `/Users/xmacbookm5/Projects/persona/` was listed and the READMEs, receipts,
  CharacterDocuments, source-preservation files and hashes for Andreas Native Head
  Study, Persona-Blink-Study, Persona-Recipe-Study, Persona-Native-Starter (including
  MHR Motion Study), Persona Rigged Cast Scene, mhr-muscular-study, the MC Tina -
  Persona folders and the Humanoit/Tripo sub-studies were read. All preview app
  `Info.plist` `LSEnvironment` values were inspected, and both preview DMGs were
  mounted read-only to list contents and hash their embedded starters. See §3.3 and
  §3.4.
- `git status`, `git ls-files`, `git check-ignore`, `cargo metadata --offline
  --format-version 1`, and `cargo package --offline --allow-dirty --list`.
- Upstream text where local docs point to it: Humanoit `LICENSES.md` at the pinned
  commit (`29ef3b4d...`), and MHR v1.2.2 `README.md`/`LICENSE` (raw GitHub). These are
  treated as external evidence; the local records remain primary.

Not performed: a build/test run, a full software-composition analysis of every
transitive dependency, a copyright-provenance review of every algorithm, or a legal
opinion. The `cargo metadata` figures below are a snapshot and should be repeated at
release freeze.

---

## 2. Code and dependency licensing

### 2.1 Verified manifest facts

`AGENTS.md` §1 says runtime crates (`foreplay-ir`, `foreplay-core`,
`foreplay-polyamour`, `foreplay-platform`, `foreplay-render`, `foreplay-physics`,
`foreplay-audio`, `foreplay-net`, `foreplay-script`, `foreplay-gdscript`) stay
`MPL-2.0` and editor/tooling crates stay `GPL-3.0-only`, and that no GPL dependency may
be added to a runtime crate.

Current manifest license fields:

| Crate | License | Note |
| --- | --- | --- |
| `foreplay-persona` | `MPL-2.0` | depends on `foreplay-core` (`MPL-2.0`) and permissive crates |
| `super-persona` | `MPL-2.0` | depends on `foreplay-persona`; optional `provider-http` deps are permissive |
| `foreplay-player` | `MPL-2.0` | **depends on `super-persona`** and imports `super_persona::CharacterDocument` |
| `foreplay-editor` | `GPL-3.0-only` | depends on both `foreplay-persona` and `super-persona` |
| `foreplay-assets` | `MPL-2.0` | owns `PersonaCookedPack` and its provenance check |
| `foreplay-render` | `MPL-2.0` | embeds `data/persona/surface-reference.jpg` |
| `foreplay-harness`, `foreplay-atlas`, `foreplay-export`, `foreplay-porthost`, `foreplay-threejs`, `foreplay-verifier` | `GPL-3.0-only` | per manifest |

The root `[workspace.package]` does not declare a `license` field; individual crates do.
At the original audit snapshot a current-tree search found **no top-level LICENSE,
COPYING or NOTICE file**; the only license-named tracked file found by `git ls-files`
was `crates/foreplay-editor/assets/lucide-LICENSE`, and the MHR license was inside the
untracked `foreplay-persona` directory. Round 10 added the top-level scope map,
NOTICE and license texts plus per-crate MPL texts (§7.1); those new files are not yet
tracked by Git. The README's licensing paragraph is not a substitute for the license
texts.

*Original narrow snapshot; superseded for current counts by the all-features audit in
§7.2 (626 packages; the `super-persona` closure is 250 packages and includes
`matsynth`, so its MPL-2.0 set is now five entries).* `cargo metadata --offline`
(including target/dev resolution) returned 189 package
records reachable from `super-persona` and 188 from `foreplay-persona`. In that snapshot
the only MPL-2.0 packages reachable from `super-persona` were `foreplay-core`,
`foreplay-ir`, `foreplay-persona` and `super-persona`; no package had a GPL-only
license field. Two dual-licensed cases need a deliberate choice:

- `self_cell` is `Apache-2.0 OR GPL-2.0-only` — select **Apache-2.0**, not the
  GPL-2.0-only option, for a GPL-3.0-only distribution.
- `r-efi` is `MIT OR Apache-2.0 OR LGPL-2.1-or-later` — select a permissive option.

The editor graph (597 package records) likewise showed no GPL-only *third-party* package
in this snapshot; the GPL-only entries reachable there are the project's own editor-side
crates. This is an informational snapshot, not a clearance. A proper audit needs
`cargo-deny`/`cargo-about`-style handling of all features and targets, build scripts,
vendored code and notices, pinned to the release lockfile.

### 2.2 GPL-3.0-only recommendation

MPL-2.0 is a file-level copyleft license. It can be combined with GPLv3-family code to
form a “Larger Work” under MPL 2.0 §3.3; this is the standard MPL/GPL compatibility
path (Mozilla's FAQ Q14; FSF's compatibility lists). It is a different relationship
from “GPL code placed inside an MPL runtime crate”, which is what the repository rule
forbids. In practice a GPL-3.0-only distribution must keep the MPL notice and make the
MPL-covered source available under the MPL terms as well as meeting GPL source
obligations for the combined work; do not strip MPL headers. Get counsel to sign off on
the exact notice text and headers.

**Recommended option A (works with today's dependency graph):**

- New `super-persona` **crate**: stays `MPL-2.0`, as do all existing runtime crates.
- **Product** (the Super Persona application/bundle/installer and product-facing
  README): **`GPL-3.0-only`**, with the GPLv3 text, corresponding-source offer, MPL
  2.0 text for the runtime files, and third-party notices.
- The GPL obligations cover the distributed combined product; the MPL files keep their
  own license. Consumers of the runtime crates can still use MPL terms.

**Option B (only if “the super-persona crate itself must be GPL-3.0-only” is a hard
requirement):**

1. Remove `foreplay-player`'s dependency on `super-persona` — e.g. move the portable
   character document types (`CharacterDocument`, `CharacterSourceOrigin`,
   `CharacterSourceProvenance`) into an MPL crate (or a new MPL document crate) and
   update the player imports.
2. Confirm no other MPL crate imports `super-persona` (the snapshot has none).
3. Re-license the project-owned `super-persona` crate as `GPL-3.0-only` with the
   copyright owners' authority, and keep `foreplay-editor` (already GPL) as its only
   non-test consumer.
4. Re-run the boundary and dependency checks.

Do **not** simply change the SPDX string of a crate whose code remains under MPL, and do
not relabel the existing MPL runtime crates as GPL. Also note the specification still
refers to a hypothetical `foreplay-super-persona` MPL crate; the implemented crate is
`super-persona` ([`super-persona-gap-audit.md`](super-persona-gap-audit.md) already
flags the naming mismatch).

### 2.3 Third-party components that need notices

| Component | Verified license / terms | How it is used now | Required action / release note |
| --- | --- | --- | --- |
| **MHR v1.2.2** (Momentum Human Rig, Meta) | Apache-2.0. Local `data/mhr-face/LICENSE-MHR.txt` (11,358 bytes) and `README.md` name “Copyright Meta Platforms, Inc. and affiliates”. Upstream README says Apache-2.0. | The checked-in `bust.pfb` is a cropped/rotated/quantised derivative of `assets/lod0.fbx`; the external full-body starter is a cook of the LOD 1 FBX. | Copy the license to distributions; retain the copyright/attribution notice; state the modifications (crop to bust, Y-up rotation, removed shape directions, 2 µm quantisation); keep the source SHA-256 and recipe. No `NOTICE` file was present in the local MHR data directory (check the release archive at freeze). |
| **Matsynth** | `MPL-2.0` at git rev `c78940fd5c66393eabd5c7a420be85875c32163f` (Cargo.toml, LICENSE in the checkout). Poly Haven reference scans used for its presets are CC0; the scan files are not in the repo. | Currently only `foreplay-player` declares `foreplay-matsynth`; `foreplay-persona` does not. | Include MPL text. Modified Matsynth files must be made available under MPL. Do not fit new skin presets to uncleared reference texture pixels. |
| **OpenRigLogic** (Epic, MIT) at oracle commit `994deb4a...` | MIT. Not present in `Cargo.toml`/`Cargo.lock` (it is an offline oracle/reference). | Oracle and C++ probe scripts under `scripts/`; `docs/persona/*` records measurements. | Keep it out of the runtime unless a deliberate MIT notice is added. If scripts/reference drivers are distributed, include the MIT notice; do not ship any reference DNA or exported oracle sample as part of the product or default tests. |
| **Humanoit** (repo pinned `29ef3b4d...`) | Its `LICENSES.md` says MIT covers original code and documentation **and only three Soft Porcelain v1 maps** (`Addons/skin/porcelain/{color,gray,normal}.png`). It explicitly excludes models, data, artwork, media and most packaged content, which requires other terms. Some code components have separate MIT/Apache notices (e.g. AnyHair, GroomLab, NixieFX, Separable SSS). | Local reference projects/GLBs and format reader; `hair_groom.rs` comments name GroomLab/AnyHair/iphg algorithms but no third-party notice file exists in the Persona tree. | Treat Humanoit character/library assets as **not redistributable** unless a specific asset record proves otherwise. If any of our code was adapted from Humanoit's code, carry the MIT notice, and carry any component's own notice (GroomLab/AnyHair are Apache-2.0 + NOTICE). Audit this before release. |
| **MakeHuman / MPFB2** | Application code is AGPL / GPLv3 — offline authoring tools only; individual CC0 packs must be recorded per asset. | Mentioned as workflow reference in `docs/persona/overhaul.md`. | Do not copy their code into the runtime. Any imported mesh/map needs its own record. |
| **GNM** | Docs report Google publishes code and model assets under Apache-2.0. | Evaluated as an optional future head-capture path. | Verify the exact model release and notices before bundling any artifact. |
| **tiny_nedo v3** | Apache-2.0 notice exists at `crates/foreplay-physics/assets/TINY_NEDO_NOTICE.txt` (not Persona-specific). | Embedded in physics/cloth code reachable from the product. | Outside this report's detailed scope, but include its notice in the product's third-party notice bundle and include it in the dependency/asset freeze. |

### 2.4 Existing enforcement is weaker than the docs imply

Verified points to fix:

- `audit_workspace_mpl_gpl_license_boundary` in
  [`crates/foreplay-verifier/src/wave5_suites.rs`](../../crates/foreplay-verifier/src/wave5_suites.rs)
  reads `crates/*/Cargo.toml`, and checks only workspace-declared direct dependencies
  against the MPL/GPL rule. It does not inspect transitive crates, non-workspace path
  dependencies, build scripts, vendored source, or any asset. Passing it says nothing
  about the licenses of the 189 packages in `super-persona`'s graph or about embedded
  data.
- `PersonaCookedPack::verify_zero_ue_eula_provenance` in
  [`crates/foreplay-assets/src/persona_pack.rs`](../../crates/foreplay-assets/src/persona_pack.rs)
  checks self-declared booleans/strings (`clean_room_verified`, `zero_ue_eula`,
  `mhr_basis_license`, `source_license`), a 64-hex `source_dna_sha256` shape, and a
  short forbidden-token list. It does not recompute or compare asset hashes against a
  provenance record, and its token list does not cover MC Tina/Fab/Humanoit names,
  texture filenames, grooms, outfits or extracted arrays. A pack containing reference
  bytes described by compliant metadata would pass. This is a consistency check, not
  a clearance gate.
- At the original audit, `scripts/package-persona-preview.py` copied a GLB supplied
  with `--starter` and a license supplied with `--starter-license` after checking they
  exist and are a `.glb`/file, with no allowlist, digest check or ownership check.
  **Round 10 change:** when `--embed-starter` is used the packager now runs the new
  allowlist bundle gate before signing and fails on an unlisted starter or a missing
  required license text. An explicit `--allow-uncleared-starter` flag remains for
  local research previews only. `--starter` without `--embed-starter` and `--library`
  still bake local workstation paths into `Info.plist`; the packager now warns about
  `--library`, but those paths still require a clean-bundle scan before distribution.
- Tests and examples that read `port_mounts` skip or are optional when the files are
  absent (the two large MC Tina tests explicitly print a skip diagnostic), so a clean
  checkout should not fetch reference data to pass. Do not “fix” a missing-fixture
  failure by copying reference assets into the repository. Two test files still carry
  a developer-home fallback (`/Users/xmacbookm5/Projects/rustgames/fab/mc_tina.mhpkg`)
  and one editor example contains `/Users/xmacbookm5/.gemini/...` paths. These are
  source cleanliness/privacy issues and should be removed; they are not assets.
- `cargo package --list` includes `foreplay-persona/data/mhr-face/{bust.pfb,README.md,
  LICENSE-MHR.txt}` in the package (good). `super-persona` packages no README or
  license text at all (its `license = "MPL-2.0"` metadata is only a field). Add a
  README/license and a third-party notice before publishing either crate.

---

## 3. Asset clearance inventory

### 3.1 What may ship, or may ship after a provenance record

| Asset | Where | Size / digest | Status and required action |
| --- | --- | --- | --- |
| MHR portrait bust | [`crates/foreplay-persona/data/mhr-face/bust.pfb`](../../crates/foreplay-persona/data/mhr-face/bust.pfb) | 3,290,107 bytes; SHA-256 `ede2fb0db0173fd532727f45350af9e6e88d539620f2d5f81f8e61d8291469df` | **Ship with Apache-2.0 notice.** Derived from MHR v1.2.2 `lod0.fbx` (recorded upstream hash `f741aff3...`); the README records the modifications. Embedded via `include_bytes!` in `face_library.rs`. |
| MHR license/README | `.../data/mhr-face/LICENSE-MHR.txt`, `README.md` | 11,358 bytes | Include with the asset and in the product notices. `README.md` records the upstream source and modifications. |
| Original portrait surface sheet | [`crates/foreplay-render/data/persona/surface-reference.jpg`](../../crates/foreplay-render/data/persona/surface-reference.jpg) | 226,355 bytes; SHA-256 `c64ba4417ca65bf12a8d5158bd7994cedb329477b469cde67a9e3f05cf437922` | **Project-owned per its README**, generated “ImageGen concept sheet”; embedded via `include_bytes!` in `persona_portrait.rs`. No prompt/tool/terms receipt is checked in, only the README. Add a provenance record naming the generating tool/terms, author, date and allowed uses. |
| MHR full-body starter (external) | `/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb` | 9,157,360 bytes; SHA-256 `e20b0c2301121889e4773b84468a8ecc8b8d718636a78e0e65c6295c1aab8708` | **Eligible after a manifest record.** MHR v1.2.2 LOD 1 cook; 19,455 GLB vertices / 36,874 triangles / 126 joints; `receipt.json` records checks. The sibling `Persona-Native-Starter/LICENSE-MHR.txt` is present. This is the file embedded in the top-level `Persona Studio.app` (`e20b...`); other previews embed the shorts/motion derivatives (see §3.3–3.4). |
| MHR studio-shorts starter (external) | `Persona-Native-Starter/MHR Full Body Starter - Studio Shorts.glb` | 9,654,020 bytes; SHA-256 `3eb3091e...` | **Reusable as a native fixture after a written shorts ownership record; no reference source is recorded.** The docs call the shorts original project artwork fitted over the MHR body; the body is Apache-2.0. Record the shorts’ author and license separately, carry the MHR license, and use it as a cleared starter in the motion study and previews. |
| Original pore maps (owned output) | `port_mounts/persona-original-pore-maps/{skin-normal.tga,skin-srmf.tga,pore-detail-preview.png}` | 128 MB; the two 4096² TGAs are 67,108,882 bytes each | **Owned generation, not a reference asset** (the format/size matches `cargo run -p foreplay-persona --example bake_skin_pores`; the generator is ours). It is currently ignored and unreferenced by release code. Prefer shipping the generator/recipe and a hash rather than 128 MB of baked maps; if shipping, move them to a tracked asset path with a manifest. |
| Other project render/evidence directories | `port_mounts/persona-face-library`, `persona-face-pass-*`, `persona-editorial-*`, `persona-fine-fibers`, `persona-groom-ab`, `persona-model-look` | ~197 MB combined with the pore maps | Project evidence/renders of the original library; not required for the product. Keep them out of release bundles unless reviewed; ensure their content is not MC Tina board captures. Do not copy the reference boards to “repair” docs links. |

### 3.2 Must not ship: reference assets and reference-derived data

All paths in this table are local reference data only. Sizes are from `du`/`ls` at the
snapshot. The broad `port_mounts/` directory also contains unrelated project data
(`port-archives` ~11 GB, `oracle-runs` ~5 GB), so never treat “all of port_mounts” as
a release input.

| Group | Current location | Size / content | Clearance decision |
| --- | --- | --- | --- |
| MC Tina extracted DNA | `port_mounts/persona-mc-tina-dna/` (`SKM_Face_DNA.dna`, `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna`) | ~15 MB, 2 files | **No ship.** Source is the local Fab package. |
| MC Tina authored/DCC DNA + GLB | `port_mounts/persona-mc-tina-author-dna/` (`head.dna`, `body.dna`, `tina-authored.glb`) | ~67 MB, 3 files | **No ship.** Derived from MC Tina’s asset/DCC export. |
| MC Tina source texture pixels | `port_mounts/persona-mc-tina-texture-pixels/` | 689 MB, **97 PNGs** (97/97 recovered from Texture2D) | **No ship.** Includes skin/head/body colour+normal overrides, `T_Body_BC/N/SRMF/Scatter`, `T_Skin_Microtiling_M`, pore maps, 22 groom and 32 outfit textures, placeholders. |
| MC Tina reference boards / UE captures | `port_mounts/persona-mc-tina-visual-board/` | ~27 MB, 68 files | **No ship.** Includes matched-camera clay/textured boards, UE reference captures, logs and reports. Docs link to these; the links are dead without the ignored tree, and that is preferable to shipping the bytes. |
| MC Tina SRMF wave renders | `port_mounts/persona-mc-tina-srmf-wave-direct/` | ~16 MB, 37 files | **No ship.** Render outputs produced from MC Tina source data. |
| MC Tina groom arrays | `port_mounts/persona-mc-tina-groom-cpp-*` plus `persona-mc-tina-groom-attrs-messy-*` | guidance ~1.1 MB; strand vertices ~131 MB; strand metadata ~3.2 MB; vertex colour ~36 MB; vertex width ~12 MB; root direction ~0.8 MB; strand width ~0.27 MB; plus metadata/log gzip files | **No ship.** Actual `HairDescription`/attribute arrays extracted from MC Tina’s three grooms; these are not merely measurements. |
| MC Tina cloth arrays | `port_mounts/persona-mc-tina-cloth-cpp-data.bin`, `...-cloth-cpp-manifest.json`, `...-cloth-cpp.json` | ~10 MB binary + metadata | **No ship.** Render/simulation arrays extracted from MC Tina `ChaosClothAsset`/outfit data. |
| MC Tina reference metadata | `port_mounts/persona-mc-tina-{inspection,look,textures,material-contract,material-residuals,groom-export,groom-outfit,groom-cpp,groom-attrs,cloth-cpp}.json/.txt` and related files | several MB to ~1.8 MB JSON for the material contract | **No ship.** Package inspection values, look/setting snapshots, material graph observations and names. Keep for internal provenance/audit only. |
| MC Tina source-row references | root-level `port_mounts/persona-mc-tina-cloth-cpp-{raw,run}.txt`, `persona-mc-tina-character-probe.txt`, etc. | varied | **No ship.** Same source. |
| MC Tina package thumbnails | `port_mounts/persona-reference-thumbnails/` | ~520 KB, 15 files | **No ship.** Package thumbnails (Halloween, MHC_NR, etc.). |
| Raw Fab reference packages | `/Users/xmacbookm5/Projects/rustgames/fab/{mc_tina.mhpkg,halloween.mhpkg,mhc_nr.mhpkg,skotukeda6.mhpkg,mhc-nr-texture.zip,ElizaCassan_lifedrawing.blend}` | 3.0 GB | **No ship / do not add to release inputs.** Local user-entitled references only. |
| Halloween DCC export | `/Users/xmacbookm5/Projects/persona/metahuman/Halloween/{Halloween.glb,Halloween.png,DCC/head.dna,DCC/body.dna}` | 75 MB tree | **No ship.** |
| MC Tina - Persona study folders | `/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona {Authored Import,Skin Preview,Skin Scene,Groom Attachment,Performance Scene}/` | GLBs, `.pgbind`, takes, receipts, PNGs; all MC Tina-derived | **No ship** (detail in §3.3). |
| Humanoit projects and local cast | `/Users/xmacbookm5/Projects/persona/humanoit/` (Petite-01.glb, multiple GLBs, Tripo-Body-Studies, JPGs) | ~198 MB | **No ship** unless each asset’s own terms permit redistribution. The Humanoit MIT grant does not cover character data/models/artwork. |
| Persona Tripo cast | `/Users/xmacbookm5/Projects/persona/Persona-Tripo-Cast/` | ~417 MB, 24 entries | **No ship.** Generated/derived from Humanoit (uncleared) + Tripo; provider terms and source rights apply. |
| Tripo working exports | `/Users/xmacbookm5/Projects/persona/tribo/` | ~2.3 GB | **No ship.** Provider/export/source terms; likely generated images and GLBs. |
| Other existing Persona studies | Andreas Native Head Study, Persona-Blink-Study, Persona-Recipe-Study, Persona Rigged Cast Scene, mhr-muscular-study, Humanoit/Tripo sub-studies — `/Users/xmacbookm5/Projects/persona/` | see §3.3 | **Reference-derived → no ship; MHR-only starters → reusable; `mhr-muscular-study` → hold.** Per-folder evidence and fixture decisions are in §3.3. |
| ElizaCassan reference study | `port_mounts/oracle-runs/ElizaCassan_study.glb` (~103 MB), `Eliza_Head_SRMF.png`, `Eliza_Body_SRMF.png` (~8.8 MB each); `/Users/xmacbookm5/Projects/rustgames/fab/ElizaCassan_lifedrawing.blend` (~192 MB) | ~120 MB in oracle-runs | **Hold / do not ship.** No license record was found in this check; provenance is unverified. The editor `snapshot_persona.rs` example reads these from `port_mounts`; keep the example as a local study. |
| Other reference heads | `port_mounts/fernbank/persona/LeePerrySmith.glb` and maps | ~688 KB | **Hold.** No license record verified; do not bundle with Persona defaults. |

**Specific MC Tina components observed in the local package (identify-only):**
280 UAssets, 22 classes, 2 indexed DNA 2.8 streams, 10 SkeletalMesh, 3
GroomAsset + 3 GroomBindingAsset, 3 ChaosOutfitAsset + 3 ChaosClothAsset, 97 Texture2D
(33 skin / 22 groom / 32 outfit / 10 placeholder), 1 Texture2DArray, 66
MaterialFunction, 15 MaterialInstanceConstant, 13 Material and 33 StaticMesh. The
grooms include `MetaHuman_Long_High_Ponytail_Groom`,
`MetaHuman_Updo_Dutch_Braid_Groom_00` and
`Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00`; the outfit groups include
`MetaHuman_Casual_Shorts_01`, `MetaOutfits_-_Casual_Wear_-_Male_Outfit` and
`Top_-_101` (with `CA_ARCJ_SHORTS`, `CA_Casual_M_Outfit`, `CA_tt101`).
The three other packages were measured as: Halloween 443,820,531 UAsset payload bytes
with 4 embedded 4K PNGs; MHC_NR 466,986,392 bytes with 2 Texture2D plus 5 embedded
PNGs; skotukeda6 466,122,383 bytes with 5 embedded PNGs. All are reference-only.
The full class/name/taxonomy lists are in
[`mhpkg-mc-tina.md`](mhpkg-mc-tina.md), [`halloween-reference.md`](halloween-reference.md)
and [`mhpkg-texture-findings.md`](mhpkg-texture-findings.md); do not copy those bytes.

### 3.3 Existing Persona studies — per-folder clearance (expanded 2026-12-20 pass)

The user pointed at the complete `/Users/xmacbookm5/Projects/persona/` tree. The
study folders below are outside the repository; no study file is referenced by an
`include_bytes!` in the product code. Tests read them by local absolute path and skip
when they are absent. A `"provenance": {"origin": "humanoit"}` or `"origin": "local"`
field records where a study came from; it is **not** a license grant. The expanded
inventory was cross-checked against
[`metahuman-example-suite.md`](metahuman-example-suite.md) §“All existing Persona
projects and studies”, which counted 9 CharacterDocuments in five study areas, 7
`fscn` scenes and 59 GLBs. None of these is a `SuperPersonaProject`.

#### 3.3.1 Reusable native inputs — MHR v1.2.2 derived; no reference source recorded

| Study | Files, hashes and receipts | Provenance and reuse decision |
| --- | --- | --- |
| **Persona-Native-Starter** | `MHR Full Body Starter.glb` (9,157,360 B, `e20b0c23…`); `MHR Full Body Starter - Studio Shorts.glb` (9,654,020 B, `3eb3091e…`); `receipt.json`; `LICENSE-MHR.txt`; four PNG views. | Base is MHR v1.2.2 (Apache-2.0) cooked by `scripts/cook_persona_mhr_starter.py`; the receipt records 18,439 source vertices → 19,455 UV-split export vertices, 36,874 triangles, 126 joints, 117 directions and the pose error measurements. The shorts variant is MHR plus a separate, documented-as-original fitted shorts mesh (`mhr-studio-shorts.md`). **Reuse as native fixtures/defaults — yes**, after adding the starter and shorts to the asset manifest; add a written authorship/ownership record for the shorts, keep the MHR license and modification note. |
| **Persona-Native-Starter / MHR Motion Study** | `characters/MHR Starter - Planted Squat and Reach.glb` (9,669,832 B, `b2bc63db…`); `README.md`; `Motion verification.json`; `LICENSE-MHR.txt`; `Scene.fscn`, `Reach.fscn`, `Persona.foreplay`; `characters/MHR Starter.persona.json`; four previews. | The source SHA-256 in `Motion verification.json` is `3eb3091e…` (the studio-shorts starter, i.e. MHR + the documented original shorts). The cooker adds project-authored glTF animation channels to a new GLB while preserving the source prefix and rig; verification covers 121 poses per clip and clearance. **Reuse as a native fixture — yes**, with the short/motion authorship record and MHR license; this is the only existing study with a CharacterDocument whose source chain contains no reference character. Do not overlook that the shorts ownership record is still needed. |
| **mhr-muscular-study** | `README.md`; `LICENSE-MHR.txt`; `fit-receipt.json`; `persona-muscular-male.glb` (SHA-256 `ad74e0e6…`); `persona-muscular-male.blend`; four clay PNGs. | Base mesh/rig/117 morphs are MHR Apache-2.0. The six added regional fit morphs were **sampled from the user-supplied “muscular man 3d model.glb”** (README; Tripo-derived per the study note). The folder has no license/receipt for that source. The README says Tripo clothing/hair/rig/textures/topology do not appear, which does **not** settle redistribution rights for the derived fit targets. **HOLD the whole GLB/blend — not a native fixture and not a default.** Regenerate a test fixture from MHR-only controls, or obtain and record written permission for the source and derived fit morphs. The pure MHR base alone is usable. |

#### 3.3.2 Reference-derived studies — local evidence only, do not ship

| Study | Reference evidence found in the folder | Decision and fixture use |
| --- | --- | --- |
| **Andreas Native Head Study** | `Andreas editable head.glb` (7,394,124 B, SHA-256 `e2c74cec…`), `Andreas native rest.glb` (`c9f45b9c…`), `Character.persona.json` rev1 and hidden rev0, `Andreas native editable head.fscn`, four morphs, receipts, renders. `Character.persona.json` says `origin: "humanoit"`; `Source preservation.json` says it copies the original UVs, skin, bind, textures, materials and eyeballs, four morph channels, and 4,560,672 original BIN-prefix bytes. Its `source_project_sha256` `be91fb9a…` matches `/Users/xmacbookm5/Projects/persona/tribo/Andreas-Humanoit/Andreas.humanoit`. | **No ship.** The receipts quantify good morph accuracy; they are not permissions or a license. No Humanoit asset license is present. All GLBs, PNGs, `Character.persona.json` and receipts are local-only; do not use as native fixtures, golden images or CI inputs. |
| **Persona-Blink-Study** | `Pregnant Woman - Eyelid Blink Study.glb` (8,526,552 B, SHA-256 `8275e0ea…`), six renders, `Source preservation.json`, `Control capability.json`, `Aperture occlusion.json`. `Source preservation.json` names its source as `Persona-Tripo-Cast/Pregnant Woman - Humanoit skin and live gaze.glb` (`121e54e7…`), preserves an 8,196,884-byte original BIN prefix, and changes only 538 right / 472 left eyelid vertices. | **No ship.** Directly derived from the Humanoit/Tripo-derived Pregnant Woman cast GLB; no license or permission record. Local-only eyelid evidence; not a fixture. |
| **Persona-Recipe-Study** | `Andreas - Body Face and Waves.humanoit` (10,965,386 B, SHA-256 `a42b45f6…`), `Recipe receipt.json`, `Upstream geometry receipt.json`, four PNGs. The archive is an edited Andreas recipe based on the same `Andreas.humanoit` source project (`be91fb9a…`); the receipt records body/face/neck/hair values and 8,100 fitted waves. | **No ship.** This is a full Humanoit character archive plus upstream-derived geometry evidence (42,307 body vertices moved, etc.); no license. Local-only recipe evidence; not a fixture. |
| **Persona Rigged Cast Scene** | `characters/character-1-1.glb` (`091ce8f0…`), `character-2-1.glb` (`cb1e49bd…`), `character-3-1.glb` (`121e54e7…`), three CharacterDocuments (`origin: "local"`), one three-node `Scene.fscn` and `Persona.foreplay`. All three GLB hashes are **byte-identical** to files in `Persona-Tripo-Cast`: “Lean Athletic Woman – Humanoit skin, gaze and body rig.glb”, “Bodybuilder Woman – Humanoit skin, gaze and body rig.glb” and “Pregnant Woman – Humanoit skin and live gaze.glb”. | **No ship.** A scene containing byte copies of Humanoit/Tripo-derived characters, with no asset license record; `origin: "local"` is not a clearance. Local-only fixture; do not use this scene as a native cast test. |
| **MC Tina - Persona Authored Import** | `MC Tina - Authored Body and Face.glb` (~10.4 MB) plus four PNGs. No receipt or license. | **No ship.** MC Tina-derived geometry and reference renders. Not a fixture. |
| **MC Tina - Persona Skin Preview** | `MC Tina - Authored Skin GLB.glb` (11,230,744 B, SHA-256 `1b50a430…`), `Material Binding Receipt.json`, front PNG. The receipt names source assets `/Game/Tina/Tex/head/Head` and `/Game/Tina/Tex/Body/Body` with hashes and says six position buffers are unchanged. | **No ship.** MC Tina DNA 2.5/2.8 geometry with MC Tina authored skin overrides. The receipt is binding evidence, not a license. Not a fixture. |
| **MC Tina - Persona Skin Scene** | CharacterDocument rev0 pointing to the same `1b50a430…` GLB, `Scene.fscn`, `Persona.foreplay`, `Player Front.png`. | **No ship.** Same reference-derived GLB in a character/scene document. Not a fixture. |
| **MC Tina - Persona Groom Attachment** | Two `.pgbind` files (2,448,228 B each), two receipts: `groups.render.root_count = 67,290`, `groups.guides.root_count = 715`, 2,226 mapped target vertices. | **No ship.** Binding/weights derived from MC Tina’s MessyWavy groom to the MC Tina head; binds are reference-derived data. Not a fixture. |
| **MC Tina - Persona Performance Scene** | `characters/MC Tina.glb` (11,230,744 B, `1b50a430…`), two scenes, two takes, character documents, three previews, README. | **No ship.** Same MC Tina-derived GLB; the control takes were emitted by the local GNM mapper (GNM’s Apache-2.0 license does not clear MC Tina’s GLB). Not a fixture. |
| **humanoit/ and tribo/ sub-studies** | `humanoit/Petite-Face-Study/Petite - face study.glb` (~60 MB) and render; `humanoit/Tripo-Body-Studies/` (Tripo DNA body studies, `Tripo Fuller Figure - Body Study.dna`, `Tripo Muscular Male - Body Study.dna`, `Fuller-Cast/*.humanoit` and PNGs); `tribo/Andreas-Humanoit/` (24 MB GLB + 10 MB `.humanoit`); `tribo/bald-female-persona/` (many large GLBs and authoring receipts, ~890 MB); `tribo/Fuller-Figure-Rig-Comparison/`; `tribo/persona-study.8kVUgb/`. | **No ship.** These are Humanoit/Tripo-derived source studies. The bald-female receipts explicitly say the base colour is original Tripo, the roughness/skin detail was matched from Humanoit, and the eyes/hair/iris maps are Humanoit Petite 01; its README says it “uses the existing exported assets and their source terms.” No license for those terms is in the folders. None are fixtures; all are local-only evidence. |

#### 3.3.3 Fixture decision summary and notices

- **Reuse as native fixtures/defaults (yes, after manifest bookkeeping):** the
  `Persona-Native-Starter` MHR base (`e20b0c23…`), the studio-shorts variant
  (`3eb3091e…`) and the MHR Motion Study GLB (`b2bc63db…`). They are the only existing
  Persona studies whose source chain is MHR v1.2.2 plus documented project-authored
  additions, and they carry `LICENSE-MHR.txt`. Add the MHR license, a modification
  notice, and a written authorship/ownership record for the shorts and the two motion
  clips. Keep the MHR copyright statement.
- **Do not reuse as fixtures (not even as silent local baselines):** all
  reference-derived studies above — Andreas Native Head Study, Persona-Blink-Study,
  Persona-Recipe-Study, Persona Rigged Cast Scene, the five MC Tina - Persona folders,
  the Humanoit/Tripo sub-studies and `mhr-muscular-study` (whole file). Reference
  studies may be used for local manual comparison only; their numbers can be cited as
  evidence, but their GLBs, PNGs, receipts with embedded geometry data, `.pgbind`
  files, takes, and `.humanoit` archives must not enter the repository, CI fixture
  cache, release library, docs thumbnails or test baselines.
- **Replacement notice check for MHR-derived fixtures:** include the MHR `LICENSE`
  text in the distributed fixture/bundle; state that the starter was cooked from
  `lod1.fbx` (plus modified/cropped bust where applicable) and that shorts/motion
  channels were added. The existing `LICENSE-MHR.txt` copies in the starter folder and
  the previews are correct and must travel with those files. The MHR license does not
  cover third-party names as trademarks; use factual provenance only.

### 3.4 Packaged previews and embedded environment paths

Read-only `hdiutil attach` inspection and direct hashing at this snapshot:

| Preview artifact | Embedded starter / license | Environment / verdict |
| --- | --- | --- |
| `preview/Persona Studio Offline Preview.dmg` (43,481,615 B) | `Persona Studio Offline.app` embeds `PersonaStarter/Starter.glb` hash `3eb3091e…` (studio shorts) and a copy of the MHR license. | `LSEnvironment` has only live/port/studio id; no reference character/library. **Not blocked on asset provenance**, but still needs the asset manifest, top-level license/notice, and release signing; not a release by itself. |
| `preview/Persona Studio Motion Preview.dmg` (44,939,598 B) | `Persona Studio Motion Preview.app` embeds `Starter.glb` hash `b2bc63db…` (MHR motion study) and license. | Same cleared MHR chain; no reference library env. Candidate preview after manifest/ownership record. |
| `preview/Persona Studio.app`, `preview/Persona Integration Preview.app` | Embed `Starter.glb` hash `3eb3091e…` + license. | `Info.plist` `LSEnvironment.FOREPLAY_PERSONA_LIBRARY = /Users/xmacbookm5/Projects/persona/Persona-Tripo-Cast` (a reference library outside the bundle). **Do not distribute this configuration as-is**; rebuild without the local library or point at a cleared tracked library. |
| `preview/Persona Studio Motion Preview.app` | Embeds `Starter.glb` hash `b2bc63db…` + license. | No reference library env found; MHR/motion chain only. Eligible after manifest/authorship record. |
| Top-level `Persona Studio.app` | Embeds base MHR starter `e20b0c23…` + `LICENSE.txt`. | `LSEnvironment` library points to `Persona-Tripo-Cast`; top-level Studio config is not shippable as-is. |
| Top-level `Persona Studio Preview.app` | No starter resource found; points `FOREPLAY_PERSONA_CHARACTER` at the external MHR starter. | Library points at `Persona-Tripo-Cast`; do not distribute as-is. |
| Top-level `Persona Sandbox Preview.app` | No reference bytes found in Resources. | `FOREPLAY_PERSONA_CHARACTER` = Humanoit `Petite-Face-Study/Petite - face study.glb`; library = `Persona-Tripo-Cast`. **Do not distribute.** |
| Top-level `Persona Sandbox Materials Preview.app` | No reference bytes found in Resources. | `FOREPLAY_PERSONA_CHARACTER` = `Persona-Tripo-Cast/Pregnant Woman - Humanoit skin and live gaze.glb`; library = `Persona-Tripo-Cast`. **Do not distribute.** |
| Top-level `Foreplay Sandbox.app` and `Foreplay Sandbox Live.app` | No starter resources. | `FOREPLAY_PERSONA_CHARACTER` = Humanoit `Petite - face study.glb`. **Do not distribute.** |

Every embedded starter found in a preview app or DMG is MHR-derived (`e20…`, `3eb…` or
`b2bc…`), and every bundled `LICENSE.txt` matches the MHR license. No reference
character files were found under any `.app/Contents/Resources` in this inspection.
The only previews with both an allowed embedded starter and no reference-library
environment path are the two DMG-contained apps (Offline and Motion) and
`preview/Persona Studio Motion Preview.app`; those are the candidates for a clean
preview after manifest bookkeeping. All other bundles configure a path into the local
reference tree (and two configure the Humanoit Petite face study). A path is not a
copied asset, but it will display reference content on the author’s workstation and
leak a developer username; rebuild these previews from cleared assets rather than
treating the env string as harmless.

### 3.5 What is already ignored, and what that does and does not mean

Verified with `git check-ignore -v` and `git status`:

- `.gitignore` has `/port_mounts/` (line 10), `/target/` (line 1) and `/dist/`.
  `port_mounts/persona-mc-tina-*` and `port_mounts/persona-original-pore-maps/*` are
  ignored. The local `/Users/xmacbookm5/Projects/persona/` and
  `/Users/.../rustgames/fab/` directories are outside the repository and cannot be
  committed by a normal `git add`.
- **But `crates/foreplay-persona/`, `crates/super-persona/` and `docs/persona/` are
  entirely untracked (`??`) at the snapshot, and `git ls-files` returns zero files for
  them.** They are not covered by `.gitignore`. They must be added deliberately so a
  release builds from a defined commit, and the added file list must be reviewed.
- Being ignored does **not** make a file safe to redistribute, and it does not stop a
  tar/copy-based packager or a manual `git add -f` from including it. It only removes it
  from ordinary `git add`/clean-checkout paths.
- A search of reachable git object names (`git rev-list --objects --all`) found MHR
  face blobs in history but no MC Tina/Halloween-named blobs. That is not a guarantee
  about every blob's contents; a release should be built from a fresh checkout and the
  resulting bundle scanned.

### 3.6 Ways reference data could still ship

1. **Whole-tree packaging.** Building from a copy of the working directory, or a tar
   that ignores `.gitignore`, includes `port_mounts/` (over 1 GB MC Tina-derived data
   plus unrelated oracle/port archives). Use `git archive` from the release commit or a
   verified clean clone, then add only the approved asset allowlist.
2. **Embedding by path.** `--embed-starter` accepts any GLB plus any license file; so
   does the Studio preview. Nothing records author/license provenance. Require a signed
   asset record and digest for the starter; default to the cleared MHR starter only.
3. **Documentation assets.** `docs/persona/mhpkg-visual-board.md`,
   `mhpkg-ue-reference.md`, `mhpkg-mc-tina.md` and related files embed or link
   `../../port_mounts/persona-mc-tina-*` boards. Git release archives omit them, and a
   docs site would render broken links. Do not fix those links by copying reference
   images into a tracked docs directory; replace with original+MHR captures or keep
   the path as an internal note marked unavailable.
4. **Reference-derived “owned” outputs.** Anything rendered from MC Tina textures,
   grooms, cloth or DNA (including `persona-mc-tina-srmf-wave-direct/` and some boards)
   remains reference-derived. Track the input chain before calling anything “our own”.
   The clean record for owned output must trace only MHR/owned inputs.
5. **Runtime default library paths.** `foreplay-player` tries
   `port_mounts/fernbank/persona/{id}.fppers` and `.../motion/{id}.fppers` (see
   `persona_runtime.rs`). Those are ignored local packs, not embedded defaults, but a
   dev machine with them present can produce captures or test output that mixes them
   in. Its `verify_zero_ue_eula_provenance()` is self-asserted (see §2.4); do not use
   it as the release gate.
6. **Prebuilt app directories, DMGs and environment paths.** As detailed in §3.4,
   the top-level and preview `.app` bundles are local output. Several embed only an
   MHR-derived starter, but their `Info.plist` `LSEnvironment` still points at
   `Persona-Tripo-Cast` or the Humanoit Petite face study; a DMG or app does not become
   cleared because its embedded starter is allowed. Build installers from the release
   pipeline with a cleared library and no absolute paths — never by zipping
   `/Users/xmacbookm5/Projects/persona/*.app`, `target/`, `dist/` or `port_mounts/`.
7. **Absolute-path test fallbacks.** Two tests fall back to a developer-home
   `mc_tina.mhpkg`; one editor example refers to a home `.gemini` directory. Not
   asset bytes, but remove the paths to avoid accidental reads of reference data and
   leakage of a developer username in source packages.

---

## 4. Replacement plan — bodies and models

**Verified basis (recommended path):**

- MHR v1.2.2 is Apache-2.0. Its release archive includes 18,439 neutral LOD 1 vertices
  (19,455 after UV split), 36,874 triangles, a 126-joint cooked starter (the overhaul
  note records 127 joints in the raw asset), 117 surface/identity directions, 3,000
  corrective directions and 72 expression controls (see `mhr-native-starter.md`,
  `overhaul.md`). The local `bust.pfb` is a cropped LOD 0 derivative with 8 neutral and
  7 expression directions. Both are eligible for the GPL product with attribution and
  modification notices.
- The checked-in bust is already what the three face-library identities (Dario, Ellis,
  Malik) use. Their identity/expression recipes are original Rust code. Their skin
  colour comes from the original surface sheet plus generated detail. The external
  full-body starter is the right native body foundation, but currently is not part of
  the repo; it is only in `/Users/xmacbookm5/Projects/persona/Persona-Native-Starter`.
- No reference multi-character assets (MC Tina, Halloween, MHC_NR, skotukeda6,
  Humanoit, Tripo) are permitted as shipped bodies or as a source of baked geometry.

**Action plan:**

1. **Freeze and vendor the allowed inputs into a tracked release asset set.**
   Record the MHR release URL/tag `v1.2.2`, archive SHA-256
   `e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94` (from the local
   receipt), the cooker script path/revision, the output GLB SHA-256, and the
   `LICENSE-MHR.txt` copy. Place the starter under a deliberate `assets/persona/...`
   path (with its license and manifest) instead of an absolute workstation path.
2. **Make the MHR starter the default.** Keep only the Apache-2.0 MHR starter (and its
   verified derivatives) as the first-launch library. Verify that default catalog
   entries do not enumerate local reference files, embeddings, or thumbnails from
   MC Tina or Humanoit.
3. **Complete the native body set.** Expose the MHR body/head/hand identity controls,
   LOD ladder and pose correctives in Persona documents. Create additional original
   faces/identities from MHR shape directions plus project-authored sculpts; record
   each as a `license_id`, author, source hash and modification. Do not derive
   identity presets from MC Tina/Halloween values.
4. **Original eyes, teeth, lashes, brows and mouth surfaces.** These must be authored
   or generated by owned geometry/materials. Do not use MC Tina’s eyes/teeth, or their
   textures, as defaults. This closes the “almost-a-body” gap and avoids reference
   dependencies in final renders.
5. **Original wardrobe/groom defaults.** Use the MHR studio shorts only after their
   ownership receipt is recorded; otherwise start with new original garments. All
   shipped grooms/outfits need their own provenance, not reference arrays.
6. **Optional later open-licensed inputs.** GNM (reported Apache-2.0) is a possible
   future head-capture path; confirm model release IDs and notices before any bundle.
   MakeHuman/MPFB remain offline authoring tools only; CC0 asset packs need per-asset
   records.

Acceptance gate: a clean checkout with no `/Users/.../persona` tree opens the native
starter and at least one original full-body character; the source of every vertex,
texture, groom and garment is in the allowlist. Do not use “no Epic/Unreal files in
the folder” as the whole test — the allowlist must list what is allowed.

---

## 5. Replacement plan — Matsynth and original skin synthesis

### 5.1 Verified Matsynth facts (pinned `c78940f`)

- `Cargo.toml`: package `matsynth` version `0.1.0`, `license = "MPL-2.0"`, dependency
  `image` only; `exclude = ["docs/"]`; `Cargo.toml`/README both point at
  `https://github.com/xirtus/Matsynth`. Workspace pin:
  `rev = "c78940fd5c66393eabd5c7a420be85875c32163f"` (also in `Cargo.lock`).
- Source engines present: `bark.rs`, `ground.rs`, `rock.rs`, `masonry.rs`, plus
  `preset.rs`/fits. `grow()` returns `Material { albedo (linear RGB), height (metres),
  rough (perceptual) }`; `normals()` derives a **tangent-space OpenGL normal** from
  height; `ao()` is a height-based horizon estimate. `write()` emits
  `<stem>_diff_<k>.png` (sRGB RGB8), `<stem>_nor_gl_<k>.png` (RGB8),
  `<stem>_rough_<k>.png` (Gray8) and `<stem>_disp_<k>.png` (Gray16). `flora_layers()`
  packs sRGB albedo + roughness in alpha and normal in RGBA8 for Flora.
- Square, tileable fields (`Field`), wrap-around bilinear sampling, tileable gradient
  and Worley noise, and compiled presets fitted to CC0 Poly Haven scans. The README
  reports roughly 92 KB of Rust plus fitted curves for the four surfaces, and says
  those materials hold up at forest distance but still read synthetic at arm's
  length — a fair warning against treating the current generators as skin-ready.
- It has **no** skin engine, no pore/free-form layer simulation, no spectral/subsurface
  thickness or scatter map, no specular/F0/flow/anisotropy channel packs, no 16-bit
  normal output, no region masks or anatomical distribution, no non-square/non-tiling
  chart material, and no existing skin presets. Its `write` path is square-only and
  hardcodes a map naming scheme. There is no Matsynth use in `foreplay-persona` today
  (only `foreplay-player` declares the workspace dependency).

The existing skin-related work is separate, in
[`skin_microdetail.rs`](../../crates/foreplay-persona/src/skin_microdetail.rs) and
[`examples/bake_skin_pores.rs`](../../crates/foreplay-persona/examples/bake_skin_pores.rs):
`SkinPoreProfile` stamps jittered elliptical pore sites on a tileable field, supports a
per-texel mask and a supplied base SRMF, and writes linear RGBA8 normal + “SRMF”
(specular, roughness, micro-cavity, flush channels; default `[128,150,255,128]`). The
example writes 4096² TGAs to `port_mounts/persona-original-pore-maps/`. This is a
useful owned seed, but it is not integrated with Matsynth and does not do SSS or
region-layer authoring.

### 5.2 Skin work packages (recommended, all MPL-compatible)

Treat the following as a new `matsynth::skin` module (MPL-2.0, same crate) plus a
clear material contract shared with the renderer. The exact channel names are ours;
do not copy MC Tina’s unverified SRMF/flow/N3C layout.

1. **S-1 — Skin material API and writer.** Add a `SkinMaterial`/channel set beneath
   `Material`: linear albedo, height, tangent normal, roughness, specular weight (or
   F0), micro-cavity/AO, flush/vascular mask, optional melanin mask, optional
   thickness/transmittance and flow/anisotropy. Write a documented `PersonaSkinSurface
   v1` manifest with colour space, units (metres/texel), generator version, seed and
   hash. Add 16-bit normal/roughness paths, RGBA16 data maps and non-square/non-tiling
   chart support. Keep the current GL-normal convention explicit in metadata.
2. **S-2 — Physical pore and microrelief simulation.** Build follicle distribution
   with multi-scale jittered Worley sites whose density, radius, elongation and
   orientation vary by region (T-zone/nose/cheek/forehead/body, lips, scalp). Use a
   funnel-shaped pore profile with micro-sulci/cross-hatching, variable depth,
   micro-follicle/vellus bumps, sebum film patches and age/sun-damage layers; drive
   them from an orientation field (Langer-line-like) and a real `size_m` scale rather
   than a fixed pixel count. Continue the Matsynth rule: change the simulation, never
   paint the output. Calibrate parameter ranges against own captures or
   license-compatible references only.
3. **S-3 — Derivative, anti-aliasing and mip quality.** Compute normals from the
   analytic/filtered height derivative with correct wrap/border handling; add a
   footprint-aware normal/roughness mip path (energy-preserving at distance), so
   4K pores do not shimmer or vanish. Ensure normal length is one, no seam at the
   1 U/V wrap, and deterministic seeds across threads.
4. **S-4 — Separate SSS/thickness from albedo.** Produce a diffusion thickness or
   transmittance field (or accept a ray-cast thickness texture generated by Persona)
   and authored per-region RGB scattering/diffusion parameters; do not call an albedo
   texture “SSS”. Drive the renderer’s existing per-vertex skin optics / separable
   SSS path with region-aware data and validate in-engine. Thin areas (ears, lips,
   nostrils, fingers) need a mode for user-supplied thickness; a pure 2D tiling
   generator cannot infer global thickness. Follow published skin-scattering methods
   and comply with any code license if reusing an implementation.
5. **S-5 — Specular/roughness/cavity/flush channels.** Derive roughness and specular
   from pore geometry and sebum distribution; derive micro-cavity from the same
   relief field; keep flush/melanin masks separate from albedo so the look compiler
   can animate them. Write invariant tests: base-channel preservation when masked,
   roughness range, normal unit length, cavity correlates with height, masks at zero
   depth are no-ops. Provide channel min/max histograms in the manifest.
6. **S-6 — Flow/anisotropy and detail normals.** Add optional tangent flow/strength
   for wrinkles and directionally stretched pores, with an explicit encoding in our
   manifest; add detail-normal and fine-detail tiles for close-ups. Do not reuse the
   reference 3-channel/N3C packing or flow-map formulas; those were observed from a
   proprietary graph (see `mhpkg-material-contract.md` §9.3) and are not an
   implementation spec for our release.
7. **S-7 — Original skin preset families.** Add project-owned skin presets/covers
   (Fitzpatrick I–VI, dry/oily, aged, vellus, regional masks) as small parameter
   records with screenshots captured from our renderer. A/B-calibrate only against
   own or clearly licensed references. Never fit presets to MC Tina, Halloween,
   Humanoit or other reference textures — that would make the fitted parameters
   reference-derived. Record seeds and author.
8. **S-8 — Integration and shipping.** Add `foreplay-matsynth` (MPL-2.0) to
   `foreplay-persona` or generate from a small deterministic CLI and commit only the
   recipe + manifest. Prefer a seed + patched Matsynth commit over a 128 MB baked TGA.
   If modifying Matsynth, publish those MPL file modifications; add the MPL text to
   the product notice bundle. Once the layer contract exists, have the renderer load
   `PersonaSkinSurface v1`; keep the old `SkinPoreProfile` as an MPL fallback.

**What to replace in texture space:** all 97 MC Tina Texture2D pixel files and every
derived map/board; the MC Tina root skin overrides, body baked set
(`T_Body_BC/N/SRMF/Scatter`, `T_Skin_Microtiling_M`), shared pore maps, animated masks
and hair/outfit atlases. Replace them with the Matsynth skin outputs and owned
geometry (MHR UVs) and own look presets. The MC Tina material graph documentation is
external research and should not become a translated shader graph; use it only to
learn what a production skin stack must support.

---

## 6. Original systems to prioritise where upstream content/features lack a clean license

| System | Current verified state | Risk to remove | Recommended original replacement |
| --- | --- | --- | --- |
| Native rig/DNA | `foreplay-persona` has its own Rust DNA 2.8 reader/evaluator; verified against OpenRigLogic (MIT oracle), no riglogic crate in Cargo; reference DNA files are only in ignored `port_mounts`. | Reference samples and brand names; no local evidence of vendored Epic code. | Keep the implementation after provenance review; ship no reference DNA; use MHR body/head data and own documents as defaults; keep OpenRigLogic only as an attributed oracle, not runtime. |
| Look/material compiler | Typed `MhpkgLookSpec` survives parse, but only freckle density maps today; no generic material layer graph; MC Tina graphs are model-specific. | Observed UE material graphs and settings cannot be shipped as data or copied shader code. | Build an original `PersonaSkinSurface` layered material (melanin/hemoglobin, pore, sebum, pigment, makeup, vellus, scatter/thickness) + lossless look compiler. Own names/layout. |
| Skin microdetail | `skin_microdetail.rs` pore field + linear normal/SRMF writer; default 4K bake in ignored `port_mounts`; no seam/region/SSS. | Reference textures are not used, but existing code is disconnected; missing layers make users reach for reference textures. | S-1…S-8 above; integrate Matsynth, region masks, thickness, 16-bit/mips, tests, original presets. |
| Groom | `hair_groom.rs` has rich own node graph, strand-to-card, XPBD attributes, etc.; references GroomLab/AnyHair/iphg in comments without a third-party NOTICE in the tree. Actual MC Tina groom arrays are ignored. | Potential unattributed algorithm adaptations; reference groom arrays. | Audit attributions (if adapted, add Apache-2.0/NOTICE and sources). Author original procedural groom library + editor; no reference guides; keep only own generated strands/cards. |
| Garment/cloth | `garment_cloth.rs` pattern/seam/drape kernels; MC Tina cloth arrays and outfits are reference-only; player defaults read ignored Fernbank packs. | Reference cloth arrays/outfits; heuristic fitting. | Original pattern-making and sewing library plus garment packs; fit/sim on MHR bodies; test clearance/seams; no reference meshes. |
| Facial expressions / face library | MHR-derived bust and original identities; seven expression directions from MHR basis; no independent high-fidelity eyelid/oral system yet. | Temptation to copy MetaHuman face/eye/teeth data. | Continue with MHR shape basis (Apache-2.0) + original sculpts and control mapping; original eyelid, eye, teeth, tongue and occlusal assets; record each. |
| Importers (`.mhpkg`, DCC, DNA, Humanoit) | Rust parsers and typed schemas; read-only inspection mostly; optional adapter. | Import code may look like product support for proprietary formats; reference docs/screenshots could leak; brand names in UI. | Keep as **user-supplied import only**, clearly labeled compatibility, no bundled samples or defaults. Isolate/rename project-facing schema; keep factual attribution; branding workstream handles UI strings. |
| Providers / local AI assets | Meshy/Tripo/Nano Banana workflows, local wizard; local outputs such as `tribo/`, `Persona-Tripo-Cast/`; no default redistribution. | Provider terms + derived assets; user prompts/images may contain restricted content. | No provider outputs in defaults/library. Require explicit provenance/consent and a redistributable license record for any asset added to a library. |
| Exchange/format naming | Spec says `foreplay-super-persona` MPL; actual crate is `super-persona` MPL; UI/tests mention `MetaHuman`, `Humanoit`, `MHC`, `Unreal`. | Stale license/name claims and third-party trademarks in the product. | Reconcile crate names/license docs (this report's Option A/B); replace product-facing brand language with neutral wording; keep vendor names only in factual provenance/compatibility sections. Other workstream owns the actual rename. |

**Brand notes (hand-off, not a renaming plan):** searches find many product/spec
references (e.g. `foreplay-persona` README/description, `docs/persona/README.md`,
`super-persona.md`, `mhpkg-*` docs and UI labels such as “Open Humanoit Editor” and
“Choose a character GLB, Humanoit project, commercial DCC package…”). A previous pass
has already changed some Cargo descriptions to “reference-format/reference-character”
wording. Branding must separate factual attribution/nominative compatibility from
product branding; do not erase third-party notices or source citations when renaming.
Apache-2.0 does not grant trademark rights in “MetaHuman”/“MHR” names or logos.

---

## 7. Release checklist

### 7.1 Round 10 implementation record (2026-12-20 evening)

This is an engineering progress record, not legal clearance. It records what was
added after the original P0 list and what the new evidence does and does not prove.

**Files added or changed this round**

- Top-level [`LICENSE`](../../LICENSE) — a scope map (not a license text) covering the
  MPL-2.0 runtime and GPL-3.0-only studio split.
- Top-level [`NOTICE`](../../NOTICE) — attribution and modification records for MHR,
  Matsynth, tinyNeDO and OpenRigLogic; explicitly states that the full Rust
  dependency/SBOM notice list is not generated yet and that reference studies are not
  redistributable by this repository.
- [`LICENSES/MPL-2.0.txt`](../../LICENSES/MPL-2.0.txt),
  [`LICENSES/GPL-3.0-only.txt`](../../LICENSES/GPL-3.0-only.txt),
  [`LICENSES/Apache-2.0.txt`](../../LICENSES/Apache-2.0.txt),
  [`LICENSES/MIT-OpenRigLogic.txt`](../../LICENSES/MIT-OpenRigLogic.txt) and
  [`LICENSES/README.md`](../../LICENSES/README.md) (provenance and SHA-256 of each
  text).
- [`crates/super-persona/README.md`](../../crates/super-persona/README.md) and
  `LICENSE`; [`crates/foreplay-persona/LICENSE`](../../crates/foreplay-persona/LICENSE).
  `cargo package --list` now includes `README.md` and `LICENSE` for `super-persona`,
  and `LICENSE` alongside the MHR data license for `foreplay-persona`.
- [`docs/persona/super-persona-release-allowlist.json`](super-persona-release-allowlist.json)
  — initial allowlist: two repository assets (`bust.pfb`,
  `surface-reference.jpg`), the three MHR starter hashes (`e20b0c23…`, `3eb3091e…`,
  `b2bc63db…`), license texts, required files and the known license ids.
- [`scripts/verify_super_persona_release_clearance.py`](../../scripts/verify_super_persona_release_clearance.py)
  — read-only default repository gate and `--bundle PATH`/`--bundle-only` clean-bundle
  gate, with optional JSON output.
- [`scripts/test_verify_super_persona_release_clearance.py`](../../scripts/test_verify_super_persona_release_clearance.py)
  — eight synthetic tests for the gate (no reference data required).
- [`scripts/package-persona-preview.py`](../../scripts/package-persona-preview.py) —
  `--embed-starter` now invokes the allowlist gate before signing; only the explicit
  `--allow-uncleared-starter` flag bypasses it for a local research preview. `--library`
  emits a warning because it bakes a workstation path into `Info.plist`.
- This report and [`super-persona-release-clearance.json`](super-persona-release-clearance.json).

**What the gate does now**

The default repository check validates the allowlist's license ids and digests, checks
the required top-level licence/notice files, checks every workspace crate license field
against `MPL-2.0`/`GPL-3.0-only`, lists Git-tracked and untracked-but-not-ignored files
(no network or file writes), and requires every asset-like file in the Persona asset
roots to have an entry. It rejects reference-like asset filenames and tracked
`port_mounts` components, warns for conditional assets and for a developer-home marker
in Persona source. The `--bundle`/`--bundle-only` check requires every asset-like file
to match an allowlisted SHA-256, rejects reference-like names, requires the MHR license
text beside an MHR starter, and rejects an `Info.plist` `LSEnvironment` that points to
an absolute path or local reference tree. It does not detect reference bytes hidden
inside source/text files or renamed assets, and it does not perform a dependency-license
or complete notice/SBOM audit.

**Run results on the tree at this snapshot**

```text
$ python3 -B scripts/verify_super_persona_release_clearance.py
PASS ... exit 0
required_files_checked: 13; allowlist_entries_checked: 2;
workspace_crates_license_fields_checked: 30;
asset_like_files_in_scope_scanned: 2; candidate_files_listed: 3846
WARNING conditional asset persona-surface-reference: record ImageGen tool/terms/author/date
WARNING developer home path marker in 3 files under persona scope
  (crates/foreplay-persona/tests/mhpkg_mc_tina_reference.rs,
   crates/super-persona/tests/mc_tina_project.rs,
   crates/super-persona/tests/metahuman_examples.rs)

$ python3 -B scripts/test_verify_super_persona_release_clearance.py -v
8 tests OK

$ python3 -B scripts/verify_super_persona_release_clearance.py \
    --bundle-only --bundle "<Persona Studio Motion Preview.app>"
PASS exit 0; 1 asset-like of 6 files; conditional MHR motion-study warning

# Known-bad check: Persona Sandbox Preview.app has reference LSEnvironment paths
exit 1, errors for developer home path and both local reference env values
```

The packager was also checked with a temporary dummy editor: an unknown starter/license
pair was rejected with exit 2 and produced no app; the MHR base starter with its license
was accepted (exit 0) and produced the app. `python3 -B -m py_compile` passed for the
new verifier, its tests and `package-persona-preview.py`.

**Status relative to the P0 list**

- **Done (engineering record):** top-level license scope map and full texts; NOTICE
  attribution for the named components; MHR/tinyNeDO/OpenRigLogic notice preservation;
  initial allowlist; read-only repository and bundle gate; packager gate for embedded
  starters; eight gate tests and recorded run results.
- **Partial at the end of Round 10:** the notice lacked a generated full Rust dependency notice/SBOM (addressed by §7.2); the
  allowlist covers only two repository assets and the three external starter hashes,
  not the whole release; the packager still has the explicit
  `--allow-uncleared-starter` bypass and accepts unvalidated `--starter`/`--library`
  paths; the `PersonaCookedPack` provenance check is unchanged; developer paths remain
  in three Persona test files.
- **Still needs owner/legal decision:** the GPL-3.0-only combined-work wording, header
  and notice text (MPL 2.0 §3.3 route); the product licence decision; image-generation
  terms for `surface-reference.jpg`; written ownership/authorship records for the
  original shorts and motion clips; copyright-holder review of the external dependency
  notices; whether any code was adapted from Humanoit/GroomLab/AnyHair; whether the
  new MHR-derived fixture/distributable scope is accepted.
- **Still open technically:** freeze/commit the untracked Persona crates and docs;
  the dependency/SBOM gap is addressed by §7.2; remove reference paths from preview
  `.app` configurations and rebuild; make cleared MHR/original
  defaults; remove developer paths; finish docs/branding; source-archive/hash/signing
  evidence; G0–G8 acceptance run.

> The dependency/SBOM gap in the two bullets above is addressed by §7.2. The
> remaining partial items there still stand.

### 7.2 Dependency license and SBOM audit (2026-12-20)

**Generated artifacts**

- [`super-persona-release-dependency-licenses.md`](super-persona-release-dependency-licenses.md)
  — readable audit and policy warnings (generated; do not hand edit).
- [`super-persona-release-dependency-audit.json`](super-persona-release-dependency-audit.json)
  — machine-readable scope/licence analysis, flagged packages and inputs.
- [`super-persona-release-sbom.cdx.json`](super-persona-release-sbom.cdx.json) —
  CycloneDX 1.5 SBOM: 626 components, 626 dependency entries, license expressions,
  scope labels, 590 registry SHA-256 package checksums and deterministic serial.
- [`scripts/audit_super_persona_dependency_licenses.py`](../../scripts/audit_super_persona_dependency_licenses.py)
  and [`scripts/test_audit_super_persona_dependency_licenses.py`](../../scripts/test_audit_super_persona_dependency_licenses.py).
- `NOTICE` now points to this audit instead of saying no dependency inventory exists;
  its digest in the asset allowlist was updated.

**Inputs and reproduction**

```sh
cargo metadata --locked --offline --all-features --format-version 1
python3 -B scripts/audit_super_persona_dependency_licenses.py --write
python3 -B scripts/audit_super_persona_dependency_licenses.py --check
python3 -B scripts/test_audit_super_persona_dependency_licenses.py
```

The audit reads the actual `Cargo.lock` and resolved graph. At this snapshot the
lock SHA-256 is `87c7fc71924bc7b747df21eb3b356e1429d0df7fb6267b650178f292c7991c922`;
the lock and cargo-metadata name@version sets both contain 626 packages, with no
mismatch. The generation is deterministic; `--check` verifies the three generated
files byte-for-byte against a fresh metadata run and reported
`dependency audit/SBOM up to date (3 files)`.

**Observed result**

| Scope | Packages | Workspace members | Third-party |
| --- | ---: | ---: | ---: |
| workspace (all resolved) | 626 | 31 | 595 |
| `super-persona` | 250 | 4 | 246 |
| `foreplay-persona` | 212 | 3 | 209 |
| `foreplay-player` | 519 | 24 | 495 |
| `foreplay-editor` | 624 | 30 | 594 |

- **0** packages with missing license fields; **0** unparseable license expressions;
  **0** unknown license IDs/exceptions; **0** workspace crate license fields outside
  `MPL-2.0`/`GPL-3.0-only`; **0** GPL-3.0-only workspace crates reachable from the
  three MPL runtime roots; **0** lock/metadata mismatches.
- The policy grouping treats permissive-style IDs plus MPL-2.0 as preferred choices
  and separately records font/special licences. There are **3 review packages**
  (version rows):
  `self_cell` 1.3.0 — `Apache-2.0 OR GPL-2.0-only` (record Apache-2.0, not the
  GPL-2.0-only option); `r-efi` 5.3.0 and 6.0.0 — `MIT OR Apache-2.0 OR
  LGPL-2.1-or-later` (choose MIT/Apache-2.0); `epaint_default_fonts` 0.36.2 —
  `(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0` (font-notice review; in the
  player/editor scope, not the `super-persona` closure).
- 31 third-party packages carry 5 distinct legacy Cargo slash expressions (for
  example `MIT/Apache-2.0`); the audit normalizes them to `OR` and records the
  original expression in the SBOM properties. They are not unknown IDs.
- Uncommon but recognized IDs in the graph include `Unicode-3.0` (19 packages
  counting an AND expression), `CDLA-Permissive-2.0` (1), `BSL-1.0` (2), `MIT-0` (3),
  `CC0-1.0` (2), `0BSD` (1), `OFL-1.1` and `Ubuntu-font-1.0` (1 each). These remain
  notice-review obligations; the grouping does not resolve them legally.
- `self_cell`'s GPL-2.0-only alternative and `r-efi`'s LGPL alternative are **not
  selected**. The other six `GPL-3.0-only` graph packages are workspace editor/tool
  crates, not third-party runtime dependencies.
- **Test/run results:** the new audit test file passed 10 tests; `--check` passed.
  The asset gate was rerun after these docs/NOTICE changes: **PASS**, exit 0,
  `required_files_checked=13`, `allowlist_entries_checked=2`,
  `workspace_crates_license_fields_checked=31`, `asset_like_files_in_scope_scanned=2`,
  `candidate_files_listed=5398`, with the same 2 warnings (the developer-path warning
  now names 6 files after later commits: `garment_fit.rs`, `g5_3_second_shape.rs`,
  `mhpkg_mc_tina_reference.rs`, `g1_import_probe.rs`, `mc_tina_project.rs` and
  `metahuman_examples.rs`). The three conditional
  allowlist records remain conditional and warn when encountered:
  `persona-surface-reference` (repo entry), `MHR Full Body Starter - Studio Shorts.glb`
  and `MHR Starter - Planted Squat and Reach.glb` (bundle assets). A clean bundle
  scan of `Persona Studio Motion Preview.app` still passed with the motion-study
  conditional warning only. The top-level `Persona Studio.app` now fails the bundle
  gate because its `Info.plist` `LSEnvironment` points at `Persona-Tripo-Cast` (the
  known issue recorded in §3.4); only the motion-preview bundle is a clean-pass
  example at this snapshot. No conditional record was promoted to cleared.

**Still requires owner/legal decision:** whether the recorded permissive branches are
acceptable for the specific release; the GPL/MPL Larger Work notice wording; the
font-licence notice obligations; what to do about unusual IDs such as
`CDLA-Permissive-2.0`; the actual complete notice-text bundle; and all the asset
provenance decisions listed elsewhere. The audit is not a legal opinion and does not
cover file-level copyright, bundled assets inside crates, vendored code or every
crate's LICENSE text.

### 7.3 Round 47 — G6-2 export reference-byte gate (2026-12-21)

[`super-persona-g6-2-byte-provenance-round47.md`](super-persona-g6-2-byte-provenance-round47.md)
records the bounded byte-level answer to the G6-2 gap. Added
`crates/super-persona/src/reference_bytes.rs`, the built-in
`crates/super-persona/data/reference-byte-ledger.json` (2,009 unique SHA-256
digests from 2,522 reference files, 12.9 GB; ledger SHA-256 `0dda6770…`) and
`scripts/build_persona_reference_byte_ledger.py`.

- `export_revision_package` now audits the complete staging directory before the
  rename; `load_revision_package` audits the complete package before acceptance.
  A whole-file match returns `RightsViolation`; the export path removes staging
  and leaves no destination. The manifest records the optional
  `reference_byte_ledger_sha256` and rejects a present mismatch.
- The check is exact SHA-256 + byte-size equality against a fixed snapshot of
  known reference files. It detects byte-identical copies only. Re-encoded,
  derived, cropped or embedded reference content, new unlisted references and
  licence compatibility are **not** covered. A pass is not a legal conclusion,
  not proof of "zero UE-EULA bytes", and round 47 does not claim a G6 pass.
- Tests: `cargo test --locked -q -p super-persona --lib reference_bytes` — 6
  passed, including an opt-in local reference probe against a known hashed file;
  `cargo test --locked -q -p super-persona --test export_package` — 2 passed.
  The ledger builder wrote 2,009 digests and its `--check` passed at the snapshot.
- Rights/SBOM check: the dependency SBOM and audit were regenerated for the
  current 626-package graph (31 workspace crates, 595 third-party; lock SHA-256
  `87c7fc71…`; 590 registry hashes). All hard checks remain zero and the same
  35 flagged packages/review directions remain. The allowlist `NOTICE` digest
  was refreshed to include the foil-core notice added in a later commit that had
  left the gate failing; the asset gate now passes with 13 required files,
  31 license fields and 2 warnings (developer-path markers now in 6 files).

### P0 — must be true before a public GPL-3.0-only binary

- [ ] **Freeze the commit.** OPEN. Add the untracked `crates/foreplay-persona`,
      `crates/super-persona` and `docs/persona` with a reviewed file list; build from a
      clean checkout/`git archive`, never from a working tree with `port_mounts`.
- [ ] **Decide and record the license model.** Recommended: product/application
      `GPL-3.0-only`; runtime crates and `super-persona` stay MPL-2.0. If the crate
      itself must be GPL, first remove the `foreplay-player → super-persona` dependency
      (see §2.2) and update the docs. Do not change existing MPL runtime crates.
- [ ] **Add license texts and notices.** Root GPLv3 text and product `LICENSE`;
      MPL-2.0 text (including Matsynth and other MPL deps); MHR LICENSE-MHR.txt with a
      NOTICE/modification statement; MIT notice for OpenRigLogic if any oracle/probe
      code is distributed; `TINY_NEDO_NOTICE.txt` if in the bundle; third-party
      notice/SBOM generated from the release `Cargo.lock`. Add README/license text to
      the `super-persona` crate itself.
      **Round 10: PARTIAL — top-level `LICENSE`, `NOTICE`, the four license texts,
      README + LICENSE in `super-persona` and MPL LICENSE in `foreplay-persona` exist;
      the generated dependency license audit + CycloneDX SBOM now exist (§7.2).
      Still missing: the complete per-crate notice-text bundle assembled from that
      inventory.**
- [x] **Run and record a real dependency audit** (`cargo-deny`/`cargo-about` or
      equivalent) on all targets/features for the release lockfile; resolve dual
      license options (choose Apache-2.0 for `self_cell`, permissive for `r-efi`); fail
      on unknown or GPL-only external licenses in MPL crates.
      **DONE (engineering record) — §7.2: 626-package all-features metadata audit + SBOM
      (595 third-party), 0 missing/unparseable/unknown, 0 GPL workspace crates in MPL
      runtime roots; `self_cell`, `r-efi`, `epaint_default_fonts` flagged for review.
      This closes the mechanical audit, not the owner/legal decision on its flags.**
- [ ] **Create the asset allowlist/manifest** with path, SHA-256, author, origin,
      license id, allowed uses, modification notes and consent/likeness record where
      applicable. Initial entries: MHR bust + license; surface-reference.jpg; the
      chosen MHR full-body starter + license; Matsynth/changed files; optional owned
      skin maps. Everything else is deny-by-default.
      **Round 10: PARTIAL — initial manifest exists at
      `docs/persona/super-persona-release-allowlist.json` with two repository assets
      and three external starter hashes; it is not yet a complete release manifest.**
- [ ] **Remove reference assets from every release/build input.** Confirm the clean
      bundle has no `port_mounts/`, no `/Users/xmacbookm5/Projects/persona` content,
      no raw `.mhpkg` or reference DCC/GLB/DNA/PNG arrays, and no MC Tina/Halloween/
      MHC/skotukeda/Humanoit/Tripo/Eliza filenames or bytes. Scan the bundle and
      installed app resources, not just source.
      **Round 10: the new read-only gate can check this (`--bundle`); no clean release
      bundle has yet been produced and checked end-to-end. OPEN.**
- [ ] **Make the default library original/allowed.** MHR starters, original faces,
      original skin generated by the approved pipeline, original grooms/clothes; no
      reference packs or boards in the library or docs thumbnails.
      **OPEN — default-library replacement is not done.**
- [ ] **Use only cleared studies as fixtures.** After the manifest/ownership records,
      reuse the MHR full-body starter (`e20b0c23…`), studio shorts (`3eb3091e…`) and
      MHR Motion Study (`b2bc63db…`) as native fixtures; do not use Andreas, Blink,
      Recipe, Rigged Cast, MC Tina - Persona, Humanoit/Tripo or the whole
      `mhr-muscular-study` as fixtures (see §3.3). Add MHR notices/modification
      statements and the shorts/motion authorship record.
      **OPEN — records still needed; the allowlist currently marks the shorts/motion
      starter hashes conditional.**
- [ ] **Sanitize preview apps and DMGs.** `LSEnvironment` in the top-level Studio,
      Studio Preview, Sandbox Preview, Materials Preview and Foreplay Sandbox apps
      points into the local reference tree; rebuild with cleared libraries or no
      library path. `preview/Persona Studio.app` and
      `preview/Persona Integration Preview.app` still set
      `FOREPLAY_PERSONA_LIBRARY` to `Persona-Tripo-Cast` even though their embedded
      `Starter.glb` (`3eb3091e…`) is allowed. The two DMGs contain only MHR-derived
      starters and no reference-library env, but still need the asset manifest and
      notices before use.
      **Round 10: PARTIAL — the gate now rejects a reference `LSEnvironment` path;
      the previews have not been rebuilt/sanitized.**
- [ ] **Packager hardening.** Replace the “any GLB + any license” path with a digest
      allowlist; set the MHR starter as the only default; record the provenance
      receipt; package no ignored directories. Test a clean install with the
      workstation reference folders unavailable.
      **Round 10: PARTIAL — `--embed-starter` now runs the allowlist bundle gate
      before signing; `--allow-uncleared-starter` remains an explicit local-only bypass
      and `--starter`/`--library` local paths are not blocked.**
- [ ] **Strengthen gates.** Add a test that walks the release bundle and rejects
      non-allowlisted asset hashes/names; add license checks for external dependency
      graphs and vendored notices. Do not rely on the self-declared
      `verify_zero_ue_eula_provenance` claims; at minimum recompute hashes against
      recorded provenance and extend the blocklist (MC Tina, Halloween, Fab,
      Humanoit, groom/texture/array names) while keeping token checks only as a
      backstop.
      **Round 10: PARTIAL — new repository/bundle gate and eight tests exist
      (§7.1); the external dependency license audit exists now (§7.2), but a
      vendored-notice check and a content-level
      `PersonaCookedPack` fix remain open.**
- [ ] **Remove developer paths** from tests/examples (two `mc_tina.mhpkg` fallbacks
      and the `.gemini` example path). Keep reference tests skipped when fixtures are
      absent; a clean checkout must not fetch them.
      **OPEN — the new gate warns about the three remaining developer-home files.**
- [ ] **Docs/branding.** Keep factual provenance sections but strip product branding
      references per the branding workstream. Do not copy `port_mounts` board images
      into tracked docs; mark them as local-only or remove the embeds. Keep research
      docs and release docs separated. Recheck that no docs link to downloaded
      binaries or local reference paths as if they were release assets.
      **OPEN — branding workstream; not changed this round.**
- [ ] **Source and install compliance.** Publish corresponding source for the GPL
      product (the exact release commit plus build scripts) and the MPL-covered
      source (including modified Matsynth files). Include install/uninstall
      instructions and a clear “no warranty” section as required. Sign/checksum
      artifacts; attach SBOM and license report.
      **Round 10: PARTIAL — license texts, notices and a generated CycloneDX SBOM
      exist (§7.1–7.2); the corresponding-source archive, checksums/signing and the
      full notice-text bundle are still open.**
- [ ] **Record a G0–G8-style acceptance run on a named build**, including
      `verify_workspace_mpl_gpl_license_boundary` (after strengthening it), clean
      checkout build, no-reference-asset package scan, and an end-to-end published
      character from the native MHR starter. Do not claim “MetaHuman parity” or
      “perfect” in release copy without the corresponding tests and scope.
      **OPEN — no G0–G8 acceptance run is recorded for this round.**

### P1 — do next

- [ ] Finish the Matsynth skin work packages; commit seed/recipe and manifests;
      remove reliance on the 128 MB ignored bake.
- [ ] Build original groom/garment starter packs; re-run reference-only studies and
      replace any derived examples/screenshots with original + MHR captures.
- [ ] Audit `hair_groom.rs` algorithm attributions against GroomLab/AnyHair/Humanoit
      and add any required Apache/MIT notices.
- [ ] Reconcile `foreplay-super-persona` vs `super-persona` naming and the stale
      `super-persona.md` claims; update gap-audit rows.
- [ ] Add an asset-record schema (or reuse the existing provenance ledger) to the
      authoring UI so users and CI can see “cleared / user-supplied reference / not
      redistributable” for every input.

---

## 8. Risks and open questions

- **MPL/GPL mechanics:** MPL 2.0 and GPLv3 can be combined via the Larger Work route,
  but the notice/header/source wording and “Incompatible With Secondary Licenses”
  status need legal review. Our files use `SPDX-License-Identifier: MPL-2.0`; no
  Exhibit-B-style restriction was found in the inspected sources, but this was not an
  exhaustive audit. Do not treat this report as a compatibility opinion.
- **No single release authority yet:** the untracked crate/docs state and concurrent
  work mean the license fields, descriptions and files can change. Re-snapshot before
  publishing.
- **Self-asserted provenance:** claims in `PersonaCookedPack`, READMEs and docs are
  not proof. The missing provenance records for the original “ImageGen” surface sheet
  and studio shorts are concrete examples. A hash-only record does not prove rights;
  it proves the reviewed bytes.
- **Unresolved algorithm attribution:** `hair_groom.rs` and the render hair code
  mention named upstream algorithms/projects; some Humanoit components are Apache-2.0
  with NOTICE obligations. Until the code is diffed/compared with those upstreams,
  “original” is unverified. Do the same for any future SSS/skin algorithm
  implementation.
- **Reference data is one careless copy away:** the ignored `port_mounts` tree holds
  over 1 GB of MC Tina-derived texture arrays, groom/cloth arrays, boards, DNA and
  look JSON; `/Users/xmacbookm5/Projects/persona` holds Humanoit/Tripo/MC Tina assets.
  Ignore rules are not a distribution policy. The self-asserted cook-pack gate and
  path-based packager cannot stop a misuse.
- **Non-persona product assets** (neural cloth weights, fonts, templates, other
  runtimes) still need the same audit before the GPL release; this report only
  details Persona.
- **AI-generated content terms:** the original ImageGen sheet and any future Matsynth
  presets from generated images need the generating provider's terms recorded. Avoid
  unverified reuse of reference-derived parameters.
- **Trademark:** vendor names are factual compatibility/provenance references only.
  The branding workstream must remove them from product names, UI, marketing and
  default file names; not every historical research document needs to be censored,
  but product-facing material must not imply endorsement or origin.
- **What is a “release” here?** If only the editor (already GPL) is shipped and the
  runtime crates are separate, the analysis is simpler. If a complete Super Persona
  application with the GPL editor + MPL runtime is distributed, the combined-work
  analysis and corresponding-source/notice bundle above apply.

---

## 9. Evidence index

**Local code / manifests**

- [`AGENTS.md`](../../AGENTS.md) — §1 licensing boundary; §3 two-track rule.
- [`LICENSE`](../../LICENSE), [`NOTICE`](../../NOTICE),
  [`LICENSES/README.md`](../../LICENSES/README.md) and the four license texts in
  `LICENSES/` — added in Round 10; provenance and hashes are in the README.
- [`docs/persona/super-persona-release-allowlist.json`](super-persona-release-allowlist.json) —
  initial asset/licence allowlist.
- [`scripts/verify_super_persona_release_clearance.py`](../../scripts/verify_super_persona_release_clearance.py)
  and [`scripts/test_verify_super_persona_release_clearance.py`](../../scripts/test_verify_super_persona_release_clearance.py)
  — repository/bundle gate and its eight synthetic tests.
- [`docs/persona/super-persona-release-dependency-licenses.md`](super-persona-release-dependency-licenses.md),
  [`super-persona-release-dependency-audit.json`](super-persona-release-dependency-audit.json)
  and [`super-persona-release-sbom.cdx.json`](super-persona-release-sbom.cdx.json) —
  generated dependency-license audit / CycloneDX 1.5 SBOM for the 626-package
  all-features locked graph; generator
  [`scripts/audit_super_persona_dependency_licenses.py`](../../scripts/audit_super_persona_dependency_licenses.py)
  and its 10-test suite.
- [`super-persona-g6-2-byte-provenance-round47.md`](super-persona-g6-2-byte-provenance-round47.md),
  [`crates/super-persona/data/reference-byte-ledger.json`](../../crates/super-persona/data/reference-byte-ledger.json),
  [`crates/super-persona/src/reference_bytes.rs`](../../crates/super-persona/src/reference_bytes.rs)
  and [`scripts/build_persona_reference_byte_ledger.py`](../../scripts/build_persona_reference_byte_ledger.py)
  — exact-reference-byte deny ledger and export-package gate evidence (round 47).
- [`Cargo.toml`](../../Cargo.toml) — workspace members and `matsynth` git pin.
- [`crates/foreplay-persona/Cargo.toml`](../../crates/foreplay-persona/Cargo.toml),
  [`crates/super-persona/Cargo.toml`](../../crates/super-persona/Cargo.toml),
  [`crates/foreplay-player/Cargo.toml`](../../crates/foreplay-player/Cargo.toml).
- [`crates/foreplay-persona/src/skin_microdetail.rs`](../../crates/foreplay-persona/src/skin_microdetail.rs),
  [`examples/bake_skin_pores.rs`](../../crates/foreplay-persona/examples/bake_skin_pores.rs),
  [`src/face_library.rs`](../../crates/foreplay-persona/src/face_library.rs).
- [`crates/foreplay-assets/src/persona_pack.rs`](../../crates/foreplay-assets/src/persona_pack.rs) —
  `verify_zero_ue_eula_provenance` implementation.
- [`crates/foreplay-verifier/src/wave5_suites.rs`](../../crates/foreplay-verifier/src/wave5_suites.rs) —
  workspace license-boundary audit.
- [`scripts/package-persona-preview.py`](../../scripts/package-persona-preview.py) —
  embed-starter flow.
- [`crates/foreplay-persona/data/mhr-face/README.md`](../../crates/foreplay-persona/data/mhr-face/README.md),
  `LICENSE-MHR.txt`, `bust.pfb`.
- [`crates/foreplay-render/data/persona/README.md`](../../crates/foreplay-render/data/persona/README.md)
  and `surface-reference.jpg`.
- `crates/foreplay-render/src/persona_portrait.rs` — `include_bytes!` of the surface sheet.

**Persona documentation**

- [`super-persona.md`](super-persona.md) §7 (licensing/source rights), §1.3 (two build
  tracks), and user-added scope.
- [`super-persona-gap-audit.md`](super-persona-gap-audit.md) — verified/partial/missing
  capability and external-data boundary.
- [`mhpkg-mc-tina.md`](mhpkg-mc-tina.md), [`halloween-reference.md`](halloween-reference.md),
  [`mhpkg-texture-findings.md`](mhpkg-texture-findings.md),
  [`mhpkg-material-contract.md`](mhpkg-material-contract.md),
  [`mhpkg-groom-cpp-findings.md`](mhpkg-groom-cpp-findings.md),
  [`mhpkg-groom-outfit-findings.md`](mhpkg-groom-outfit-findings.md),
  [`mhpkg-cloth-cpp-findings.md`](mhpkg-cloth-cpp-findings.md),
  [`mhpkg-visual-board.md`](mhpkg-visual-board.md),
  [`mhpkg-ue-reference.md`](mhpkg-ue-reference.md) — local reference studies (do not
  redistribute their referenced bytes).
- [`mhr-native-starter.md`](mhr-native-starter.md), [`mhr-studio-shorts.md`](mhr-studio-shorts.md),
  [`mhr-motion-studies.md`](mhr-motion-studies.md),
  [`metahuman-example-suite.md`](metahuman-example-suite.md),
  [`face-library.md`](face-library.md), [`overhaul.md`](overhaul.md),
  [`humanoit-project-intake.md`](humanoit-project-intake.md),
  [`player-control-takes.md`](player-control-takes.md),
  [`super-persona-adoption.md`](super-persona-adoption.md),
  [`release-evidence.md`](release-evidence.md).

**External references used for the license check (2026-12-20)**

- MHR v1.2.2: <https://github.com/facebookresearch/MHR/releases/tag/v1.2.2> and raw
  `README.md`/`LICENSE` (Apache-2.0 confirmation).
- Humanoit `LICENSES.md` at pinned
  `29ef3b4d429ff6211194d36fe369158e784d0e1c`:
  <https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/LICENSES.md>
  (MIT scope; asset exclusions; component notices).
- Mozilla MPL 2.0 FAQ (MPL §3.3 Larger Work with (L)GPL):
  <https://www.mozilla.org/en-US/MPL/2.0/FAQ/>. The MPL license text itself:
  <https://www.mozilla.org/en-US/MPL/2.0/>.
- Matsynth repository README/Cargo.toml and `docs/METHOD.md` in the pinned Cargo
  checkout. Poly Haven scans used for its presets are credited CC0 in that README.

**Observed counts for the asset inventory (for reproducibility)**

- `port_mounts/persona-mc-tina-*` + `persona-reference-thumbnails`: ~1.1 GB; the
  `persona-mc-tina-texture-pixels/` alone is ~689 MB in 97 PNGs.
- `du -sh /Users/xmacbookm5/Projects/rustgames/fab`: 3.0 GB; four `.mhpkg` packages,
  one texture zip and one blend.
- `du -sh /Users/xmacbookm5/Projects/persona/{humanoit,metahuman,Persona-Tripo-Cast,tribo}`:
  198 MB, 113 MB, 417 MB and 2.3 GB respectively (all local reference stores; sizes
  grew on 2026-12-20 as the MC Tina - Persona studies were added).
- New study folders: `Andreas Native Head Study` 12 MB, `Persona-Blink-Study` 10 MB,
  `Persona-Recipe-Study` 11 MB, `Persona-Native-Starter` 30 MB, `preview` 441 MB;
  top-level `.app` bundles are 98–118 MB each.
- `git status --short` at snapshot: `?? crates/foreplay-persona/`, `?? crates/super-persona/`,
  `?? docs/persona/`; `git ls-files` returns 0 files for those paths.
- `git check-ignore -v port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna`:
  `.gitignore:10:/port_mounts/`.
- Embedded asset `sha256` values: bust `ede2fb0d...` (matches its README), surface
  sheet `c64ba441...` (matches its README), external MHR starter `e20b0c23...` (equals
  the `Starter.glb` embedded in the top-level `Persona Studio.app`). Preview starters:
  `3eb3091e...` (Studio Shorts) in `preview/Persona Studio.app`,
  `preview/Persona Integration Preview.app` and the `Persona Studio Offline Preview.dmg`;
  `b2bc63db...` (MHR Motion Study) in `preview/Persona Studio Motion Preview.app` and
  its DMG. All bundled `LICENSE.txt` copies hash `cfc7749b...`, byte-identical to
  `Persona-Native-Starter/LICENSE-MHR.txt`.
