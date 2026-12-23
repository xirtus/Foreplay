# Continuum / Tessera cook artifact seed v1 — Wave I P-03

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave I **P-03**
(Cook artifact seed) · **Status:** **SEED-SCOPE PASS — 19/19 unit tests** + CLI evidence in
[receipt.json](receipt.json).

This lands the first immutable cooked-artifact manifest and content-addressed cache seed for
`ContinuumRecipe` and `TesseraGeometryRecipe` in `foreplay-export`. It is the P-03 **artifact
contract seed**: format version, source digest, compiler identity/version, settings hash, payload
digest/size, units, stable content address, write/read roundtrip, duplicate and old-revision
behaviour, per-asset last-good pointer, and source/compiler/settings invalidation. There is **no
editor, Tessera, Continuum, player or render integration**.

Authorities: [closure board](../continuum-tessera-closure-board.md) · [completion report P-03
gate](../continuum-tessera-rea-completion-report.md) · [IR Continuum recipe](../../../crates/foreplay-ir/src/continuum_recipe.rs) ·
[IR Tessera recipe](../../../crates/foreplay-ir/src/tessera_recipe.rs) ·
[machine receipt](receipt.json).

## What landed

| file | change |
|---|---|
| [crates/foreplay-export/src/cook_artifact.rs](../../../crates/foreplay-export/src/cook_artifact.rs) | new module: digest/content-address types, `CookManifest`, `CookSettings`/`CookConfig`, payload envelope, seed cookers for both IR recipes, `CookArtifactCache`, 19 unit tests (no production consumer) |
| [crates/foreplay-export/src/lib.rs](../../../crates/foreplay-export/src/lib.rs) | one additive line: `pub mod cook_artifact;` |
| [crates/foreplay-export/examples/cook_artifact.rs](../../../crates/foreplay-export/examples/cook_artifact.rs) | CLI example: `canonical`, `cook`, `show`, `last-good` |
| [continuum.rain.v1.json](continuum.rain.v1.json) / [tessera.beech_budget.v1.json](tessera.beech_budget.v1.json) | checked-in canonical fixtures (`canonical` output) used for the receipt |
| [docs/design/continuum-cook-artifact-v1/receipt.json](receipt.json) | hashes, invalidation rows, cache outcomes, test command |

No other file was edited. The recipe validation itself stays owned by `foreplay-ir`; the seed
cooker calls the recipe's existing `validate()`/`to_json()` and records its `asset_id`,
`source_revision`, units, owner and capabilities without redefining them.

## Artifact contract

### `CookManifest` — schema `foreplay.cook-manifest/v1`, `format_version = 1`

| field | meaning |
|---|---|
| `schema`, `format_version` | `foreplay.cook-manifest/v1`, `1` |
| `kind` | `continuum_recipe` or `tessera_geometry_recipe` |
| `asset_id` | recipe `asset_id` (stable identity, not a path) |
| `source_schema` | `foreplay.ir.continuum-recipe/v1` or `foreplay.ir.tessera-geometry-recipe/v1` |
| `source_revision` | authored revision label carried from the recipe |
| `source_digest` | SHA-256 of the canonical validated source recipe JSON (`to_json()` bytes) |
| `compiler_id`, `compiler_version` | identity + version of the seed canonicalizer, e.g. `foreplay.continuum.recipe-canonicalizer` `1.0.0` |
| `settings_hash` | SHA-256 of the compact canonical `CookSettings` JSON |
| `payload_schema` | `foreplay.cook-payload/v1` |
| `payload_digest`, `payload_bytes` | SHA-256 and exact length of the payload bytes |
| `units` | `continuum_meters_seconds` (`m,s`) or `tessera_meters_pixels` (`m,px`) |
| `content_address` | SHA-256 over the address preimage below |

`source_digest` is computed over `ContinuumRecipe::to_json()` / `TesseraGeometryRecipe::to_json()`
bytes (pretty JSON, no trailing newline). Parsing an equivalent document with different
whitespace or key order and calling `to_json()` again yields the same digest and address; the
checked-in fixture files include a trailing newline for readability and hash to the same canonical
bytes after that newline is stripped.

### Content address

`content_address = sha256(compact_JSON(CookAddressPreimage))` with fields, in declaration order:

```
schema, format_version, kind, asset_id, source_schema, source_revision,
source_digest, compiler_id, compiler_version, settings_hash,
payload_schema, payload_digest, payload_bytes, units
```

`CookManifest::address_preimage_bytes()` returns the exact preimage bytes and
`CookManifest::computed_address()` recomputes the address. The preimage contains no timestamp,
host, path, cache location or creation order. `CookArtifactCache::load` re-checks the stored key
against the recomputed address, the payload digest and size, and the payload envelope against the
manifest before returning an artifact.

### Settings and invalidation

```rust
CookSettings { format_version: 1, detail: Full | Summary }
CookConfig { kind, compiler_id, compiler_version, settings }
```

* `Full` embeds the validated recipe document in the payload (`"recipe"`).
* `Summary` embeds only a derived compact plan (`"summary"`, e.g. Continuum particle count/trail
  capacity/capability keys; Tessera source triangle counts/cluster-build/LOD/VRAM budgets), no
  recipe. Default is `Full`.
* Default `settings_hash` is `sha256:c11dcb71…`; the `Summary` settings hash is
  `sha256:34a3fadf…` (full values in the receipt).
* `CookConfig::with_compiler_version(..)` / `with_settings(..)` exist for invalidation evidence
  and compiler bumps. `CookConfig::validate` rejects a compiler id that is not the seed compiler
  for the kind, an empty compiler version and unsupported settings versions.

Invalidation rules (all covered by tests and CLI rows below):

| change | source_digest | settings_hash | payload_digest | content_address |
|---|---|---|---|---|
| source recipe (seed 1337 → 1338) | changes | same | changes | **changes** |
| compiler version (1.0.0 → 1.0.1) | same | same | changes (version is in the payload) | **changes** |
| settings (`full` → `summary`) | same | changes | changes | **changes** |

Because a new address is a cache miss, a stale revision can never be served for changed inputs.
The old address remains present and loadable.

### Seed compilers

`foreplay.continuum.recipe-canonicalizer` `1.0.0` and `foreplay.tessera.recipe-canonicalizer`
`1.0.0` validate the recipe, serialize the canonical source, build a `CookPayloadEnvelope`
(`foreplay.cook-payload/v1`) that repeats the manifest's semantic digest fields and settings,
and hash the payload. These are **recipe canonicalizers**, not the Tessera cluster/visbuf encoder
or the Continuum GPU particle program: payloads are canonical JSON, not cluster or particle
bytecode.

## Content-addressed cache

`CookArtifactCache::open(root)` stores nothing until a write. Layout under the caller-supplied
root (tests use a per-test temp dir removed on drop):

```
<root>/blobs/sha256/<payload-digest-hex>      payload bytes
<root>/manifests/sha256/<address-hex>.json    CookManifest
<root>/refs/<kind>/<asset-hash>.json          LastGoodRef for one (kind, asset_id)
```

`asset-hash = sha256("foreplay.cook-last-good/v1\0<kind>\0<asset_id>")`; the asset id is never a
path segment. Paths are exposed by `payload_path`, `manifest_path`, `last_good_path`.

| API | behaviour |
|---|---|
| `cook_continuum_recipe(&ContinuumRecipe, &CookConfig)` / `cook_tessera_recipe(..)` | validate + cook; validation failure returns `InvalidRecipe` and no address is produced |
| `CookArtifactCache::store(&CookedArtifact)` | verify first; write payload blob then manifest via same-dir temp file + `sync_all` + atomic rename; return `Inserted` or `Duplicate` |
| `load(&ContentAddress)` | missing → `NotFound`; otherwise re-verify manifest address, payload digest/size, envelope/manifest agreement |
| `publish(&CookedArtifact)` | verify, store, then atomically write the per-asset last-good pointer; returns `PublishReport { store, previous_last_good, last_good }` |
| `last_good(kind, asset_id)` / `load_last_good(..)` | read the pointer / load + provenance-check the artifact (`source_digest` + `source_revision` must match the manifest) |
| `store` conflict | existing bytes at a key differ → `CacheConflict`, nothing overwritten |
| failure | failed cook, failed verification, or conflicting bytes write nothing and leave the previous last-good pointer untouched |
| duplicate | identical manifest+payload → `Duplicate`, no rewrite; duplicate publish keeps last-good (`previous_last_good == last_good`) |
| old revision | never deleted or rewritten; an older address remains loadable after newer publishes and after a failed new cook |

The last-good pointer is per `(kind, asset_id)`. Publishing an older known artifact re-points
last-good at it while newer entries stay in the cache. The pointer is a single slot (no history
list) and the cache has no garbage collection, locking or signature layer; see limits.

## Evidence

### Canonical fixtures (default `Full` settings, compiler `1.0.0`)

| fixture | source_digest | payload_digest | bytes | content_address |
|---|---|---|---|---|
| `continuum.effect.rain.v1` | `sha256:7d2a4535c7e256ba0632d668fc2689c3d6322dabe986f7e4a466a22f3ea95ec3` | `sha256:a94e2c55fde78c12e90f91fddaf36167049730049520d31ccb2cf0a455ba33c9` | 1769 | `sha256:e678dd4ab4c71286af76c1aa6084fe72c0b807fecc83efa22d94436cf1f0e32e` |
| `tessera.geometry.beech_budget.v1` | `sha256:86734caa5860a4f0016fbc5347764a6deeb9000a9a4301c62db5ff9b094ecf9d` | `sha256:8aa6eae6b2590ea1e4cd045251d3f3c68544a75f567b293f4ce41df661f3fad6` | 1490 | `sha256:c476f59d1ad789f0b34e0019076996e0c5ac83667f7b041e666a001de992bd30` |

Both default settings rows share `settings_hash`
`sha256:c11dcb7161143d8683eb9a88172d82645ac04a58114d6e533e3a92134a01c316`. The golden unit test
`golden_default_fixture_hashes_match_the_receipt` asserts these values.

### Invalidation rows captured via the CLI

| scenario | source_digest | settings_hash | payload_digest | bytes | content_address |
|---|---|---|---|---|---|
| Continuum seed `1337 → 1338` | `sha256:1989f9c4…` | unchanged | `sha256:1603893f…` | 1769 | `sha256:7540e1a6f064da4f858ed0ffffeaffb8ec27e08d50da44aafddacf940eab4313` |
| Continuum compiler `1.0.0 → 1.0.1` | unchanged | unchanged | `sha256:55729b5a…` | 1769 | `sha256:abeb1806ba2ee395a5d5d86417be9ae38471164fcf66d271630488875580f66c` |
| Continuum settings `full → summary` | unchanged | `sha256:34a3fadf…` | `sha256:2cc1a2a9…` | 900 | `sha256:1aac08343b7427b91aff08c1da7faafb670d75f7496ddd1cfab991a63568d0ae` |
| Tessera settings `full → summary` | unchanged | `sha256:34a3fadf…` | `sha256:e4ce4696…` | 1232 | `sha256:7c84e6071d6b75ed6d6f67f6e9a867762c440f822203b088977c6b7e4f90fe45` |

Full digests are in [receipt.json](receipt.json). Re-running the same cook is a `Duplicate` and
does not change the address.

### Cache / duplicate / failure transcript (CLI, temp cache)

1. First Continuum cook → `inserted`, last-good = `e678dd4a…`; immediate repeat → `duplicate`,
   same address, `previous_last_good == last_good`.
2. Source change → `inserted` `7540e1a6…`, last-good advances (old address stays readable);
   compiler bump → `abeb1806…`; settings summary → `1aac0834…`.
3. Invalid recipe (`particle_count = 0`) → CLI exit 2 with
   `invalid ContinuumRecipe source recipe: … must be in 1..=1000000`; last-good before/after both
   `sha256:1aac0834…` → unchanged.
4. `show` of the original `e678dd4a…` address after all invalidations → `verified: true`,
   `compiler_version: 1.0.0`, `detail: full`, `recipe_present: true`.
5. Cache after the run: 14 files (6 blobs, 6 manifests, 2 per-kind last-good refs); address path
   names are digest hex only.

The unit test `failed_cook_or_tampered_artifact_keeps_previous_last_good` adds the tampered-payload case:
a payload whose bytes no longer match its manifest fails `PayloadDigestMismatch` before any cache
write, and last-good plus the old artifact survive.

### Tests and CLI

```bash
CARGO_TARGET_DIR=/tmp/foreplay-cook-artifact-target \
  cargo test -p foreplay-export --lib cook_artifact::tests
# => 19 passed; 0 failed; 72 filtered out

CARGO_TARGET_DIR=/tmp/foreplay-cook-artifact-target \
  cargo build -p foreplay-export --example cook_artifact

BIN=/tmp/foreplay-cook-artifact-target/debug/examples/cook_artifact
$BIN canonical continuum > rain.json
$BIN canonical tessera > beech.json
$BIN cook continuum --recipe rain.json --cache cache
$BIN cook tessera --recipe beech.json --cache cache
$BIN cook continuum --recipe rain.json --cache cache            # duplicate
$BIN cook continuum --recipe rain.json --cache cache --detail summary
$BIN cook continuum --recipe rain.json --cache cache --compiler-version 1.0.1
$BIN show cache sha256:e678dd4ab4c71286af76c1aa6084fe72c0b807fecc83efa22d94436cf1f0e32e
$BIN last-good cache continuum continuum.effect.rain.v1
```

The 19 tests cover: all manifest gate fields for both kinds; source-digest stability across JSON
formatting; source/compiler-version/settings invalidation; settings/config fail-closed validation;
invalid-recipe rejection; content-addressed store/load roundtrip across reopen; duplicate and
conflicting-bytes handling; last-good advance and per-kind/per-asset isolation; old revision
retention; failed-cook/tampered-artifact retention; manifest/payload/envelope tampering detection;
and the golden fixture hashes.

## Limits — not claimed

* **Seed only.** This satisfies the P-03 artifact/cache contract seed at proof scope. It is not a
  production cook pipeline and does not close P-03's P0 row on its own: no editor/harness RPC, no
  catalog binding, no Tessera cluster/visbuf bits, no Continuum particle bytecode, no GPU upload
  or render evidence, no measured performance claims.
* **Payload is canonical JSON.** The envelope/manifest format is versioned v1; it is not a stable
  binary ABI for GPU consumption. A real compiler would keep the same manifest/address/cache
  contract and supply its own payload bytes and compiler id/version.
* **Content address is identity, not trust.** There is no signature, author identity or
  authenticity check; immutability is enforced by fail-closed conflict detection and atomic
  replacement, not by OS read-only permissions or an append-only filesystem.
* **Concurrency/durability are per-file only.** No cross-process lock; last-good is last-writer
  wins. Blob is written before manifest (atomic rename each), so a crash can leave an orphan blob
  or leave last-good at the old revision after a successful store — the old revision is never
  lost. No garbage collection: old revisions accumulate indefinitely.
* **One settings knob in v1** (`detail: full | summary`); the settings document is versioned so
  future compiler settings can be added without changing the manifest schema.
* **Canonicalization depends on IR `to_json()`.** The source digest is over that serde_json
  rendering (pretty JSON, float formatting); a change to canonicalization requires a format
  version bump. The source `source_revision` string is only a label; the digest is authoritative.
* **Fixtures exercised:** canonical `ContinuumRecipe::rain()` and
  `TesseraGeometryRecipe::beech_budget()`. Other validated recipes of either kind take the same
  path by construction but are not separately receipted here.
