# Mounted gameplay identity, audit 81–84

[The verifier](../../../scripts/ue_hyper_tags.py) checks editor pin links, project configuration, archived table rows, the mounted world, and icon references. The [receipt](tag-mapper.json) stores counts and hashes. The optional 128 KiB `tag-mapper.json` with actual names, row keys, labels and identifiers stays in the private mount.

* **81 · Gameplay tags.** The current placement has 74 declarations in the main settings file and 2,136 across 53 tag files. Three repeated declarations leave 2,207 distinct names. The existing [Registry](../../../crates/foreplay-core/src/gameplay_query.rs) resolves 2,542 names including implicit parents. Of 17 redirects (six main and eleven additional), 15 have registered targets. The two missing destinations stay unavailable. Matching folds ASCII case and respects internal spaces and dot boundaries. Redirects affect exact aliases. They do not rewrite arbitrary subtrees.
* **82 · Tag mapper.** The showcase game state supplies generator order. The extractor follows the actual `Generate Tag Map` pins, including index zero of the inventory tag container and the composite state-effect table. Ten in-scope generators inspect 552 rows. One missing key and 154 rows outside the safe subset leave 397 records under 261 distinct keys. The empty farming table remains empty. One other generator is outside scope. The source lookup returns a table and row. This adaptation also links 228 available labels and 184 mounted inventory icons. It never infers a missing icon or imports new art.
* **83 · Generic helpers.** The [core adapter](../../../crates/foreplay-core/src/tag_mapper.rs) mirrors the strict squared-distance comparison and final root in `BFL_Generic.Get Closest Actor From Array`. Deterministic IR order breaks ties. Two rows of `DT_Playable_Maps` resolve through the existing map loader and annotate matching level nodes. Broader game-instance, save and generic Blueprint behavior is outside this pass.
* **84 · Actor identifier.** The observed `AC_Actor_Identifier` contains an identity tag and affiliation sets. `BFL_Actor_Identifier.Get Relationship Status Between Actors` first tests shared or explicitly friendly membership, then opposing membership, using exact tags. Direction matters. The adapter uses the showcase controller and eight explicit placed overrides, four in the core area and four in the affiliation area. Missing components stay unclassified. It does not infer every class default or reproduce the engine's missing-component fallback. Persistence identity is separate. The source contains 10,445 distinct actor GUIDs, and a streamed actor can occur several times. A serializable `ActorPath` additionally records the root level and the sequence of instance GUIDs. Existing saves retain their original format.

## Runtime

[Project::mount](../../../crates/foreplay-player/src/hyper.rs) validates the sidecar against the source property digest. Older mounts can omit it. A malformed present sidecar fails loading. The [mounted adapter](../../../crates/foreplay-player/src/hyper/tags.rs) adds `gameplay_tag` to matched pickup IR nodes (256 of 394 source placements), `playable_map` to classified levels and `actor_identity` or `own_affiliations` where available. Raw actor tags remain separate.

Use `project.tags()?.lookup(tag, None)` in an Option-returning UI helper for automatic lookup. The first matching parent category wins, followed by an exact row lookup. Initialization order is the deterministic Foreplay policy for overlapping categories. Engine map iteration order was not replayed. Use `lookup(tag, Some(category))` for a specific table. This matters for the 98 keys used by multiple tables, including recipe records keyed by an inventory tag. Use `project.nearest_identity(&world, position, tag)` to locate a streamed actor by identity or membership, including descendants. Use `world.resolve_actor(&hit.path)` to find it after a new instantiation.

## Verification

Run from the repository root with the existing private property, quest, scene and widget archives. Use `--write --root "$FOREPLAY_HYPER_ROOT"` once to compare the installed configuration and generate the sidecar. The normal verifier runs from the archives alone.

```sh
python3 -B scripts/ue_hyper_tags.py --verify
cargo test --release --locked --offline -j2 -p foreplay-core --lib -- tag_mapper:: gameplay_query::
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
cargo test --release --locked --offline -j2 -p foreplay-player --lib -- --include-ignored hyper::tags:: hyper::tests:: hyper_play::navigation::field::
```
