# Which rewrite sources need restoring?

The [measured inventory](inventory.md) covers the named UE projects, packs and plugins behind the port studies, the UE 5.9 engine studies, and 15 game or archive references on 14 December 2026. [Machine-readable receipt](inventory.json). No launcher, download or asset import was involved.

**Current Rust fixtures and catalog tests do not require a blanket download.** The archive work answers a different question. Can we revisit every installed file, hash it and inspect every package table? A prior semantic scrape, an IR scene or an entry in the launcher cannot answer that alone. This audit measures availability, not passing gameplay tests, behavioral equivalence or redistribution rights.

Later assembly of [Voyager](../voyager-fps/traversal/README.md) supersedes its original status. Historical figures below remain tied to the initial snapshot.

## Recovery order for a City-depth research archive

1. **Use existing copies first.** City Sample, Electric Dreams Env and Fluid Flux match all project placement paths and sizes. Electric’s previous selection had 527 paths out of 23,388 packages. Flux had 615 of 863. [City’s separate receipt](../city-sample/README.md) uses the Fab cache copy, which is 27 bytes smaller than the project placement. Both matched their own manifests. Keep variants distinct.
2. **Highest-value absent originals.** Restore Lyra and Action RPG for modular abilities, plus GOAP NPC separately for its plugin. Hyper, Moore’s and Voyager supply the three [catalog compiler](../../../scripts/compile_scraped_catalogs.py) inputs if new extraction is required. Prioritize River Generator for procedural environments and Ultimate Character for animation, where the old scrape reports a parse error. These eight placements total 43,815 files and 55,087,952,743 installed bytes. A backup of the correct build also works.
3. **Then retrieve specific subsystems as needed.** The other 12 absent manifest-backed products total 9,539 files and 19,349,342,264 installed bytes. They include the two standalone City packs, jRPG, Modern RPG, Caves, Survival and six Wave 8 packs. Only 9 of 1,405 Vehicle files and 1 of 1,434 Crowd files even have a basename and length candidate in the installed City project. That test permits collisions and cannot establish identity. For exact pack coverage restore both standalone packs.
4. **Ocean content needs a separate provenance check.** Against [the historical counts](../myproject-ocean-and-plugins/01_ocean_audit.md), the two surviving staging trees have 457 of 460 and 229 of 232 assets, with none of the expected 3 and 5 maps. No matching placement manifest was found. Find original backups or licensed installs for both before claiming complete coverage. The other two monster packs are absent from both checked locations. No download size is inferred.
5. **Seven plugin source trees are usable now.** All manifest-listed source, resources, descriptors and content are present for Athena, World Director, Stamina, NPC Eyes, CrowdSim, Advanced Flock and MAUT. The 725 missing files are under Binaries or Intermediate. Restore the original builds only for exact installation receipts or binary studies. A fresh compilation would not establish a byte match.

The 20 absent manifest-backed products sum to **74,437,295,007 installed bytes**. This excludes the unmanifested ocean recovery and missing generated plugin artifacts, and does not predict network transfer or temporary disk requirements.

## Reproduction and scope

Run from the repository root. The offline check uses the receipt and committed catalogs. A local refresh reads known project roots and creates a new snapshot beneath `snapshots/`. It skips staging directories, refuses reused names and leaves this original inventory and all archive indices untouched. Run it after assembly.

```sh
python3 -B scripts/audit_port_sources.py --check
python3 -B -m unittest discover -s scripts -p test_audit_port_sources.py
python3 -B scripts/audit_port_sources.py --refresh after-restore-01
python3 -B scripts/audit_port_sources.py --check after-restore-01
```

The allowlist follows [PLAN Phase 23](../../../PLAN.md), [the game matrix](../j3games-flagships/01_feature_audit.md), templates, plugin audits, [the scrape reader](../../../scripts/ue_deep_uasset_scrape.py) and [the local mount list](../../../scripts/mount_coastal_models.py). Every committed legacy scrape is mapped. For the shared MyProject scrape, the count is filtered to the corresponding content or plugin prefix. The engine rows aggregate stock source, shader and plugin trees, excluding third-party and generated folders. No assumption is made about undistributed engine implementation files. Game counters exclude common dependencies, builds and VCS directories. Lluvia Negra overlaps RainGame. Cybercity is a companion reference, not a reconstruction of the deployed Dystopia build. Private source-material archives and unrelated home directories are outside scope.

The [scanner](../../../scripts/audit_port_sources.py) uses the launcher placements log, including historical removed cache entries, known Unreal Projects folders and the NarExport staging project. It skips symlinks and flags skipped paths. Size matches require every manifest path and byte count. Additional files are counted separately. Metadata only means a recorded placement with no observed regular files. Unavailable means no such placement or files were seen. Neither status rules out backups or custom installation locations. No account IDs, absolute user paths, package bodies or source text are in these receipts.

For deeper analysis, give [the archive tool](../../../scripts/ue_port_archive.py) an assembled project root, individual plugin root or direct child of Content. Keep its database under the ignored `port_mounts/port-archives/<key>/reference` directory. Only the receipt belongs in [indices](indices). For a complete matching placement use the placements check. For a partial tree record its narrower scope and preserve the inventory discrepancy. Replay the index with `--verify` before relying on it. A successful hash does not prove package tables, serialized graph wiring or executable behavior were parsed.

## Deep technique checks

The [aggregate technique receipt](techniques.json) covers all eleven non-City live roots in [indices](indices), including both partial ocean trees. **25,336 available files, 63,109,272,874 bytes, 25,131 complete package table sets**. The [extractor](../../../scripts/ue_rewrite_inventory.py) verifies each private SQLite database digest and each selected code and graph package digest before inspection. It keeps direct package imports separate from name candidates. Dependency reachability allows cycles. An import from a material does not prove that a particular shader branch executes. No visual asset, code body or named private graph is published.

- **Electric Dreams** has 18 PCG graphs with 1,939 node exports and 15,369 pins. 15,079 pins have a node as their export owner. [The property reader](../../../scripts/ue_city_properties.py) resolved all 2,385 edge exports by checking both endpoints, opposite pin directions, both node arrays and reciprocal edge membership. For nodes with an owned settings object, 61 wires connect attribute noise to density filtering, 30 connect density filtering to point transforms and 32 connect transforms to static mesh spawning. Counting unique node paths removes parallel edges. 21 noise → density → transform paths are present, three reaching a mesh spawner directly. These measurements motivate noise-modulated density before transforms in [the Rust PCG graph](../../../crates/foreplay-core/src/pcg_graph.rs). The [patch adapter](../../../crates/foreplay-core/src/biome_patch.rs) applies density selection, parent-first footprint pruning and exclusion masks to [original coastal plants](../../../crates/foreplay-player/src/showcase_biome.rs). These stages do not implement every PCG node.
- **Fluid Flux** has 115 materials and 250 material functions. Material packages directly import 227 distinct function packages. There are 982 material function call exports and 113 2D render-target exports. The CPU [surface water bake](../../../crates/foreplay-core/src/surface_water.rs) shares a single spatial field across tire and ripple sampling. The drainage approach follows the local RainGame `pavement.js` and `waterfield.js` design references. No exact Flux solver or render-target scheduling is inferred from export counts.
- **Ocean staging** has 74 animation sequences and 15 animation Blueprints in the animal set. The 16 spline component exports, 16 blend space player exports and 25 modify-bone exports support pursuing spline-constrained traversal with pose offsets. The separate surviving monster tree has 141 animation sequences and five skeletal meshes. No inference about missing maps or actual movement timing is made.
- **Plugins and Electric Dreams source** together account for 160 code files, 21,671 lines, 640 property annotations and 221 function annotations. Lexical markers exclude comments and literals. CrowdSim has three files with spline markers, Director has four with instancing and three with navigation, NPC Eyes has one with spatial queries, Flock has two with instancing. These suggest testing separate route simulation, visibility checks and instanced presentation. This is static API evidence, not a measured scheduler.

**Limits.** The detailed property pass targets PCGGraph, Blueprint, AnimBlueprint and WidgetBlueprint primary classes. All 338 selections yielded object records, including 45 legacy selections recovered by the updated reader. All 19,938 observed K2 exports yielded pin tables. The reader reported zero pin errors and 21,091 reciprocal Blueprint links, including 11,820 in Flux. Missing or opaque records remain unknown. Header verification and successful file hashes are independent of this partial property decoding.

Use Python 3.14+ with standard-library Zstandard. The first two commands require only the checkout. The last replays the local data without writing. Use `--write` only when refreshing the aggregate receipt.

```sh
python3 -B scripts/ue_rewrite_inventory.py --check
python3 -B -m unittest discover -s scripts -p test_ue_rewrite_inventory.py
python3 -B scripts/ue_rewrite_inventory.py
```
