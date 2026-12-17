# Offline coverage by parser

[Depth receipt](depth.json) reconciles five restored projects with their private metadata mounts. It also checks eleven earlier indices including Electric Dreams and Fluid Flux, which are excluded from these totals. Across 189,298 files and 154,804,390,801 bytes, the index verified package tables for 186,231 files. The other files enter the package index by digest. Some receive a separate pass for code, configuration or Mach-O metadata.

| Project | Packages | Tagged exports | Deliberately skipped | Unsupported | Packages with any unsupported export | Local imports | Unresolved imports |
|---|---:|---:|---:|---:|---:|---:|---:|
| City |148,370|2,394,013|28,059|23,489|21,576|1,085,496|23,040|
| Hyper |13,656|343,087|12,363|0|0|42,301|4,985|
| Lyra |8,690|159,400|2,810|5,367|2,300|27,517|6,087|
| Voyager |7,941|294,231|13,610|6|5|25,369|3,870|
| Moore |7,574|301,704|13,336|2,665|1,989|16,434|4,670|

**Reading the counts.** Each file contributes its size once to each of the separate by-extension and by-group breakdowns. Export serialization lengths are a separate measure. A tagged record may contain opaque properties or an unread native tail. The status breakdown after legacy recovery separates intentionally omitted art and objects without script data from budget or export limits, invalid boundaries, name indices, GUIDs and undecodable tags. Registry, descriptor and initial pin failures remain visible alongside supplemental recovery. Engine imports have their own bucket. Unresolved imports may refer to external plugins or content outside the mount.

**Graph checks.** K2 execution pins, data pins and mixed pairs are counted separately. Topology collapses parallel edges and measures reachability from explicit entries only. Cycle counts are per package. Hyper has 107,690 node tables, 40,147 execution links, 77,610 data links and 123 mixed links. Moore has 66,644 tables after the text decoder update. City has 13,001 recovered tables across 14,496 recognized node exports. The current classifier reports one additional node compared with the original index. A missing pin table, macro expansion, event binding, latent operation or native call can change apparent reachability. These are static observations.

Lyra has 39 local behavior tree child links with matching parent references. Voyager has 273 confirmed links and four without matching parents. Moore has 390 confirmed and six without matching parents. Environment query counts use explicit generator, option and test references. State tree exports count presence only. PCG settings references classify transitions with an explicit bucket for external or absent settings. City has 83 PCG graph exports and 5,284 distinct local node pairs, Electric Dreams 18 and 2,326. Neither graph is evaluated here.

**Boundaries.** The local receipts retain identifiers, technical properties, graph references, digests and structural evidence. Package archives report zero raw asset bytes. Art reconstruction, native executable behavior and complete script semantics remain unverified. Native counts reconcile file and slice reports. Surface and motion checks compare input identities where available. These comparisons do not independently decode those payloads. Source code and build tools were never executed by this audit. A separate source archive, if present, is outside these counts.

## Reproduce

From the workspace root with the private mounts available, run the following.

```sh
python3 -B -W error scripts/ue_depth_audit_tests.py
python3 -B scripts/ue_depth_audit.py --verify
```

For a new mount, run `python3 -B scripts/ue_depth_audit.py --derive <key>` once per project with packages. Derivation checks property stream and supplement hashes and joins paths and export counts to the verified SQLite index. It creates a private gzip summary by file ID. A changed property identity selects a versioned file. Use `--publish` once for a fresh report. Verification reopens the local indices, checks private derivatives against receipts, recomputes public totals from the private summaries and compares the full published bytes. No installation is required.
