# City Sample evidence

The assembled Mac Fab project for **CitySample_5.9** matched **149,283 files and 110,499,536,778 bytes** on 14 December 2026. Both report verifiers passed. [Source review](source-review.md) connects the installed C++ and configuration to the existing Rust systems. The [Harbor Corridor replay](../../../templates/lantern-crossing/README.md#harbor-corridor) exercises the two-junction traffic case without any downloaded content.

The local launcher manifest for [City Sample](https://www.fab.com/listings/4898e707-7855-404b-af0e-a505ee690e68) identifies build `5.9.0-61469031+++UE5+Release-5.9-Mac` and 105,117 download chunks. Counts and hashes here refer to this assembled library copy. The [earlier project deployment](../rewrite-source-audit/inventory.md) had the same file and package counts but 110,499,536,805 bytes, 27 more than Fab. Matching each placement by size does not establish identical file contents. The SHA-256 below applies only to Fab.

## What was measured

| Report | Verified result | Limits |
| --- | --- | --- |
| [Quick inventory](inventory.json) | 147,931 assets and 439 maps. The quick parser classified 8,688 ordinary packages with zero unreadable files. It prefiltered 24,880 heavy packages and excluded 114,303 external actors and 60 external objects from class inference. | Scans eligible project and plugin Content trees. Asset classes are inferred from package metadata. |
| [Deep inventory](deep_inventory.json) | All 148,370 package tables verified with zero scan errors. Header lengths total 1,365,606,912 bytes. Also inspected 615 code files, 25 configuration files, 27 descriptors and 22 dylibs. | Checks declared lengths, table counts, names and selected object references with a 32 MiB header limit. Bulk, cache, media and other file types receive inventory counts here. |
| [Byte coverage and dependencies](coverage.json) | Hashed all 149,283 placed files, including bulk data. Resolved 1,085,496 directed local package edges. There were 5,213 engine-mount references and 23,040 other unresolved package references. | Resolution uses observed package imports and local project or plugin mounts. References can lead outside the installation. Soft references, runtime loads and graph execution are outside this metric. |
| [Semantic summary](deep_uasset_scrape.json) | 303 headers and 645 classified public or Blueprint-exposed reflected signatures, including 638 with Blueprint exposure. Among parsed packages, 628 had K2 node exports. The deep table scan found 14,495 such exports, 81 PCG graphs and 2,736 PCG node exports. | Header analysis is lexical. Export containment cannot establish Blueprint pin wiring, execution order or behavior. |
| [Native inspection](native_inspection.json) | 22 placement paths, 19 distinct payload hashes, 60,746,632 bytes and 43 Mach-O slices. All 22 include arm64 and 21 also include x86_64. | Static inspection. Selected-slice symbol observations can omit stripped or hidden names. The installation includes tool libraries as well as editor modules. |

The full file-tree SHA-256 is `441a44f2b2aca30354ce1eee695755c313781d57ec9fc0de806ed723ffaf978c`. The dylib subtree SHA-256 is `4348f5a0beb6c742d263cf54501909f0654335f9aeee9b60db87f8d746b62320`. The coverage tool orders UTF-8 relative paths by byte value and hashes each length-prefixed path, byte count and raw leaf SHA-256 under the `foreplay.ue_tree_sha256/1` domain. These are local baselines. The launcher placement record provides paths and sizes only.

### Interpreting subsystem coverage

The direct column counts packages with a matching script module or imported type. World Partition also includes external-package layout evidence. Reachability includes the direct packages and follows local imports transitively, deduplicating each traversal. Categories overlap.

| Marker | Direct packages | Reachable packages |
| --- | ---: | ---: |
| MassTraffic | 59 | 3,396 |
| Crowd | 22 | 2,122 |
| PCG | 259 | 3,244 |
| WorldPartition | 114,375 | 121,867 |
| RuleProcessor | 0 | 0 |

The more specific `MassCrowd` marker occurs in 12 directly evidenced packages. ZoneGraph occurs in 25 and CitySample in 246. These finer categories have no separate reachability traversal.

**RuleProcessor is installed.** Its plugin declares `PointCloud` and `PointCloudEditor` modules. The package classifier searches for the literal marker `RuleProcessor` and finds no matching imported module or type. Two ordinary packages contain the marker in their name tables, and 71 headers match by path or code. Neither observation proves that a particular map runs a rule. Similarly, `CitySamplePCG` contains example content and uses engine PCG modules. A folder match is weaker evidence than a script import.

## What survives offline

The [procedural study](procedural-evidence.md) traces the separation of layout, point attributes, facade assembly and instancing. The [Rust implementation](source-review.md#incremental-district-generation) can rebuild original streets from authored Foreplay scenes without the sample or Houdini.

| Evidence | Independently checkable scope |
| --- | --- |
| [Source and ZIP index](code-index.json) | 729 indexed text files including two ZIP scripts, 318,934 lines. The 745 distinct archive entries include 201 directory entries and represent 920,838,701 uncompressed bytes. The original pass checked CRC and computed member SHA-256. The building metadata includes 28 definitions, 216 levels, 2,243 module entries and 1,923 dressing anchors. |
| [Procedural index](procedural-index.json) | All 40 relevant member paths match the procedural record set, covering nine HDA libraries, two scenes and 29 Ogawa point caches. The 19 main caches account for 1,078,370 records and 139 attribute columns. Ten samples add 114,432 records and 64 columns, with possible overlap. Array lengths were checked against ID counts. |
| Project networks | Eight project libraries expose 51 stored graphs with 11,653 typed nodes, 494 typed parameter declarations and 11,309 direct local connections. Of 13,181 input records, 574 were empty, 1,232 indirect and 66 unresolved. Two scenes added 48 typed nodes and 34 direct local connections. A typed connection need not be active during generation. |
| Utility library | 310 graphs among 317 Labs definitions. Seven definitions had no compressed network. 7,203 of 7,356 parameter declarations had both a name and type. 245 input records remain unresolved. A tool's presence does not prove use in a project graph. |

The [supplementary workflow pass](toolchain.json) followed 935 routing dots in the project libraries. Of the 1,232 indirect inputs above, 970 resolved to local operators through dots, eight to subnet ports through dots and 247 directly to subnet ports. Seven indirect inputs remain unresolved, bringing the total to 73 including the earlier 66. Both scenes together resolved their seven indirect inputs. The separate Labs library has 273 unresolved inputs after tracing its dots. These additions refine the original counts without increasing the number of input records. The pass also classified the five export helper roles and dispatcher of the legacy freeway Python tool after omitting five print statements for syntax analysis. No helper ran.

The [package archive](port-archive.json), [property index](property-index.json) and [behavior index](behavior-index.json) describe separate UE evidence. The [point probe](point-probe.json) exercised two smaller selections. Its rows should not be added to the Alembic counts. The retained technical indexes cannot replay an artist's operator network, regenerate the original city or establish rendered fidelity.

## Verify existing evidence

Run from the Foreplay repository root. The first command reads only the four archived reports. It invokes the deep verifier and checks totals, package categories, source and graph evidence, dependency accounting and the trusted tree field. It cannot detect a later change on disk. Only the coverage report records a complete content digest.

```sh
d=docs/ports/city-sample
python3 -B scripts/verify_ue_city_reports.py \
  "$d/inventory.json" "$d/deep_inventory.json" \
  "$d/coverage.json" "$d/deep_uasset_scrape.json" \
  --expected-files 149283 --expected-bytes 110499536778 \
  --expected-sha256 441a44f2b2aca30354ce1eee695755c313781d57ec9fc0de806ed723ffaf978c
```

### Offline procedural verification

The verifiers compare aggregate receipts and SHA-256 against the private SQLite and JSON indexes. The extra check independently compares member sets. These commands never reopen the installation and cannot recalculate CRCs from absent payloads. The synthetic tests work without private indexes.

```sh
python3 -B scripts/ue_city_code_index.py --verify
python3 -B scripts/ue_city_procedural.py --verify
python3 -B scripts/ue_toolchain.py city-sample --verify
python3 -B - <<'PY'
import json, sqlite3
from pathlib import Path
p = Path("port_mounts/port-archives/city-sample-5.9/code")
data = json.loads((p / "procedural.json").read_bytes())
db = sqlite3.connect(f"file:{p}/reference.sqlite3?mode=ro&immutable=1", uri=True)
for group, kind, count in [("libraries","houdini_asset",9), ("scenes","houdini_scene",2), ("clouds","point_cache",29)]:
    members = {r[0] for r in db.execute("SELECT path FROM members WHERE kind=?", (kind,))}
    assert len(members) == count and members == set(data[group])
print("40 of 40 procedural members matched")
PY
python3 -B scripts/test_ue_city_code_index.py
python3 -B scripts/test_ue_city_procedural.py
python3 -B scripts/ue_toolchain_tests.py
```

### Optional native recheck

This check requires the local Mac placement. It reopens only placement metadata and dylibs in the project, plus the archived reports. It checks every listed path exactly once, verifies each size against placement and each file digest against both native and deep records, and recomputes the coverage category digest. It compares the universal architecture table to the inner Mach-O headers, the selected slice's command, segment and dependency counts to the REA inspection, and each slice's linked image count to the deep scan. The latter includes the library's own install name. It does not rerun REA or inspect executable instructions.

```sh
egl="$HOME/Library/Application Support/com.epicgames.eglv2"
python3 -B scripts/verify_ue_city_native.py "$egl/FabLibrary/City Sample-4898e707" \
  --placements "$egl/fab/placements.jsonl" --reports docs/ports/city-sample
```

The three repeated payloads are `libUbaDetours`, `libUbaHost` and `liboo2core` in the arm64 and x64 automation runtime directories. Each path has its own evidence entry. The Perforce native helper is the sole arm64-only file. The other 15 libraries correspond to editor module manifest entries.

## Repeat a full scan

Wait for completed assembly and a confirmed launcher placement. For a fresh check, write to a new directory outside the project. This rereads the entire installation. Existing outputs are preserved. Apple `lipo`, `nm` and `otool` are needed for the deep native pass.

```sh
set -e
egl="$HOME/Library/Application Support/com.epicgames.eglv2"
root="$egl/FabLibrary/City Sample-4898e707"
out=$(mktemp -d)
for pair in inventory:inventory deep:deep_inventory coverage:coverage semantics:deep_uasset_scrape
do
  python3 -B "scripts/ue_city_${pair%:*}.py" "$root" \
    --placements "$egl/fab/placements.jsonl" \
    --expected-files 149283 --expected-bytes 110499536778 \
    -o "$out/${pair#*:}.json"
done
python3 -B scripts/verify_ue_city_reports.py \
  "$out/inventory.json" "$out/deep_inventory.json" \
  "$out/coverage.json" "$out/deep_uasset_scrape.json" \
  --expected-files 149283 --expected-bytes 110499536778 \
  --expected-sha256 441a44f2b2aca30354ce1eee695755c313781d57ec9fc0de806ed723ffaf978c
```

The four scans do not regenerate the independent REA evidence. Keep any failed output for diagnosis. A deep scan with errors can leave a partial JSON file and exit 1. Its `failures_by_file_id` keys group failures and its entries use the first 20 hex digits of SHA-256 of the POSIX relative path. The separate map identifiers hash case-folded relative paths without extensions. Associations based on external directories do not measure runtime cell residency.

### Evidence boundaries

- The deep schema distinguishes imported script modules, name-table matches and paths. Typed exports track selected resolved types. Source analysis counts reflection macros after masking comments and string contents. Descriptor counts include two files requiring relaxed JSON handling.
- The `foreplay.ue_deep_scrape/semantic-1` schema stores aggregate objects under `assets` and `cpp_source`. Signature shapes group owner role, result family and arity. Exact access can depend on preprocessing. Feature pairs indicate co-occurrence. Tag candidates and configured tags contribute counts without retaining their values.
- The native archive retains relative library names, evidence identifiers and aggregate observations. The reports omit source and Blueprint bodies, asset payloads, raw symbols, materials and serialized property defaults. They cannot reconstruct the project. No editor session, packaged gameplay run or performance comparison follows from these checks.

### Synthetic regression suite

```sh
python3 -B -m unittest discover -s scripts -p 'test_ue_city*.py'
```

The suite covers package parsing, placement mismatches, changed bytes, malformed metadata, dependency cycles, report consistency and native slice accounting. It runs on temporary synthetic fixtures without opening installed projects.

### Earlier comparison fixture

The Mac Electric Dreams deployment provided a separate test project. All 23,461 placed files matched the recorded path and size, totaling 60,472,322,963 bytes. All 23,388 package tables passed the checks, including 20,727 external actors, 77 external objects and 163 maps. The report counted 18 PCG graphs and 1,939 node exports. Four universal libraries had both arm64 and x86_64 slices. The main library's arm64 linked image count of 28 also matched REA Mach-O inspection `ev_54ed52a81de4bfa84cb9bebae59fb2d5f1a43931f24188c2e7758600f12d9821`. The resulting JSON occupied 26,123 bytes. The index grows with the number of maps, PCG graphs, libraries and diagnostic entries. Most packages contribute only to aggregate counts. These numbers describe the test project only.
