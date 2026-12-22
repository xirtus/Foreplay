# Quest and gameplay data study

The [property receipt](property-index.json) covers 13,656 local editor packages.
The [quest receipt](quest-evidence.json) checks 26 specific connections in the
player quest manager. Its graph contains 6,960 typed pins and 2,754 paired
connections. Each retained output references an input that points back to the
same owning node and pin GUID.

## Observed behavior and Foreplay policy

| Editor evidence | [Foreplay implementation](../../../crates/foreplay-core/src/gameplay_query.rs) |
| --- | --- |
| A successful actor tag component lookup enables the update. Its quantity defaults to one. | Callers supply an actor pulse after successful lookup. |
| A successful inventory lookup combines two tag inputs and passes the stack amount. | An item pulse carries primary and additional tags. A matching objective counts the amount once even when both inputs match. |
| The target predicate has exact matching disabled. Two objective kinds branch to an additional exact source comparison. | Objectives accept descendant target tags. The caller opts into the exact source requirement. |
| Ability use, learning and traversal callbacks lead to an objective update. A counter adds the incoming amount to its existing value. | Repeated events remain distinct. Local policy caps progress at the goal and checks the current route before incrementing. |

The runtime takes original, caller-defined tags. It has no dependency on editor
archives or project-specific identifiers. The harbor fixture exercises event
selection, stack counts, duplicate matches, missing tags, closed stages and
overflow. This is a local rules implementation. Network authority, replication,
stage progression and full graph execution remain outside this study.

The merged config declarations contain 2,207 names, or 2,542 with implicit
parents. Fifteen of 17 redirects resolve. The receipt fingerprints both missing
destinations. They may be supplied by other runtime modules. The Rust registry
rejects unresolved destinations, conflicts and cycles.

## Scope and recovery

The initial generic decoder reported 1,820,410 failed name reads. The largest
groups were 1,795,250 cinematic control rig fields, 7,384 animation sequencer
fields and 5,633 collision body fields. Native structures had been interpreted
as property lists. The updated decoder reads typed boxes, Slate vectors,
pin declarations and delegate references. It recovered 29,548 properties,
including 5,633 valid body element boxes, 1,329 built instance bounds and
9,330 graph pin type declarations. The 3,916 delegate properties contain 3,040
bound references. These describe possible callbacks. They do not establish
which callbacks fired in a playthrough. All 25,813 table properties in 654 rows
decoded. Bounds alone cannot reproduce a mesh or its exact collision geometry.

Of 1,854,232 opaque property records, 1,805,855 are explicitly excluded curve
properties. The other 48,377 include unsupported native encodings, omitted code
and malformed or over-budget values. Counts apply to traversed properties
within tagged exports. Other native bytes and art bodies are excluded.

Control rig sections contain 596,346 excluded channel properties each for
translation, rotation and scale, plus 6,212 other excluded curve properties.
These counts describe fields, not distinct characters, bones or animation
keys. For original rigs, separate the three transform tracks, leave constant
channels at bind values and normalize quaternion rotations before composing
local joint transforms. This is a design recommendation. No cinematic keys,
curve samples, executable scripts or character assets are needed for it.

## Offline verification

Run from the repository root with the ignored research vault available.
The first two checks use the private archive without opening the source project.
The synthetic tests need no project or archive.

```sh
python3 -B scripts/ue_city_properties.py --key hyper-gamedev-suite --verify
python3 -B scripts/ue_hyper_quest.py --verify
python3 -B scripts/test_ue_city_properties.py
```
