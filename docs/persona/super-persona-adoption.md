# Super Persona appearance integration

The Super Persona work supplies verified appearance and rig inputs for the shared Persona tools. The Tina diagnostics prove what those inputs contain. Persona's detailed source inspector already uses Foreplay's Hero Strand pass with card-derived guides and GPU followers. The regular sandbox and portable Player currently display imported hair meshes as textured triangles.

## Reuse now

| Input | Verified behavior | Ordinary Persona path |
| --- | --- | --- |
| Official Creator head and body export | The authored Tina pair uses DNA 2.5 and 2.8, with 27 aligned shared joints. The 92-vertex neck boundary matches to under 0.002 mm at rest and during the neck check. | Import the authored pair or its rigged GLB derivative. Keep the raw Fab dependency preview labeled independently. |
| Skin overrides | Actual Tina head and body albedo maps render on the authored geometry and preserve its skins, pose clips and editable face controls. The package's baked body SRMF belongs to an Alina dependency. | Bind the head and body maps through `persona-materials.json`. Treat `Tex/Body/2` as the verified chest normal role when the native material can apply that regional blend. |
| Groom strands | The full C++ export passed independent verification for 281,867 strands across three styles. MessyWavy has 67,290 render strands and 715 guides. Its authored scalp transfer verified all 68,005 roots against Tina's animated mesh. | Use the existing close-up strand renderer and the shared card baker. Editor and Player still need portable groom playback. |
| Garments | The cloth extractor verified six LOD collections, 60,196 render vertices, and the original UV, tangent, section and bone arrays. | Use the authored render mesh and weights once it is bound to the intended body. Keep the simulation topology where the file supplies it. |

[Native MetaHuman preview](metahuman-native-preview.md) · [Groom attributes and bindings](mhpkg-groom-attrs-round8.md) · [Cloth C++ findings](mhpkg-cloth-cpp-findings.md) · [Material contract](mhpkg-material-contract.md)

## Shared groom workflow

1. Export the selected style with source curve order, guide IDs, sample positions, radii, and colors. Store attachment triangles and barycentric weights. The verified `.pgbind` carries source IDs, target triangles and source rest offsets for all MessyWavy roots. In the sampled neck clip, 67,964 of 68,005 roots moved over 1 mm and all returned to their exact rest positions. [Scalp transfer verification](../trajectories/notes/2026-12-20T21-04-52Z_persona_tina_groom_root_transfer.md)
2. Carry the attachment geometry receipt and guide IDs in the Persona character revision. Polymour already checks the source, revision, and root identity before accepting a constrained guide edit. Use the same identity for a baked Houdini guide take and regenerate affected follower data after an accepted edit.
3. Share the existing Hero Strand pass for selected close-ups. Use the existing card baker to cook distant tiers from the same guides. Preserve the source point radii and colors through cooking, and retain the packed geometry on the GPU across frames.
4. Match the source and Persona cameras on the actual authored character. Compare the hairline, temple and shoulder coverage at rest and in a head turn. Measure frame time, memory and silhouette error for strands and cards before choosing gameplay tiers. A real groom-head bind and a good diagnostic image establish different parts of this check.

[Guide exchange](polymour-sculpt-exchange.md) · [Tina reference and comparison renders](mhpkg-visual-board.md)

## Measured card bake

`StrandToCardBaker::bake_cards_with_budget` assigns more card segments to curved guides under a fixed budget. It retains each guide's root, tip and lock ID, with the original arc-length texture coordinates at retained points. Existing callers keep their existing bake behavior.

At 4,096 quads, the opt-in baker reduced 95th-percentile guide centerline error from 13.868 to 3.816 mm on MessyWavy and from 17.866 to 9.070 mm on the held-out HighPonytail. The optimized CPU cook took 0.658 ms and 1.250 ms respectively in the local fixture. The HighPonytail median rose from 2.836 to 3.273 mm, even as its largest errors decreased. These are guide geometry and offline cook measurements. Frame performance and hair coverage still require renderer checks.

For crowd tiers with fewer cards than guide IDs, cluster representative guides before baking. The budgeted baker rejects requests that cannot retain every supplied lock.

## Standalone Persona Hair

The public source preview packages the guide and card tools, GPU Hero Strand renderer, and portable triangle-frame scalp attachment as a standalone Rust crate. It ships two original procedural styles, Long Waves and Close Curls. The demo builds its display bust and 24,576 strands for each style from Rust. On Apple M5 Metal, a fresh run reproduced both published gallery PNGs byte for byte. The Tina character and her local groom captures remain comparison fixtures. [Persona Hair 0.1.0 Preview](https://github.com/xirtus/hair/releases/tag/v0.1.0)

The local gallery adds an original Coiled Bun with adjustable height and size, alongside wave length and curl radius controls for the existing styles. The same fiber controls adjust strand width, pigment and highlight roughness across all three. Native Metal renders verify high and low bun placement, a warmer bun material, shorter waves and wider curls. Changing each shape preserved the exact scalp roots in the generator test. The standalone renders use the original display bust. Character fitting and native Studio controls have separate acceptance checks.

An isolated Tina study fits the original high and low buns to the calibrated LOD0 scalp and publishes each as a local portable character document. Both point to the byte-identical authored wardrobe source and carry separate groom attachments. All 24,576 roots followed the existing neck animation and returned exactly to their starting positions. The high and low shapes reopen independently in Studio and Player. Generating those shapes uses the gallery controls. Live groom controls inside Studio remain open.

The audited Humanoit catalog contains one downloadable hairstyle, Shadow Blonde · Layered Waves. The editor can also display hairstyles saved or recently used in its browser workspace. A name visible in that library does not establish that the style is distributed with Humanoit. [Pinned Humanoit catalog](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/services/content-catalog.mjs#L48-L57) · [User library rows](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/hair-studio/library.js#L176-L197)

The local Persona studies open Shadow Blonde on Petite, the original sculpted scalp crop on the MHR Wizard character, and the authored MessyWavy groom on Tina. These are character-bound sources. An interchangeable hairstyle library in Persona still needs reusable presets, scalp fitting across identities and an editor picker.

The public CI passed CPU and library tests and compiled the studio example on Linux, macOS, and Windows. Actual GPU rendering was verified separately on Metal. [Release CI](https://github.com/xirtus/hair/actions/runs/50682332927)

The preview implements fiber shading and capsule projection for generated followers. Persona Studio reads authored strand bindings from a portable character document. Foreplay's world viewport and Player still need strand drawing and a measured interactive budget. Full-resolution Tina renders and card-bake timing establish separate limits for those paths. [Tina groom pose and timings](metahuman-deepseek-adoption.md)
