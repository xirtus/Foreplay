# Kotor Bay geography

The Kotor region uses a metre-scale WGS84 local projection centered at 42.45° N, 18.725° E. X increases west, Z increases north, and Y is elevation. The source coverage includes Vrmac, Tivat, Kotor, and the inner bay's opposite shore. The grid snaps over the requested bounds of 42.39–42.51° N and 18.64–18.81° E.

- `region.json` contains the connected road and footway geometries, building rings and selected OSM tags, shoreline, mapped fortification lines and piers, ferry geometries and named places. Points are two-element arrays `[x,z]` quantized to 0.1 m. The quantization controls storage precision. Survey accuracy varies by source feature. Road widths and lane counts are numbers when OSM has parseable tags. A bridge or tunnel has its OSM structure, layer and access flags where mapped. Those tags give vertical ordering constraints. Decks, clearances and portals still need measured heights.
- `elevation.i16` contains integer metres from Copernicus GLO-30. `water.u8` is aligned with it, with 1 for mapped water and 0 for land. Both grids run X ascending within rows and Z ascending across rows. The terrain is a 30 m surface model that may include vegetation and buildings. Shoreline structure, curb height, drainage and interior floors need higher-resolution or surveyed sources. The water mask gives no bathymetry.
- Building outlines follow the mapped exterior and mapped interior rings. Height and levels are present only where recorded. Building outlines indicate the mapped presence and layout of structures. Use photos, surveys and authorized imagery to model accurate façades. Use measured entrances or verify frontage snapping before choosing a landmark spawn. The grade, road width, restrictions and signs still need local verification.
- The source timestamps and SHA-256 digests are recorded in `region.json`. Geographic features come from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) via [Geofabrik Montenegro](https://download.geofabrik.de/europe/montenegro.html). The regional derivative database `region.json` and its OSM-derived `water.u8` are distributed under the [Open Data Commons Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The source feature geometries are provided separately from the game code and content. Keep this attribution accessible in the game and in any distributed copy of these databases.
- Elevation source notice for `elevation.i16`: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. [Copernicus GLO-30 licence](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf) · [AWS public dataset](https://registry.opendata.aws/copernicus-dem/).
- Montenegro's [20 cm national orthophoto announcement](https://www.gov.me/clanak/novi-ortofoto-crne-gore-dostupan-na-geoportalu) documents public viewing. Confirm download and derivative-game rights for the exact survey edition before ingesting it. This cook uses the PBF and DEM sources above. Keep the supplied Google screenshot as a route visualization reference.

## Anchors

- **Markov Rt pilot.** The 450 m road segment follows OSM way [197886345](https://www.openstreetmap.org/way/197886345) from WGS84 42.46367° N, 18.73562° E toward 42.46550° N, 18.73105° E. Its start is approximately regional `[-871.4, 1520.0]` m. Transform pilot coordinates using regional basis vectors `pilot +X → [+0.476, −0.879]` and `pilot +Z → [+0.879, +0.476]`. The approximate endpoint match is geometric. The pilot's two recessed driveways, heights and lighting are authored.
- **Kamelija.** [OSM way 167167782](https://www.openstreetmap.org/way/167167782) is the retail footprint assigned to Kotor's mall. The named POI `w167167782` is `[-3710.1, -2490.4]` m. Use the footprint and matched source imagery for the exterior. An exact entrance and interior layout still need verification. The separately listed Kamelija hotel is in Tivat.
- **Old Town.** The [Sea Gate](https://www.openstreetmap.org/node/421915233) and [Kampana Tower](https://www.openstreetmap.org/node/7004908570) have mapped named POIs. The drawn fortification ways retain their individual IDs and footprint paths.

[ATLAS.webp](ATLAS.webp) shows the whole cooked area, the road and pedestrian networks, the ferry, the 450 m pilot and an Old Town inset.

## Rebuild

Run from the Foreplay worktree. Match the source digests recorded in `region.json` for an exact rebuild. Geofabrik's latest URL advances daily. A deliberate update records the new timestamp and digest.

```sh
uv venv --python 3.12 /tmp/kotor-geo-venv
uv pip install --python /tmp/kotor-geo-venv/bin/python osmium==4.4.0 rasterio==1.5.2 shapely==2.2.0 numpy==2.5.5
curl -fL https://download.geofabrik.de/europe/montenegro-latest.osm.pbf -o /tmp/kotor-montenegro.osm.pbf
curl -fL https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N42_00_E018_00_DEM/Copernicus_DSM_COG_10_N42_00_E018_00_DEM.tif -o /tmp/kotor-glo30.tif
/tmp/kotor-geo-venv/bin/python templates/kotor-bay/geo/cook.py \
  --osm /tmp/kotor-montenegro.osm.pbf --dem /tmp/kotor-glo30.tif --out templates/kotor-bay/geo
python3 templates/kotor-bay/geo/verify.py
```

The verifier checks both raster grids, known water and land points, mapped bridges and tunnels, road connectivity through the bay settlements, and reachable mapped stairs. Connectivity uses undirected geographic topology. Use per-feature restrictions when implementing traffic route choice.

To redraw the atlas, add `matplotlib==3.11.2` to the same environment and run `/tmp/kotor-geo-venv/bin/python templates/kotor-bay/geo/atlas.py`.
