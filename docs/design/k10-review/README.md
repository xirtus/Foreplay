# Causeway • 1985 Chevrolet K10 lifted study

[Stock versus raised stance](stance.jpg) · [Exploded body and frame](assembly.jpg) · [Suspension plates](hardware.jpg) · [Articulation](travel.jpg) · [Rear](rear.png) · [Underside](under.png) · [Driver](driver.png) · [Editable Blender scene](K10703.blend)

The reference is the **US K10703 regular cab, E63 short Fleetside, 6.2 L diesel**. Basic trim, aqua paint and cream accents are styling assumptions. The square cab, separate box, arch profile and stacked front lamp volumes follow the period silhouette. All parts are original blockout geometry. The custom package adds six inches of suspension height, 35-inch tires, separate reservoir dampers, tower plates, axle clamps and staggered rear shocks. This is a fictional game package for visual and kinematic review. Its design allowances have no road or fabrication validation.

## What is known

[GM 1985 Chevrolet Truck information kit, PDF p. 12](https://news.chevrolet.com/content/dam/company/no_search/heritage-archive-docs/vehicle-information-kits/chevrolet-trucks/1985-Chevrolet-Truck.pdf#page=12) gives the diesel K10 column. Both hypoid live axles use 3.08 gearing. The front has single-stage leaf springs, a stabilizer and manual locking hubs. The rear has two-stage multi-leaf springs. GM lists 25 mm shocks, 11.86 in front discs, 11.15 × 2.75 in rear drums, a four-speed floor manual, two-speed New Process 208 transfer case, P235/75R15 tires and 15 × 6 wheels. The model blocks out the brakes and geartrain envelopes. [PDF p. 21](https://news.chevrolet.com/content/dam/company/no_search/heritage-archive-docs/vehicle-information-kits/chevrolet-trucks/1985-Chevrolet-Truck.pdf#page=21) gives powertrain combinations.

[PDF p. 18, printed C/K p. 15](https://news.chevrolet.com/content/dam/company/no_search/heritage-archive-docs/vehicle-information-kits/chevrolet-trucks/1985-Chevrolet-Truck.pdf#page=18) gives standard unloaded dimensions and 4502 lb curb mass, 2868 front and 1634 rear. The regular-cab illustration shows a longer bed, so use the **K10703 table row** to position the rear axle. [PDF p. 59](https://news.chevrolet.com/content/dam/company/no_search/heritage-archive-docs/vehicle-information-kits/chevrolet-trucks/1985-Chevrolet-Truck.pdf#page=59) shows single-wheel E63 plan geometry. The 37.95 in dimension C on PDF p. 141 refers to camper loading.

| Datum | GM inches | Model mm |
|---|---:|---:|
| Wheelbase | 117.5 | 2984.50 |
| Overall length | 193.8 | 4922.52 |
| Front overhang | 33.8 | 858.52 |
| Rear overhang by subtraction | 42.5 | 1079.50 |
| Body width excluding mirrors | 79.6 | 2021.84 |
| Front to cab back | 109.3 | 2776.22 |
| Inside box length | 78.2 | 1986.28 |
| Box inside width / between tubs | 65 / 50 | 1651 / 1270 |
| Stock height | 73.4 | 1864.36 |

The wheelbase, overall ends, roof and bed length are asserted against scene data. Source figures reflect brochure rounding. Door, hinge and panel locations, tire offsets, frame profiles and pickups are inferred. The new roof is 2094.51 mm using 152.4 mm extra suspension height and 77.75 mm nominal tire radius gain. Tires are unloaded cylinder proxies. The stock profile renders the same body on smaller tires with the custom chassis hidden. Stock axle track and trim are illustrative. It does not establish the factory chassis geometry.

## Custom suspension and movement

[Hardpoint pairs](hardpoints.csv) use mm with X rearward, Y toward the passenger and Z upward from ground under the front axle. Scene units are metres. Collections 01–07 separate frame, powertrain, axles, steering, springs, dampers and wheels. Collections 08–11 hold the body, glazing, detachable bed and interior. Individual closure meshes have no working hinges yet. The explosion raises the body by 1810 mm. Collection 12 is the stock comparison.

Each axle clamps to two packs between a fixed forward eye and trailing shackle. Two side plates, a ribbed tower, paired U-bolts, an upper clamp plate, a strike pad, frame stop and distinct damper eyes show the attachment scheme. The piggyback reservoir sits alongside the barrel. Rear dampers lean in opposite directions. The rear helper leaf is a visual proxy. The [push-pull steering reference](https://www.offroaddesign.com/tech/offroad-design-steering-knowledge/pitman-arm-tech) supports the side-pointing pitman arm and longitudinal drag link. The model carries a transverse tie rod and front stabilizer. [Spring application data](https://springworks.com/products/1973-1991-chevy-gmc-4-wheel-drive-k-series-v-series-jimmy-blazer-and-suburban-front-leaf-spring-2-leaves-22-400) supports the front leaf family. Exact donor eye spacing, arch, bushing travel, shock curves, knuckle and yoke geometry remain unknown.

[Seven paired inputs per axle](sweep.csv) cover rest, equal +90 bump, equal −120 droop, ±140 opposing travel in both directions and each side at +120 alone. Inputs prescribe heave and roll at nominal track. The seat moves on an effective fixed front half chord. Circle intersection holds the rear chord and shackle lengths. These are equivalent links approximating a flexible leaf. The rigid axle orientation follows seat displacement while retaining 1742 mm hub spacing. Rotation about the axle centre introduces a small difference between input and solved hub height. The projected leaf solver requires up to 6.77 mm of lateral seat accommodation per side. That compliance remains unverified.

| Sampled range, mm | Front | Rear |
|---|---:|---:|
| Shock eye distance | 472.62–688.30 | 472.89–693.65 |
| Shortest stop gap | 10.00 | 5.35 |
| Prop shaft span | 997.66–1098.85 | 1631.05–1639.38 |
| Minimum tire-to-opening vertical gap | 60.72 | 60.94 |

The first right rear extension reached 714.55 mm at −120 mm rebound. Lowering both rear upper eyes from 969 to 947 mm brought the sweep inside the proposed 405–710 mm envelope. The tire check samples 13 transverse sections every degree around a 318 mm-wide cylinder at 5° steering steps through ±30° front lock, rear straight. The analytic arch profile is tested inside the sidewall band. A separate local-plane check gives 76.05 mm to the front leaf edge at lock. These are sample bounds. Full mesh collision, brake hose routing, tire deformation, joint angles and available shaft slip remain open. The front shaft needs about 101 mm of span change. The straight-ahead drag link would need 568.65–576.17 mm, indicating unresolved bump steer. No fixed-link steering closure or loaded dynamics has been demonstrated.

[Two starting tunes](presets.csv) share the donor and wheelbase. The lifted variant uses matched 3.73 axle gearing to compensate for the larger tires. Rates and damper values are game tuning proposals. Measure the custom mass, sprung split, CG, wheel loads, rebound, roll and steering response before driving tests.

## Rebuild

Run beside this file with Blender 5.2 and a Python environment containing Pillow on macOS.

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b -t 6 --python-exit-code 1 -P build.py
python3 sheets.py
```

The script uses local drawing and Blender helpers from the sibling Mark III study. All truck meshes are freshly generated. No third-party meshes, drawings, textures or photographs were included. The original [modular vehicle plan](../causeway-modular-vehicle-plan.md) still governs the later fitting, closure, handling, damage, replay and promotion gates. No native integration, default car replacement or changes to the Lincoln study were made.
