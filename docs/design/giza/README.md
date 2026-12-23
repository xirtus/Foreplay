# Giza: the pyramids, block by block

Part of the free landmark set (`crates/foreplay-polyamour/src/landmark_set.rs`, sets "Giza" and
"Giza, the younger pyramids"). This is the accurate layer. Invented rooms, secret doors and strange
machines belong to the adventure and never go into these files.

| File | What it makes |
| --- | --- |
| `giza_pyramid.rs` | The shared maker: courses, casing, linings, and stones cut round every space |
| `giza_khufu.rs` | The Great Pyramid with all its rooms and passages |
| `giza_khafre.rs` | Khafre's and Menkaure's pyramids |
| `giza_plateau.rs` | Where each monument stands, north is -Z and east +X |

Each pyramid comes new (white casing, capstone) and as it stands today, and in three detail levels:
`Full` has a block in every visible place (about 200,000 for Khufu), `Near` stays inside the
wrecker's budget of 60,000 pieces and `Far` is a handful of shapes. Every stone is a closed solid
with its real material, so the pyramids can be demolished; tests check this with
`demolish::demolishable`.

Pictures: `cargo run --release -p foreplay-tessera-scatter --example giza -- --view all --size 1920x1200 --samples 3`
(views `hill`, `hill_new`, `foot`, `corner`, `entrance`, `section`, `rooms`).

## How sure each part is

Every open space carries a `Sure`: `Seen`, `Scanned` or `Suggested`.

* **Seen and measured.** Khufu's 203 course heights, the descending and ascending passages with the
  granite plugs, the unfinished room, the Queen's Chamber with its niche and shafts, the Grand
  Gallery, the portcullis room, the King's Chamber with the five spaces over it, the well shaft and
  the grotto, the forced tunnel and the notch in the edge. The chambers of the two others.
* **Scanned.** The corridor behind the chevrons on Khufu's north face (about 9 m long, seen by a
  camera in 2023) and the big void over the Grand Gallery. The void is at least 30 m long; its
  shape, slope and exact place are not known, so the box in the model is a guess.
* **Suggested.** Two hollows behind the east face of Menkaure's pyramid, from radar and ultrasound
  in 2025. Nobody has looked inside them.
* **Our guesses.** How the hidden mass is jointed (large blocks deep inside, real courses at the
  faces and round the rooms), the course heights of Khafre and Menkaure, the capstones, and the
  bends of the well shaft between its measured lengths.
* **Not modelled.** Reliefs, graffiti, the boat pits, causeways, temples and the queens' pyramids.

The ground in the example is not the surveyed plateau: TerrainForge land with level places for the
monuments, a slope to the valley in the east and a hill in the south to look from.

## Sources

* W. M. Flinders Petrie, *The Pyramids and Temples of Gizeh* (1883), chapters 7, 8, 9, 11 and 13
* Course heights of the Great Pyramid: <https://cheops-pyramide.ch/khufu-pyramid/stonecourses-pyramid.html>
* Morishima and others, 2017, the big void: <https://ar5iv.arxiv.org/html/1711.01576>
* Procureur and others, 2023, the north face corridor: <https://pmc.ncbi.nlm.nih.gov/articles/PMC9981702/>
* Wikipedia pages on the three pyramids and the ScanPyramids project

![The foot of the Great Pyramid](foot.jpg)
![Cut along the passages](section.jpg)
![The King's and Queen's Chambers and the Grand Gallery](rooms.jpg)
