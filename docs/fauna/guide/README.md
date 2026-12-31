# Fauna guide

This is the text of the guide. Open [index.html](index.html) from a copy of the repository for the figures that turn and morph and for the starter sheet.

How we grow an animal from its bones out: the research, the sources and the exact steps, so that anyone can do it again and get it right the first time.

The animal side of Genny. Written 25 December 2026.

![Our bare lynx in grey clay with its bone lengths, beside the coat it carries](img/lynx.jpg)

Our own bare lynx, standing on measured bones. **In progress:** this version still has faint rings on the legs and chest and a dent behind the whisker pad. On the right, in blue, its coat as deep as it looks from outside.

## One plan of the body, many animals

Fauna grows animals from measurements. It has no bought models and no recorded animation.

Every four-legged mammal in Fauna has the same bones in the same order and the same 44 muscles on each side. Only the lengths, thicknesses and coats differ. That is why a wolf can turn into a horse without ever changing its mesh.

Fauna is part of **Genny**, our system for growing bodies. Genny does people and Fauna does animals. The goal is one body and one face that change through every animal we have, and later to a person. A [first preview](index.html) of that runs on this page.

The code is the crate `foreplay-fauna` in the Foreplay engine. Movement comes from Instinct, eyes from the shared eye crate.

**How to read the marks.** Every step says how far we can trust it today.

**Proven:** It worked on several animals, or it was checked against measured data.

**In test:** It helped on one animal, but nobody has accepted a finished result yet.

**Planned:** Nobody has done it yet.

All animals pictured here are our own work. The three skulls are CT scans that anyone may use. Photographs and other people's models are linked and never copied.

## Our furry animals weighed twice what they should

We fitted the flesh to the outline of a photograph. A photograph of a furry animal shows its *fur*. Then the coat grew on top, so the fur was counted twice. The first lynx weighed 24 kg. A real one weighs 11 to 12.

The scale shows it at once. A body is almost as dense as water, so one litre of model is about one kilogram.

| Animal | Ours | Target | Ours / target |
| --- | --- | --- | --- |
| Lynx, rebuilt | 13.3 kg | 12.9 kg | 1.03 × |
| Horse | 577 kg | 539 kg | 1.07 × |
| Cow | 740 kg | 685 kg | 1.08 × |
| Lioness | 217 kg | 145 kg | 1.50 × |
| Leopard | 102 kg | 65 kg | 1.57 × |
| Puma | 110 kg | 69 kg | 1.59 × |
| Greyhound | 83 kg | 51 kg | 1.62 × |
| Deer | 108 kg | 63 kg | 1.71 × |
| Hare | 3.2 kg | 1.7 kg | 1.89 × |
| Fox | 12.7 kg | 6.7 kg | 1.90 × |
| Bobcat | 22.3 kg | 11.2 kg | 1.99 × |
| Bear | 464 kg | 212 kg | 2.19 × |
| Mouse | 50 g | 20 g | 2.50 × |
| Wolf | 113 kg | 45 kg | 2.53 × |

**Weight of our model divided by its target.** All but the lynx are from before their rebuild. The bear has since come down to 275 kg and the mouse to 32 g. The targets are the general figures in our own animal sheets, not weighings of one animal, so read small differences loosely. Lion and tiger are left out: the lion's volume includes its mane, and both use a figure shared with the bear.

### What the chart tells us

- The rebuilt lynx, made with the steps below, is within 3 percent.
- The horse and cow weigh the right amount and still look wrong. Their fault is one smooth tube with no ribs, hips or muscles in it. **The scale finds padding. It does not find missing anatomy.**
- The greyhound has almost no coat and is still 1.6 times too heavy. So fur explains much of the fault and not all of it: some bodies are simply drawn too thick.

## The manual

This is the order we would have chosen, knowing what we know now. Each mistake we made has become a check that sits before the next expensive step.

**Fit the animal around an accurate skeleton.** It is the backbone of the manual: bones first, then everything else around them.

The rule for all of it: change one thing at a time, and do not go past a check that fails. If the same check fails twice, the fault is one step further back.

Weight from [Campione and Evans 2012](https://doi.org/10.1186/1741-7007-10-60): log of the mass in grams = 2.749 × log of both girths together − 1.104, from 245 animals, with a mean error of about 25 percent. The page we read did not state its units; grams and millimetres are our reading, because they give sensible weights. Use a real weight if you can find one. The hair stands off by 0.58 of its length, as on our lynx. That share is ours and not a measurement of nature.

### Step 1. Collect the numbers for one real animal

**Proven**

Write them down with their source beside them: length of every leg bone, nose to tail, height at the shoulder, neck girth, weight, and hair length for each region. Use one real adult and not an average of several.

Look first in museum skeleton atlases, wildlife agency reports and Mammalian Species accounts. Search PubMed for dissections. Then read what earlier threads learned about this kind of animal.

> **Go on only if:** Every number has a source, and you have a weight.
>
> **If not:** No bone lengths? Take the nearest relative of the same build, and write down that it is a stand-in.

### Step 2. Fetch a real skull

**Proven**

The free collection holds 413 dogs and wild dogs and 18 cats. It is one zip of 51 GB, but the script takes out a single skull of 35 to 180 MB in about a minute. The last line measures it and draws three views.

Look at the picture before you trust the height: some scans include the lower jaw and some hold it slightly open.

```
cd crates/foreplay-fauna/tools
python3 skull_scan.py list CARA                       # names that fit
python3 skull_scan.py fetch 173_C_CARA ~/skulls       # one skull
python3 skull_scan.py measure ~/skulls/173_C_CARA.nii.gz
```

> **Go on only if:** You know the skull's length, its width across the cheekbones and its width at the jaw.
>
> **If not:** No scan of your animal? Use the closest relative and scale it by skull length.

### Step 3. Stand the bones up

**Proven**

Set the joints as far apart as the bones are long. Check the whole animal in this order: body length against height, then the leg bones, then the angles. Our horse was 18 cm too long and nobody had noticed.

> **Go on only if:** Every bone is within 5 percent of its measurement, and length against height matches.
>
> **If not:** Fix the bones now. Flesh added over wrong joints has to be done again.

### Step 4. Build the bare body in real millimetres

**In test**

Write one table. Each row is a piece of flesh: its bone, where it starts and ends, its two radii, its width and its softness.

- **Trunk:** a chain of about eleven short pieces, softness 8 mm. The chest is deep and narrow (width 0.6 to 0.75), and the belly is drawn up behind it.
- **On top, each as its own piece:** back muscles left and right of the spine, shoulder blade, triceps, haunch, front and back of the thigh, flank fold, calf, heel sinew.
- **Softness:** 14 to 26 mm where muscle runs into muscle, 4 to 10 mm at joints and feet. More than that makes lumps, because two soft parts swell by a quarter of their softness where they meet.

The working example is `BARE` in `src/lynx.rs`.

```
// bone        from (mm)              to (mm)                r1    r2    width softness
(Mid(CHEST),  [0.0, 377.0, 100.0],  [0.0, 374.0,  55.0],  87.0, 86.0, 0.68,  8.0),
(Fore(1),     [54.0, 362.0, 208.0], [56.0, 250.0, 134.0], 30.0, 23.0, 0.62, 18.0),
```

> **Go on only if:** No fur anywhere in these numbers. Every radius is flesh or bone.
>
> **If not:** A radius read off a photo needs the hair taken off first.

### Step 5. Add what shows under short hair

**In test**

Cows, horses, greyhounds and lions show their ribs, hip bones and the ridge of the shoulder blade. Add these as thin pieces with softness 3 to 8 mm. A thick coat hides them, so the lynx did without.

Soft flesh swallows such thin pieces. So `src/ridge.rs` pushes ribs, loin edge, tendons and grooves into the grown skin instead. The cow, pig, wild boar, bison and buffalo are the first animals built this way.

> **Go on only if:** In grey clay you can point to the ribs, the hip and the shoulder blade.
>
> **If not:** A smooth tube at the right weight is still a potato sack.

### Step 6. Weigh it

**Proven**

Count litres on a grid. One litre is about one kilogram. Add your animal's name to the list in `examples/weigh.rs`.

```
cargo run --release -p foreplay-fauna --example weigh -- lynx
```

> **Go on only if:** Within 10 percent of the real weight. For the lynx: 10 to 13 kg, and a neck 21 to 24 cm round.
>
> **If not:** Too heavy means fur or padding is in the flesh. Go back to step 4, not on to the coat.

### Step 7. Judge it bare, in grey

**In test**

Draw it without coat or colour. Put it beside a short-haired animal of the same build, for a lynx the caracal, and beside a picture of a shorn one. Judge the outline first, then the hollows, then the joints.

```
cargo run --release -p foreplay-fauna --example clay -- lynx.png lynx 0.004 body
cargo run --release -p foreplay-fauna --example clay -- head.png lynx
```

> **Go on only if:** Somebody who was not told names the animal. No rings, no balls for knees, no even tube.
>
> **If not:** **No fur before this holds up.** Fur over a wrong body hides the fault and doubles the work.

### Step 8. Build the head around the real skull

**Proven**

Put the skull from step 2 inside the head at the same size, and look from a true side view and from the front. This comes before eyes, lids, colours and fur, because all of them sit on the bone.

![The same real wolf skull drawn inside our wolf 19 and wolf 20, from the side. It sticks out of 19 at the jaw and forehead and fits 20 almost everywhere.](img/skull-inside-19-20.jpg)

**Our wolf 19, left, and 20, right, with the same real skull inside.** Yellow is bone. In 19 it sticks out under the jaw and at the forehead.

One look found what nineteen versions had missed: the lower jaw was about 12 mm too thin, the forehead lay too far back, which made the eyes stick out, and the throat started too far back.

Number 20 was built around the bone. The share of bone outside the head fell from 4.0 to 0.8 percent, and the side outline came from 10.7 to 4.1 mm off its reference. A sliver of bone still showed at the front of the chin. Number 21 left only a thin edge under the chin: 0.5 percent outside, and 4.0 mm off.

**A good number is not enough.** A first try for 21 had only 0.3 percent of the bone outside, and the wolf had an underbite. So also compare close-ups of the chin and the eye with the reference. The full story is in [Making the wolf](../wolf/README.md).

> **Go on only if:** No bone pokes out anywhere. Jaw, forehead and brow all have room for muscle and skin over the bone, and the throat begins where the jaw ends. Close-ups of chin and eye match the reference too.
>
> **If not:** Bone outside the skin? Move the skin, never the skull. Correct one place at a time.

### Step 9. Solve the head from photographs

**Proven**

Mark the same points on 10 to 14 calm photographs: front, three quarters and true side. The solver finds one shape and the camera of every photo. Hold the bare head against the skull from step 2. The method is laid out in `tools/README.md`.

With marks on 5 to 7 photos, the heads of raccoon, bear and mouse took about 15 minutes each.

```
cd crates/foreplay-fauna/tools
python3 photo_points.py grid PHOTO.jpg grid.png     # read the points off this
python3 photo_points.py solve marks/ANIMAL.json     # shape and cameras
python3 photo_points.py miss  marks/ANIMAL.json     # our error in mm, point by point
```

> **Go on only if:** The mean miss is about 6 pixels on an 880 pixel photo, and the bare jaw is as wide as the skull says.
>
> **If not:** One photo far worse than the rest has a mark on the wrong side.

### Step 10. Lay it over a real photograph

**Proven**

Draw ours from the photograph's own camera and blend the two half and half. Do the whole side view as well as the head. Use a **true profile**: a front view hides the depth of the snout.

The photograph shows fur, so the bare outline must sit inside it.

```
cd crates/foreplay-fauna/tools
export DUMP=ours.f32         # write every triangle once
cargo run --release -p foreplay-fauna --example portrait -- x.png lynx-side 400 1
python3 overlay.py views ours.f32 views.png 90,0        # read places off our animal
python3 overlay.py lay   ours.f32 marks.json laid.png   # photo | ours | half and half
```

> **Go on only if:** The gap between bare body and outline is as wide as the hair stands off, everywhere.
>
> **If not:** Gap wider than the hair: the body is wrong. Gap right and the outline still off: the hair is wrong.

### Step 11. Grow the coat from measured hair

**In test**

Set the length of each region from measurements. Never set it to whatever fills the outline. Long coats use two layers and overlapping locks; the function is `pelt` in `examples/portrait/beast.rs`. On the head, `mask::coat` takes the fur's depth off the solved face and gives it back as hair.

Render one picture at a time. Two at once run out of memory.

```
DRAFT=1 PLAIN=1 CLOUDY=1 cargo run --release -p foreplay-fauna \
   --example portrait -- lynx-side.png lynx-side 900 4
```

> **Go on only if:** Lynx: 50 to 55 mm on the back and 60 to 70 on the belly, and the outline now meets the photograph.
>
> **If not:** Looks like straw? The hairs run too parallel: gather them into locks. Looks like a helmet? The face hair is too long.

### Step 12. Show it to someone, one change at a time

**Proven**

Compare the new version with the last accepted one, side by side, at 1000 pixels a head. Write down the single thing that changed. Keep every version and never overwrite one.

> **Go on only if:** The person can say which is better, and you know why.
>
> **If not:** Wolf 18 was refused because snout, lids, ruff and colours all changed together. Nobody could tell which one broke it.

### Step 13. Make it move, then record it

**Proven**

Instinct moves the skeleton. Check walk, run and turn, and check that a hunter still reaches its prey. Then write the numbers, their sources and what you learned into the animal's note, so that the next one starts further ahead.

```
cargo test --release -p foreplay-fauna --test animals
```

> **Go on only if:** Tests are green, feet stay where they are set down, and the note is written.
>
> **If not:** If the test fails on a measure, check the measure before the test.

## Made possible by free data

Museums, universities and thousands of volunteers gave their scans, bones, tables and photographs away. Our animals are better for every one of them, and we are proud to name them.

If you use one of these too, please cite its makers as shown. We read each licence at its source on 26 December 2026.

| Free data | How it helped us | Made by | Licence |
| --- | --- | --- | --- |
| **[CT scans of 413 canid and 18 felid skulls](https://doi.org/10.6084/m9.figshare.c.7296568.v1)** | The best gift of all. Its grey wolf set the forehead, jaw and chin of our wolf after nineteen versions without it. Its caracal showed that our lynx was far too wide at the jaw, and its red fox gave our fox a lower jaw of the right depth. | Czeibert, Nagy, Csörgő, Donkó, Petneházy, Csóka, Garamszegi, Kolm, Kubinyi 2024, [Scientific Data 11, 753](https://doi.org/10.1038/s41597-024-03572-x) | [CC0, free for anything](https://creativecommons.org/publicdomain/zero/1.0/) |
| **[Body measurements of polar bears, 1981 to 2017](https://doi.org/10.5066/P9TVK3PX)** | Length, chest girth, skull width, tail and weight of wild bears. Our polar bear has the length, girth and weight of its grown females. | Rode 2020, U.S. Geological Survey | [CC0, free for anything](https://creativecommons.org/publicdomain/zero/1.0/) |
| **[Digimouse](https://neuroimage.usc.edu/neuro/Digimouse)** | A whole mouse of 28 g in CT, with every bone marked. It gave our mouse its skull, the bare skin over it and the lengths of its leg bones. | Dogdas, Stout, Chatziioannou, Leahy 2007, [Physics in Medicine and Biology 52, 577 to 587](https://doi.org/10.1088/0031-9155/52/3/003) | Free to use as you wish; its makers ask for the citation |
| **[The skeleton of the brown bear](https://doi.org/10.5281/zenodo.21861111)** | Tables of every bone, for males and females. Our bear's legs were set to them. | Ruzhanova-Gospodinova 2026, Zenodo | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **[Brown bear skull](https://doi.org/10.5281/zenodo.21172082)** | A whole skull with its jaw. Laid over photographs of living bears, it showed how much muscle and skin lie on the bone of the bridge and brow. | Scan the World 2026, Zenodo | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| **[Horse skull](https://doi.org/10.5281/zenodo.10302350)** | Laid inside our horse's head, to check the bone under the eye, bridge and jaw. | matousekfoto, for the Municipal Museum of Ústí nad Labem, 2020, Zenodo | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **Skulls of [cow](https://doi.org/10.48370/OFD/CR4JZV), [pig](https://doi.org/10.48370/OFD/BZJSSC), [wild boar](https://doi.org/10.48370/OFD/QZW2BR) and [European bison](https://doi.org/10.48370/OFD/OKSAL2)** | They went inside five heads. They showed that our boar's forehead lay 40 mm above the bone and that our cow's jaw was up to 16 mm too thin. The bison also stood in for its American cousin and for the African buffalo. | Mammal Research Institute, Polish Academy of Sciences 2022, zoological collection nos. 146091, 171882, 1255 and 113213, Open Forest Data | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **[Leg bones of American bison and cattle](https://3d.si.edu/object/3d/bison-bison-linnaeus-c-metatarsal%3A70a0f74e-4ce4-4019-8740-922d95890db8)** | Thigh, shin and cannon bone, from which our bison and cow got the length of their hind legs. | Smithsonian Institution, Smithsonian 3D | [CC0, free for anything](https://creativecommons.org/publicdomain/zero/1.0/) |
| **[Giraffe skeleton](https://data.public.lu/en/datasets/photogrammetric-3d-scan-of-a-giraffe-skeleton/)** | An adult male, bone by bone. The shoulder blade, six leg bones and the ribs of our giraffe are measured from it, and it checked the length of the head against the height. | Musée national d'histoire naturelle Luxembourg 2026, MNHNL 132557 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **[Giraffe skull](https://www.artec3d.com/3d-models/giraffe-skull)** | The skull that our giraffe's head was fitted round. | Giraffe skull by Artec 3D | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **[Young alligator, whole head in CT](https://doi.org/10.5281/zenodo.21244897)** | It shows how wide an alligator's head is with its skin on. | Witmer Lab, Ohio University; shared by Scan the World 2026, Zenodo | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| **[Saltwater crocodile skull](https://doi.org/10.5281/zenodo.10271627)** | Its side line confirmed that of our Nile crocodile. | D'Arcy Thompson Zoology Museum, University of Dundee, 2017, DUNUC 1520, Zenodo | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) |
| **[Spotted hyena skull](https://digimorph.geo.utexas.edu/specimens/Crocuta_crocuta/female/)** | CT slices anyone can look through. They showed that our first hyena head was about 12 percent too large. | Owen 2006, "Crocuta crocuta", Digital Morphology, University of Texas at Austin, USNM 164506 | Copyright of its makers; open to view, and we only viewed and measured |
| **[Skeleton of the Iberian lynx](https://thevirtualmuseumoflife.com/lynx/)** | Every leg bone and vertebra measured. The new lynx stands on these lengths. | The Virtual Museum of Life, BioScripts and Universidad de Sevilla 2013 | None stated, so we link to it and cite the lengths |
| **[AVONET](https://doi.org/10.1111/ele.13898)** | Bill, wing, tail and leg of every kind of bird. Our crow, owl, gull, tern, pelican, cormorant, frigatebird, toucan and macaw have their sizes from it. | Tobias, Sheard, Pigot et al. 2022, Ecology Letters 25, 581 to 597 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the paper) |
| **[Blue morpho](https://www.gbif.org/occurrence/1039103235) and [monarch](https://www.gbif.org/occurrence/4506648867)** | Two pinned butterflies. The edges and veins of our wings were measured on them. | Yale Peabody Museum, YPM ENT 417146, photograph by Paul Shamble; UC Santa Barbara Invertebrate Zoology Collection, UCSB-IZC00045250 | [CC0, free for anything](https://creativecommons.org/publicdomain/zero/1.0/) |
| **[Plates of animal anatomy for artists](https://search.library.wisc.edu/digital/AVetAnatImgs)** | Drawn around 1900 and still the clearest view of the muscles, lids and ears of a horse and a cow. | Ellenberger, Baum, Dittrich; University of Wisconsin-Madison Libraries, Veterinary Anatomical Illustrations | The plates are out of copyright by age; the library lets anyone use its images for teaching and research |
| **[iNaturalist](https://www.inaturalist.org)** | Thousands of people photograph wild animals and share where and when. Most of our faces were solved from their pictures, and many outlines and patterns were measured on photographs that they gave away as CC0. | The observers of iNaturalist | Each photograph has its own; none of them is in the repository or on this page |
| **[A hen and her chick](https://www.inaturalist.org/observations/72319326)** | Sharp photographs of both on one shore, by Rachel Stringham. The outlines of our hen and of our chick follow them. | iNaturalist observation 72319326 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **[Rooster in profile](https://www.inaturalist.org/observations/37180539)** | A sharp photograph from the side, given away freely. The outlines of our rooster's comb, wattle and ear lobe follow it. | iNaturalist observation 37180539 | [CC0, free for anything](https://creativecommons.org/publicdomain/zero/1.0/) |
| **[Red-tailed hawks](https://www.inaturalist.org/observations/192676471) (also [in profile](https://www.inaturalist.org/observations/256220199) and [from below](https://www.inaturalist.org/observations/411634279))** | Sharp photographs by Cricket Raspet, tcantrell52 and Britt Wren. The outline of our hawk's head and bill, and its marks, follow them. | iNaturalist observations 192676471, 256220199, 411634279 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **[Midcontinent sandhill cranes, measured](https://doi.org/10.5066/P9A5IXCM)** | Bill, shank and wing of hundreds of wild cranes, bird by bird. Our crane has the means of the greater ones. | U.S. Geological Survey, Northern Prairie Wildlife Research Center, doi 10.5066/P9A5IXCM | Public domain (U.S. Government work) |
| **[A sandhill crane in profile](https://www.inaturalist.org/observations/116459138) (also [standing](https://www.inaturalist.org/observations/421131078) and [in the air](https://www.inaturalist.org/observations/151358689))** | Sharp photographs, the first by Siddarth Machado, the others given away freely. The outline of our crane, its colours and the hang of its feathers follow them. | iNaturalist observations 116459138, 421131078, 151358689 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [CC0, free for anything](https://creativecommons.org/publicdomain/zero/1.0/) |
| **Side views of twenty more: [mallard](https://www.inaturalist.org/observations/262157562), [greylag goose](https://www.inaturalist.org/observations/151742738), [wild turkey](https://www.inaturalist.org/observations/38556986), [bighorn ram](https://www.inaturalist.org/observations/84541399), [llama](https://www.inaturalist.org/observations/420498582), [red deer](https://www.inaturalist.org/observations/405823358), [bullfrog](https://www.inaturalist.org/observations/30891108), [toad](https://www.inaturalist.org/observations/168186111), [desert tortoise](https://www.inaturalist.org/observations/332383257), [Komodo dragon](https://www.inaturalist.org/observations/254724725), [axolotl](https://www.inaturalist.org/observations/420956330), [platypus](https://www.inaturalist.org/observations/67233845), [pangolin](https://www.inaturalist.org/observations/341230008), [bat](https://www.inaturalist.org/observations/153383910), [stag beetle](https://www.inaturalist.org/observations/148179958), [wood ant](https://www.inaturalist.org/observations/90050073), [firefly](https://www.inaturalist.org/observations/13888577), [luna moth](https://www.inaturalist.org/observations/71094596), [pond skater](https://www.inaturalist.org/observations/11142696), [scorpion](https://www.inaturalist.org/observations/43213816)** | One sharp photograph of each gave its outline, its joints and its colours. We measured on them and copied nothing. | iNaturalist observations by their photographers | Free licences and others; only looked at |

### People who measured

These studies measured real animals and printed the numbers. We used the numbers and link to the work.

| Animal | What we took from it | Study |
| --- | --- | --- |
| **Wolf** | Skull measures of wolves in Nunavut; how a male's skull differs from a female's | [Krizan 2005, Government of Nunavut](https://gov.nu.ca/sites/default/files/publications/2022-01/wolf%20morphology%20-%20final%20wildlife%2011.pdf); [Okarma and Buchalczyk 1993](https://doi.org/10.4098/at.arch.93-21) |
| **Lynx** | Body, tail, neck and weight; length of the hair | [Slough and Ward 1990, Yukon](https://emrlibrary.gov.yk.ca/emrlibrary/environment/lynx-harvest-study-1988-89-progress-report.pdf); [Carrlee 2009, Alaska Fur ID Project](https://alaskafurid.wordpress.com/2009/11/02/lynx/) |
| **Dogs** | Shoulder heights of breeds | [Sutter et al. 2008](https://doi.org/10.1007/s00335-008-9153-6) |
| **Brown bear** | Size and girth of 55 males; its gaits | [Pasitschniak-Arts 1993](https://doi.org/10.2307/3504138); [Shine et al. 2015](https://doi.org/10.1242/jeb.121806) |
| **Horse** | Twelve skulls; the lengths of the leg bones | [Merkies et al. 2020](https://doi.org/10.3390/ani10061002); [Uetsuki, Teikyo University](https://teikyo-bunkazai.com/application/files/6617/4539/2021/2313.pdf) |
| **Giraffe** | The skull of a Masai cow; its gallop | [Kargopoulos et al. 2024](https://doi.org/10.1371/journal.pone.0315043); [Basu et al. 2019](https://doi.org/10.7717/peerj.6312) |
| **Elephant and hippo** | The footfalls and the speed of the largest walkers | [Hutchinson et al. 2003](https://doi.org/10.1038/422493a); [Hutchinson and Pringle 2024](https://doi.org/10.7717/peerj.17675) |
| **Nile crocodile** | Heads of 322 wild ones | [Warner 2015, University of KwaZulu-Natal](https://researchspace.ukzn.ac.za/handle/10413/13305) |
| **Dolphins, manatee, hammerhead** | Beat and width of the tail; why a hammerhead swims on its side | [Fish 1998](https://doi.org/10.1242/jeb.201.20.2867); [Kojeszewski and Fish 2007](https://doi.org/10.1242/jeb.02790); [Payne et al. 2016](https://doi.org/10.1038/ncomms12289) |
| **Birds' lids** | Which lid moves when a bird blinks, pecks or sleeps | [Morris and Parsons 2023](https://doi.org/10.3390/ani13233656) |
| **Birds' lids** | How long a blink takes, in grackles | [Yorzinski 2020](https://doi.org/10.1098/rsbl.2020.0786) |
| **Chickens** | The order of the feet when they scratch the ground (a preprint, not yet reviewed) | [Liu 2026](https://doi.org/10.21203/rs.3.rs-10362834/v1) |
| **Rooster** | A crow has four parts, and how long the last one is | [Wright, Westander and Jensen 2025](https://doi.org/10.1098/rstb.2024.0199) |
| **Hen** | Weight, chest, breast, shank and toe of village hens | [Maharani et al. 2021](https://doi.org/10.14202/vetworld.2021.1665-1676) |
| **Rooster** | Weight, chest, shank, toe and wing of village cocks | [Maharani et al. 2021](https://doi.org/10.14202/vetworld.2021.1665-1676) |
| **Hummingbird, honey bee, pelican** | The stroke and the beat of the wing | [Tobalske et al. 2007](https://doi.org/10.1242/jeb.005686); [Altshuler et al. 2005](https://doi.org/10.1073/pnas.0506590102); [Hainsworth 1988](https://doi.org/10.1242/jeb.135.1.431) |
| **Any four-legged animal** | Its weight from two bones | [Campione and Evans 2012](https://doi.org/10.1186/1741-7007-10-60) |

## What else we looked at

These sources are not in our animals yet. We list them so that nobody has to check them twice. "Opened" means that somebody looked inside the files, not only at the web page.

| Source | What it really holds | Licence | Our verdict |
| --- | --- | --- | --- |
| **[Dog muscle model](https://simtk.org/projects/dogmodel)** | Not opened, needs a free account. 134 muscles as lines from bone to bone, 84 joint movements. No thickness. | MIT | **Use** for where muscles attach. |
| **[MorphoSource](https://www.morphosource.org)** | Not opened, needs a free account. Two scans of Canada lynx, [one](https://www.morphosource.org/concern/media/000167463) and [two](https://www.morphosource.org/concern/media/000167464), 220 MB each. Bobcat bones, wolf and fox skulls, a bison skull. | Each item its own; the two lynx scans permit commercial use | **Most wanted next.** |
| **[Greyhound hind leg CT](https://doi.org/10.6084/m9.figshare.7240520.v1)** | File list read. 1,900 slices from hip to toes, 498 MB. No chest. | None stated | **Measure only.** Good for the thickness of thigh and shin. |
| **[Greyhound sit to stand](https://doi.org/10.6084/m9.figshare.7240547.v2)** | File list read. Movement and force recordings, 7.5 GB. | None stated | Not needed for shape. |
| **[Cat muscles, Cuff et al.](https://doi.org/10.1111/joa.12474)** | Weights and lengths of single muscles in nine kinds of cat. We found this one ourselves. Tables not read yet. | Paper; cite the numbers | **Use** for cat muscles. |
| **[Greyhound dissections, Williams et al.](https://doi.org/10.1111/j.1469-7580.2008.00961.x)** | Weights of the muscles in front and hind legs of racing greyhounds. We found these ourselves. | Paper; cite the numbers | **Use** for dog legs. |
| **[Sketchfab](https://sketchfab.com)** | Lynx, bobcat and fox bones from museums, and a young cow's skeleton. Needs an account. | Each model its own, mostly CC BY | Extra views, with credit. |
| **[AnimalLift](https://huggingface.co/datasets/Chunyi99/AnimalLift)** | Two wolves opened. Both share one smooth mesh of 3,889 points, without ribs or muscles. | CC BY-NC-ND 4.0 | Private study only. No use for measuring. |
| **SMAL, SMALR, SMALify, Animal3D** | Not opened. Average body shapes, with the fur included. | The model: non-commercial research | Private study only. Low value, since the fur is part of the shape. |
| **[Canine head MRI, Minnesota](https://vanat.ahc.umn.edu/mriHeadAtlas/)** | The page exists. Contents not looked at. | Not checked | Open question. |
| **[Yorkshire terrier head](https://doi.org/10.6084/m9.figshare.29039192)** | One 2.2 kg dog with a head injury and a large swelling. | None stated | **Do not use.** It is not a healthy head. |

### The rule for other people's files

This project is not commercial, so sources marked non-commercial are open to us for private study, as far as each licence allows. We look at them, measure them and hold our own hand-drawn shapes against them. Their files and meshes never go into our repositories or onto this page. Our repositories are public under licences that let others sell the result.

### Measured numbers for the lynx

| What | Measured | From |
| --- | --- | --- |
| **Leg bones** | shoulder blade 117, upper arm 155, radius 150, ulna 177, thigh 181, shin 179, heel 46 mm | one adult Iberian lynx, [Virtual Museum of Life](http://thevirtualmuseumoflife.com/lynx) |
| **Spine** | neck C3 to C7 78, chest 202, loin 200, sacrum 51, longest rib 107 mm | the same skeleton |
| **Whole animal** | nose to tail 919 mm (male) and 876 mm (female), tail 115 mm, neck 227 and 215 mm round, 12.2 and 11.0 kg | Canada lynx, [Yukon harvest study](https://emrlibrary.gov.yk.ca/emrlibrary/environment/lynx-harvest-study-1988-89-progress-report.pdf) |
| **Hind foot** | 234 mm | [Lavoie et al. 2019](https://doi.org/10.1093/mspecies/sez019) (not read in full) |
| **Hair** | guard hair 50 to 55 mm on the back and 60 to 70 on the belly; underfur 30 to 40 | [Alaska Fur ID](https://alaskafurid.wordpress.com/2009/11/02/lynx/) |

**Guesses that are left:** we found no limb bones of a Canada lynx, so an Iberian one stands in, scaled up. The hair on legs, neck and ruff is the photo outline less the bare body. The thickness of each muscle is judged by eye and held in check only by the total weight.

## Real skulls to measure against

These are real animals, scanned at 0.3 mm and released for any use. A cat's skull is short and wide, a dog's is long and narrow. Our first lynx head was 108 mm wide at the jaw. The caracal, a cat of similar build, has 66 mm there.

![Three real skulls: grey wolf, red fox and caracal](img/skull.jpg)

| Skull, with the lower jaw as scanned | Length | Width | Height | Width for each unit of length |
| --- | --- | --- | --- | --- |
| **Grey wolf** | 265 mm | 131 mm | 117 mm | 0.50 |
| **Red fox** | 149 mm | 76 mm | 58 mm | 0.51 |
| **Caracal** | 126 mm | 90 mm | 68 mm | 0.71 |

One animal each, measured by us on the scans, along the longest line from nose to back. Data: Czeibert et al. 2024, [CC0 collection](https://doi.org/10.6084/m9.figshare.c.7296568.v1). The surface here is simplified for the page.

## The same 44 muscles in every mammal

A muscle is stored as a share along two bones, not as a place in space. So it lands correctly on a hare and on a horse. It keeps its volume: it thickens when it shortens, as real muscle does.

**Head**Masseter, temporalis, buccinator, zygomaticus, levator of the upper lip, levator of nose and lip, depressor of the lower lip.

**Neck**Splenius, sternocephalicus, brachiocephalicus, scalenus, trapezius (neck), serratus ventralis (neck).

**Trunk**Longissimus dorsi, latissimus dorsi, trapezius, serratus ventralis (chest), external oblique, rectus abdominis.

**Front leg**Supraspinatus, infraspinatus, deltoid, pectoralis, deep pectoralis, long and lateral triceps, biceps brachii, brachialis, extensor carpi radialis, front digital extensor, ulnaris lateralis, flexor carpi radialis, front digital flexors.

**Hind leg**Gluteus medius, tensor fasciae latae, biceps femoris, semitendinosus, semimembranosus, gracilis, sartorius, quadriceps, gastrocnemius, long digital extensor, deep digital flexor.

The bones share one order as well: pelvis, loin, chest, neck, nape, head, ears and tail, then for each leg the shoulder blade (front only), upper, lower, cannon and foot. Cats have a few more tail bones at the end of the list, so nothing else moves.

### How thick is a muscle?

This is our weakest point. The dog model of Stark et al. gives the paths of 134 muscles as lines, without thickness. Two sets of dissections give the rest.

**Greyhound hind leg.** The muscles of one hind leg weighed 2.77 kg in dogs of about 32 kg. The biceps femoris alone weighed 485 g, the semitendinosus 196, the semimembranosus 170, and the two heads of the calf 45 and 41. The weight sits high and falls away towards the foot ([Williams et al. 2008](https://doi.org/10.1111/j.1469-7580.2008.00961.x)).

**Nine kinds of cat.** From a black-footed cat of 1.1 kg to a lion of 133 kg, muscles keep nearly the same proportions ([Cuff et al. 2016](https://doi.org/10.1111/joa.12474)). There is no lynx among them, but there is a caracal of 6.6 kg. So the caracal, scaled up, is our best stand-in for a lynx. Its table is not read yet.

## One mesh, ten animals

Nothing is swapped here. The same points, triangles and muscles move from one animal to the next. **This is a first preview.** Only the lynx has its new body here. The other nine are the old ones, most of them too heavy, and the ears and eyes are simple stand-ins. Seams and tears from carrying the mesh over are smoothed, but some still show.

![Ten animals from one mesh, bodies and faces](img/morph.jpg)

### What is missing for the real showcase

- **Names on the flesh.** The rows of a body table have no names yet, so two tables cannot be mixed row by row. The preview instead carries the wolf's mesh onto each animal.
- **Landmarks on every face.** Cats share 20. Dogs and hoofed animals need the same set.
- **A bridge to people.** Genny's people use the medical names, for example scapula where Fauna says blade. They have a collarbone, no tail, and a skin that comes from a scan.

## A coat is hair, never flesh

Two things surprised us. Fur lies at an angle, so hair 52 mm long lifts the outline by only about 30 mm. And a real coat is two coats: short woolly underfur, and longer guard hairs that stand out of it.

![Cross section of a lynx coat: hairs 52 mm long lift the outline by about 30 mm](img/coat.jpg)

Drawn to scale from the lynx's measured hair: underfur 30 to 40 mm, guard hair 50 to 55 mm. The lean and the share of guard hairs, 36 percent, are ours.

### How to build it

- Start with crimped underfur. It gives the coat its body.
- Let 36 percent of the hairs stand over it as guard hairs.
- Gather them into locks that overlap like roof shingles.
- Colour each hair along its length: dark root, pale band, dark tip.
- Give every region its own length. A ruff is not longer body hair.
- Leave coats under 13 mm to the older, simpler hairs for now.

### Measured hair lengths

| Animal | Guard hair | Underfur |
| --- | --- | --- |
| **Lynx** | 64 to 102 mm | 25 to 38 mm |
| **Wolf** | 58 to 102 mm, mane 119 to 152 | not noted |
| **Red fox** | about 51 mm | 25 to 38 mm |
| **Black bear** | about 102 mm | 43 to 51 mm |
| **Brown bear** | 76 to 102 mm | not noted |

From the [teacher's guide of the Alaska Department of Fish and Game](https://adfg.alaska.gov/static/education/educators/pdfs/furs_of_alaska_mammals_teachers_guide.pdf), turned from inches into millimetres. Its lynx is longer than the 50 to 70 mm of Alaska Fur ID. We used the shorter figure and have not settled which is right.

## Faces are measured, not judged by eye

We have drawn the wolf's face twenty-one times. The whole story, with every version, is in [Making the wolf](../wolf/README.md). Four early rounds went wrong because each picture looked plausible on its own. It moved forward once we marked the same points on 10 to 14 photographs and laid ours over the real animal, from the same camera.

![Our wolf, version 1](img/wolf-01.jpg) ![Our wolf, version 5](img/wolf-05.jpg) ![Our wolf, version 11](img/wolf-11.jpg) ![Our wolf, version 17](img/wolf-17.jpg) ![Our wolf, version 18](img/wolf-18.jpg) ![Our wolf, version 20](img/wolf-20.jpg)

- **1:** The first head, judged by eye.
- **5:** Rebuilt on the proportions of a real skull.
- **11:** The male: a wedge of a face, solved from photographs.
- **17:** The lid runs on past the eye.
- **18:** Refused. Too much changed at once.
- **20:** Built around a real skull. Accepted for now. Drawn in plainer light.

Our own renders of one wolf.

### The order for a head

1. **The real skull.** Build the head around it, [as in step 8](#step-8-build-the-head-around-the-real-skull). Then add muscle, then fur. Fur makes a wolf's head 200 to 240 mm wide on a skull of 135.
2. **Eyes, before any fur.** The slant of the slit, its dark corners and how far the upper lid covers the iris decide which animal people see.
3. **Snout from a true side photo.** A front view cannot tell a long level snout from a short one that hangs. In a real wolf, the way from eye to nose is 1.9 times the way from eye to eye. Ours was 1.57.
4. **Markings traced by hand.** Trace every spot, stripe and crease from a zoomed photograph. Noise never looks right.
5. **Ask somebody who was not told** which animal it is.

## Shape rules, checked one by one

Gemini suggested a set of rules against "potato sack" bodies. We tested each against data before using it.

| Rule | Verdict | Why |
| --- | --- | --- |
| Never build the trunk as one tube. The chest is deep and narrow and the belly is drawn up. | **Confirmed** | This took our lynx from 24 to about 12 kg. |
| Below the elbow and knee there is mostly bone and tendon. | **Supported** | It fits the outline of the lynx, and greyhound muscles get lighter towards the foot. |
| A tail is thin and nearly all hair. | **Plausible** | We have not measured one. |
| Wolves lack the muscle that lifts a dog's inner brow. | **Confirmed** | Four dissected wolves had only a small tendon there ([Kaminski et al. 2019](https://doi.org/10.1073/pnas.1820653116)). Coyotes do have the muscle ([Cunningham et al. 2024](https://doi.org/10.1098/rsos.241046)). |
| The ring muscle round a wolf's eye is denser and holds the lids tight. | **Not supported** | The same dissections found no difference in that muscle. |
| So a wolf has no heavy upper lid. | **Does not follow** | The missing muscle lifts the brow. Without it the brow sits lower, if anything. Go by photographs. |
| Hair is 40 to 120 mm on mane and tail. | **Too short for a wolf's mane** | The Alaskan guide gives 119 to 152 mm for the mane. We found no figure for tails. |
| Hair is 3 to 6 mm on nose and shins. A cat's belly pouch is loose skin and not fat. | **Not checked** | Look for a measured value before using either. |

### Asking an AI for reference pictures

Generated pictures help with looks: colour, texture, how layers sit. They invent bones, and ours doubled the cheekbones. Never take a size from them, and never put them in the repository. This prompt gives a sheet that is useful to look at.

```
One adult [ANIMAL], shown as a clean anatomical study sheet, plain grey background,
even light, no text. A 2 x 2 grid of the SAME animal in the SAME pose and camera:
top left the skeleton only; top right the muscles over the bones;
bottom left the animal shorn to bare skin; bottom right with its natural winter coat.
View: true side profile, standing square, all four feet visible, long lens, no perspective.
Correct proportions for the species. Symmetrical skull, one cheekbone on each side.
```

Make four sheets and change only the view: the whole body from the side, the head from the side, the head from the front, and one eye close up.

## What went wrong, and the check that now stops it

| What happened | The cause | The check | In step |
| --- | --- | --- | --- |
| **Lynx of 24 kg, wolf of over 100** | Flesh fitted to the outline of the fur, then furred again | Weigh the bare body before any hair | [Step 6](#step-6-weigh-it) |
| **Cow and bison like a stuffed sack** | One even tube, right in weight, with no ribs or hips | Point to ribs, hip and shoulder blade in clay | [Step 5](#step-5-add-what-shows-under-short-hair) |
| **Horse 18 cm too long** | Only the head had been compared | Body length against height, before anything else | [Step 3](#step-3-stand-the-bones-up) |
| **Rings on the legs, balls for knees** | Soft pieces swell where they meet | Softness 4 to 10 mm at joints | [Step 4](#step-4-build-the-bare-body-in-real-millimetres) |
| **Head like a box, 108 mm at the jaw** | Fur built into the skull | Bare jaw against the scan: 66 mm on a caracal | [Step 8](#step-8-build-the-head-around-the-real-skull) |
| **Muzzle too short** | Judged from the front only | Always lay a true side photograph as well | [Step 10](#step-10-lay-it-over-a-real-photograph) |
| **Face like a combed helmet** | Body-length hair on the face | A measured length for every region | [Step 11](#step-11-grow-the-coat-from-measured-hair) |
| **Coat like straw** | Single hairs, all parallel | Locks that overlap, crimped underfur | [Step 11](#step-11-grow-the-coat-from-measured-hair) |
| **Wolf looked startled or sad** | Eyes left until last, wrong slant and a wrong stand-in iris | Slit, dark corners and lid before the fur | [Step 9](#step-9-solve-the-head-from-photographs) |
| **Wolf 18 refused** | Snout, lids, ruff and colours changed together | One change a round, beside the last accepted one | [Step 12](#step-12-show-it-to-someone-one-change-at-a-time) |
| **Doubled cheekbones** | Sizes taken from a generated picture | Generated pictures for looks only | [Step 1](#step-1-collect-the-numbers-for-one-real-animal) |
| **Wolf 19: thin jaw, no throat, eyes that stick out** | The head was fitted to pictures and the skull was only glanced at | A real skull inside the head, and no bone may poke out | [Step 8](#step-8-build-the-head-around-the-real-skull) |

## Animals that are not four-legged mammals

The method stays the same: weigh, measure the frame, judge it bare, then dress it. The plan of the body changes.

| Group | Its own plan | Can it join the morph? |
| --- | --- | --- |
| **Birds** | Feathers placed one by one on wing bones, in `seabird::Kind` and one module per land bird | Partly. Trunk, neck, head and legs could share names. Wings could not. |
| **Bony fish** | One table of measures per kind, in `bony` | With each other, yes. To a mammal, not without a bridge. |
| **Whales and dolphins** | `whale::Rorqual` and `dolphin::Plan` | With each other, once their bones share names. |
| **Snakes, spiders, crabs, octopus** | `snake`, `spider`, `decapod`, `octopus` | Only within their own group. |

## What we still don't know

- Whether the new lynx will be accepted with its coat on. Its fur is unfinished, so this page doesn't show it.
- Whether the new cow, pig, boar, bison and buffalo look right. They now have ribs, hip bones and a shoulder blade that show, and they have not been accepted yet.
- How thick each muscle of a lynx is. The caracal table and the greyhound scan could answer much of it.
- What the two scans of real Canada lynx at MorphoSource show. They need a free account, and the page doesn't say which part of the body they cover.

## References

The biomedical papers were found through PubMed. "Not read in full" marks a paper where we saw only the summary. Except where a figure is said to be ours, check an exact number against the paper before you reuse it: some texts reached us as an automatic summary.

1. Czeibert K, Nagy, Csörgő et al. 2024. [High-resolution computed tomographic (HRCT) image series from 413 canid and 18 felid skulls](https://doi.org/10.1038/s41597-024-03572-x). Scientific Data. Source of the three skulls.
2. Stark, Fischer, Hunt et al. 2021. [A three-dimensional musculoskeletal model of the dog](https://doi.org/10.1038/s41598-021-90058-0). Scientific Reports. Head, belly and toe muscles are not in it.
3. Cuff, Sparkes, Randau et al. 2016. [The scaling of postcranial muscles in cats (Felidae) I: forelimb, cervical, and thoracic muscles](https://doi.org/10.1111/joa.12477) (not read in full). Journal of Anatomy.
4. Cuff, Sparkes, Randau et al. 2016. [The scaling of postcranial muscles in cats (Felidae) II: hindlimb and lumbosacral muscles](https://doi.org/10.1111/joa.12474). Journal of Anatomy.
5. Williams, Wilson, Rhodes et al. 2008. [Functional anatomy and muscle moment arms of the pelvic limb of an elite sprinting athlete: the racing greyhound](https://doi.org/10.1111/j.1469-7580.2008.00961.x). Journal of Anatomy.
6. Williams, Wilson, Daynes et al. 2008. [Functional anatomy and muscle moment arms of the thoracic limb of an elite sprinting athlete: the racing greyhound](https://doi.org/10.1111/j.1469-7580.2008.00962.x). Journal of Anatomy.
7. Campione, Evans 2012. [A universal scaling relationship between body mass and proximal limb bone dimensions in quadrupedal terrestrial tetrapods](https://doi.org/10.1186/1741-7007-10-60). BMC Biology.
8. Kaminski, Waller, Diogo et al. 2019. [Evolution of facial muscle anatomy in dogs](https://doi.org/10.1073/pnas.1820653116). PNAS.
9. Cunningham, Shankar, vonHoldt et al. 2024. [Coyotes can do ‘puppy dog eyes’ too: comparing interspecific variation in Canis facial expression muscles](https://doi.org/10.1098/rsos.241046). Royal Society Open Science.
10. Lavoie, Renard, Larivière 2019. [Lynx canadensis (Carnivora: Felidae)](https://doi.org/10.1093/mspecies/sez019) (not read in full). Mammalian Species.
11. Slough, Ward 1990. Yukon Department of Renewable Resources. [Lynx harvest study, 1988 to 89 progress report](https://emrlibrary.gov.yk.ca/emrlibrary/environment/lynx-harvest-study-1988-89-progress-report.pdf). Body measures and weights of Canada lynx.
12. Carrlee 2009. Alaska Fur ID Project. [Lynx](https://alaskafurid.wordpress.com/2009/11/02/lynx/). Hair lengths.
13. Alaska Department of Fish and Game. [Furs of Alaska Mammals, teacher’s guide](https://adfg.alaska.gov/static/education/educators/pdfs/furs_of_alaska_mammals_teachers_guide.pdf). Hair lengths.
14. The Virtual Museum of Life, BioScripts and Universidad de Sevilla 2013. [Skeleton of the Iberian lynx](http://thevirtualmuseumoflife.com/lynx). Bone lengths. Linked only, all rights theirs.

Fauna guide, part of Genny. Our code: [github.com/xirtus/foreplay](https://github.com/xirtus/foreplay). All animal models and renders on this page are our own, and the skulls are CC0.
