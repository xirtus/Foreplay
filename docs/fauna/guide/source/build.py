#!/usr/bin/env python3
"""Puts the Fauna guide together.

  build.py              ../index.html, and ../README.md for reading on GitHub
  build.py one FILE     everything in one HTML file, to send or publish

Text is in body.html, looks in ../style.css, the 3D figures in ../viewer.js and
their shapes in ../shapes.js. What changes as work goes on (the steps and their
status, weights, sources, checks, wolves, references) is a table in this file.
README.md needs the package markdownify.
"""
import base64
import pathlib
import random
import re
import sys

H = pathlib.Path(__file__).resolve().parent
G = H.parent
ONE = sys.argv[1:2] == ["one"]
WOLFPAPER = sys.argv[3] if len(sys.argv) > 3 else "../wolf/README.md"
E = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
TAG = {"proven": "Proven", "test": "In test", "plan": "Planned"}

# our litres, target kilograms
WEIGHTS = [("Lynx, rebuilt", 13.3, 12.9), ("Horse", 577, 539), ("Cow", 740, 685), ("Lioness", 217, 145), ("Leopard", 102, 65), ("Puma", 110, 69), ("Greyhound", 82.8, 51), ("Deer", 108, 63), ("Hare", 3.17, 1.68), ("Fox", 12.7, 6.7), ("Bobcat", 22.3, 11.2), ("Bear", 464, 212), ("Mouse", .050, .020), ("Wolf", 113, 44.7)]
f = lambda x: f"{x:.0f}" if x >= 30 else f"{x:.1f}" if x >= 1 else f"{x*1000:.0f} g"
kg = lambda x: f(x) if x < 1 else f(x) + " kg"
weights = "".join(f'<span>{n}</span><span class="cell"><i class="{"ok" if a/b < 1.25 else "bad"}" style="width:{a/b/3*100:.1f}%"></i></span><span class="v"><b>{a/b:.2f} ×</b> &nbsp;{kg(a)} for {kg(b)}</span>' for n, a, b in WEIGHTS)

pic = lambda n: "data:image/jpeg;base64," + base64.b64encode((G / "img" / n).read_bytes()).decode() if ONE else "img/" + n

# number, title, status, text, command, what must be true, what to do if not
STEPS = [
 ("Collect the numbers for one real animal", "proven", "<p>Write them down with their source beside them: length of every leg bone, nose to tail, height at the shoulder, neck girth, weight, and hair length for each region. Use one real adult and not an average of several.</p><p>Look first in museum skeleton atlases, wildlife agency reports and Mammalian Species accounts. Search PubMed for dissections. Then read what earlier threads learned about this kind of animal.</p>", None, "Every number has a source, and you have a weight.", "No bone lengths? Take the nearest relative of the same build, and write down that it is a stand-in."),
 ("Fetch a real skull", "proven", "<p>The free collection holds 413 dogs and wild dogs and 18 cats. It is one zip of 51 GB, but the script takes out a single skull of 35 to 180 MB in about a minute. The last line measures it and draws three views.</p><p>Look at the picture before you trust the height: some scans include the lower jaw and some hold it slightly open.</p>", "cd crates/foreplay-fauna/tools\npython3 skull_scan.py list CARA                       # names that fit\npython3 skull_scan.py fetch 173_C_CARA ~/skulls       # one skull\npython3 skull_scan.py measure ~/skulls/173_C_CARA.nii.gz", "You know the skull's length, its width across the cheekbones and its width at the jaw.", "No scan of your animal? Use the closest relative and scale it by skull length."),
 ("Stand the bones up", "proven", "<p>Set the joints as far apart as the bones are long. Check the whole animal in this order: body length against height, then the leg bones, then the angles. Our horse was 18 cm too long and nobody had noticed.</p>", None, "Every bone is within 5 percent of its measurement, and length against height matches.", "Fix the bones now. Flesh added over wrong joints has to be done again."),
 ("Build the bare body in real millimetres", "test", "<p>Write one table. Each row is a piece of flesh: its bone, where it starts and ends, its two radii, its width and its softness.</p><ul><li><b>Trunk:</b> a chain of about eleven short pieces, softness 8 mm. The chest is deep and narrow (width 0.6 to 0.75), and the belly is drawn up behind it.</li><li><b>On top, each as its own piece:</b> back muscles left and right of the spine, shoulder blade, triceps, haunch, front and back of the thigh, flank fold, calf, heel sinew.</li><li><b>Softness:</b> 14 to 26 mm where muscle runs into muscle, 4 to 10 mm at joints and feet. More than that makes lumps, because two soft parts swell by a quarter of their softness where they meet.</li></ul><p>The working example is <code>BARE</code> in <code>src/lynx.rs</code>.</p>", "// bone        from (mm)              to (mm)                r1    r2    width softness\n(Mid(CHEST),  [0.0, 377.0, 100.0],  [0.0, 374.0,  55.0],  87.0, 86.0, 0.68,  8.0),\n(Fore(1),     [54.0, 362.0, 208.0], [56.0, 250.0, 134.0], 30.0, 23.0, 0.62, 18.0),", "No fur anywhere in these numbers. Every radius is flesh or bone.", "A radius read off a photo needs the hair taken off first."),
 ("Add what shows under short hair", "test", "<p>Cows, horses, greyhounds and lions show their ribs, hip bones and the ridge of the shoulder blade. Add these as thin pieces with softness 3 to 8 mm. A thick coat hides them, so the lynx did without.</p><p>Soft flesh swallows such thin pieces. So <code>src/ridge.rs</code> pushes ribs, loin edge, tendons and grooves into the grown skin instead. The cow, pig, wild boar, bison and buffalo are the first animals built this way.</p>", None, "In grey clay you can point to the ribs, the hip and the shoulder blade.", "A smooth tube at the right weight is still a potato sack."),
 ("Weigh it", "proven", "<p>Count litres on a grid. One litre is about one kilogram. Add your animal's name to the list in <code>examples/weigh.rs</code>.</p>", "cargo run --release -p foreplay-fauna --example weigh -- lynx", "Within 10 percent of the real weight. For the lynx: 10 to 13 kg, and a neck 21 to 24 cm round.", "Too heavy means fur or padding is in the flesh. Go back to step 4, not on to the coat."),
 ("Judge it bare, in grey", "test", "<p>Draw it without coat or colour. Put it beside a short-haired animal of the same build, for a lynx the caracal, and beside a picture of a shorn one. Judge the outline first, then the hollows, then the joints.</p>", "cargo run --release -p foreplay-fauna --example clay -- lynx.png lynx 0.004 body\ncargo run --release -p foreplay-fauna --example clay -- head.png lynx", "Somebody who was not told names the animal. No rings, no balls for knees, no even tube.", "<b>No fur before this holds up.</b> Fur over a wrong body hides the fault and doubles the work."),
 ("Build the head around the real skull", "proven", f"""<p>Put the skull from step 2 inside the head at the same size, and look from a true side view and from the front. This comes before eyes, lids, colours and fur, because all of them sit on the bone.</p><figure class="inset"><img src="{pic("skull-inside-19-20.jpg")}" alt="The same real wolf skull drawn inside our wolf 19 and wolf 20, from the side. It sticks out of 19 at the jaw and forehead and fits 20 almost everywhere." width="1400" height="474"><figcaption><b>Our wolf 19, left, and 20, right, with the same real skull inside.</b> Yellow is bone. In 19 it sticks out under the jaw and at the forehead.</figcaption></figure><p>One look found what nineteen versions had missed: the lower jaw was about 12 mm too thin, the forehead lay too far back, which made the eyes stick out, and the throat started too far back.</p><p>Number 20 was built around the bone. The share of bone outside the head fell from 4.0 to 0.8 percent, and the side outline came from 10.7 to 4.1 mm off its reference. A sliver of bone still showed at the front of the chin. Number 21 left only a thin edge under the chin: 0.5 percent outside, and 4.0 mm off.</p><p><b>A good number is not enough.</b> A first try for 21 had only 0.3 percent of the bone outside, and the wolf had an underbite. So also compare close-ups of the chin and the eye with the reference. The full story is in <a href="{WOLFPAPER}">Making the wolf</a>.</p>""", None, "No bone pokes out anywhere. Jaw, forehead and brow all have room for muscle and skin over the bone, and the throat begins where the jaw ends. Close-ups of chin and eye match the reference too.", "Bone outside the skin? Move the skin, never the skull. Correct one place at a time."),
 ("Solve the head from photographs", "proven", "<p>Mark the same points on 10 to 14 calm photographs: front, three quarters and true side. The solver finds one shape and the camera of every photo. Hold the bare head against the skull from step 2. The method is laid out in <code>tools/README.md</code>.</p><p>With marks on 5 to 7 photos, the heads of raccoon, bear and mouse took about 15 minutes each.</p>", "cd crates/foreplay-fauna/tools\npython3 photo_points.py grid PHOTO.jpg grid.png     # read the points off this\npython3 photo_points.py solve marks/ANIMAL.json     # shape and cameras\npython3 photo_points.py miss  marks/ANIMAL.json     # our error in mm, point by point", "The mean miss is about 6 pixels on an 880 pixel photo, and the bare jaw is as wide as the skull says.", "One photo far worse than the rest has a mark on the wrong side."),
 ("Lay it over a real photograph", "proven", "<p>Draw ours from the photograph's own camera and blend the two half and half. Do the whole side view as well as the head. Use a <b>true profile</b>: a front view hides the depth of the snout.</p><p>The photograph shows fur, so the bare outline must sit inside it.</p>", "cd crates/foreplay-fauna/tools\nexport DUMP=ours.f32         # write every triangle once\ncargo run --release -p foreplay-fauna --example portrait -- x.png lynx-side 400 1\npython3 overlay.py views ours.f32 views.png 90,0        # read places off our animal\npython3 overlay.py lay   ours.f32 marks.json laid.png   # photo | ours | half and half", "The gap between bare body and outline is as wide as the hair stands off, everywhere.", "Gap wider than the hair: the body is wrong. Gap right and the outline still off: the hair is wrong."),
 ("Grow the coat from measured hair", "test", "<p>Set the length of each region from measurements. Never set it to whatever fills the outline. Long coats use two layers and overlapping locks; the function is <code>pelt</code> in <code>examples/portrait/beast.rs</code>. On the head, <code>mask::coat</code> takes the fur's depth off the solved face and gives it back as hair.</p><p>Render one picture at a time. Two at once run out of memory.</p>", "DRAFT=1 PLAIN=1 CLOUDY=1 cargo run --release -p foreplay-fauna \\\n   --example portrait -- lynx-side.png lynx-side 900 4", "Lynx: 50 to 55 mm on the back and 60 to 70 on the belly, and the outline now meets the photograph.", "Looks like straw? The hairs run too parallel: gather them into locks. Looks like a helmet? The face hair is too long."),
 ("Show it to someone, one change at a time", "proven", "<p>Compare the new version with the last accepted one, side by side, at 1000 pixels a head. Write down the single thing that changed. Keep every version and never overwrite one.</p>", None, "The person can say which is better, and you know why.", "Wolf 18 was refused because snout, lids, ruff and colours all changed together. Nobody could tell which one broke it."),
 ("Make it move, then record it", "proven", "<p>Instinct moves the skeleton. Check walk, run and turn, and check that a hunter still reaches its prey. Then write the numbers, their sources and what you learned into the animal's note, so that the next one starts further ahead.</p>", "cargo test --release -p foreplay-fauna --test animals", "Tests are green, feet stay where they are set down, and the note is written.", "If the test fails on a measure, check the measure before the test."),
]
def code(c): return f'<div class="code"><button type="button">Copy</button><pre><code>{E(c)}</code></pre></div>' if c else ""
steps = "".join(f'<article class="step" id="step-{i}"><div class="no">{i}</div><div><h3>{t}</h3><span class="tag {s}">{TAG[s]}</span>{x}{code(c)}</div><aside class="gate"><b>Go on only if</b><p>{g}</p><p class="no-go">{n}</p></aside></article>' for i, (t, s, x, c, g, n) in enumerate(STEPS, 1))

L = lambda u, t: f'<a href="{u}">{t}</a>'
SOURCES = [
 (L("https://simtk.org/projects/dogmodel", "Dog muscle model"), "Not opened, needs a free account. 134 muscles as lines from bone to bone, 84 joint movements. No thickness.", "MIT", "<b>Use</b> for where muscles attach."),
 (L("https://www.morphosource.org", "MorphoSource"), "Not opened, needs a free account. " + "Two scans of Canada lynx, " + L("https://www.morphosource.org/concern/media/000167463", "one") + " and " + L("https://www.morphosource.org/concern/media/000167464", "two") + ", 220 MB each. Bobcat bones, wolf and fox skulls, a bison skull.", "Each item its own; the two lynx scans permit commercial use", "<b>Most wanted next.</b>"),
 (L("https://doi.org/10.6084/m9.figshare.7240520.v1", "Greyhound hind leg CT"), "File list read. 1,900 slices from hip to toes, 498 MB. No chest.", "None stated", "<b>Measure only.</b> Good for the thickness of thigh and shin."),
 (L("https://doi.org/10.6084/m9.figshare.7240547.v2", "Greyhound sit to stand"), "File list read. Movement and force recordings, 7.5 GB.", "None stated", "Not needed for shape."),
 (L("https://doi.org/10.1111/joa.12474", "Cat muscles, Cuff et al."), "Weights and lengths of single muscles in nine kinds of cat. We found this one ourselves. Tables not read yet.", "Paper; cite the numbers", "<b>Use</b> for cat muscles."),
 (L("https://doi.org/10.1111/j.1469-7580.2008.00961.x", "Greyhound dissections, Williams et al."), "Weights of the muscles in front and hind legs of racing greyhounds. We found these ourselves.", "Paper; cite the numbers", "<b>Use</b> for dog legs."),
 (L("https://sketchfab.com", "Sketchfab"), "Lynx, bobcat and fox bones from museums, and a young cow's skeleton. Needs an account.", "Each model its own, mostly CC BY", "Extra views, with credit."),
 (L("https://huggingface.co/datasets/Chunyi99/AnimalLift", "AnimalLift"), "Two wolves opened. Both share one smooth mesh of 3,889 points, without ribs or muscles.", "CC BY-NC-ND 4.0", "Private study only. No use for measuring."),
 ("SMAL, SMALR, SMALify, Animal3D", "Not opened. Average body shapes, with the fur included.", "The model: non-commercial research", "Private study only. Low value, since the fur is part of the shape."),
 (L("https://vanat.ahc.umn.edu/mriHeadAtlas/", "Canine head MRI, Minnesota"), "The page exists. Contents not looked at.", "Not checked", "Open question."),
 (L("https://doi.org/10.6084/m9.figshare.29039192", "Yorkshire terrier head"), "One 2.2 kg dog with a head injury and a large swelling.", "None stated", "<b>Do not use.</b> It is not a healthy head."),
]
sources = "".join(f'<tr><td><b>{a}</b></td><td>{b}</td><td data-l="Licence">{c}</td><td>{d}</td></tr>' for a, b, c, d in SOURCES)

CC = lambda k, v="4.0": L("https://creativecommons.org/publicdomain/zero/1.0/", "CC0, free for anything") if k == "0" else L(f"https://creativecommons.org/licenses/{k}/{v}/", f"CC {k.upper()} {v}")
OFD = "https://doi.org/10.48370/OFD/"
# Free data that we really used: name and link, what it gave us, how its makers want to be cited, licence. Every licence was read at its source on 26 December 2026.
THANKS = [
 (L("https://doi.org/10.6084/m9.figshare.c.7296568.v1", "CT scans of 413 canid and 18 felid skulls"), "The best gift of all. Its grey wolf set the forehead, jaw and chin of our wolf after nineteen versions without it. Its caracal showed that our lynx was far too wide at the jaw, and its red fox gave our fox a lower jaw of the right depth.", "Czeibert, Nagy, Csörgő, Donkó, Petneházy, Csóka, Garamszegi, Kolm, Kubinyi 2024, " + L("https://doi.org/10.1038/s41597-024-03572-x", "Scientific Data 11, 753"), CC("0")),
 (L("https://doi.org/10.5066/P9TVK3PX", "Body measurements of polar bears, 1981 to 2017"), "Length, chest girth, skull width, tail and weight of wild bears. Our polar bear has the length, girth and weight of its grown females.", "Rode 2020, U.S. Geological Survey", CC("0")),
 (L("https://neuroimage.usc.edu/neuro/Digimouse", "Digimouse"), "A whole mouse of 28 g in CT, with every bone marked. It gave our mouse its skull, the bare skin over it and the lengths of its leg bones.", "Dogdas, Stout, Chatziioannou, Leahy 2007, " + L("https://doi.org/10.1088/0031-9155/52/3/003", "Physics in Medicine and Biology 52, 577 to 587"), "Free to use as you wish; its makers ask for the citation"),
 (L("https://doi.org/10.5281/zenodo.21861111", "The skeleton of the brown bear"), "Tables of every bone, for males and females. Our bear's legs were set to them.", "Ruzhanova-Gospodinova 2026, Zenodo", CC("by")),
 (L("https://doi.org/10.5281/zenodo.21172082", "Brown bear skull"), "A whole skull with its jaw. Laid over photographs of living bears, it showed how much muscle and skin lie on the bone of the bridge and brow.", "Scan the World 2026, Zenodo", CC("by-nc-sa")),
 (L("https://doi.org/10.5281/zenodo.10302350", "Horse skull"), "Laid inside our horse's head, to check the bone under the eye, bridge and jaw.", "matousekfoto, for the Municipal Museum of Ústí nad Labem, 2020, Zenodo", CC("by")),
 ("Skulls of " + L(OFD + "CR4JZV", "cow") + ", " + L(OFD + "BZJSSC", "pig") + ", " + L(OFD + "QZW2BR", "wild boar") + " and " + L(OFD + "OKSAL2", "European bison"), "They went inside five heads. They showed that our boar's forehead lay 40 mm above the bone and that our cow's jaw was up to 16 mm too thin. The bison also stood in for its American cousin and for the African buffalo.", "Mammal Research Institute, Polish Academy of Sciences 2022, zoological collection nos. 146091, 171882, 1255 and 113213, Open Forest Data", CC("by")),
 (L("https://3d.si.edu/object/3d/bison-bison-linnaeus-c-metatarsal%3A70a0f74e-4ce4-4019-8740-922d95890db8", "Leg bones of American bison and cattle"), "Thigh, shin and cannon bone, from which our bison and cow got the length of their hind legs.", "Smithsonian Institution, Smithsonian 3D", CC("0")),
 (L("https://data.public.lu/en/datasets/photogrammetric-3d-scan-of-a-giraffe-skeleton/", "Giraffe skeleton"), "An adult male, bone by bone. The shoulder blade, six leg bones and the ribs of our giraffe are measured from it, and it checked the length of the head against the height.", "Musée national d'histoire naturelle Luxembourg 2026, MNHNL 132557", CC("by")),
 (L("https://www.artec3d.com/3d-models/giraffe-skull", "Giraffe skull"), "The skull that our giraffe's head was fitted round.", "Giraffe skull by Artec 3D", CC("by")),
 (L("https://doi.org/10.5281/zenodo.21244897", "Young alligator, whole head in CT"), "It shows how wide an alligator's head is with its skin on.", "Witmer Lab, Ohio University; shared by Scan the World 2026, Zenodo", CC("by-nc-sa")),
 (L("https://doi.org/10.5281/zenodo.10271627", "Saltwater crocodile skull"), "Its side line confirmed that of our Nile crocodile.", "D'Arcy Thompson Zoology Museum, University of Dundee, 2017, DUNUC 1520, Zenodo", CC("by-nc-sa", "2.0")),
 (L("https://digimorph.geo.utexas.edu/specimens/Crocuta_crocuta/female/", "Spotted hyena skull"), "CT slices anyone can look through. They showed that our first hyena head was about 12 percent too large.", "Owen 2006, &quot;Crocuta crocuta&quot;, Digital Morphology, University of Texas at Austin, USNM 164506", "Copyright of its makers; open to view, and we only viewed and measured"),
 (L("https://thevirtualmuseumoflife.com/lynx/", "Skeleton of the Iberian lynx"), "Every leg bone and vertebra measured. The new lynx stands on these lengths.", "The Virtual Museum of Life, BioScripts and Universidad de Sevilla 2013", "None stated, so we link to it and cite the lengths"),
 (L("https://doi.org/10.1111/ele.13898", "AVONET"), "Bill, wing, tail and leg of every kind of bird. Our crow, owl, gull, tern, pelican, cormorant, frigatebird, toucan and macaw have their sizes from it.", "Tobias, Sheard, Pigot et al. 2022, Ecology Letters 25, 581 to 597", CC("by") + " (the paper)"),
 (L("https://www.gbif.org/occurrence/1039103235", "Blue morpho") + " and " + L("https://www.gbif.org/occurrence/4506648867", "monarch"), "Two pinned butterflies. The edges and veins of our wings were measured on them.", "Yale Peabody Museum, YPM ENT 417146, photograph by Paul Shamble; UC Santa Barbara Invertebrate Zoology Collection, UCSB-IZC00045250", CC("0")),
 (L("https://search.library.wisc.edu/digital/AVetAnatImgs", "Plates of animal anatomy for artists"), "Drawn around 1900 and still the clearest view of the muscles, lids and ears of a horse and a cow.", "Ellenberger, Baum, Dittrich; University of Wisconsin-Madison Libraries, Veterinary Anatomical Illustrations", "The plates are out of copyright by age; the library lets anyone use its images for teaching and research"),
 (L("https://www.inaturalist.org", "iNaturalist"), "Thousands of people photograph wild animals and share where and when. Most of our faces were solved from their pictures, and many outlines and patterns were measured on photographs that they gave away as CC0.", "The observers of iNaturalist", "Each photograph has its own; none of them is in the repository or on this page"),
 (L("https://www.inaturalist.org/observations/72319326", "A hen and her chick"), "Sharp photographs of both on one shore, by Rachel Stringham. The outlines of our hen and of our chick follow them.", "iNaturalist observation 72319326", CC("by")),
 (L("https://www.inaturalist.org/observations/37180539", "Rooster in profile"), "A sharp photograph from the side, given away freely. The outlines of our rooster's comb, wattle and ear lobe follow it.", "iNaturalist observation 37180539", CC("0")),
 (L("https://www.inaturalist.org/observations/192676471", "Red-tailed hawks") + " (also " + L("https://www.inaturalist.org/observations/256220199", "in profile") + " and " + L("https://www.inaturalist.org/observations/411634279", "from below") + ")", "Sharp photographs by Cricket Raspet, tcantrell52 and Britt Wren. The outline of our hawk's head and bill, and its marks, follow them.", "iNaturalist observations 192676471, 256220199, 411634279", CC("by")),
 (L("https://doi.org/10.5066/P9A5IXCM", "Midcontinent sandhill cranes, measured"), "Bill, shank and wing of hundreds of wild cranes, bird by bird. Our crane has the means of the greater ones.", "U.S. Geological Survey, Northern Prairie Wildlife Research Center, doi 10.5066/P9A5IXCM", "Public domain (U.S. Government work)"),
 (L("https://www.inaturalist.org/observations/116459138", "A sandhill crane in profile") + " (also " + L("https://www.inaturalist.org/observations/421131078", "standing") + " and " + L("https://www.inaturalist.org/observations/151358689", "in the air") + ")", "Sharp photographs, the first by Siddarth Machado, the others given away freely. The outline of our crane, its colours and the hang of its feathers follow them.", "iNaturalist observations 116459138, 421131078, 151358689", CC("by") + ", " + CC("0")),
 ("Side views of twenty more: " + ", ".join(L(f"https://www.inaturalist.org/observations/{n}", a) for a, n in [("mallard", 262157562), ("greylag goose", 151742738), ("wild turkey", 38556986), ("bighorn ram", 84541399), ("llama", 420498582), ("red deer", 405823358), ("bullfrog", 30891108), ("toad", 168186111), ("desert tortoise", 332383257), ("Komodo dragon", 254724725), ("axolotl", 420956330), ("platypus", 67233845), ("pangolin", 341230008), ("bat", 153383910), ("stag beetle", 148179958), ("wood ant", 90050073), ("firefly", 13888577), ("luna moth", 71094596), ("pond skater", 11142696), ("scorpion", 43213816)]), "One sharp photograph of each gave its outline, its joints and its colours. We measured on them and copied nothing.", "iNaturalist observations by their photographers", "Free licences and others; only looked at"),
]
thanks = "".join(f'<tr><td><b>{a}</b></td><td>{b}</td><td data-l="Cite">{c}</td><td data-l="Licence">{d}</td></tr>' for a, b, c, d in THANKS)
P = lambda d, t: L("https://doi.org/" + d, t)
STUDIES = [
 ("Wolf", "skull measures of wolves in Nunavut; how a male's skull differs from a female's", L("https://gov.nu.ca/sites/default/files/publications/2022-01/wolf%20morphology%20-%20final%20wildlife%2011.pdf", "Krizan 2005, Government of Nunavut") + "; " + P("10.4098/at.arch.93-21", "Okarma and Buchalczyk 1993")),
 ("Lynx", "body, tail, neck and weight; length of the hair", L("https://emrlibrary.gov.yk.ca/emrlibrary/environment/lynx-harvest-study-1988-89-progress-report.pdf", "Slough and Ward 1990, Yukon") + "; " + L("https://alaskafurid.wordpress.com/2009/11/02/lynx/", "Carrlee 2009, Alaska Fur ID Project")),
 ("Dogs", "shoulder heights of breeds", P("10.1007/s00335-008-9153-6", "Sutter et al. 2008")),
 ("Brown bear", "size and girth of 55 males; its gaits", P("10.2307/3504138", "Pasitschniak-Arts 1993") + "; " + P("10.1242/jeb.121806", "Shine et al. 2015")),
 ("Horse", "twelve skulls; the lengths of the leg bones", P("10.3390/ani10061002", "Merkies et al. 2020") + "; " + L("https://teikyo-bunkazai.com/application/files/6617/4539/2021/2313.pdf", "Uetsuki, Teikyo University")),
 ("Giraffe", "the skull of a Masai cow; its gallop", P("10.1371/journal.pone.0315043", "Kargopoulos et al. 2024") + "; " + P("10.7717/peerj.6312", "Basu et al. 2019")),
 ("Elephant and hippo", "the footfalls and the speed of the largest walkers", P("10.1038/422493a", "Hutchinson et al. 2003") + "; " + P("10.7717/peerj.17675", "Hutchinson and Pringle 2024")),
 ("Nile crocodile", "heads of 322 wild ones", L("https://researchspace.ukzn.ac.za/handle/10413/13305", "Warner 2015, University of KwaZulu-Natal")),
 ("Dolphins, manatee, hammerhead", "beat and width of the tail; why a hammerhead swims on its side", P("10.1242/jeb.201.20.2867", "Fish 1998") + "; " + P("10.1242/jeb.02790", "Kojeszewski and Fish 2007") + "; " + P("10.1038/ncomms12289", "Payne et al. 2016")),
 ("Birds' lids", "which lid moves when a bird blinks, pecks or sleeps", P("10.3390/ani13233656", "Morris and Parsons 2023")),
 ("Birds' lids", "how long a blink takes, in grackles", P("10.1098/rsbl.2020.0786", "Yorzinski 2020")),
 ("Chickens", "the order of the feet when they scratch the ground (a preprint, not yet reviewed)", P("10.21203/rs.3.rs-10362834/v1", "Liu 2026")),
 ("Rooster", "a crow has four parts, and how long the last one is", P("10.1098/rstb.2024.0199", "Wright, Westander and Jensen 2025")),
 ("Hen", "weight, chest, breast, shank and toe of village hens", P("10.14202/vetworld.2021.1665-1676", "Maharani et al. 2021")),
 ("Rooster", "weight, chest, shank, toe and wing of village cocks", P("10.14202/vetworld.2021.1665-1676", "Maharani et al. 2021")),
 ("Hummingbird, honey bee, pelican", "the stroke and the beat of the wing", P("10.1242/jeb.005686", "Tobalske et al. 2007") + "; " + P("10.1073/pnas.0506590102", "Altshuler et al. 2005") + "; " + P("10.1242/jeb.135.1.431", "Hainsworth 1988")),
 ("Any four-legged animal", "its weight from two bones", P("10.1186/1741-7007-10-60", "Campione and Evans 2012")),
]
studies = "".join(f'<tr><td><b>{a}</b></td><td>{b[0].upper() + b[1:]}</td><td>{c}</td></tr>' for a, b, c in STUDIES)

MUS = [("Head", "#e39a86", "masseter, temporalis, buccinator, zygomaticus, levator of the upper lip, levator of nose and lip, depressor of the lower lip"), ("Neck", "#d9776a", "splenius, sternocephalicus, brachiocephalicus, scalenus, trapezius (neck), serratus ventralis (neck)"), ("Trunk", "#c2453f", "longissimus dorsi, latissimus dorsi, trapezius, serratus ventralis (chest), external oblique, rectus abdominis"), ("Front leg", "#b3262c", "supraspinatus, infraspinatus, deltoid, pectoralis, deep pectoralis, long and lateral triceps, biceps brachii, brachialis, extensor carpi radialis, front digital extensor, ulnaris lateralis, flexor carpi radialis, front digital flexors"), ("Hind leg", "#8f1d2c", "gluteus medius, tensor fasciae latae, biceps femoris, semitendinosus, semimembranosus, gracilis, sartorius, quadriceps, gastrocnemius, long digital extensor, deep digital flexor")]
assert sum(m.count(",") + 1 for _, _, m in MUS) + 1 == 44  # "long and lateral triceps" are two
muscles = "".join(f'<div><b><i style="background:{c}"></i>{n}</b>{m[0].upper() + m[1:]}.</div>' for n, c, m in MUS)

WOLF = [("01", "The first head, judged by eye."), ("05", "Rebuilt on the proportions of a real skull."), ("11", "The male: a wedge of a face, solved from photographs."), ("17", "The lid runs on past the eye."), ("18", "Refused. Too much changed at once."), ("20", "Built around a real skull. Accepted for now. Drawn in plainer light.")]
wolves = "".join(f'<figure><img src="{pic(f"wolf-{n}.jpg")}" alt="Our wolf, version {int(n)}" width="560" height="605"><figcaption><b>{int(n)}</b>{t}</figcaption></figure>' for n, t in WOLF)

CHECKS = [
 ("Lynx of 24 kg, wolf of over 100", "Flesh fitted to the outline of the fur, then furred again", "Weigh the bare body before any hair", 6),
 ("Cow and bison like a stuffed sack", "One even tube, right in weight, with no ribs or hips", "Point to ribs, hip and shoulder blade in clay", 5),
 ("Horse 18 cm too long", "Only the head had been compared", "Body length against height, before anything else", 3),
 ("Rings on the legs, balls for knees", "Soft pieces swell where they meet", "Softness 4 to 10 mm at joints", 4),
 ("Head like a box, 108 mm at the jaw", "Fur built into the skull", "Bare jaw against the scan: 66 mm on a caracal", 8),
 ("Muzzle too short", "Judged from the front only", "Always lay a true side photograph as well", 10),
 ("Face like a combed helmet", "Body-length hair on the face", "A measured length for every region", 11),
 ("Coat like straw", "Single hairs, all parallel", "Locks that overlap, crimped underfur", 11),
 ("Wolf looked startled or sad", "Eyes left until last, wrong slant and a wrong stand-in iris", "Slit, dark corners and lid before the fur", 9),
 ("Wolf 18 refused", "Snout, lids, ruff and colours changed together", "One change a round, beside the last accepted one", 12),
 ("Doubled cheekbones", "Sizes taken from a generated picture", "Generated pictures for looks only", 1),
 ("Wolf 19: thin jaw, no throat, eyes that stick out", "The head was fitted to pictures and the skull was only glanced at", "A real skull inside the head, and no bone may poke out", 8),
]
checks = "".join(f'<tr><td><b>{a}</b></td><td data-l="Cause">{b}</td><td data-l="Check">{c}</td><td><a href="#step-{d}">Step {d}</a></td></tr>' for a, b, c, d in CHECKS)

D = lambda d, t: f'<a href="https://doi.org/{d}">{t}</a>'
NR = " (not read in full)"
REFS = [
 "Czeibert K, Nagy, Csörgő et al. 2024. " + D("10.1038/s41597-024-03572-x", "High-resolution computed tomographic (HRCT) image series from 413 canid and 18 felid skulls") + ". Scientific Data. Source of the three skulls.",
 "Stark, Fischer, Hunt et al. 2021. " + D("10.1038/s41598-021-90058-0", "A three-dimensional musculoskeletal model of the dog") + ". Scientific Reports. Head, belly and toe muscles are not in it.",
 "Cuff, Sparkes, Randau et al. 2016. " + D("10.1111/joa.12477", "The scaling of postcranial muscles in cats (Felidae) I: forelimb, cervical, and thoracic muscles") + NR + ". Journal of Anatomy.",
 "Cuff, Sparkes, Randau et al. 2016. " + D("10.1111/joa.12474", "The scaling of postcranial muscles in cats (Felidae) II: hindlimb and lumbosacral muscles") + ". Journal of Anatomy.",
 "Williams, Wilson, Rhodes et al. 2008. " + D("10.1111/j.1469-7580.2008.00961.x", "Functional anatomy and muscle moment arms of the pelvic limb of an elite sprinting athlete: the racing greyhound") + ". Journal of Anatomy.",
 "Williams, Wilson, Daynes et al. 2008. " + D("10.1111/j.1469-7580.2008.00962.x", "Functional anatomy and muscle moment arms of the thoracic limb of an elite sprinting athlete: the racing greyhound") + ". Journal of Anatomy.",
 "Campione, Evans 2012. " + D("10.1186/1741-7007-10-60", "A universal scaling relationship between body mass and proximal limb bone dimensions in quadrupedal terrestrial tetrapods") + ". BMC Biology.",
 "Kaminski, Waller, Diogo et al. 2019. " + D("10.1073/pnas.1820653116", "Evolution of facial muscle anatomy in dogs") + ". PNAS.",
 "Cunningham, Shankar, vonHoldt et al. 2024. " + D("10.1098/rsos.241046", "Coyotes can do ‘puppy dog eyes’ too: comparing interspecific variation in Canis facial expression muscles") + ". Royal Society Open Science.",
 "Lavoie, Renard, Larivière 2019. " + D("10.1093/mspecies/sez019", "Lynx canadensis (Carnivora: Felidae)") + NR + ". Mammalian Species.",
 'Slough, Ward 1990. Yukon Department of Renewable Resources. <a href="https://emrlibrary.gov.yk.ca/emrlibrary/environment/lynx-harvest-study-1988-89-progress-report.pdf">Lynx harvest study, 1988 to 89 progress report</a>. Body measures and weights of Canada lynx.',
 'Carrlee 2009. Alaska Fur ID Project. <a href="https://alaskafurid.wordpress.com/2009/11/02/lynx/">Lynx</a>. Hair lengths.',
 'Alaska Department of Fish and Game. <a href="https://adfg.alaska.gov/static/education/educators/pdfs/furs_of_alaska_mammals_teachers_guide.pdf">Furs of Alaska Mammals, teacher’s guide</a>. Hair lengths.',
 'The Virtual Museum of Life, BioScripts and Universidad de Sevilla 2013. <a href="http://thevirtualmuseumoflife.com/lynx">Skeleton of the Iberian lynx</a>. Bone lengths. Linked only, all rights theirs.',
]
refs = "".join(f"<li>{r}</li>" for r in REFS)

def fur():
    import math; random.seed(4); W, Y, S = 1060, 262, 4.4; o = []
    def hair(x, L, lean, col, w, wave=0):
        # a hair leaves the skin at `lean` degrees above it and lies down a little more towards its tip
        p = [(x, Y)]; a = math.radians(lean); n = 12
        for i in range(1, n + 1): t = i / n; b = a * (1.16 - .30 * t); q = p[-1]; p.append((q[0] + L * S / n * math.cos(b), q[1] - L * S / n * math.sin(b) + (wave * math.sin(i * 2.4 + x) if i < n else 0)))
        return p
    line = lambda p, col, w: f'<path d="M{" ".join(f"{a:.0f},{b:.0f}" for a, b in p)}" stroke="{col}" stroke-width="{w}"/>'
    for i in range(210): o.append(line(hair(20 + i * 3.65, random.uniform(30, 40), random.uniform(28, 46), 0, 0, 1.7), random.choice(["#b9a692", "#a8937d", "#c9b9a7"]), 1.1))
    for i in range(62):
        p = hair(22 + i * 12.4 + random.uniform(-3, 3), random.uniform(50, 55), random.uniform(32, 38), 0, 0)
        o += [line(p[:6], "#4a3b30", 2.1), line(p[5:10], "#d8c4a4", 2), line(p[9:], "#1c1714", 1.5)]
    X = 20
    t = lambda x, y, s, a="start", b="": f'<text x="{x}" y="{y}" text-anchor="{a}" {b}>{s}</text>'
    top = Y - 30 * S
    return f'''<div style="overflow-x:auto"><svg class="draw" style="min-width:760px" viewBox="0 0 {W+20} 330" role="img" aria-label="Cross section of a lynx coat: hairs 52 millimetres long lean over and lift the outline by about 30 millimetres" font-family="Public Sans,sans-serif" font-size="15"><g fill="none" stroke-linecap="round">{"".join(o)}</g><rect x="0" y="{Y}" width="980" height="16" fill="#e3a79b"/>{t(0, Y+40, "Bare skin. The body you build ends here.", b='font-weight="650"')}
<g stroke="#0b4f8a" stroke-width="1.6"><path d="M1002 {Y}V{top}M995 {Y}h14M995 {top}h14" fill="none"/></g><path d="M0 {top}H980" stroke="#0b4f8a" stroke-width="1.6" stroke-dasharray="7 5"/>{t(1015, (Y+top)/2, "30", b='fill="#0b4f8a" font-weight="700"')}{t(1015, (Y+top)/2+17, "mm", b='fill="#0b4f8a" font-weight="700"')}
{t(0, 24, "The outline a photograph shows", b='fill="#0b4f8a" font-weight="650"')}<path d="M110 32V{top-5}" stroke="#0b4f8a"/>{t(520, 24, "Guard hair, 50 to 55 mm: dark root, pale band, dark tip")}<path d="M870 32V{top+14}" stroke="#10131a"/>{t(520, 48+12, "Underfur, 30 to 40 mm, crimped", b='')}<path d="M545 66V{Y-62}" stroke="#10131a"/>
<path d="M760 {Y+34}h{20*S}M760 {Y+28}v12M{760+20*S} {Y+28}v12" stroke="#10131a" stroke-width="1.6"/>{t(760+20*S+10, Y+40, "20 mm")}</svg></div>'''

UI = r'''
{
  for (const b of document.querySelectorAll(".code button")) b.addEventListener("click", async () => { const t = b.nextElementSibling.textContent; try { await navigator.clipboard.writeText(t); b.textContent = "Copied"; } catch { const r = document.createRange(); r.selectNodeContents(b.nextElementSibling); const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = "Selected"; } setTimeout(() => b.textContent = "Copy", 1600); });
  const v = i => parseFloat(document.getElementById(i).value), out = document.getElementById("c-out");
  const work = () => { const h = v("c-h"), f = v("c-f"), l = v("c-l"), t = v("c-t"), s = [];
    if (h > 0 && f > 0) { const m = 10 ** (2.749 * Math.log10(h + f) - 1.104) / 1000, n = x => x >= 30 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x.toFixed(2); s.push(`Target about ${n(m)} kg. Expect ${n(m * .75)} to ${n(m * 1.25)}, so the bare body should hold about ${n(m)} litres.`); }
    if (l >= 0) { const d = l * .58; s.push(`The coat stands about ${d.toFixed(0)} mm off the skin.`); if (t > 0) s.push(t > 2 * d ? `So the bare trunk is about ${(t - 2 * d).toFixed(0)} mm high, not ${t.toFixed(0)}.` : "The hair is longer than the trunk allows. Check both numbers."); }
    out.textContent = s.join(" ") || "Enter both bone girths for a target weight, or the hair and trunk for the bare outline."; };
  for (const i of ["c-h", "c-f", "c-l", "c-t"]) document.getElementById(i).addEventListener("input", work);
}
'''
body = (H / "body.html").read_text()
PIECES = dict(weights=weights, steps=steps, sources=sources, thanks=thanks, studies=studies, muscles=muscles, wolves=wolves, checks=checks, refs=refs, fur=fur(), wolfpaper=WOLFPAPER)
page = body
for k, x in PIECES.items():
    assert "{{" + k + "}}" in page, k
    page = page.replace("{{" + k + "}}", x)

ABOUT = "Research paper and step by step manual for Fauna, the animal side of Genny in Foreplay: how to grow an animal from bones, muscle and bare skin to fur, with checks, commands, sources and licences, real skull scans, hair lengths, muscle data, shared bone and muscle names, and a first morph between ten animals."
FONTS = "https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400..700&family=Public+Sans:wght@400..700&family=JetBrains+Mono&display=swap"


def html():
    read = lambda n: (G / n).read_text()
    look = f"<style>{read('style.css')}</style>" if ONE else '<link rel="stylesheet" href="style.css">'
    code = "".join(f"<script>{read(n)}</script>" if ONE else f'<script src="{n}"></script>' for n in ("shapes.js", "viewer.js"))
    names = "".join(f'<meta name="{n}" content="{ABOUT}">' for n in (["claude:search"] if ONE else ["description"]))
    return f'<!DOCTYPE html>\n<html lang="en" data-theme="light"><head><meta charset="utf-8"><title>Fauna guide</title>{names}<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="{FONTS}" rel="stylesheet">{look}</head><body>{page}<script>{UI}</script>{code}</body></html>\n'


def markdown():
    """The same text for GitHub, which shows neither scripts nor our style sheet."""
    from markdownify import markdownify

    t = body
    rows = "".join(f"<tr><td>{n}</td><td>{kg(a)}</td><td>{kg(b)}</td><td>{a / b:.2f} ×</td></tr>" for n, a, b in WEIGHTS)
    t = re.sub(r'<div class="wt".*?</div>', "<table><thead><tr><th>Animal</th><th>Ours</th><th>Target</th><th>Ours / target</th></tr></thead><tbody>" + rows + "</tbody></table>", t, flags=re.S)
    flat = "".join(f'<h3 id="step-{i}">Step {i}. {x[0]}</h3><p><b>{TAG[x[1]]}</b></p>{x[2]}' + (f"<pre><code>{E(x[3])}</code></pre>" if x[3] else "") + f"<blockquote><p><b>Go on only if:</b> {x[4]}</p><p><b>If not:</b> {x[5]}</p></blockquote>" for i, x in enumerate(STEPS, 1))
    t = t.replace("{{steps}}", flat).replace("{{fur}}", '<p><img src="img/coat.jpg" alt="Cross section of a lynx coat: hairs 52 mm long lift the outline by about 30 mm"></p>')
    t = t.replace("{{wolves}}", "<p>" + " ".join(f'<img src="img/wolf-{n}.jpg" alt="Our wolf, version {int(n)}">' for n, _ in WOLF) + "</p><ul>" + "".join(f"<li><b>{int(n)}:</b> {x}</li>" for n, x in WOLF) + "</ul>")
    for k, x in PIECES.items():
        t = t.replace("{{" + k + "}}", x)
    t = re.sub(r"<nav.*?</nav>|<div class=\"calc\">.*?</output>|<h3>Before you start: a starter sheet</h3>\s*<p>.*?</p>|<svg id.*?</svg>|<input[^>]*>|<div class=\"dial\">.*?(?=<p class=\"by\">)|<div class=\"row\".*?</div>|<button.*?</button>", "", t, flags=re.S)
    t = re.sub(r'<p>Fill in what you have measured\..*?</p>', "", t, flags=re.S)
    t = re.sub(r'<span class="tag \w+">(.*?)</span>', r"<b>\1:</b>", t)
    for n, a in (("lynx", "Our bare lynx in grey clay with its bone lengths, beside the coat it carries"), ("skull", "Three real skulls: grey wolf, red fox and caracal"), ("morph", "Ten animals from one mesh, bodies and faces")):
        t = re.sub(rf'<canvas id="{n}".*?</canvas>', f'<p><img src="img/{n}.jpg" alt="{a}"></p>', t)
    t = re.sub(r'<canvas id="face".*?</canvas>', "", t).replace(" Drag to turn it.", "").replace("<h1>Fauna</h1>", "<h1>Fauna guide</h1>")
    t = t.replace(" The black line is a perfect match. Hatched red is more than a quarter too heavy.", "").replace(" The blue shell is its coat, as deep as it looks from outside.", " On the right, in blue, its coat as deep as it looks from outside.")
    slug = lambda m: "#" + re.sub(r"[^a-z0-9 -]", "", f"step {m[1]}. {STEPS[int(m[1]) - 1][0]}".lower()).replace(" ", "-")
    t = re.sub(r"#step-(\d+)", slug, t)
    t = re.sub(r'href="#(?!step-)([\w-]+)"', lambda m: 'href="index.html"', t)
    t = markdownify(t, heading_style="ATX", bullets="-", strip=["span"])
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    head, rest = t.split("\n", 1)
    return head + "\n\nThis is the text of the guide. Open [index.html](index.html) from a copy of the repository for the figures that turn and morph and for the starter sheet.\n" + rest + "\n"


if ONE:
    pathlib.Path(sys.argv[2]).write_text(html())
else:
    (G / "index.html").write_text(html())
    (G / "README.md").write_text(markdown())
