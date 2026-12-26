# Making the wolf

Twenty-one versions of one grey wolf's head, and what finally made it look right: build around a real skull, add muscle, then fur, and lay every version over a reference before anyone judges it.

Written 25 December 2026. For whole animals, bodies included, read the [Fauna guide](../guide/README.md).

## The result

From nose to throat, the side outline of number 21 lies 4 mm from the reference on average. Number 17, the version before the skull work, was 19 mm off.

The wolf is grown by code in [foreplay-fauna](../../../crates/foreplay-fauna), hair by hair. No photograph, scan or outside model is inside it. The references were studied and measured. They are not in this repository, and neither are pictures of them.

## Twenty-one versions

The face improved each time a real measurement replaced a guess. Green frames mark the four versions that were kept.

![All twenty-one versions of the wolf's face, numbered, each with one line on what changed or was wrong, and number 21 from the side and close up](img/versions.jpg)

The jumps came from these steps:

- **6:** the same points marked on 13 photographs of real wolves, and one head solved from all of them. Eyes and nose then lay within about 7 mm of the real animals.
- **9 and 10:** our wolf drawn from the same camera as a photograph and laid on top of it. This version became the female.
- **15 to 17:** the same overlay on a front view made for this purpose.
- **20:** a scanned skull laid inside the head.
- **21:** the front of the jaw bone traced for the chin, and the slant of number 10 brought back to the eye.

## Skull, muscle, fur

Everything hangs on the skull, so it goes in first. A CT scan of a real grey wolf was scaled and turned until the eye and the tip of the nose met the same points in every picture.

![The scanned skull from the side, and number 21 with the outline of the same skull drawn over it](img/skull.jpg)

1. **Skull.** It sets the depth of the lower jaw, the slope of the forehead and how far back the eyes sit.
2. **Muscle.** The round chewing muscle fills the cheek behind the mouth. Without it there is a notch between jaw and neck.
3. **Fur.** The gap between an outline with bare muscle and one with fur is the thickness of the coat: about 50 mm on the throat, close to nothing on the bridge of the nose.

## How far off each version was

| Version | Average distance of the side outline | Bone outside the head |
| --- | --- | --- |
| 17, before the skull work | 19.3 mm | 12.3 % |
| 18, longer snout, refused | 11.4 mm | 3.8 % |
| 19, 17 plus snout, jaw and lid | 10.7 mm | 4.0 % |
| 20, built around the skull | 4.1 mm | 0.8 % |
| 21, chin and eye corrected | 4.0 mm | 0.5 % |

Measured from the nose to the throat, at the scale of the scanned skull, without the ears and the back of the neck.

The simplest test needs no reference at all: no bone may lie outside the animal. The red areas are parts of the real skull that stick out of our head. In 21 a thin edge is left under the chin; the reference itself has 0.4 %.

One number is not enough, though. A first try for 21 pushed the chin forward until only 0.3 % of the bone was outside, and he had an underbite. The chin has to slope back as the front of the jaw bone does, with the upper lip hanging over it.

![Versions 18 to 21 from the side; the parts of a real skull that stick out are red](img/bone-outside.jpg)

The skull is one wolf's and the reference is a made picture, so a few millimetres of difference are within reason.

## The eyes

The eyelids decide whether he looks mean, sad or like a wolf, far more than the iris does.

![Close-ups of the eye in versions 2, 5, 10, 13, 17, 18, 20 and 21](img/eyes.jpg)

- **Slant:** the inner corner points down towards the nose and ends in a long black point. The other way round he looks angry.
- **Opening:** nearly as high as the iris. A low, wide slit reads as a glare.
- **Upper lid:** it rests on the top of the pupil, and the pupil is small.
- **Rim:** soft, black and wide, darkest below.
- **Outer corner:** the lid line runs on past the eye and fades into the dark band of the cheek.
- **Fold above:** full but soft. Number 18 had deep folds and looked sad.
- **Depth:** the forehead stands in front of the eye. In 17 and 19 it did not, so the eyes sat at the very edge of the face and seemed to stick out.

From 15 on the eye was turned level and its inner corner filled up, which was a step back from 10. Number 21 turns it back and pushes the skin away from that corner, so the dark point shows again.

In [dissections of four wolves and six dogs](https://doi.org/10.1073/pnas.1820653116), the muscle that lifts a dog's inner eyebrow was missing or only a small tendon in the wolves.

## Hindsight

The skull should have gone in on the first day, together with a true side view. Nearly every refused version comes back to one of those two, or to changing too much at once.

| Version | What went wrong | Cause | Check that catches it |
| --- | --- | --- | --- |
| 1 to 4 | Mean, weasel-like, eyes stick out | Judged by eye | Lay ours over a real photograph from the same camera |
| 5 | Looks like a mouse | Narrow skull measures, but no thickness for muscle and fur on top | Compare the furred width: a wolf's head is about twice as wide as its skull |
| 7 | Smiling mouth | Lip line curled up at the ends | Mouth line level or falling in a side view |
| 8 | Square face | Fur under the cheeks and jaw made a box | Trace the outline of the face, not only the features |
| 9 to 17 | Snout a quarter too short, seen only after 17 | Judged from the front, where a short sloping snout looks like a long level one | A true side view from the start. Eye to nose = 1.9 × eye to eye |
| 18 | No longer the same wolf | Snout, lids, mane and all the shades changed together | One change per version, always beside the last accepted one |
| 19 | Thin jaw, no throat, odd angles | The scan was at hand but only glanced at | Skull inside the head: no bone may lie outside |
| 20 | Blunt chin, boxy inner corner of the eye | Average numbers were good, so the small shapes were not compared up close | Close-ups of chin and eye beside the reference and the best earlier version |

What worked and should be repeated:

- Every version saved under its own number, never overwritten. That made it possible to go back from 18 to 17.
- Comments pinned to the exact spot on a picture.
- Overlays at one scale. Front and profile on top of each other, one in warm and one in cold colours, exposed the short snout.
- Pictures judged at full quality, not as quick drafts.

## The order for the next animal

With these steps the wolf might have taken about five versions instead of twenty-one. That number is an estimate, not a measurement.

1. **Collect.** A scanned skull of the species, a true front view and a true side view, and a side view with bare muscle if one can be had.
2. **Align.** Put eye and nose tip of all of them on the same points, at one scale in millimetres.
3. **Skull.** Set forehead, jaw depth and eye position on the bone. Go on only when no bone lies outside.
4. **Muscle.** Add the chewing muscle, the cheek and the front of the neck.
5. **Eyes.** Slant, opening, lids and dark rim, before any fur. Compare close-ups at the same size.
6. **Fur.** Its length per region is the gap between the outlines with and without a coat. Then the colours.
7. **Overlay.** Front and side over the reference, with the average distance in millimetres.
8. **Show.** One change per version, beside the last accepted one, with what still differs named first.

The commands are in [the tools' README](../../../crates/foreplay-fauna/tools/README.md).

## What is still off in number 21

| Still off | What would fix it |
| --- | --- |
| Too heavy at the back of the neck and under it | Build the neck from bones and muscle first, as was done for the head |
| Fur thin and stringy, not in thick tufts | Hair that clumps into locks, with a dense undercoat |
| No rust brown behind the ears | A colour change only |

Better data would help in two places: a CT scan or dissection of a wolf's neck and body, and hair lengths measured region by region.

## Made possible by free data

This wolf stands on things that other people measured, scanned and photographed, and then gave away. We are proud to name them. If you use their work too, please cite it as shown.

| Free data | How it helped our wolf | Made by | Licence |
| --- | --- | --- | --- |
| [CT scans of 413 canid and 18 felid skulls](https://doi.org/10.6084/m9.figshare.c.7296568.v1) | The turning point. Grey wolf 037 was laid inside the head from version 19 on, and set the forehead, the depth of the jaw and the chin of 20 and 21. | Czeibert, Nagy, Csörgő, Donkó, Petneházy, Csóka, Garamszegi, Kolm, Kubinyi 2024, [Scientific Data 11, 753](https://doi.org/10.1038/s41597-024-03572-x) | [CC0](https://creativecommons.org/publicdomain/zero/1.0/), free for anything |
| [Nunavut wolf morphology and diet study](https://gov.nu.ca/sites/default/files/publications/2022-01/wolf%20morphology%20-%20final%20wildlife%2011.pdf) | The mean measures of real wolf skulls that our head is drawn on: length, cheekbones, canines and brows. | Krizan 2005, Government of Nunavut, Final Wildlife Report 11 | None stated; a public report, and we cite its numbers |
| [Craniometrical characteristics of wolves from Poland](https://doi.org/10.4098/at.arch.93-21) | 89 males and 60 females showed how a male's skull differs from a female's. | Okarma, Buchalczyk 1993, Acta Theriologica 38 | A paper; we cite its numbers |
| [Evolution of facial muscle anatomy in dogs](https://doi.org/10.1073/pnas.1820653116) | It told us which muscles move a wolf's face, and that the one which lifts a dog's inner eyebrow is missing. | Kaminski, Waller, Diogo, Hartstone-Rose, Burrows 2019, PNAS 116, 14677 to 14681 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [iNaturalist](https://www.inaturalist.org) | The same points were marked on 13 photographs of wild wolves, and one head was solved from all of them. Eyes and nose then lay within about 7 mm of the real animals. | The photographers below, and five more whose pictures are not under a free licence | Each photograph has its own |

Photographs under free licences, with thanks: [James Telford](https://www.inaturalist.org/observations/168328453) and [Rob Foster](https://www.inaturalist.org/observations/79770024) (CC BY); [Justin](https://www.inaturalist.org/observations/2866680), [Stephen DeHart](https://www.inaturalist.org/observations/60882042), [Cameron Eckert](https://www.inaturalist.org/observations/18588822), [Stanley Wood](https://www.inaturalist.org/observations/261686984), [Lauren Newton](https://www.inaturalist.org/observations/128631227) and [bluegras365](https://www.inaturalist.org/observations/107358438) (CC BY-NC).

We only looked at the photographs and measured them. No photograph and no scan file is in this repository. All pictures of our wolf are our own work.

The [Fauna guide](../guide/README.md#made-possible-by-free-data) thanks the makers of the free data behind our other animals.
