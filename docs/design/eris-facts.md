# Measured facts behind Eris: injuries, hunts, habitats

Collected on 26 December 2026. Most were read through a summary of the page, so check an exact number in the source before you publish it. The code that uses them: `crates/foreplay-eris/src/living/{wounds,chase,shore,sea}.rs`.

## Violence without a weapon
- BJS VRITHED: 97.0 % treated and released, 3.0 % hospitalized. All violence: bruises 33.7 %, cuts/stab/internal 30.6 %, muscular/skeletal 16.6 %, head 3.6 %.
- Shepherd 1990 (539 UK victims in hospital): punched 72 %, kicked 42 %. Face 83 % of fractures, 66 % of lacerations, 53 % of hematomas; upper limb 14 % of cases; 26 % had a fracture, mostly nose; 17 % admitted.
## Healing (NHS / NHS inform)
nose ~3 weeks (nhs.uk/conditions/broken-nose) | ribs 2-6 weeks | concussion up to ~2 weeks, no contact sport 3 weeks | jaw/cheek 6-8 weeks (uhsussex leaflet) | hand bone 3-4 weeks, boxing after ~3 months | ankle fracture 6-8 weeks | sprain/strain ~2 weeks, no running up to 8 weeks | dislocated shoulder: must be put back, sling days to 3 weeks, 12-16 weeks to full, comes out again more easily in the young | big fractures 3-6 months
Sore leg: shorter stance on the sore side (NBK559243).
## Hunting
- Wild dogs: chase median 324 m, mean 447 m, 15.5 % per dog per chase, 2.43 chases per dog per day, top 19 m/s. Cheetah: median 139 m, 26 % (PMC4820543).
- Lion/cheetah vs zebra/impala: muscle 20 % stronger, acceleration 37 % and braking 72 % better; prey usually runs at half its top speed and turns at the last moment (Wilson 2018, nature25479).
- Hyena: wildebeest chase ~5 km up to 60 km/h; zebra 10-25 hyenas, 15-30 km/h, ends ~3 km when one falls behind; prefers 56-182 kg; avoids buffalo, giraffe.
- Tiger: stalks to ~12 m, 1 in 10-20 succeeds, rarely chases far (factsanddetails); Siberian vs wapiti in snow 30 %.
- Success (Wikipedia table): wolf 20, hyena 30.5, lion 8-57 (QENP buffalo 54, warthog 36), leopard 14-38, great white 48.
- Lions kill where prey is catchable, not dense: confluences (<500 m), banks >0.4 m, near water on plains (Hopcraft 2005).
## Water
- Hwange (Valeix 2009): buffalo, kudu, giraffe avoid risky waterholes; all avoid them at night with lions near. Lions visit a hole 8-9 times/100 days, stay 6-7 h (pcjournal.705). Prefer kills within 2 km of water (PMC3566210).
- Hippo: 11 victims Bujumbura, 7 of 9 by day, mostly in/at water, legs 8, 4 amputations; case fatality in other papers 29-87 % (PMC7416829).
## Monterey Bay
- Orcas at the Farallones 2.5 h: all 17 tagged white sharks gone in 8 h (PMC6467992).
- Humpbacks against mammal-eating orcas: 115 cases, 89 % for other species' sake, mobbing in 55 % (Pitman 2016).
- Animals by season: montereybay.noaa.gov/visitor/seasons.html

## Accidents, bruises
- Cyclists hit by cars ([PMC2598373](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2598373/)): head and neck 31.7 %, legs 27.7 %, trunk 22.4 %, arms 14.2 %. Broken: 20.4 % of leg, 32.3 % of arm, 17.9 % of trunk injuries. 12.5 % stayed in hospital.
- Skiing ([PMC6299353](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6299353/)): knee 27 to 41 %, broken shins up to 6.4 %.
- What breaks bones ([PMC5732068](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5732068/)): men of 18 to 49, falls from standing 9.5 %, motor vehicles 18.4 %, recreation 26.9 %, work and other 30.2 %; from 50 on, falls 30.7 %.
- Amputations at work (US Bureau of Labor Statistics): 6,200 in 2018, 0.5 % of cases with days away, 58 % by machines; 1999: 94 % fingers, 71 % of those fingertips.
- Bruise colours (from PubMed): 369 photographs of 89 people, yellow only after 18 hours ([Langlois and Gresham 1991](https://doi.org/10.1016/0379-0738(91)90154-b), abstract only). Colour does not tell the age for sure ([Maguire 2005](https://doi.org/10.1136/adc.2003.044073), abstract only).

Hit by a car, by its speed (PubMed, Tefft 2013, https://doi.org/10.1016/j.aap.2012.07.022): badly
hurt 10 % at 17.1 mph, 25 % at 24.9, 50 % at 33.0, 75 % at 40.8, 90 % at 48.1; dead 10 % at 24.1 mph,
25 % at 32.5, 50 % at 40.6, 75 % at 48.0, 90 % at 54.6. Somebody of 70 is as badly off as somebody of
30 at 11.8 mph more. `World::run_over` gives 7, 50 and 90 % dead at 24.1, 40.6 and 54.6 mph.

## How fast they run (Garland 1983, table; read through a fetch tool, km/h)
[The relation between maximal running speed and body mass](https://biologyfiles.ucr.edu/people/faculty/Garland/Garl1983_JZL.pdf): lion 59, leopard 60, cheetah 110, spotted hyena 65, wolf 64, coyote 65, red fox 72, dog 67, black and grizzly bear 48, raccoon 24, zebra 70, wildebeest 80 to 90, Thomson's gazelle 81, impala 47, buffalo 57, giraffe 60, elephant 35, hippo 25, white-tailed deer 64, mule deer 61, elk 72, bison 56, jackrabbit 64, snowshoe hare 50, cottontail 40, grey squirrel 27, warthog 55, horse 70. Not in it: puma, lynx, cat, boar.

## Hours of the hunt
Kills in Liuwa Plain, Zambia (Droege 2017, [PMC5215178](https://pmc.ncbi.nlm.nih.gov/articles/PMC5215178)), share by day 8 to 16 | twilight | night: cheetah 0.70, 0.29, 0.02; wild dog 0.30, 0.42, 0.28; lion 0.15, 0.36, 0.48; spotted hyena 0.16, 0.26, 0.58.
Nile crocodiles in South Africa and Eswatini ([Pooley 2019](https://www.cambridge.org/core/product/6398E2EA56FC62E2C518071584658CD4)): 49 % of attacks deadly; swimming 31 %, fishing 22 %, chores at the edge 18 %, crossing 16 %; most from December to March, above 16 degrees.
Hippos ([review](https://eprints.whiterose.ac.uk/id/eprint/201657/1/fcosc-03-954722.pdf)): deadly in 55 % (Mozambique) to 87 % (Uganda).

## Monterey Bay
Transient orcas, 2006 to 2021, 87 kills ([McInnes 2024](https://mmru.ubc.ca/wp-content/pdfs/McInnes%20et%20al%202024b.pdf)): California sea lions 42, grey whale calves 19, elephant seals 6, harbour seals 5, common dolphins 5, white-sided dolphins 2, harbour porpoise 2, Dall's porpoise 1, minke 1. How long: sea lion 18 to 90 min, grey calf 1.6 to 5.3 h, elephant seal 10 to 20 min, harbour seal under 5 min, dolphins 15 to 25 min. Groups: sea lions mean 5.9, calves 13.1. Calves only in April and May, elephant seals May to December, sea lions most in October and November. One calf got away into the kelp.
Through the year ([sanctuary](https://montereybay.noaa.gov/visitor/seasons.html)): elephant seals on land December to March, pups mid January; harbour seal pups February to June; grey whales south December to February, mothers with calves north March to May close to shore; humpbacks March to November; sea lions most in autumn; otter pups January to March and in autumn; dolphins most in August and September.
All read through a fetch tool's summary.

## Forearm crutches
Set ([Lane Community College, physical therapist assistants](https://media.lanecc.edu/users/howardc/PTA104L/104LAmbAids/104LAmbAids5.html), read through a fetch tool): the grip as high as the wrist crease of a hanging arm, the elbow then bent 20 to 30 degrees, the cuff 1 to 1.5 inches below the crease of the elbow.
How long: up to 6 weeks without weight after a broken ankle ([NHS Fife](https://nhsfife.org/services/all-services/patient-advice/ankle-fractures-non-weight-bearing)). The leaflets of King's College Hospital on [nailed shins](https://kch.nhs.uk/wp-content/uploads/2023/01/Tibial-IM-nail-v5.pdf) and [thighs](https://www.kch.nhs.uk/wp-content/uploads/2023/01/Femoral-IM-nail-v5.pdf) leave it to the surgeon, so six weeks there is a guess.
