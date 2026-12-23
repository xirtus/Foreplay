# Vulva surface pass 7 — true local body-triangle anus cut: geometry worked, look rejected

**Mode:** ENGINE R&D, procedural only. Base `1c7cdb6c` (pass 6, merged).

This was the last planned anus attempt. **All code was reverted**; only this
record is committed. Accepted code state remains `1c7cdb6c`.

## What was tried

Per lead's "true local mesh cut" route (no apron, no height sheet):

1. Connected BFS over actual body triangles around the tet anal centre
   `(0, y_pubis−0.055h, z_pubis−0.030h)`; seed = nearest-centroid triangle,
   grow to shared-edge neighbours whose centroid is inside radius `r`.
   Radius candidates `[0.0096, 0.0115, 0.0085, 0.013, 0.0145, 0.0165, 0.018] × h`.
   (Plain radius selection gave disconnected/multi-loop boundaries; BFS was
   needed to get one loop.)
2. The first valid disk had a **6-vertex boundary loop** (boundary edges =
   boundary verts, all degree 2, one cycle). `aperture_triangles` went 3 → 7
   (3 vulva + 4 anus body triangles hidden); boundary components
   `[6, 6, 58, 560]` = anus outer loop, anus deepest ring, introitus throat,
   outer grid rim.
3. Loop copied into the pelvic layer at exact body vertex positions (bind
   from a triangle containing the vertex, bary=[1,0,0]); angle of each loop
   vertex around the anal axis computed from the ring-plane basis.
4. Two inward rings (`t=0.33, 0.66`) lerped from the loop to the tet first
   ring at each boundary angle, with `0.0008h·(1−t)·sin(6θ)` radial pucker;
   then the actual tet first ring circle at those angles (h-scaled helper),
   then shared throat stations 1..3.
5. New vertices appended (19871 total, +42 over pass 6); rendered
   `woman_anus_closeup.png` and `woman_anus_under.png` from the same cameras.

## Result: still visually rejected

The anus close-up was dominated by **long vertical pink triangles** running
the full height of the frame (the 6-vertex skin loop spans the V-cleft
vertically and the ring is lower/shorter), with the hole/throat hidden behind
this collar wall; it did not read as a puckered anus. The seam loop is too
sparse (6 verts) and its long edges produce a sliver funnel. Subdividing the
local body triangles (the lead's allowed escape) would be the next thing to
try, but that is beyond this last planned attempt.

## Decision

Per lead: stop anus after this attempt. All pass-7 code (helpers, selection,
extrusion, study cameras) reverted to `1c7cdb6c`. Pass 6's tuned vulva is the
accepted state. Undercuts and throat smoothing remain; no further anus work
is planned by this thread.
