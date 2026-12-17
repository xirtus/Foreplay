# Windward Circuit and Sky Gates

These two original time trials use the Foreplay player showcase. They share a
120 Hz input clock. Each scene contains the course, spawn point, finish area
and held controls for a reference run. Both manual and recorded controls drive
the same physics and checkpoint code.

## Windward Circuit

Hold W to accelerate. Steer right with D before the red barrier, then use A
to return toward the middle. Thread all three arches. After the last arch,
brake with Space and stop inside the green box. At full speed allow about
15 metres to stop. Shift applies the handbrake and S selects reverse.

The car uses the four-wheel raycast controller. A barrier collision or leaving
the road ends the run. The barrier uses a chassis-sized box as a
fixed axis-aligned approximation throughout the turn. Gates score when the
car centre crosses between the posts. The finish requires all four wheels on
the ground and speed below 0.05 m/s.

## Sky Gates

Hold W and E together for takeoff. Keep W held through the rings. Bank right
briefly with D on the way to the first ring, then counterbank with A to line
up with the second. Release E around 13 metres above the ground. Start
descending with Q just beyond the second ring. Pass through the final ring,
release Q about 3 metres above the strip, and press Space after touchdown.
The HUD shows height above ground (AGL), vertical speed (VY), distance ahead
(Z), and signed right (X) and up (Y) offsets to the next target.

The fixed-wing controller integrates lift, thrust and drag. The trial adds
pitch trim, bank control and a flat runway contact model. Rings score at the
aircraft centre. On arrival, keep descent speed at or below 3.5 m/s and
wings within about 13 degrees of level. Roll to a stop on the runway.
Landing elsewhere, missing a ring or running off either strip ends the run.

## Scene authoring

World coordinates are in metres, +Y up, forward along -Z. The root course
position and size describe the ground in world space. Child positions are
also in world space. Sizes are full extents. Gates are ordered by decreasing
Z. The start node holds arrays of Vec3(first_tick, end_tick, strength) for
forward, right, lift and brake. End ticks are exclusive. Channels are zero
outside their spans. Strengths range from -1 to 1, with positive brake
values indicating Space. The driving replay lasts 1,200 ticks, flight 2,400.
