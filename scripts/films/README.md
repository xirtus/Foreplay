# Films on your own computer

One line in Terminal draws a film's frames on a Mac or a Linux machine:

```sh
curl -fsSL https://raw.githubusercontent.com/xirtus/Foreplay/master/scripts/films/render.sh | bash -s -- skate
```

It works in `~/Projects/foreplay-films` only: a fresh copy of the engine and
its build in `work/`, the frames in `frames/<film>/`. It stops before the disk
goes under 200 GB free, runs at low priority with two cores left free, and
prints its speed after a few frames. Stop it with Ctrl-C and paste the line
again to go on. When all frames are there it removes `work/`; `-- skate --clean`
removes `work/` earlier. Frames are never deleted.

`FILM_HOME`, `FILM_FREE_GB`, `FILM_SPARE_CORES` and `FILM_REF` (branch or tag)
change the defaults.

## Adding a film

1. An example that takes `film OUT WIDTH [SHOT..]`, writes numbered pictures into
   `OUT`, keeps the ones that are there, writes each under another name first and
   then renames it, uses at most `FILM_CORES` threads, and prints its speed.
   `crates/foreplay-skate/examples/skate_film` is one.
2. `scripts/films/<name>.film` with `PACKAGE`, `EXAMPLE`, `WIDTH` and `SHOTS`.
