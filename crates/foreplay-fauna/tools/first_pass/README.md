# First pass: an animal from one photograph

The tables of the mallard, greylag goose, wild turkey (`waterfowl.py`, with
`bird.py` and `fly.py`), bighorn ram and llama (`hoof.py`) were written by these
scripts. Run them from the root of the repository.

- `waterfowl.py` holds what was read off a side photograph in pixels: pairs of
  points on the outline, the bill, the eye, the legs. `waterfowl.py fit` also
  fits the head and neck with `../bird_head_fit.py` (needs numpy and scipy),
  trying several numbers of rows and keeping the one without folds.
- `fly.py` draws a bird's neck out straight for its flying shape.
- `hoof.py` grows legs and skull of a hoofed animal from the gazelle's and adds
  its own trunk, horns and sizes.

The Rust files are what counts. Running a script again overwrites every change
made in them by hand.
