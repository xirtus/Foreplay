# The film "Powder"

- `powder.sh SHOT OUT` draws one shot (hours without a graphics card). Its list says which scene, second, sun and camera each has.
- On GitHub's runners: `[powder film: race steep]` in a commit message, or start the workflow `powder-film` by hand. Each shot becomes an artifact `powder-SHOT` for 14 days.
- `denoise.py` cleans the pictures, `cut.sh FOLDER OUT.mp4` joins `FOLDER/SHOT.mp4` in the right order.
- `shake.py` and `pan.py` check that the camera is steady. Also look at 24 pictures in a row of every shot: feet, knees, hems.

## What we learnt
- A fault in a shot is mended in the scene, never cut out of the film.
- Try a shot small first: `EVERY=12` draws every 12th picture, `FROM=76` starts later, `PLAIN=1` leaves out the clothes, 0 rays only prints. See the same seconds and the same `FILM` as the real shot, or sun and camera differ.
- The sun is placed from the camera. On a mountain `Run::sunny` turns it until it reaches the skier; low sun from the side shows ribs and slides, sun from ahead leaves the snow flat.
- Needles in the shade smear in the denoiser: `MORE=4` to `7` sends more rays there.
- Two sheets of snow close together must let light walk through both, or dark seams appear.
- `CLOTH` stays 0.02; 0.007 takes half an hour a picture. Clothes need the last 0.7 s before the first picture to settle, which the program sees to.
- Clothes are worked out in a place that goes along with the hips and turns with them, or a fast skier runs out of them.
- Trousers that hide the boots make a crouched skier look as if kneeling.
- Never draw beside a build on 16 GB of memory.
