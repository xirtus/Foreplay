# From a film to a table of angles

How the ski movements in `foreplay-motion` (`turn`, `trick`, `flight`, `rise`, `lounge`) were measured. It runs without a graphics card, about one second a frame on two cores.

**Clips, tracks and pictures with skeletons on them never go into this repository.** Only small tables of angles do, and the text calls the source "reference clip".

1. Networks, in a folder named by `FILM_MODELS`: `rtmw3d.onnx` (RTMW3D-x, Apache 2.0, Hugging Face `Soykaf/RTMW3D-x`) finds 133 points with depth; `yolox_m_humanart.onnx` (YOLOX-m humanart, from OpenMMLab's download page) finds people. Python needs `onnxruntime opencv-python numpy scipy`.
2. `track.py CLIP TRACK.npz` follows one skier. The crop turns with the trunk, so flips are followed too. Is somebody else followed, name the start: `track.py CLIP TRACK.npz FRAME X Y`.
3. `sheet.py CLIP TRACK.npz OUT.jpg 24` lays the skeleton over the film. Always look before using a track.
4. `lift.py TRACK.npz BODY.npz 20-90` gives one skeleton with bones of fixed length, in metres.
5. Read the angles off it, average several turns of the same kind, and write a small table in Rust. Then print our own skier's joints with `ski_stills` (`JOINTS=file`, 0 rays) and compare with the same ruler.

## What we learnt
- From in front or behind, depth is weak: how far the hands are ahead and how much the trunk folds are half guesses. Take a clip from the side for those, and share between left and right what one camera cannot tell apart.
- Somebody under about 60 pixels high gives no useful track.
- `Build.size` is the height over 1.75 m, not metres.
- Arms start a trick 0.45 s before the edge; started at the edge, the hands leap.
- A spin with a grab goes round one tilted axis, not round two at once.
- Compare in motion, frame by frame. A good still says nothing about stiffness.
