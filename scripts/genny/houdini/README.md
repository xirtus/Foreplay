# Otto/Otis capture manifest helper

`capture_manifest.py` writes and checks the private capture plan defined by
[`docs/genny/visual-ground-truth-protocol.md`](../../../docs/genny/visual-ground-truth-protocol.md).
It uses only the Python standard library (Python 3.9+) and does **nothing to
Houdini**: no scene import, no `.hip`/`.hipnc` parsing, no render automation.
It enumerates the 60 protocol PNGs, records hashes/dimensions, and fails closed
on missing or changed files when asked.

**Keep the capture directory outside this repository.** Images, manifests and
pose/joint exports created with Houdini Apprentice are private evaluation
evidence, not product assets. This helper never deletes or edits images.

## Exact invocation

From the repository root:

```sh
python3 -m unittest discover -s scripts/genny/houdini -p 'test_*.py' -v

RUN="$HOME/private/foreplay-captures/otto-v1-tissue-20261221"
mkdir -p "$RUN"
python3 scripts/genny/houdini/capture_manifest.py init \
  --manifest "$RUN/manifest.json" --run-id otto-v1-tissue-20261221

# After manually rendering the protocol's 60 PNGs into "$RUN":
python3 scripts/genny/houdini/capture_manifest.py refresh \
  --manifest "$RUN/manifest.json" --root "$RUN"
python3 scripts/genny/houdini/capture_manifest.py verify \
  --manifest "$RUN/manifest.json" --root "$RUN"
python3 scripts/genny/houdini/capture_manifest.py summary \
  --manifest "$RUN/manifest.json"
```

During an incremental capture, `verify --allow-missing` checks whatever is
present while permitting missing shots. It still fails on an unhashed,
mismatched, non-PNG or wrong-size file. Run `refresh` after adding images;
`verify` with no flag is the final complete-package gate.

Fill the helper's `null` metadata fields in the private manifest by hand:
Houdini build, frames, units/orientation, camera targets, ROI, renderer/OCIO
settings, any deviations, and the private pose-target sidecar. The helper
cannot infer machine or Houdini state. Do not change the expected names unless
you version the protocol; `refresh` hashes only the 60 planned paths.

## Commands

| Command | Effect |
|---|---|
| `init --manifest PATH --run-id ID [--force]` | Write a new planned manifest and create its parent directory. It does not create shot folders or images. `--force` is required to replace an existing manifest. |
| `refresh --manifest PATH --root DIR` | For each planned shot, set `present` / `missing` / `wrong-size` / `not-png`, byte count, SHA-256, and PNG dimensions. Always writes the manifest. |
| `verify --manifest PATH --root DIR [--allow-missing]` | Recompute every hash; fail on missing shots (unless allowed), unsealed shots, changed content/size, non-PNG content, or dimensions other than 1920×1080. |
| `summary --manifest PATH` | Print run ID, shot count and status counts. |

The shot plan is 8 T-pose + 7 bicep-hold + 7 squat-hold + 14 bicep-ramp +
24 run-cycle = **60 PNGs**. The helper never asserts that these images exist;
`init` leaves every shot `expected` with a null digest.
