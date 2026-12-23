# GNM face capture in Persona

Google GNM Head provides head geometry with separate identity, expression and joint rotation parameters. GNM Prediction fits the head to images or video and can convert expression parameters to 68 named Android OpenXR face weights. The currently released tools apply to the head. For body rigging, fit and skin a separate humanoid skeleton and verify its pose and retarget chain. [Google GNM Head Prediction](https://google.github.io/GNM/prediction/index.html) · [OpenXR face parameter reference](https://registry.khronos.org/OpenXR/specs/1.1/man/html/XrFaceParameterIndicesANDROID.html)

## Bring facial weights into Persona

Keep the capture and fitted identity local. Export the named weights from GNM's OpenXR mapper into the following Persona interchange wrapper. Use one sample per frame with the same keys across frames. This wrapper is for Persona intake.

```json
{
  "schema": "persona.gnm.openxr-capture/1",
  "fps": 24,
  "first_frame": 0,
  "samples": [
    {"eyes_closed_l": 0, "eyes_closed_r": 0, "jaw_drop": 0},
    {"eyes_closed_l": 0.9, "eyes_closed_r": 0.8, "jaw_drop": 0.3}
  ]
}
```

Inspect the selected character for its actual channels with `persona_inspect`. Pass the compatible channels to the converter.

```sh
python3 scripts/import-persona-gnm-take.py capture.json face-take.json \
  --controls face/blink_both face/jaw_open
```

Open the result under **Persona Live → Houdini control take**. A rig with independent eyelids can use `face/blink_left` and `face/blink_right`. A shared blink uses the lower eye closure weight, so a wink leaves a shared blink open. The converter reports omitted capture channels and writes a new file. Head rotation, gaze frames and fit of the canonical geometry need a calibrated mapping to the target rig.

## Verified local mapper

The fixture runs Google's real v4 expression mapper on the CPU and passes its 68 named weights through the same Persona take converter. Its three numeric PCA frames exercise neutral, jaw opening and bilateral eye closure. On macOS arm64 with Python 3.12.13, LiteRT 2.5.0 and NumPy 2.5.5, jaw weight rose from 0.0063 to 0.7597. The bilateral closure frame produced 0.5693 and 0.5716. The expression mapper itself returns zero on all eight gaze channels. Use separately fitted eyeball rotations for gaze. [Pinned mapper checkpoint and tensor documentation](https://huggingface.co/google/gnm-expression-mapper-v4/tree/90363294a9c1d3cefc2e983c6ab9e75ae34d178f/v4_0/tflite/gnm_head_pca_to_openxr)

```sh
uv venv --python 3.12 /tmp/persona-gnm
uv pip install --python /tmp/persona-gnm/bin/python 'ai-edge-litert==2.5.0' 'numpy==2.5.5'
mkdir -p /tmp/persona-gnm-model
revision=90363294a9c1d3cefc2e983c6ab9e75ae34d178f
release="https://huggingface.co/google/gnm-expression-mapper-v4/resolve/${revision}/v4_0/tflite/gnm_head_pca_to_openxr"
curl --fail --location "$release/metadata.json" --output /tmp/persona-gnm-model/metadata.json
curl --fail --location "$release/model.tflite" --output /tmp/persona-gnm-model/model.tflite
/tmp/persona-gnm/bin/python -B scripts/verify-persona-gnm-mapper.py /tmp/persona-gnm-model /tmp/persona-gnm-check
```

The verifier checks both file digests, the 383-to-68 float32 tensor contract and the converted take's exact sample values. Image-based landmark inference, fitting and matched-camera rendered validation remain separate checks.
