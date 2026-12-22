#!/usr/bin/env python3
"""Verify the Persona jiggle lab sources, artifacts and WebAssembly bridge.

Passing this receipt means the static lab page, its three.js bundle, the review
server's wasm policy and the WebAssembly kernels are all present and the kernel
bridge still reproduces the published matched implicit-material benchmark.
"""

from pathlib import Path
import gzip
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "scripts/review/static"
WEB = ROOT / "scripts/review/tissue_lab_web"
DOC = ROOT / "docs/persona/tissue-jiggle-lab.html"

failures = []


def check(condition, message):
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        failures.append(message)


def main():
    for name, minimum in (("tissue-lab.js", 300_000), ("tissue-lab.wasm", 60_000), ("tissue-lab.css", 5_000),
                          ("tissue-lab-tina.json.gz", 900_000)):
        path = STATIC / name
        check(path.is_file() and path.stat().st_size >= minimum, f"{name} exists and is non-trivial")
    for path in (DOC, WEB / "main.js", WEB / "cages.js", WEB / "build.mjs",
                 ROOT / "scripts/review/tissue_lab_wasm/src/lib.rs",
                 ROOT / "scripts/extract_tissue_lab_bodies.py"):
        check(path.is_file(), f"{path.relative_to(ROOT)} exists")

    html = DOC.read_text()
    check("data-persona-tissue-lab" in html, "lab document carries the reader mount attribute")
    check("../../scripts/review/static/tissue-lab.js" in html, "lab document loads the bundled Three.js module")
    check("../../scripts/review/static/tissue-lab.css" in html, "lab document loads the lab stylesheet")
    check("tissue-project-review.html" in html, "lab links back to the recorded native review")

    review_js = (STATIC / "review.js").read_text()
    check('data-persona-tissue-lab' in review_js and 'tissue-lab.js' in review_js,
          "Project Review reader mounts the lab document")
    review_html = (ROOT / "docs/persona/tissue-project-review.html").read_text()
    check("tissue-jiggle-lab.html" in review_html and "jiggle-lab" in review_html,
          "tissue project review links the jiggle lab")

    serve = (ROOT / "scripts/review/serve.py").read_text()
    check("wasm-unsafe-eval" in serve, "review server CSP allows WebAssembly")
    check('".wasm"' in serve, "review server serves .wasm static files")

    bundle = (STATIC / "tissue-lab.js").read_text(errors="ignore")
    check("tissue-lab.wasm" in bundle, "bundle resolves the wasm artifact by URL")
    check("/Users/" not in bundle and "/private/tmp" not in bundle, "bundle has no machine-local absolute paths")
    check("three.js r180" in bundle, "bundle records the bundled three.js version")
    check("tissue-lab-tina.json.gz" in bundle, "bundle carries the Tina body bundle reference")
    check("tet_impulse" in bundle, "bundle carries the localized Tina velocity-impulse bridge")
    check("tet_set_planes" in bundle, "bundle carries the whole-organ local-frame contact-plane bridge")
    check("contactPlanesAt" in bundle and "Contact depth" in bundle,
          "bundle carries the whole-organ Press / Grip contact driver and depth control")
    check("Press" in html and "Grip" in html and "tet_set_planes" in html,
          "lab document describes the whole-organ Press / Grip local-frame contact")
    check("wholeSkin" in bundle, "bundle carries the whole-organ Tina skin binding")
    check("ragdoll" in bundle, "bundle carries the Ragdoll depth-field option")
    check("Ragdoll depth field" in html, "lab document describes the Ragdoll depth field")
    check("gravity" in bundle and "Gravity (Tina)" in html, "lab carries the Tina gravity option")
    check("Tina" in html and "Pinch" in html and "pinch" in html, "lab document describes the Tina bodies and pinch")
    check("tet_impulse" in html, "lab document describes the localized Tina impulse driver")
    check("Whole-organ skin" in html, "lab document describes the whole-organ skin binding")

    # The live-browser proof receipt: every recorded check must have passed.
    receipt = ROOT / "docs/persona/tissue-review-media/jiggle-lab-browser-proof.json"
    if receipt.is_file():
        proof = json.loads(receipt.read_text())
        proof_checks = proof.get("checks", [])
        check(proof.get("schema") == "foreplay.persona.tissue-lab-browser-proof/1"
              and len(proof_checks) > 10 and all(item.get("pass") for item in proof_checks),
              f"browser proof receipt: {sum(bool(item.get('pass')) for item in proof_checks)}/{len(proof_checks)} checks passed")
        measurements = proof.get("measurements", {})
        check(measurements.get("breastBounce", {}).get("peak", 0) > 0.008
              and measurements.get("gluteBounce", {}).get("peak", 0) > 0.008,
              "browser proof receipt records >8 mm actual breast and glute cage displacement")
        skin = measurements.get("breastBounce", {}).get("skinPeakStats", {})
        glute_skin = measurements.get("gluteBounce", {}).get("skinPeakStats", {})
        check(skin.get("peak", 0) > 0.008 and skin.get("moved", 0) >= 200
              and glute_skin.get("peak", 0) > 0.004
              and glute_skin.get("moved", 0) >= 30,
              "browser proof receipt records whole-organ skin displacement (breast and glute)")
        check(any("WHOLE organ skin" in item.get("message", "") for item in proof_checks),
              "browser proof receipt has the whole-organ skin checks")
        check(any("upper pole" in item.get("message", "") for item in proof_checks)
              and measurements.get("breastBounce", {}).get("skinMaskY", {}).get("max", 0) >= 1.299,
              "browser proof receipt records upper-pole skin coverage (rest y max >= 1.299)")
        curvature = measurements.get("curvature", {})
        check(curvature.get("ragdoll", {}).get("maxDihedralChangeDeg", 99)
              < curvature.get("weights", {}).get("maxDihedralChangeDeg", 0),
              "browser proof receipt records the Ragdoll field reducing the worst surface bend")
        check(any("half-life" in item.get("message", "") for item in proof_checks),
              "browser proof receipt records the post-stop ring half-life")
        check(any("Swing" in item.get("message", "") for item in proof_checks)
              and any("anchor API" in item.get("message", "") for item in proof_checks)
              and "setAnchorMotion" in html,
              "browser proof receipt records Swing and the anchor-motion API")
        check(any("Run has spectral peaks" in item.get("message", "") for item in proof_checks)
              and any("glute ring" in item.get("message", "") for item in proof_checks),
              "browser proof receipt records Run cadence spectrum and glute ring")
        check(any("chest follows" in item.get("message", "") for item in proof_checks)
              and measurements.get("breastBounce", {}).get("skinMaskY", {}).get("max", 0) >= 1.326,
              "browser proof receipt records chest-follow (mask rest y max >= 1.326)")
        check(measurements.get("breastPress", {}).get("depthPeakMm", 0) > 10
              and measurements.get("breastPress", {}).get("silhouetteGainPct", 0) >= 5
              and measurements.get("breastPress", {}).get("movedFraction", 0) >= 0.9
              and measurements.get("breastGrip", {}).get("depthPeakMm", 0) > 10
              and measurements.get("breastGrip", {}).get("silhouetteGainPct", 0) >= 5
              and measurements.get("gluteGrip", {}).get("silhouetteGainPct", 0) >= 5,
              "browser proof receipt records whole-organ Press and Grip (12 mm, >=90% free verts, >=5% silhouette)")
    else:
        check(False, "browser proof receipt exists")

    # ---- the extracted Tina body bundle (real authored breast/glute cages) ----
    with gzip.open(STATIC / "tissue-lab-tina.json.gz", "rt") as stream:
        tina = json.load(stream)
    check(tina.get("schema") == "foreplay.persona.tissue-lab-bodies/1", "Tina body bundle schema")
    regions = {item["id"]: item for item in tina.get("regions", [])}
    expected = {"breast_left": (68, 100, 104), "breast_right": (68, 100, 104),
                "glute_left": (23, 26, 26), "glute_right": (23, 26, 26)}
    check(set(regions) == set(expected), "Tina bundle carries both breast and both glute regions")
    for name, (points, tets, triangles) in expected.items():
        region = regions.get(name, {})
        check(len(region.get("points", [])) == points * 3 and len(region.get("tetrahedra", [])) == tets * 4
              and len(region.get("triangles", [])) == triangles * 3,
              f"{name}: {points} points, {tets} tets, {triangles} skin triangles")
        count = len(region.get("points", [])) // 3
        check(all(0 <= index < count for index in region.get("pins", [])), f"{name}: pins are in range")
        check(all(0 <= index < count for index in region.get("triangles", [])), f"{name}: triangle indices in range")
        check(region.get("rest_volume", 0) > 0, f"{name}: positive rest cage volume")
    check(all(len(tina["meshes"][name]["positions"]) > 0 for name in ("body", "head", "top", "shorts")),
          "Tina bundle carries the rest-pose body, head, top and shorts meshes")
    check(len(tina["meshes"]["body"]["positions"]) == 32334 * 3, "Tina body mesh vertex count")
    check(".gz" in serve, "review server serves the gzipped Tina bundle")

    with tempfile.TemporaryDirectory(prefix="fp-tissue-lab-verify.") as directory:
        fixture = Path(directory) / "fixture.json"
        sys.path.insert(0, str(ROOT / "scripts"))
        import persona_tissue_reference
        fixture.write_text(json.dumps(persona_tissue_reference.fixture()))
        result = subprocess.run(
            ["node", str(WEB / "verify_wasm.mjs"), str(fixture)],
            capture_output=True, text=True, timeout=300,
        )
        tail = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "(no output)"
        check(result.returncode == 0 and "All tissue lab wasm checks passed." in result.stdout,
              f"WebAssembly bridge reproduces the published implicit-material benchmark — {tail}")
        if result.returncode != 0:
            print(result.stdout[-4000:])
            print(result.stderr[-2000:])

    # The standalone page must resolve both artifacts with relative links.
    for relative in ("../../scripts/review/static/tissue-lab.js", "../../scripts/review/static/tissue-lab.css"):
        target = (DOC.parent / relative).resolve()
        check(target.is_file(), f"relative document reference resolves: {relative}")

    if failures:
        print(f"\n{len(failures)} check(s) failed")
        return 1
    print("\nAll tissue jiggle lab checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
