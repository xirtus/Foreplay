# Worldcraft · Symbols

[Open the study](index.html) · [Symbols](symbols.jpg) · [Labels](labels.jpg) · [Jump in Japanese](jump-ja.jpg) · [Door rule in Arabic](access-ar.jpg) · [Compact](compact.jpg)

This is a companion to the [full workbench](../workbench.html). It explores one small part of the editor. The rooftop is a static reference image. The calculations, test ruler, trajectory, undo history and rule controls run locally in the browser. No model, engine session or network is involved.

## What to try

- Toggle **Aa** and the shapes button to compare the two views. Selection, edits, undo history and preview position stay the same. The language menu offers English, Spanish, Japanese and Arabic. Hover or focus a control to see its name.
- Click a portrait in the rule, scene or object strip to inspect the same subject. The first group measures the separation. **> 6 m ⇒ 3 m** means the drone starts approaching only beyond six metres and stops three metres away. Change either value, then press Play and drag the test marker. The two distances must remain distinct.
- Choose the jump arc. Adjust speed, height or gravity. The preview draws a level-ground trajectory and calculates airtime and range using constant horizontal velocity, a symmetric jump and gravity of 9.81 m/s² times the selected multiplier. The visual scale fits the available canvas. It does not account for collisions.
- Choose the key. Toggle the keycard and drag the character on the ruler. **∧** requires both card possession and proximity. The lock changes at the exact distance boundary. This is a test of a rule on a virtual door independent of the rooftop artwork.

Keys **1–4** select tools. **Backslash** alternates the two views. **G** hides the panels. **Escape** exits the current transient state. Use **Cmd/Ctrl Z** to undo and add **Shift** to redo. Reloading resets the study.

## Design recommendation

Keep one command, one target and one history entry across display modes. Let the label be optional. Keep quantities and units visible. A portrait refers to an actual object and a glyph denotes an operation. A thin arrow denotes motion, a wide arrow separates the test from its result. The rule stays in a fixed spatial order while menus and translated sentences follow the reading direction.

Use this approach for frequently repeated, reversible operations. Keep text for ambiguous identifiers, permissions, conflicts, missing dependencies and irreversible actions. When two objects look alike, expose their names or a distinguishing thumbnail before committing. In production both views should dispatch the same typed editor commands and preserve object IDs rather than parsing visible labels.

### International usability check

These translations and browser checks are a starting point. Human comprehension has not been measured. Show the symbol view first and ask creators to predict what happens at 6 m, at 7 m, and at the door with no keycard. Have them change the stop distance without changing the start distance. Repeat with labels, alternating which view comes first across participants. Track reversed actor roles, mistaken operators, time to first correct edit and requests for labels. Keep labels on by default for any operation repeatedly misunderstood.

## Run and verify

Open the HTML directly. For a self-contained export run `node pack.cjs /path/to/output.html`. To check the source, run `node check.cjs` with Playwright and Chromium available. Add `WEBKIT=1` for WebKit. The optional `WEBKIT_PATH` selects an installed WebKit launcher. Set `STUDY` to the exported HTML path to exercise it offline. Set `CAPTURE=1` when testing the source to refresh the five screenshots.

The layout checks cover ten sizes, four locales, two presentations and four tools per browser. They check control names, duplicate IDs, panel bounds, overlap and rule wrapping. Additional checks exercise edits, constraints, undo, replay and the door truth table. A screenshot is a design reference, not an engine performance measurement.

The rooftop image comes from the existing Foreplay study. Lucide and Feather notices are embedded in the icon files and travel with the export.
