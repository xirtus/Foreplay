# Worldcraft symbol study

[Study](../../design/symbols/index.html) · [Usage and scope](../../design/symbols/README.md)

`Read docs/design/workbench.html and workbench.check.cjs`

The existing editor study uses the rooftop plate and a local icon library.

`Create docs/design/symbols/{index.html,style.css,glyphs.js,words.js,study.js,check.cjs,pack.cjs,README.md}`

Supplemental rule editor with labels, four languages, adjustable jump, following and keycard examples.

`node check.cjs`

Initial layout checks reported Arabic landscape overlap and Spanish narrow toolbar overflow. Adjusted direction-specific positioning and sizing.

`CAPTURE=1 node check.cjs`

chromium PASS 320 combinations of viewport, locale, mode and tool. Named controls, no duplicate IDs or overlapping panels.

`WEBKIT_PATH=$HOME/Library/Caches/ms-playwright/webkit-2359/pw_run.sh WEBKIT=only node check.cjs`

webkit PASS 320 combinations of viewport, locale, mode and tool. Named controls, no duplicate IDs or overlapping panels.

`node pack.cjs "/Users/xmacbookm5/.codex/visualizations/2026/12/14/01a27590-838f-7303-bd73-32610b536cb8/Worldcraft-Symbols.html"`

A CSS variable did not render the embedded data image. Rebuilt with direct background-image and compared the rendered rule against the source.

`STUDY="/Users/xmacbookm5/.codex/visualizations/2026/12/14/01a27590-838f-7303-bd73-32610b536cb8/Worldcraft-Symbols.html" WEBKIT_PATH=$HOME/Library/Caches/ms-playwright/webkit-2359/pw_run.sh WEBKIT=1 node check.cjs`

chromium PASS standalone build, no external resources
webkit PASS standalone build, no external resources

Run from docs/design/symbols with Playwright on NODE_PATH. Browser study only. Human comprehension has not been measured.
