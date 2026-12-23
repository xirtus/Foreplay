# Saved Quick Look snapshots

These are the exact Quick Look thumbnail renders of the four illustrated
`docs/people` checks, saved so the top of each page can be reviewed without
opening the HTML files. They were made on macOS 27.0.1 with:

```sh
qlmanage -t -s 1600 -o /tmp/ql docs/people/<name>.html
# copies /tmp/ql/<name>.html.png to docs/people/snapshots/<name>.png
```

| Snapshot | HTML report | Date |
|---|---|---|
| [reference-face-measurements.png](reference-face-measurements.png) | [reference-face-measurements.html](../reference-face-measurements.html) | 2026-12-22 |
| [reference-body-measurements.png](reference-body-measurements.png) | [reference-body-measurements.html](../reference-body-measurements.html) | 2026-12-22 |
| [pelvic-system.png](pelvic-system.png) | [pelvic-system.html](../pelvic-system.html) | 2026-12-22 |
| [reference-body-views.png](reference-body-views.png) | [reference-body-views.html](../reference-body-views.html) | 2026-12-22 |

Each PNG is 1600 × 1600 (Quick Look returns a square top-of-page preview).
The HTML pages link directly to their matching snapshot near the top of the
page. Re-rendering is only needed if the page content changes.
