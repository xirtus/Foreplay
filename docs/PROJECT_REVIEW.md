# Foreplay Project Review

[Open the dashboard](http://127.0.0.1:8767/). It reads the working checkout and updates open tabs automatically. It runs on this Mac under a per-user LaunchAgent after sign-in.

| View | What it shows |
| --- | --- |
| **Overview** | Project totals, a selectable 7-, 14-, or 30-day activity chart, uncommitted work by area, and recent visual and verifier evidence. Select a day or work area to see its underlying activity. |
| **Plans & progress** | Original Markdown checkboxes, the gap register, and the Hyper parity register. Open a checklist or register row for its evidence. |
| **Library** | Plans, reports, Markdown, text, HTML, PDFs, logs, and data. The global search field searches titles, paths, text, and verifier receipts. Press `/` to focus it. |
| **Visual gallery** | Images, videos, and audio with previews and original downloads. Filter by area, source, or collection. Select two images or clips and choose **Compare selected**. |
| **Verification** | Recorded verifier outcomes, commands, observations, and linked trajectory notes. |
| **Activity** | Checkout changes, local commits, file modification times, and recorded trajectory timestamps. |

The dashboard rescans every eight seconds by default. The chart uses each indexed file's current modification time and the timestamp inside each trajectory record. Checkbox totals reflect the marks in the source documents. Working-tree activity reflects Git state. Verifier entries reflect recorded outcomes, including previous runs. Exact duplicate JSONL receipts count once. Use the source links to inspect the evidence behind each total.

## Sources and coverage

- Repository plans, reports, Markdown and other text are discovered automatically across the checkout. Structured data is indexed in `docs/`, `templates/`, and `.github/`, as well as at the repository root. Markdown opens with its local document and media links. HTML reports have a readable preview with local images and video players, along with their original source. [Persona tissue review](persona/tissue-project-review.html)
- The gallery discovers media across `~/Projects`, Codex renders under `~/.codex/visualizations`, and named local project captures under `/tmp`. It also scans `dist/`, evidence in `port_mounts/`, and explicitly linked folders. The source filter shows where a file comes from.
- Open [Videos](http://127.0.0.1:8767/#gallery?kind=Video) or [Images](http://127.0.0.1:8767/#gallery?kind=Image) and use **Project or area** or **Collection** to narrow the gallery. The same source file appears once when sources overlap.
- Put durable review material in `docs/` or a linked folder. Temporary captures remain available while their source files are present. Browser playback depends on the media format. An original download stays available for supported gallery entries.
- Search indexes up to 256 KB per text file. The reader previews up to 768 KB and provides the complete original for download. Git changes and document links can open supported source files directly.
- The server listens on loopback. Local project discovery indexes media and skips hidden folders, caches, dependency trees, and Rust build output. Use `--no-local-captures` to limit the index to the checkout, its local evidence mounts, and explicitly linked folders.

## Run or install

From the checkout, run the server in the foreground with Python 3.10 or later.

```bash
python3 -B scripts/review/serve.py
```

On macOS, install the same service at sign-in. Add `--source` once for each extra folder. Re-running the installer replaces that user's dashboard service with the supplied settings.

```bash
python3 -B scripts/review/serve.py --install --source "Art review=/path/to/art-review"
```

`--port`, `--interval`, and `--no-local-captures` configure the local server. FFmpeg or macOS `sips` can create thumbnails. The frontend and Markdown renderer are served from the checkout, and the dashboard can run offline.

To stop it for the session or remove the sign-in service, use the two commands below. Logs live in `~/Library/Logs/ForeplayReview/`.

```bash
launchctl bootout "gui/$(id -u)/dev.foreplay.project-review"
rm ~/Library/LaunchAgents/dev.foreplay.project-review.plist
```
