# Looking at live clothes, unfinished tools

Throwaway tools behind the clothes repairs #825 to #1019, kept so that nobody has to write them again. Not for master as they are: the
paths (`/tmp/bd`, `/home/user/foreplay`) are those of the machine they were written on. Copy this folder to `/tmp/bd` and
change them.

- `wide.sh NAME`: Tunde, Kenji and Leander in three wide stances from two sides, one sheet, and the longest pulled edges. About a minute.
- `src/bin/hole.rs`: open edges of a garment near the crotch.
- `recorder.py on|off`: puts a recorder into `attire.rs`. A film run with `SGDUMP=DIR` then writes every step (time, bones, skin) there.
- `playback.sh NAME=ready.rs`: plays such a recording (`REC=`) with another `ready.rs` and draws it; `dbg.sh on` first, `off` before a commit.
  `KEPT=` is the film's own kept clothes file. `holes.py` counts what shows through, `sheet.py` makes one sheet of the pictures.

Recordings and kept clothes files are large and made in minutes, so they are not here.
