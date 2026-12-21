# MrsDaisy handling lab

The lab compares stock input with a bounded post-handbrake countersteer assist at 120 Hz. The assist works through ordinary steering, gives near-full player input priority, fades at high speed and tapers to zero after 450 ms. The shared tire solver and drift judge still determine handling and score. Stock remains the default.

```sh
cargo run -p foreplay-gameplay --example mrsdaisy -- handling-compare > handling.csv
cargo run -p foreplay-gameplay --example mrsdaisy -- linked-drift --profile stock > stock.csv
cargo run -p foreplay-gameplay --example mrsdaisy -- linked-drift --profile countersteer > assisted.csv
```

`handling-compare` produces one row per trial and profile. Individual trials give four wheel rows per simulation tick, with requested and applied steering, contact height, compression, sidewall, slip work, water and field feedback. Retry starts from the same fixture and policy. Line up the two traces by tick. Recovery uses the last release and a 1.5-second measurement window. `settle_s` is the time to twelve consecutive ticks within 7° of the car's travel direction and 0.35 rad/s yaw, with three or more supporting wheels and speed of at least 3 m/s. A blank settle time means the run did not meet that condition in the window.

| Trial | Measured outcome |
| --- | --- |
| Stock asphalt linked drift | The assist kept one link and banked 71 points versus stock's 74. Opposite-slip peak dropped from 13.24° to 12.59°, settle time from 1.158 s to 1.125 s, and speed at the end stayed near 23.1 m/s. The earlier full-gain assist lost the bank. |
| Spin recovery | Both runs registered one spin and recovered to roughly 9.2 m/s by the end. The assisted run reduced the largest supported slip angle from 131.5° to 126.8°. Both missed the settle window. |
| Matched dry and wet contacts | The 2 mm film lowered initial grip from 0.925 to 0.813. Stock end speed dropped from 19.73 to 15.56 m/s. The assist shortened settlement from 0.925 to 0.733 s dry and 0.442 to 0.417 s wet. These lower-grip runs followed the same input policy and did not bank a link. |
| Unilateral curb | The SUV cleared the 14 cm step with 30 ticks of edge support and zero reported structural impulse. |
| Firm and muddy grade | On the same 12% grade, the firm run reached 16 m in 7.74 s. With mud beginning after the entry, the SUV stalled around 6.2 m with 0.499 m peak wheel sink and 0.332 m tire-observed rut depth. Inspect the soil load, rut and throttle traces before tuning a crawl preset. |

These are scripted fixture results. The comparison matrix repeated byte-for-byte on the same build. Use the assisted trace as a candidate for a human driving comparison. [MrsDaisy reference audit](mrsdaisy-reference-audit.md)
