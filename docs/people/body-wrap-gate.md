| ref | passes | keep_head | keep_hands | front | side | back | 30° | 60° | 120° | 150° | mean IoU | min IoU | IoU gate |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| vicky | 8 | true | true | 0.98908 | 0.98700 | 0.98892 | 0.99153 | 0.98935 | 0.98919 | 0.99081 | **0.98941** | **0.98700** | FAIL |
| mandy | 8 | true | true | 0.99113 | 0.98906 | 0.99110 | 0.99208 | 0.98988 | 0.98944 | 0.99213 | **0.99069** | **0.98906** | FAIL |
| nicole | 8 | true | true | 0.98728 | 0.98722 | 0.98769 | 0.99208 | 0.99025 | 0.99052 | 0.99197 | **0.98957** | **0.98722** | FAIL |
| jason | 8 | true | true | 0.99083 | 0.98634 | 0.99098 | 0.99189 | 0.98860 | 0.98849 | 0.99193 | **0.98987** | **0.98634** | FAIL |
| james | 8 | true | true | 0.99024 | 0.98506 | 0.99024 | 0.99140 | 0.98901 | 0.98903 | 0.99150 | **0.98950** | **0.98506** | FAIL |
| halloween | 8 | true | true | 0.98705 | 0.97934 | 0.98708 | 0.98604 | 0.98516 | 0.98463 | 0.98592 | **0.98503** | **0.97934** | FAIL |

2 mm common-origin raster; view order from `body_wrap_metrics`'s standard orthographic projections. `keep_head=?` means the old `metric-options.txt` did not record it.

Before (unwrapped fit) → after (dense wrap), same gate inputs:

| ref | unwrapped mean / min IoU | wrapped mean / min IoU | our→ref mean mm before → after | ref→ours mean mm before → after |
|---|---:|---:|---:|---:|
| vicky | 0.79845 / 0.74791 | 0.98941 / 0.98700 | 22.68 → 1.90 | 20.80 → 3.54 |
| mandy | 0.86200 / 0.84263 | 0.99069 / 0.98906 | 11.91 → 1.27 | 13.98 → 3.05 |
| nicole | 0.87340 / 0.86232 | 0.98957 / 0.98722 | 9.03 → 1.41 | 8.24 → 1.53 |
| jason | 0.88095 / 0.85641 | 0.98987 / 0.98634 | 12.74 → 2.26 | 12.44 → 5.94 |
| james | 0.85120 / 0.77958 | 0.98950 / 0.98506 | 29.13 → 1.86 | 23.86 → 1.85 |
| halloween | 0.87436 / 0.83704 | 0.98503 / 0.97934 | 11.41 → 2.26 | 10.17 → 2.86 |

Supplementary body-only silhouette (everything below 0.88 x stature; the head/face is judged separately and `keep_head` intentionally keeps our own skull dome):

| ref | body mean IoU | body min IoU |
|---|---:|---:|
| vicky | 0.99336 | 0.99188 |
| mandy | 0.99389 | 0.99291 |
| nicole | 0.99220 | 0.98818 |
| jason | 0.99366 | 0.99301 |
| james | 0.99417 | 0.99369 |
| halloween | 0.99135 | 0.99029 |

| ref | our→ref mean / p95 / max (mm) | ref→ours mean / p95 / max (mm) | symmetric mean (mm) | normalized similarity | stature m |
|---|---:|---:|---:|---:|---:|
| vicky | 1.895 / 9.363 / 27.306 | 3.542 / 16.499 / 59.032 | 2.719 | 99.847 % | 1.7727 |
| mandy | 1.266 / 5.063 / 24.102 | 3.050 / 16.306 / 48.216 | 2.158 | 99.879 % | 1.7771 |
| nicole | 1.414 / 6.324 / 14.844 | 1.532 / 6.324 / 36.153 | 1.473 | 99.913 % | 1.7017 |
| jason | 2.261 / 11.389 / 34.475 | 5.939 / 29.068 / 63.219 | 4.100 | 99.780 % | 1.8647 |
| james | 1.864 / 9.501 / 23.101 | 1.846 / 9.126 / 33.711 | 1.855 | 99.894 % | 1.7420 |
| halloween | 2.255 / 8.544 / 27.563 | 2.864 / 11.263 / 50.558 | 2.560 | 99.848 % | 1.6860 |
