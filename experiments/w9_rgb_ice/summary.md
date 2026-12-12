# RGB-ice evaluation

run `logs/rgb_ice/2026-12-12_00-12-09_w9_rgb`, TinySeg threshold 0.450 (val), colour box {'hc': 0.7083333333333333, 'hw': 0.08, 's_min': 0.05, 'v_min': 0.4}

## test (7736 frames)

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.377 | 0.458 | 0.680 |
| colour | 0.050 | 0.056 | 0.294 |

| BEV band (m ahead) | ice share | observed now | TinySeg F1 now | TinySeg F1 memory | TinySeg AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.054 | 0.01 | 0.512 | 0.535 | 0.771 | 0.088 |
| 0.75-1.2 | 0.064 | 0.49 | 0.621 | 0.587 | 0.824 | 0.085 |
| 1.2-2.0 | 0.062 | 0.84 | 0.673 | 0.626 | 0.878 | 0.086 |
| 2.0-3.3 | 0.064 | 0.79 | 0.544 | 0.495 | 0.780 | 0.079 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.502 (95 % CI +0.425 .. +0.574, 95 episodes)

| slowdown (deployed rule) | rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|
| privileged | 0.174 | 1 | 1 |
| tinyseg | 0.228 | 0.928 | 0.946 |
| colour | 0.343 | 0.725 | 0.696 |
| none | 0.104 | 0.928 | 0.590 |

Agreement, TinySeg - colour: +0.202 (95 % CI +0.122 .. +0.285)

## test_appearance (7943 frames)

| pixels | ice IoU | precision | recall |
|---|---:|---:|---:|
| tinyseg | 0.257 | 0.284 | 0.728 |
| colour | 0.046 | 0.056 | 0.216 |

| BEV band (m ahead) | ice share | observed now | TinySeg F1 now | TinySeg F1 memory | TinySeg AUROC memory | colour F1 memory |
|---|---:|---:|---:|---:|---:|---:|
| behind_0.75 | 0.045 | 0.01 | 0.350 | 0.379 | 0.749 | 0.083 |
| 0.75-1.2 | 0.048 | 0.47 | 0.425 | 0.378 | 0.816 | 0.084 |
| 1.2-2.0 | 0.054 | 0.77 | 0.414 | 0.386 | 0.822 | 0.085 |
| 2.0-3.3 | 0.060 | 0.70 | 0.405 | 0.378 | 0.756 | 0.081 |

Memory F1 at 0.75-1.2 m, TinySeg - colour: +0.294 (95 % CI +0.214 .. +0.380, 96 episodes)

| slowdown (deployed rule) | rate | agreement with privileged | privileged slowdowns kept |
|---|---:|---:|---:|
| privileged | 0.194 | 1 | 1 |
| tinyseg | 0.342 | 0.839 | 0.967 |
| colour | 0.310 | 0.775 | 0.720 |
| none | 0.131 | 0.936 | 0.671 |

Agreement, TinySeg - colour: +0.064 (95 % CI -0.032 .. +0.157)

