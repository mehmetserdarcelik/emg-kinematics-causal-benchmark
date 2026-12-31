# Tables

**Table 1** Prediction error 100 ms ahead under variable delay (0–160 ms). Differences are delay-aware fusion minus the alternative; negative values favour delay-aware fusion

| Target (RMSE of delay-aware fusion, °/s) | Alternative | RMSE of the alternative (°/s) | Median paired difference [95% CI] (°/s) | Median change (%) | Improved participants | Holm p |
|---|---|---|---|---|---|---|
| MJ elbow (8.66) | Kinematics alone† | 9.68 | −0.849 [−1.095, −0.715] | −9.0 | 17/17 | < 0.001 |
|  | Individual fixed weight† | 9.20 | −0.592 [−0.649, −0.453] | −5.9 | 17/17 | < 0.001 |
|  | Group fixed weight | 9.17 | −0.468 [−0.519, −0.401] | −4.7 | 17/17 | < 0.001 |
|  | Individual weight per delay | 8.69 | −0.088 [−0.146, −0.025] | −0.6 | 14/17 | 0.013 |
|  | Individual inverse-error weight | 8.72 | −0.069 [−0.158, −0.005] | −0.9 | 13/17 | 0.015 |
| MJ shoulder (7.52) | Kinematics alone† | 8.54 | −1.214 [−1.391, −0.972] | −14.8 | 17/17 | < 0.001 |
|  | Individual fixed weight† | 8.04 | −0.535 [−0.626, −0.495] | −7.4 | 17/17 | < 0.001 |
|  | Group fixed weight | 8.02 | −0.538 [−0.595, −0.449] | −7.0 | 17/17 | < 0.001 |
|  | Individual weight per delay | 7.56 | −0.022 [−0.056, −0.001] | −0.3 | 13/17 | 0.040 |
|  | Individual inverse-error weight | 7.56 | −0.031 [−0.066, −0.019] | −0.4 | 14/17 | 0.015 |
| SJ elbow (9.66) | Kinematics alone† | 11.43 | −2.042 [−2.383, −1.834] | −17.8 | 17/17 | < 0.001 |
|  | Individual fixed weight† | 10.70 | −1.040 [−1.214, −0.860] | −9.9 | 17/17 | < 0.001 |
|  | Group fixed weight | 10.66 | −0.972 [−1.148, −0.902] | −9.4 | 17/17 | < 0.001 |
|  | Individual weight per delay | 9.71 | −0.039 [−0.101, −0.015] | −0.4 | 14/17 | 0.037 |
|  | Individual inverse-error weight | 9.80 | −0.145 [−0.167, −0.137] | −1.5 | 16/17 | < 0.001 |

RMSE values are medians across 17 participants (25-ms EMG window). The change is the median of the within-participant percentage differences. CI: bootstrap confidence interval. p: exact two-sided Wilcoxon signed-rank test with Holm correction. †Primary comparisons (six tests).

**Table 2** Robustness of delay-aware fusion under variable delay. Cells show the median within-participant change in RMSE (%) and, in parentheses, the number of improved participants out of 17

| Condition | MJ elbow vs. kinematics | MJ elbow vs. fixed weight | MJ shoulder vs. kinematics | MJ shoulder vs. fixed weight | SJ elbow vs. kinematics | SJ elbow vs. fixed weight |
|---|---|---|---|---|---|---|
| Main analysis (25-ms window) | −9.0 (17) | −5.9 (17) | −14.8 (17) | −7.4 (17) | −17.8 (17) | −9.9 (17) |
| Second network initialisation | −8.6 (17) | −6.2 (17) | −14.5 (17) | −7.4 (17) | −18.2 (17) | −9.7 (17) |
| 200-ms EMG window | −5.2 (17) | −4.1 (17) | −8.8 (17) | −5.3 (17) | −9.0 (17) | −5.7 (17) |
| Consistent data stream‡ | −8.9 (17) | −6.1 (17) | −14.7 (17) | −7.4 (17) | −17.6 (17) | −9.9 (17) |
| Assumed delay −40 ms‡ | −6.2 (17) | −2.0 (16) | −10.2 (17) | −2.1 (15) | −12.4 (17) | −2.2 (15) |
| Assumed delay −20 ms‡ | −8.1 (17) | −4.6 (17) | −12.9 (17) | −5.6 (17) | −16.0 (17) | −7.8 (17) |
| Assumed delay +20 ms‡ | −8.6 (17) | −4.4 (17) | −15.0 (17) | −6.1 (17) | −17.6 (17) | −7.7 (17) |
| Assumed delay +40 ms‡ | −7.6 (17) | −2.4 (16) | −14.1 (17) | −3.6 (15) | −16.9 (17) | −4.0 (17) |
| Time-shifted EMG (negative control) | 0.0 (0) | −0.1 (10) | 0.0 (4) | −0.1 (14) | 0.0 (0) | −0.1 (10) |

Fixed weight: individually optimised. For the assumed-delay rows, the wrong delay determined the kinematic model of every method and the weight of delay-aware fusion. All comparisons outside the negative control had Holm p ≤ 0.002. With time-shifted EMG, fusion matched kinematics alone exactly for both elbow targets and showed no significant improvement for the shoulder (Holm p = 0.59); it was slightly better than the fixed weight for all targets (Holm p ≤ 0.031). ‡Post hoc.
