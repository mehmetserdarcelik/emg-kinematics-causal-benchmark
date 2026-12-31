# Supplementary material

Participants: n = 17. SJ: single-joint; MJ: multi-joint; d: nominal delay of the kinematic feedback.

# S1. Data audit

All checks used the files of Zenodo record 11209324 (MD5 of the archive `ea2dd9d26ec61a5870b6455b8abe5918`). Each participant contributed ten SJ and ten MJ trials of ≈ 29.4 s; raw EMG (2 kHz) and kinematics/torque (100 Hz) had no missing values. In all 340 trials, the time stamps of both streams started at 0 and were uniformly spaced, every 20th EMG time stamp coincided with a kinematic time stamp (maximum difference < 10⁻¹⁴ s), the EMG contained exactly 20 additional samples (10 ms) at the end, which were discarded, and the angle, velocity, torque and filtered-EMG files shared one time base (`src/time_audit.py`).

**S1.1 Velocity units.** For each trial, the numerical derivative of the provided angle (central differences × 100 Hz) was regressed on the provided angular velocity, without an intercept; the slope is the ratio in Table S1.1. The MJ ratios of ≈ 100 indicate rad·sample⁻¹ units; MJ velocities were multiplied by 100.

**Table S1.1.** Ratio between the numerical derivative of the angle and the provided velocity (all participants and trials).

| Joint | Smallest ratio | Median ratio | Largest ratio | Median correlation |
|:--------------------------|------------:|---------------:|------------:|-----------:|
| SJ elbow                  |       1.001 |          1.003 |       1.012 |      0.998 |
| MJ elbow (as provided)    |     100.084 |        100.328 |     100.902 |      0.998 |
| MJ shoulder (as provided) |     100.048 |        100.175 |     100.691 |      0.999 |

**S1.2 MVC recordings.** The share of spectral power above 20 Hz (Welch, 1024-sample segments) was computed for both MVC files of each participant and for SJ trials 0 and 5. MVC files: 0.00–0.00% (all 34 files); trial EMG: 63–96% (participant medians). The MVC files have a positive mean and an autocorrelation ≈ 1 between successive samples, consistent with a processed envelope rather than raw EMG, so MVC normalisation was not used.

**S1.3 Packet loss and angle saturation.** A dropout was defined as a run of ≥ 20 identical raw samples (10 ms), the criterion of the online detector (amplitude resolution 0.1007). Constant runs clustered at lengths of 15, 29, 43 and 57 samples, that is 1 + 14k, which suggests that the last value was held while k packets of 14 samples were lost; only 197 runs had 4–14 samples. The detector therefore marked the loss of two or more consecutive packets but not of single ones: 231 177 runs of 15 samples (7.5 ms), in 2 644 trial–channel pairs, were not flagged. Over all analysed channels (SJ: 7 elbow muscles; MJ: 12 muscles), 29 973 segments were found in 1 491 of 3 230 trial–channel pairs, with a total duration of 744 s. Most segments were brief (10–20 ms), but 10 trial–channel pairs contained segments of 1–7.1 s. Because every brief segment invalidates all feature windows that contain it, the fraction of affected samples is much larger than the dropout duration itself. Table S1.2 lists, per participant, the number of affected trial–channel pairs and segments, their total duration, the percentage of 100-Hz samples whose 200-ms feature window contained a dropout in any channel, and the percentage of MJ elbow samples above 129.5°. Channels with the longest total dropout duration: TRIMed (SJ, 154 s), TRILong (SJ, 105 s), TRILat (SJ, 98 s), DELTAnt (MJ, 85 s), PECT (MJ, 59 s), TRIMed (MJ, 59 s).

**Table S1.2.** Dropouts and angle saturation per participant. Pairs: affected trial–channel pairs; time: total duration of the segments; affected: share of 100-Hz samples.

| Participant   | SJ pairs | SJ segments | SJ time (s) | SJ affected (%) | MJ pairs | MJ segments | MJ time (s) | MJ affected (%) | MJ elbow > 129.5° (%) |
|:--------------|--------------------:|--------------:|------------------:|--------------------------:|--------------------:|--------------:|------------------:|--------------------------:|------------------------:|
| S01           |                  30 |          2274 |             109.4 |                      66   |                  87 |          2105 |              73.7 |                      63.3 |                     0.1 |
| S02           |                  17 |           256 |              10.4 |                      10.2 |                  50 |           218 |               6.7 |                      11.1 |                     4.7 |
| S03           |                  35 |           443 |              14.6 |                      17.2 |                  82 |           773 |              24   |                      37.7 |                     0   |
| S04           |                  30 |          1788 |              34.5 |                      51.8 |                  81 |          1842 |              30.7 |                      58.6 |                     2.4 |
| S05           |                  20 |            42 |               0.6 |                       2.8 |                  61 |           348 |               7.7 |                      15.8 |                     0.8 |
| S06           |                  12 |           266 |              12.5 |                      11.1 |                  40 |           317 |              10.4 |                      13.5 |                     0.5 |
| S07           |                  34 |          1879 |              54.4 |                      36.3 |                  84 |          3678 |              85.9 |                      72.3 |                     0   |
| S08           |                  26 |            75 |               1.6 |                       4.4 |                  48 |           140 |               4   |                       6.8 |                     1.1 |
| S09           |                   9 |            26 |               0.5 |                       1.4 |                  13 |            19 |               1.7 |                       1.6 |                     4.6 |
| S10           |                  23 |           278 |               6.5 |                      10.5 |                  69 |           476 |              13.6 |                      17   |                     0.1 |
| S11           |                  30 |          1355 |              27.7 |                      44.1 |                  60 |           697 |              11.3 |                      26.6 |                     0.2 |
| S12           |                  20 |           164 |               3.6 |                       6.9 |                  25 |            52 |               1.3 |                       3.2 |                     2.2 |
| S13           |                  24 |            76 |               2.2 |                       5.3 |                  81 |           718 |              11.7 |                      33.1 |                     0.3 |
| S14           |                  30 |           807 |              16   |                      23.7 |                  35 |            88 |               2.4 |                       4.6 |                     0   |
| S15           |                  43 |          1513 |              27   |                      53.2 |                  84 |          2355 |              43.2 |                      62.1 |                     0.2 |
| S16           |                  31 |          1022 |              24.8 |                      27.5 |                  62 |           667 |              14.3 |                      15.7 |                     0.6 |
| S17           |                  27 |           726 |              15.6 |                      24.3 |                  88 |          2490 |              39.4 |                      77.7 |                     0.3 |

# S2. Evidence that the provided kinematics are zero-phase filtered

The source publication states a 4th-order, 3-Hz Butterworth low-pass filter for the kinematics but not its direction [QuesadaIJRR2026]. Four supporting indications point to zero-phase (forward–backward) filtering. All values below are computed by `src/filter_evidence.py`.

1. **Statement in the first preprint.** The first bioRxiv version of the source study (posted 12 January 2024, Section II.D.2) states that "all filters were bidirectionally applied" [QuesadaBioRxiv2024v1]. The sentence appears in the EMG subsection; later versions restrict the statement to EMG and do not specify the direction for the kinematics.
2. **Spectral roll-off.** Marker noise is approximately white at high frequency, so after filtering the spectrum follows |H|² for a single pass and |H|⁴ for a forward–backward pass. The slope of the median power spectral density (Welch, 512-sample DPSS window, NW = 8) of the differenced SJ elbow angle (170 trials) was compared with 200 simulated white-noise signals filtered once or forward–backward with the stated filter (Table S2.1).
3. **Phase relative to the torque.** In SJ, the reference torque is dominated by the viscous interaction torque measured by the F/T sensor. Its spectrum is broadband (slope −45 to −10 dB/decade between 10 and 40 Hz across participants, compared with −293 dB/decade for the twice-differenced angle), indicating that it was not low-pass filtered at 3 Hz. A causal 3-Hz filter would delay the velocity by ≈ 140–146 ms (group delay at 0.3–1 Hz). Instead, the peak of the cross-correlation between the provided velocity and the torque (±300 ms) showed the velocity *leading* the torque by a median of 65 ms (participant medians 40–90 ms; 17/17 participants). Because the torque also contains terms computed from the provided kinematics, this test is not fully independent of them; however, in SJ the torque is dominated by the measured interaction torque. After an additional causal 3-Hz pass, the velocity lagged the torque by a median of 80 ms, confirming the sensitivity of the test.
4. **Practice of the same laboratory.** Another study from the same group with the same ABLE exoskeleton filtered the motion-capture position of the exoskeleton end effector, and the interaction force, with a zero-phase, fifth-order, 5-Hz low-pass Butterworth filter [Verdel2023]; the kinematics of the present dataset were also obtained from motion capture [QuesadaIJRR2026].

**Table S2.1.** Spectral slope (dB/decade) of the differenced angle signal.

| Signal | 2nd difference, 20–40 Hz | 1st difference, 8–20 Hz |
|---|---|---|
| Simulation, single pass (lfilter) | −133 | −72 |
| Simulation, forward–backward (filtfilt) | −294 | −163 |
| **Provided SJ elbow angle** | **−293** | **−198** |

**Future information in the provided kinematics.** For a forward–backward 4th-order 3-Hz Butterworth filter, the impulse response extends into the future. Its energy beyond +50, +100, +150 and +200 ms is 16.4, 3.1, 1.1 and 1.0% (absolute weight: 27.2, 13.8, 9.0 and 7.7%); 95% of the absolute weight lies within ±350 ms. Kinematic inputs delayed by a nominal d therefore still contain some information from after t − d, particularly for d ≤ 50 ms.

Because raw kinematics are not available, the filtering cannot be undone, and re-filtering the provided signals causally would not remove the future information they already contain. The nominal delays are interpreted with this limitation (Sections 2.1 and 4.4).

# S3. Decision rules, deviations and corrections

**S3.1 Linear test of the EMG contribution (Section 2.6).** The rules were written and frozen on 14 October 2026, after earlier exploratory analyses of the same data (including networks that received EMG and delayed kinematics together at d = 0, 50, 100 and 150 ms) but before this test was run. They were documented internally and were not publicly registered.

- *Outcome:* angular velocity 100 ms ahead for the SJ elbow, MJ shoulder and MJ elbow at nominal delays of 0, 50, 100 and 150 ms; one Holm family of 12 tests; participant-level median ΔR² with 95% bootstrap confidence interval.
- *Rule:* the contribution is positive if the median ΔR² ≥ 0.01 and the Holm-corrected p < 0.05, and negligible if the confidence interval lies within ±0.01; otherwise the result is inconclusive.
- *Specificity:* the delay finding was to be withdrawn if, at d = 150 ms and for at least two of the three targets, EMG shifted circularly by 5, 7 or 9 s (any of the three) gained as much as aligned EMG (difference < 0.01) or gained ΔR² ≥ 0.03 over kinematics alone.

The delays between these four values and the relative measure ΔR²/(1 − R²_{kin}) were added later and are descriptive.

**S3.2 Delay-aware fusion (Sections 2.3–2.5).** The plan was written before the variable-delay analysis was run, but after the dataset and the weights selected separately at each delay had been examined. The analysis is therefore exploratory. These earlier results are public (code repository, version 1.1.0, https://doi.org/10.5281/zenodo.23690468). The plan fixed the fusion rule, the comparators, the delay sequences and the following criteria.

- *Primary comparison:* RMSE under variable delay against kinematics alone and against the individual fixed weight, for three targets; one Holm family of six tests.
- *No-harm criterion:* median within-participant increase in RMSE over kinematics alone of no more than 1% at d = 0 and at d = 40 ms.
- *Decision:* the rule is presented as a method only if all six comparisons favour it (Holm p < 0.05) and the no-harm criterion is met; if it did not outperform the fixed weight, only the relation between delay and EMG contribution was to be reported; if inverse-error weighting was clearly better, that simpler rule was to be put forward.

**S3.3 Additions after the main result was known (post hoc).** The two-parameter rule, group inverse-error weighting, the consistent data stream, the wrong delay that also determined the kinematic model, the distribution of the individual optimal weights, the correlation between the errors of the two predictors, the relative measure in S3.1, and the analysis of undetected packet loss (Table S8.5).

**Deviation.** For the delay at which kinematics alone and EMG alone are equally accurate, the original plan specified a network trained on kinematics and the 200-ms EMG window. Section 3.1 uses the more accurate ridge regression (S6.1) and the 25-ms window, and reports the first tested delay at which the median RMSE of kinematics alone exceeded that of EMG alone. This comparison is descriptive.

**S3.4 Correction.** While this analysis was being prepared, an error was found in the handling of the first feature window of each trial: for window lengths of 25 and 75 ms, the first feature vector was computed from an incompletely filled window instead of being marked as invalid. The error was corrected and all networks and ridge models with these windows were computed again. For delay-aware fusion itself, the RMSE under variable delay changed by at most 0.45% in any participant (1.0% with the second initialisation), and no primary or secondary comparison of the main analysis changed its conclusion. One comparison of the negative control changed: the cost of a delay reported 40 ms too long for the MJ shoulder, a difference of 0.03%, was no longer significant. All results in this article come from the corrected networks.

# S4. Networks trained on other participants

The EMG predictor of the article was trained for each participant. To show why, networks trained on the other 16 participants (leave-one-subject-out) were compared with participant-specific networks for the *current* angular velocity (horizon 0, 200-ms window, three initialisations averaged). In a second variant, the features of every participant, including the new one, were normalised with the EMG of that participant's first trial (about 30 s, without kinematics). The first trial of the new participant was not used for testing in either variant; the participant-specific networks were tested on all ten trials by cross-validation. This comparison was not repeated for prediction 100 ms ahead.

**Table S4.1.** Median R² [95% confidence interval] of the current angular velocity.

| Target | Participant-specific | Other participants | Other participants, 30-s normalisation | Participant-specific better than other participants |
|---|---|---|---|---|
| MJ elbow | 0.761 [0.741, 0.826] | 0.609 [0.567, 0.656] | 0.667 [0.551, 0.692] | 17/17 |
| MJ shoulder | 0.850 [0.813, 0.857] | 0.768 [0.723, 0.792] | 0.792 [0.749, 0.816] | 16/17 |
| SJ elbow | 0.930 [0.915, 0.941] | 0.853 [0.797, 0.886] | 0.906 [0.883, 0.913] | 17/17 |

# S5. Length of the EMG window

The 25-ms window was selected in an exploratory sweep on the same participants (Table S5.1; one initialisation). Because detected packet loss invalidates every window that contains it, longer windows lose more samples. The comparison between 25 and 200 ms was therefore repeated on samples without detected packet loss, both in the last 200 ms and in the whole network context (about 2.7 s; the first 2.7 s of each trial and participants with less than 10 s of such data were excluded). The advantage of the short window for velocity remained (Table S5.2). Suspected single-packet losses, which were not detected (S1.3), were still present in these samples, so that they may have contributed to this advantage.

**Table S5.1.** Median R² of the angular velocity predicted from EMG alone, by window length.

| Horizon | Target | 25 ms | 50 ms | 75 ms | 100 ms | 150 ms | 200 ms | 250 ms |
|---|---|---|---|---|---|---|---|---|
| 0 ms | MJ elbow | 0.811 | 0.804 | 0.790 | 0.786 | 0.772 | 0.754 | 0.737 |
| 0 ms | MJ shoulder | 0.878 | 0.876 | 0.873 | 0.868 | 0.860 | 0.846 | 0.838 |
| 0 ms | SJ elbow | 0.954 | 0.951 | 0.949 | 0.945 | 0.939 | 0.932 | 0.924 |
| 100 ms | MJ elbow | 0.730 | 0.715 | 0.698 | 0.680 | 0.658 | 0.640 | 0.612 |
| 100 ms | MJ shoulder | 0.834 | 0.827 | 0.817 | 0.807 | 0.785 | 0.763 | 0.742 |
| 100 ms | SJ elbow | 0.879 | 0.869 | 0.860 | 0.852 | 0.829 | 0.811 | 0.790 |

**Table S5.2.** Prediction of velocity 100 ms ahead from EMG alone with 25- and 200-ms windows, with and without samples affected by detected packet loss. Gain: median paired difference in R² [95% confidence interval].

| Samples | Target | R², 25 ms | R², 200 ms | Gain | Better with 25 ms |
|---|---|---|---|---|---|
| All samples | MJ elbow | 0.730 | 0.640 | 0.076 [0.070, 0.090] | 17/17 |
| All samples | MJ shoulder | 0.834 | 0.763 | 0.065 [0.049, 0.077] | 17/17 |
| All samples | SJ elbow | 0.879 | 0.811 | 0.062 [0.059, 0.081] | 17/17 |
| No detected loss in the last 200 ms | MJ elbow | 0.722 | 0.649 | 0.075 [0.062, 0.088] | 17/17 |
| No detected loss in the last 200 ms | MJ shoulder | 0.837 | 0.775 | 0.055 [0.046, 0.067] | 17/17 |
| No detected loss in the last 200 ms | SJ elbow | 0.883 | 0.819 | 0.060 [0.056, 0.073] | 17/17 |
| No detected loss in the whole network context | MJ elbow | 0.783 | 0.737 | 0.064 [0.048, 0.080] | 10/10 |
| No detected loss in the whole network context | MJ shoulder | 0.842 | 0.805 | 0.041 [0.031, 0.050] | 10/10 |
| No detected loss in the whole network context | SJ elbow | 0.893 | 0.830 | 0.053 [0.038, 0.058] | 13/13 |

# S6. Kinematic predictor and contribution of EMG at constant delays

**S6.1 Choice of the kinematic predictor.** Temporal convolutional networks with the architecture of the EMG network were trained on the delayed angle and velocity (increment target), with and without the input noise used for EMG. The ridge regression was more accurate (Table S6.1) and was therefore used as the kinematic predictor, so that EMG was compared with the strongest kinematic model available.

**Table S6.1.** Median R² of the velocity predicted 100 ms ahead from delayed kinematics alone.

| Target | Delay (ms) | Ridge | Network without input noise | Network with input noise |
|---|---|---|---|---|
| MJ elbow | 100 | 0.882 | 0.816 | 0.698 |
| MJ elbow | 150 | 0.748 | 0.586 | 0.539 |
| MJ shoulder | 100 | 0.911 | 0.861 | 0.768 |
| MJ shoulder | 150 | 0.814 | 0.671 | 0.637 |
| SJ elbow | 100 | 0.898 | 0.874 | 0.764 |
| SJ elbow | 150 | 0.791 | 0.757 | 0.647 |

**S6.2 Linear test at every delay.** Asterisks mark the four pre-specified delays, whose 12 comparisons form one Holm family; the other delays are descriptive.

**Table S6.2.** Gain from adding EMG to the kinematic prediction by residual fusion (200-ms window). Medians [95% confidence intervals]; error removed: 100 × ΔR²/(1 − R²_{kin}).

| Target | Delay (ms) | R², kinematics alone | ΔR² | ΔR² > 0 | Holm p | Error removed (%) |
|---|---|---|---|---|---|---|
| MJ elbow | 0* | 0.991 | 0.0001 [0.0000, 0.0001] | 17/17 | < 0.001 | 0.8 [0.5, 0.8] |
| MJ elbow | 20 | 0.982 | 0.0001 [0.0001, 0.0002] | 17/17 | – | 0.8 [0.5, 1.0] |
| MJ elbow | 40 | 0.969 | 0.0004 [0.0003, 0.0004] | 17/17 | – | 1.2 [1.0, 1.5] |
| MJ elbow | 50* | 0.959 | 0.0006 [0.0005, 0.0007] | 17/17 | < 0.001 | 1.4 [1.2, 1.6] |
| MJ elbow | 60 | 0.948 | 0.0009 [0.0007, 0.0010] | 17/17 | – | 1.7 [1.5, 2.0] |
| MJ elbow | 80 | 0.920 | 0.0017 [0.0014, 0.0024] | 17/17 | – | 2.2 [1.5, 2.6] |
| MJ elbow | 100* | 0.882 | 0.0039 [0.0025, 0.0050] | 17/17 | < 0.001 | 3.0 [2.4, 4.4] |
| MJ elbow | 120 | 0.838 | 0.0067 [0.0054, 0.0099] | 17/17 | – | 4.0 [3.2, 5.9] |
| MJ elbow | 140 | 0.778 | 0.0107 [0.0084, 0.0134] | 17/17 | – | 4.8 [3.9, 7.5] |
| MJ elbow | 150* | 0.748 | 0.0133 [0.0112, 0.0183] | 17/17 | < 0.001 | 5.3 [4.8, 8.1] |
| MJ elbow | 160 | 0.717 | 0.0170 [0.0143, 0.0267] | 17/17 | – | 6.3 [5.2, 8.9] |
| MJ shoulder | 0* | 0.993 | 0.0000 [0.0000, 0.0000] | 15/17 | 0.004 | 0.3 [0.0, 0.5] |
| MJ shoulder | 20 | 0.987 | 0.0000 [0.0000, 0.0001] | 16/17 | – | 0.4 [0.1, 0.8] |
| MJ shoulder | 40 | 0.977 | 0.0002 [0.0001, 0.0003] | 16/17 | – | 0.6 [0.4, 1.4] |
| MJ shoulder | 50* | 0.969 | 0.0003 [0.0002, 0.0006] | 17/17 | < 0.001 | 0.8 [0.5, 1.9] |
| MJ shoulder | 60 | 0.961 | 0.0004 [0.0003, 0.0010] | 17/17 | – | 1.0 [0.8, 2.5] |
| MJ shoulder | 80 | 0.939 | 0.0017 [0.0009, 0.0025] | 17/17 | – | 2.6 [1.6, 3.6] |
| MJ shoulder | 100* | 0.911 | 0.0045 [0.0027, 0.0069] | 17/17 | < 0.001 | 5.2 [3.2, 6.5] |
| MJ shoulder | 120 | 0.876 | 0.0073 [0.0062, 0.0114] | 17/17 | – | 7.5 [5.1, 8.7] |
| MJ shoulder | 140 | 0.836 | 0.0136 [0.0116, 0.0191] | 17/17 | – | 9.8 [7.2, 11.2] |
| MJ shoulder | 150* | 0.814 | 0.0208 [0.0161, 0.0261] | 17/17 | < 0.001 | 11.2 [8.4, 13.2] |
| MJ shoulder | 160 | 0.792 | 0.0259 [0.0209, 0.0358] | 17/17 | – | 13.4 [10.2, 14.8] |
| SJ elbow | 0* | 0.992 | 0.0000 [0.0000, 0.0001] | 14/17 | 0.001 | 0.4 [0.1, 0.9] |
| SJ elbow | 20 | 0.985 | 0.0001 [0.0000, 0.0002] | 15/17 | – | 0.5 [0.2, 1.2] |
| SJ elbow | 40 | 0.973 | 0.0002 [0.0000, 0.0004] | 14/17 | – | 0.8 [0.1, 1.3] |
| SJ elbow | 50* | 0.965 | 0.0004 [0.0001, 0.0006] | 15/17 | < 0.001 | 1.1 [0.2, 1.5] |
| SJ elbow | 60 | 0.955 | 0.0007 [0.0001, 0.0010] | 15/17 | – | 1.5 [0.2, 2.1] |
| SJ elbow | 80 | 0.930 | 0.0011 [0.0003, 0.0022] | 17/17 | – | 2.0 [0.5, 2.8] |
| SJ elbow | 100* | 0.898 | 0.0030 [0.0009, 0.0045] | 17/17 | < 0.001 | 3.4 [1.2, 4.1] |
| SJ elbow | 120 | 0.859 | 0.0062 [0.0022, 0.0092] | 17/17 | – | 4.8 [1.8, 6.1] |
| SJ elbow | 140 | 0.814 | 0.0107 [0.0060, 0.0171] | 17/17 | – | 6.5 [4.2, 8.3] |
| SJ elbow | 150* | 0.791 | 0.0166 [0.0097, 0.0212] | 17/17 | < 0.001 | 7.7 [5.4, 9.6] |
| SJ elbow | 160 | 0.766 | 0.0218 [0.0141, 0.0271] | 17/17 | – | 9.5 [6.5, 11.5] |

**S6.3 Shifted EMG.** EMG was shifted circularly within each trial, which preserves its statistics but destroys its alignment with the movement.

**Table S6.3.** Negative controls at d = 150 ms. Median paired difference in R² [95% confidence interval]; Holm correction over the nine comparisons of each block.

| Comparison | Target | Difference in R² | Positive | Holm p |
|---|---|---|---|---|
| aligned EMG − kinematics alone | MJ elbow | 0.0133 [0.0112, 0.0183] | 17/17 | < 0.001 |
| aligned EMG − kinematics alone | MJ shoulder | 0.0208 [0.0161, 0.0261] | 17/17 | < 0.001 |
| aligned EMG − kinematics alone | SJ elbow | 0.0166 [0.0097, 0.0212] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 5 s | MJ elbow | 0.0152 [0.0116, 0.0197] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 7 s | MJ elbow | 0.0146 [0.0117, 0.0203] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 9 s | MJ elbow | 0.0133 [0.0110, 0.0250] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 5 s | MJ shoulder | 0.0209 [0.0167, 0.0252] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 7 s | MJ shoulder | 0.0215 [0.0164, 0.0264] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 9 s | MJ shoulder | 0.0210 [0.0161, 0.0262] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 5 s | SJ elbow | 0.0167 [0.0099, 0.0216] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 7 s | SJ elbow | 0.0172 [0.0106, 0.0214] | 17/17 | < 0.001 |
| aligned EMG − EMG shifted by 9 s | SJ elbow | 0.0167 [0.0103, 0.0220] | 17/17 | < 0.001 |
| EMG shifted by 5 s − kinematics alone | MJ elbow | −0.0006 [−0.0012, −0.0004] | 1/17 | < 0.001 |
| EMG shifted by 7 s − kinematics alone | MJ elbow | −0.0006 [−0.0010, −0.0002] | 1/17 | 0.006 |
| EMG shifted by 9 s − kinematics alone | MJ elbow | −0.0001 [−0.0006, 0.0001] | 6/17 | 0.179 |
| EMG shifted by 5 s − kinematics alone | MJ shoulder | −0.0004 [−0.0009, −0.0001] | 2/17 | 0.010 |
| EMG shifted by 7 s − kinematics alone | MJ shoulder | −0.0004 [−0.0010, −0.0002] | 1/17 | 0.007 |
| EMG shifted by 9 s − kinematics alone | MJ shoulder | −0.0003 [−0.0005, 0.0000] | 4/17 | 0.026 |
| EMG shifted by 5 s − kinematics alone | SJ elbow | −0.0002 [−0.0003, −0.0001] | 1/17 | 0.007 |
| EMG shifted by 7 s − kinematics alone | SJ elbow | −0.0005 [−0.0011, −0.0002] | 1/17 | 0.010 |
| EMG shifted by 9 s − kinematics alone | SJ elbow | −0.0005 [−0.0007, 0.0000] | 2/17 | 0.010 |

**S6.4 Additional causal filter.** The provided angles and velocities were passed once more through the stated fourth-order 3-Hz Butterworth filter, in the forward direction only, before they entered the kinematic model; the target was unchanged. The weight of EMG (25-ms window) was selected for each participant and delay on the validation trial. The filter changes both the phase and the magnitude of the inputs and does not remove the information from the future that they already contain.

**Table S6.4.** Fusion with additionally filtered kinematics. Median R² and median paired gain [95% confidence interval].

| Target | Delay (ms) | Kinematics alone | Fusion | Gain | Gain > 0 |
|---|---|---|---|---|---|
| MJ elbow | 0 | 0.892 | 0.895 | 0.005 [0.002, 0.007] | 13/17 |
| MJ elbow | 20 | 0.852 | 0.861 | 0.013 [0.009, 0.020] | 16/17 |
| MJ elbow | 40 | 0.805 | 0.831 | 0.028 [0.025, 0.036] | 17/17 |
| MJ elbow | 50 | 0.779 | 0.816 | 0.038 [0.035, 0.047] | 17/17 |
| MJ elbow | 60 | 0.752 | 0.803 | 0.054 [0.047, 0.061] | 17/17 |
| MJ elbow | 80 | 0.695 | 0.775 | 0.091 [0.077, 0.105] | 17/17 |
| MJ elbow | 100 | 0.627 | 0.757 | 0.130 [0.117, 0.158] | 17/17 |
| MJ elbow | 120 | 0.566 | 0.740 | 0.175 [0.157, 0.211] | 17/17 |
| MJ elbow | 140 | 0.507 | 0.735 | 0.224 [0.206, 0.263] | 17/17 |
| MJ elbow | 150 | 0.480 | 0.734 | 0.250 [0.232, 0.287] | 17/17 |
| MJ elbow | 160 | 0.453 | 0.733 | 0.275 [0.253, 0.313] | 17/17 |
| MJ shoulder | 0 | 0.913 | 0.926 | 0.012 [0.008, 0.015] | 17/17 |
| MJ shoulder | 20 | 0.880 | 0.905 | 0.023 [0.020, 0.030] | 17/17 |
| MJ shoulder | 40 | 0.842 | 0.886 | 0.043 [0.039, 0.052] | 17/17 |
| MJ shoulder | 50 | 0.820 | 0.877 | 0.057 [0.051, 0.066] | 17/17 |
| MJ shoulder | 60 | 0.798 | 0.870 | 0.072 [0.064, 0.082] | 17/17 |
| MJ shoulder | 80 | 0.751 | 0.859 | 0.106 [0.096, 0.118] | 17/17 |
| MJ shoulder | 100 | 0.704 | 0.851 | 0.146 [0.132, 0.158] | 17/17 |
| MJ shoulder | 120 | 0.658 | 0.846 | 0.187 [0.172, 0.201] | 17/17 |
| MJ shoulder | 140 | 0.615 | 0.843 | 0.229 [0.215, 0.242] | 17/17 |
| MJ shoulder | 150 | 0.595 | 0.842 | 0.249 [0.234, 0.263] | 17/17 |
| MJ shoulder | 160 | 0.575 | 0.842 | 0.269 [0.254, 0.285] | 17/17 |
| SJ elbow | 0 | 0.905 | 0.917 | 0.012 [0.009, 0.014] | 17/17 |
| SJ elbow | 20 | 0.869 | 0.900 | 0.032 [0.026, 0.033] | 17/17 |
| SJ elbow | 40 | 0.827 | 0.889 | 0.060 [0.059, 0.063] | 17/17 |
| SJ elbow | 50 | 0.805 | 0.885 | 0.077 [0.074, 0.083] | 17/17 |
| SJ elbow | 60 | 0.782 | 0.882 | 0.096 [0.092, 0.109] | 17/17 |
| SJ elbow | 80 | 0.733 | 0.881 | 0.141 [0.132, 0.158] | 17/17 |
| SJ elbow | 100 | 0.685 | 0.881 | 0.188 [0.172, 0.208] | 17/17 |
| SJ elbow | 120 | 0.638 | 0.881 | 0.233 [0.211, 0.251] | 17/17 |
| SJ elbow | 140 | 0.595 | 0.881 | 0.276 [0.253, 0.291] | 17/17 |
| SJ elbow | 150 | 0.576 | 0.881 | 0.296 [0.272, 0.324] | 17/17 |
| SJ elbow | 160 | 0.558 | 0.881 | 0.315 [0.291, 0.340] | 17/17 |

# S7. Signal processing and training

- **Muscles.** Anterior, medial and posterior deltoid; pectoralis major; latissimus dorsi; long, lateral and medial triceps; long and short biceps; brachialis; brachioradialis. The seven elbow muscles were used in SJ.
- **Filters.** Notch filter at 50 Hz (Q = 30) and Butterworth band-pass of 20–450 Hz (fourth-order prototype, eighth order overall), each applied in a single forward pass with initial states set from the first sample. The 20-Hz cutoff follows [DeLuca2010].
- **Features.** Six per channel, computed at 2 kHz in a sliding window that ends at the current sample, and sampled at 100 Hz. The threshold for zero crossings and slope sign changes was 2% of a causal exponential moving estimate of the root mean square of the channel (time constant 5 s). Mean absolute value, root mean square, waveform length and difference absolute standard deviation were log-transformed before standardisation.
- **Packet loss.** A run of at least 20 identical raw samples (10 ms) was marked as packet loss as soon as this length was reached. Shorter constant runs, including the frequent runs of 15 samples (S1.3), were not marked. Marked samples were set to zero after filtering. Features whose window contained marked samples were replaced by the last valid value; windows without a preceding valid value, including the incompletely filled windows at the start of each trial, were set to the training mean.
- **Kinematic predictor.** Ridge regression on the angles and velocities of the condition's joints at t − d and at ten earlier times (50-ms steps); regularisation selected on the validation trial.
- **EMG network.** A 1 × 1 input convolution (64 channels), six residual blocks of two causal dilated convolutions each (kernel 3; dilations 1–32; GELU; dropout 0.2) and a 1 × 1 output layer; receptive field 253 samples (2.53 s), about 151 000 parameters. The angles and velocities of the condition were predicted together at t + 100 ms.
- **Training.** AdamW [Loshchilov2017], learning rate 2·10^{−3} (halved on plateaus), weight decay 10^{−3}; random 6-s segments, batch size 64, 50 steps per epoch, at most 60 epochs; Gaussian input noise (σ = 0.1 of the standardised features); mean squared error of the standardised targets, ignoring the first 253 samples of each segment; early stopping on the complete validation trial (patience 8). Features and targets were standardised with the training trials. No hyperparameter was changed for the fusion analysis.
- **Causality.** For every window length, the raw EMG after a time t* was replaced by noise; the features and the network outputs up to t* were unchanged.
- **Computation.** On one core of a desktop CPU (AMD Ryzen 9 3950X), a network prediction with its full context took a median of 5.9 ms and the features about 0.04 ms per 10 ms of signal. These are computation times and not an end-to-end latency.

# S8. Additional results of delay-aware fusion

All results refer to the 25-ms window unless stated otherwise.

**Table S8.1.** Constant delays: weight learned from the other participants (range across the 17 held-out participants), RMSE of kinematics alone, and median within-participant change in RMSE relative to kinematics alone for delay-aware fusion (and its largest value in any participant) and for three individual rules.

| Target | Delay (ms) | Weight a(d) | RMSE, kinematics alone (°/s) | Delay-aware (%) | Delay-aware, largest (%) | Fixed weight (%) | Inverse-error weight (%) | Weight per delay (%) |
|---|---|---|---|---|---|---|---|---|
| MJ elbow | 0 | 0.01 | 2.13 | −0.2 | 0.4 | 70.7 | 0.2 | 0.1 |
| MJ elbow | 20 | 0.02 | 3.19 | −0.2 | 0.7 | 35.3 | 0.7 | 0.0 |
| MJ elbow | 40 | 0.03 to 0.04 | 4.52 | −0.3 | 0.8 | 15.1 | 1.4 | −0.2 |
| MJ elbow | 50 | 0.04 to 0.05 | 5.25 | −0.4 | 1.1 | 10.7 | 1.6 | −0.3 |
| MJ elbow | 60 | 0.05 to 0.06 | 5.98 | −0.6 | 1.0 | 6.7 | 1.7 | −0.4 |
| MJ elbow | 80 | 0.09 to 0.10 | 7.56 | −1.3 | 0.8 | 1.4 | 1.4 | −1.0 |
| MJ elbow | 100 | 0.18 to 0.19 | 9.90 | −3.3 | −0.5 | −2.8 | −1.6 | −2.8 |
| MJ elbow | 120 | 0.29 to 0.31 | 12.39 | −7.6 | −3.9 | −6.4 | −6.4 | −6.2 |
| MJ elbow | 140 | 0.40 to 0.42 | 14.60 | −11.2 | −7.0 | −7.8 | −10.5 | −10.0 |
| MJ elbow | 150 | 0.45 to 0.47 | 15.52 | −13.1 | −8.6 | −8.3 | −12.6 | −12.0 |
| MJ elbow | 160 | 0.51 to 0.53 | 16.39 | −14.9 | −10.1 | −9.0 | −14.7 | −14.2 |
| MJ shoulder | 0 | 0.01 | 2.01 | −0.1 | 0.2 | 84.3 | 0.6 | 0.2 |
| MJ shoulder | 20 | 0.02 to 0.03 | 2.95 | 0.0 | 0.6 | 40.6 | 1.0 | 0.1 |
| MJ shoulder | 40 | 0.04 to 0.05 | 4.08 | −0.5 | 0.2 | 19.3 | 1.3 | −0.2 |
| MJ shoulder | 50 | 0.06 to 0.07 | 4.71 | −0.8 | 0.1 | 12.9 | 1.0 | −0.5 |
| MJ shoulder | 60 | 0.08 to 0.09 | 5.35 | −1.3 | −0.3 | 8.1 | 0.7 | −1.0 |
| MJ shoulder | 80 | 0.15 to 0.16 | 6.79 | −3.1 | −0.9 | −0.1 | −1.2 | −3.0 |
| MJ shoulder | 100 | 0.26 to 0.27 | 8.90 | −7.2 | −2.3 | −6.8 | −6.6 | −6.8 |
| MJ shoulder | 120 | 0.39 to 0.41 | 10.92 | −13.1 | −5.4 | −10.7 | −13.1 | −13.0 |
| MJ shoulder | 140 | 0.50 to 0.52 | 12.59 | −18.1 | −8.9 | −12.9 | −18.1 | −18.0 |
| MJ shoulder | 150 | 0.56 to 0.58 | 13.39 | −20.4 | −10.5 | −13.4 | −20.3 | −20.3 |
| MJ shoulder | 160 | 0.61 to 0.63 | 14.19 | −22.8 | −12.5 | −13.8 | −22.5 | −22.7 |
| SJ elbow | 0 | 0.01 to 0.02 | 2.79 | −0.2 | 0.2 | 97.6 | 0.6 | −0.1 |
| SJ elbow | 20 | 0.02 to 0.03 | 4.08 | −0.3 | 0.3 | 48.9 | 1.7 | −0.1 |
| SJ elbow | 40 | 0.04 to 0.05 | 5.63 | −0.6 | 0.5 | 24.5 | 2.1 | −0.3 |
| SJ elbow | 50 | 0.06 to 0.07 | 6.49 | −0.9 | 0.6 | 15.8 | 2.0 | −0.6 |
| SJ elbow | 60 | 0.09 to 0.10 | 7.41 | −1.3 | 0.7 | 9.0 | 1.5 | −1.0 |
| SJ elbow | 80 | 0.18 to 0.19 | 9.43 | −3.2 | 0.5 | −0.6 | −1.4 | −3.0 |
| SJ elbow | 100 | 0.36 to 0.37 | 11.83 | −7.8 | −1.7 | −7.6 | −7.4 | −7.5 |
| SJ elbow | 120 | 0.58 to 0.59 | 14.42 | −15.9 | −8.4 | −13.7 | −15.6 | −15.5 |
| SJ elbow | 140 | 0.74 to 0.76 | 16.61 | −23.6 | −15.2 | −16.8 | −22.3 | −23.1 |
| SJ elbow | 150 | 0.81 to 0.83 | 17.62 | −27.2 | −18.4 | −17.9 | −25.5 | −26.8 |
| SJ elbow | 160 | 0.87 to 0.88 | 18.61 | −30.6 | −21.7 | −18.9 | −28.6 | −30.3 |

**Table S8.2.** Weight that was optimal for each participant on the validation trials, and uncentred correlation between the errors of the two predictors (post hoc, descriptive).

| Target | Delay (ms) | Median weight | Interquartile range | Range | Median error correlation |
|---|---|---|---|---|---|
| MJ elbow | 0 | 0.01 | 0.01 to 0.02 | 0.00 to 0.03 | 0.06 |
| MJ elbow | 40 | 0.03 | 0.03 to 0.04 | 0.00 to 0.07 | 0.18 |
| MJ elbow | 80 | 0.10 | 0.08 to 0.14 | 0.02 to 0.17 | 0.30 |
| MJ elbow | 120 | 0.32 | 0.23 to 0.37 | 0.16 to 0.44 | 0.39 |
| MJ elbow | 160 | 0.52 | 0.46 to 0.60 | 0.34 to 0.66 | 0.47 |
| MJ shoulder | 0 | 0.01 | 0.01 to 0.01 | 0.00 to 0.04 | 0.09 |
| MJ shoulder | 40 | 0.04 | 0.04 to 0.05 | 0.00 to 0.12 | 0.19 |
| MJ shoulder | 80 | 0.15 | 0.13 to 0.17 | 0.09 to 0.24 | 0.28 |
| MJ shoulder | 120 | 0.41 | 0.38 to 0.43 | 0.24 to 0.48 | 0.33 |
| MJ shoulder | 160 | 0.62 | 0.59 to 0.66 | 0.45 to 0.74 | 0.40 |
| SJ elbow | 0 | 0.02 | 0.01 to 0.02 | 0.01 to 0.03 | 0.14 |
| SJ elbow | 40 | 0.05 | 0.04 to 0.06 | 0.01 to 0.09 | 0.32 |
| SJ elbow | 80 | 0.20 | 0.15 to 0.22 | 0.11 to 0.26 | 0.48 |
| SJ elbow | 120 | 0.57 | 0.54 to 0.62 | 0.50 to 0.71 | 0.57 |
| SJ elbow | 160 | 0.87 | 0.84 to 0.91 | 0.77 to 0.99 | 0.60 |

**Table S8.3.** Two-parameter rule a(d) = b(d − d_{0}), limited to 0–1 (post hoc), under variable delay. Parameters: median (range) across held-out participants. Changes in RMSE: median (number of participants with a lower error, out of 17).

| Window | Target | b (per 100 ms) | d_{0} (ms) | Change vs. kinematics alone (%) | Change vs. individual fixed weight (%) | Learned curve vs. two-parameter rule (%); Holm p |
|---|---|---|---|---|---|---|
| 25 ms | MJ elbow | 0.48 (0.46 to 0.48) | 54 (54 to 56) | −8.9 (17) | −5.9 (17) | −0.09 (17); < 0.001 |
| 25 ms | MJ shoulder | 0.54 (0.54 to 0.56) | 48 (46 to 50) | −14.8 (17) | −7.3 (17) | −0.08 (16); < 0.001 |
| 25 ms | SJ elbow | 0.82 (0.82 to 0.84) | 52 (52 to 54) | −17.8 (17) | −9.8 (17) | −0.06 (14); 0.002 |
| 200 ms | MJ elbow | 0.42 (0.40 to 0.42) | 68 (66 to 68) | −5.2 (17) | −4.1 (17) | −0.02 (10); 0.378 |
| 200 ms | MJ shoulder | 0.50 (0.50 to 0.52) | 66 (64 to 68) | −8.8 (17) | −5.1 (17) | −0.03 (12); 0.052 |
| 200 ms | SJ elbow | 0.72 (0.70 to 0.74) | 72 (72 to 74) | −8.9 (17) | −5.7 (17) | −0.02 (10); 0.349 |

**Table S8.4.** Increase in RMSE under variable delay when the assumed delay was wrong (assumed minus true delay), relative to delay-aware fusion with the correct delay. Medians [95% confidence intervals].

| Target | Error of the delay (ms) | Wrong weight only (%) | Wrong kinematic model and weight (post hoc) (%) |
|---|---|---|---|
| MJ elbow | −40 | 2.9 [1.3, 3.6] | 10.3 [10.0, 13.6] |
| MJ elbow | −20 | 0.9 [−0.2, 1.4] | 3.1 [2.4, 4.6] |
| MJ elbow | +20 | 0.7 [0.3, 1.7] | 2.2 [1.6, 2.9] |
| MJ elbow | +40 | 2.8 [1.8, 4.5] | 8.1 [6.8, 9.5] |
| MJ shoulder | −40 | 4.3 [2.2, 5.0] | 13.1 [12.5, 14.7] |
| MJ shoulder | −20 | 1.2 [0.1, 1.6] | 4.3 [3.4, 4.8] |
| MJ shoulder | +20 | 1.2 [0.6, 1.7] | 2.3 [1.7, 2.6] |
| MJ shoulder | +40 | 4.2 [2.8, 5.1] | 8.6 [7.1, 9.4] |
| SJ elbow | −40 | 5.4 [3.2, 7.5] | 16.4 [13.8, 19.2] |
| SJ elbow | −20 | 1.2 [0.3, 2.3] | 5.4 [3.8, 6.4] |
| SJ elbow | +20 | 1.4 [0.7, 2.3] | 1.3 [0.9, 2.6] |
| SJ elbow | +40 | 4.8 [4.0, 6.5] | 6.7 [6.1, 8.9] |

**Undetected packet loss (post hoc).** The main comparison was repeated without retraining, and with unchanged weights, on samples for which the 25-ms feature window or, more strictly, the last 200 ms did not overlap a constant run of at least five raw samples in any analysed channel. For the stricter criterion, samples in the first 200 ms of a trial were excluded. Participants with less than 10 s of such data were excluded. Earlier parts of the 2.5-s network context could still contain such runs. In both subsets, the median differences favoured delay-aware fusion for all targets (Holm p < 0.001 and ≤ 0.047, respectively; 18 comparisons, including those on the affected samples).

**Table S8.5.** Delay-aware fusion on samples without short constant runs (variable delay). Share of samples: median across all 17 participants, before exclusions. Changes in RMSE: median (number of participants with a lower error).

| Samples | Target | Share of samples (%) | Participants | Change vs. kinematics alone (%) | Change vs. individual fixed weight (%) |
|---|---|---|---|---|---|
| All samples | MJ elbow | 100 | 17 | −9.0 (17) | −5.9 (17) |
| All samples | MJ shoulder | 100 | 17 | −14.8 (17) | −7.4 (17) |
| All samples | SJ elbow | 100 | 17 | −17.8 (17) | −9.9 (17) |
| No overlap with the 25-ms window | MJ elbow | 53 | 17 | −8.3 (17) | −5.7 (17) |
| No overlap with the 25-ms window | MJ shoulder | 53 | 17 | −13.9 (17) | −7.2 (17) |
| No overlap with the 25-ms window | SJ elbow | 64 | 17 | −18.4 (17) | −10.1 (17) |
| No overlap with the last 200 ms | MJ elbow | 3 | 8 | −7.5 (7) | −5.0 (6) |
| No overlap with the last 200 ms | MJ shoulder | 3 | 8 | −13.0 (8) | −7.2 (8) |
| No overlap with the last 200 ms | SJ elbow | 12 | 13 | −17.6 (13) | −9.6 (13) |

# References

- [DeLuca2010] De Luca CJ, Gilmore LD, Kuznetsov M, Roy SH (2010) Filtering the surface EMG signal: movement artifact and baseline noise contamination. J Biomech 43:1573-1579. https://doi.org/10.1016/j.jbiomech.2010.01.027
- [Loshchilov2017] Loshchilov I, Hutter F (2019) Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR 2019). https://doi.org/10.48550/arXiv.1711.05101
- [QuesadaBioRxiv2024v1] Quesada L, Verdel D, Bruneau O, Berret B, Amorim M-A, Vignais N (2024) EMG-to-torque models for exoskeleton assistance: a framework for the evaluation of in situ calibration. bioRxiv, version 1, posted 12 January 2024. https://doi.org/10.1101/2024.01.11.575155
- [QuesadaIJRR2026] Quesada L, Verdel D, Bruneau O, Berret B, Amorim M-A, Vignais N (2026) EMG-to-torque models for exoskeleton assistance: a framework for the evaluation of in situ calibration. Int J Robot Res 45:1948-1967. https://doi.org/10.1177/02783649251414884
- [Verdel2023] Verdel D, Bruneau O, Sahm G, Vignais N, Berret B (2023) The value of time in the invigoration of human movements when interacting with a robotic exoskeleton. Sci Adv 9:eadh9533. https://doi.org/10.1126/sciadv.adh9533
