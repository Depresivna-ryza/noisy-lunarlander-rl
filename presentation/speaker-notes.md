# Speaker notes

Target 14:10; hard stop 15:00.

1. **Title (0:20).** Introduce the topic: runtime monitoring of sensor faults in
   a PPO LunarLander agent. State the team and move to the study design.

2. **Study design (0:35).** Present the four stages and the two research
   questions. Note that faulted episodes are excluded from policy and monitor
   training.

3. **Baseline (1:00).** Report the training configuration and the healthy
   evaluation: 99 landings out of 100, mean return 258.4. Emphasise that the
   agent never observes a fault during training.

4. **Fault model (1:20).** Define the two fault types and the onset distribution.
   Clarify that faults apply to all following steps within an episode.

5. **Noise growth rate (0:55).** Explain the fixed-onset sweep and the choice of
   σ = 0.001. Do not discuss every point on the plot.

6. **Severity (1:10).** State the main result: severity depends on both sensor
   and onset. Early noise and early frozen vy are the most damaging cases.

7. **Sensor effects (1:10).** Report the vy result and the contrast with the other
   channels. Mention the braking hypothesis as plausible but not established.

8. **Monitor design (1:05).** Define the score, threshold and evaluation
   protocol. Note the healthy-only training constraint and the additional
   monitors.

9. **Mahalanobis (1:10).** Report false alarms and detection rates. Conclude
   that the monitor detects noise but not frozen channels reliably.

10. **Predictor (1:15).** Describe the input and score. Report the improvement
    over the baseline and the remaining 39 undetected frozen episodes.

11. **Threshold activation (0:50).** Use the example to show how the score
    crosses the calibrated threshold after onset and raises an alarm before
    episode termination.

12. **Delta (0:55).** Report the detection rates and explain why the method is
    effective for this fault model. State the generality limitation.

13. **Identification (1:00).** Report the 54.3% accuracy and the per-sensor
    pattern. Conclude that detection does not imply reliable diagnosis.

14. **Summary (0:55).** Present the four main findings and the limitations.

15. **Conclusion (0:30).** State the overall conclusion, future work, and open
    the discussion. Backup slides are available for details.
