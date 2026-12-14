# Speaker notes

Main deck target 11:15; discussion material follows for the remainder of the
15-minute slot.

1. **Title (0:20).** Introduce the topic and the team.

2. **Problem and approach (0:50).** Present the three stages: train the agent,
   introduce sensor faults, monitor and detect. The lower image motivates the
   comparison: healthy agent versus frozen `vy`.

3. **LunarLander (0:50).** Describe the observation vector, the four discrete
   actions, the reward structure, and the termination conditions. Mention that
   the animation shows observation, action and reward during one episode.

4. **Baseline (1:00).** Report the PPO configuration and the healthy evaluation:
   99 landings out of 100, mean return 258.4. The agent never sees a fault
   during training.

5. **Fault model (1:20).** Define the wrapper scope, the onset distribution and
   the two fault types. Clarify that faults apply to all following steps within
   an episode.

6. **Noise growth rate (0:50).** Explain the fixed-onset sweep and the choice of
   σ = 0.001. Read only the two thresholds: 10⁻⁴ and 10⁻².

7. **Severity (0:55).** Point to the early-onset failure region and state that
   onsets after step 400 do not affect the outcome.

8. **Monitor design (1:10).** Define the score, threshold, healthy-only training
   and input restrictions. State that a pre-onset alarm is a false positive and
   disqualifies the episode from post-onset detection. Use the score plot to
   show the first threshold crossing after onset.

9–10. **Mahalanobis (1:00).** Explain the healthy mean/covariance and the distance
   score. Let the plot support the detection rates; do not list all counts.

11–12. **Predictor (1:10).** Explain the input window, the next-observation target
    and the normalized error. Note the improvement visible in the plot.

13–14. **Delta (0:50).** Explain the increment representation and why a frozen
    channel produces a distinctive signal.

15–16. **Identification (1:00).** Explain the ranking procedure. State that the
    plot reports 54.3% overall accuracy and that velocity channels are often
    assigned to their position counterparts.

Each monitor has an overview followed by a larger copy of its results plot.
The listed time covers both slides.

## Discussion material

- **Less successful monitors:** activation Mahalanobis, observation-window
  Mahalanobis, conditional VAE. Explain why they were not selected.
- **Pink versus white noise:** white noise is the reported model; pink noise was
  considered as a more realistic alternative.
- **Additional plots:** use the aggregate returns, per-channel effects, delay
  histograms, onset timing, per-sensor predictor results and the frozen-`vy`
  score as needed.
