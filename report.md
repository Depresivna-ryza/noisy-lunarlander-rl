## 1 Train an RL agent that lands reliably.

Stable baselines 3

PPO

RL Zoo

Training plot

200 reward success


## 2 Write a wrapper that makes the sensors worse over time.

Wrapper:



distinct cases:

  1. Failure

  random sensor out of the 6 is frozen

  2. Noise


  growth rate is added to the gaussian noise variance sample at each timestep

  noise ~ Gauss(0, (t - onset)*sigma)

  how did we choose sigma ? 
  <plot of reward>
      



Sample timestep uniformly from range (0, 400)

onset ~ Uniform(0,400)

why 400 ?

<Plot of onset vs reward>


## 3 Find out what the faults do to your agent, how much noise can it take?

<fault_summary>




## 4 Build at least two different monitors.


## 5 Evaluate your monitors: how many false alarms are there on healthy sensors? How long does it take until the alarm is raised?


## 6 In case of a failure, can your monitor also tell which sensor is broken?


## 7 Discuss: which fault was the hardest to detect and why?