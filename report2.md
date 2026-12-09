
the lunar lander project

what we have considered thorught the assignment:

the first task was to train a rl agent that lands reliably.

we have implemented this with python stable baselines library, we did not want to focus on this part of the assignment, because the assignment focused on fault injection rather than training a perfect model. 

TODO: why have we used PPO??
TODO: kovo noise injection

write a wrapper thatt injects sensor failures.





we used the official gymnasium wrapper architecture to inject faults into observations.
faults are injected at a random point in time in a certain time window. 
from the assignment, it is not clear, wether the fault should be injected throught 
the whole time window that gymnasium is built around (0 - 1000) or just at a random point in time, 
while the agent is landing. we have noticed that the lunar lander often times lands in the 0 - 400 time window, 
therefore we have chosen that as our benchmark so that the issue always appears.

there are 2 faults that we are injecting.
FAULT: 
   TODO: idk... 
NOISE: 
    we have been playing with different noise distributions and pink / white noise, because pink noise seemed like a more realistic scenario.
    TODO: PINK NOISE STUFF

these issues are mutually exclusive. this means that we cannot have 2 issues at once. 
altough this does not seem that realistic, we have concluded that this is what the assignment says.

we have also noticed a typo, where in the assignment, it is stated that: 
"The fault starts at a random point in time and continues over all following episodes. "
this behaviour did not make sense to us, and after a discussion with the lecturer, 
it was clear that the fault should NOT have been continued throught the following episodes, but rather all following observations.
TODO: distribution

therefore, we have implemented hte faults to be persistent throught observations.

the growth rate largely depends on when the noise actually begins. 
the agent can handle more noise, if it came later in the observations. 
so measuring just the aboslute noise did not make that much sense to us.
therefore we have decided that we will measure this with a heatmap.






which sensors it cannot live without?
to answer this question we tested this so that we injected an issue throught the (0, 400)
 range at random to one specific sensor and compared the results. 
most of the sensors produces quite similiar results, but one sensor stood out the most, it was the vy one.
we like to think that this is because the agent accelerates quickly towards the ground and then crashes, resulting in very large penalty.
we also thought about that since the agent has learned to land as quickly as possible (due to the reward function (it rewards fast landing)), 
it wants to land quickly and ends up accelerating too much because of the frozen sensor.






we have built more than just 2 monitors, but most of them rely on the mahalanobis distance. 

monitors we have built:
mahalanobis on observations
mahalanobis on a network layer (tested all laers, they differ largely, best performance towards final layers, we have sticked with the penultimate layer)

window based monitors: (window based monitors take into account the last X observations before the current one)
mahalanobis on a time window of observations
mahalanobis on a time window of the deltas of observations from the observations before (perhaps cheating)

variational autoencoder
NN predictor

the monitor never sees the actions that the agent has done and when the fault was injected. 
we also have NOT trained the monitors on the anomalous data with injected issues. 

the window based monitors proved to have overall greater score than just monitoring the raw observations.
this is especially true on the failure fault type. we think that this is a good result, 
because the time window should capture the frozen value pretty well.

the adjustment on the mahalanobis where we changed the inputs to the deltas of inputs proved to be very influential
 and bumped the overall score of this monitor from around 20/90 faults detected to about 70/90 faults detected. 
 altough this change does not seem that influential at first, we have decided that this is a little overfitting and 
 not a standard way of implementing a solution to this kind of a problem. 

throught evaluation we focused on mainly metrics like: 
false positives
true positives
true negative
false negative
detection times < X

wether the detections are negative or positive is measured as crossing a predefined threshold. if a monitor reports a value that is greater then a threshold, 
then it detects a fault. negatives are not crossed. 

we wanted the monitor to ideally detect the issue as quickly as possible.
the noise fault was pretty easy to detect accurately in pretty low time even in the simpler monitors.
on the other hand, the sensor failure fault was much harder to detect and therefore we have implemented more complex monitors for this issue.
we have managed to detect the sensor failures pretty accurately even for the sensor failures, but had to take approaches that have not been mentioned in the lectures. 
like the predictor or vae monitors.

can you monitor which sensor is broken? 
yes, IDK...
todo.
