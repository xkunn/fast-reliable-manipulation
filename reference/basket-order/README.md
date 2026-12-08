# Which can went into the basket first?

On the standard LIBERO-Long task “put both the alphabet soup and the tomato sauce in the basket,” both policies placed the soup first in every successful rollout we observed. The task accepts either placement order.

| Policy | Starts | Successes | Soup first among successes | Tomato sauce first among successes |
| --- | ---: | ---: | ---: | ---: |
| Released VLANeXt-B-Long, five Euler steps | 50 | 45 | 45 | 0 |
| VLANeXt-B-Long with one-step MeanFlow | 50 | 47 | 47 | 0 |

The policies completed 45 starts in common and chose soup first on all 45. MeanFlow completed two additional starts (episodes 40 and 50) using the same order. Both failed on episodes 15, 19 and 42. [Paired episode labels](episodes.csv)

## How to check the result

The videos come from task 0 of the [paired 500-episode standard Long evaluation](../libero-long.json). Each policy ran once on each of the same 50 starting states, with evaluation seed 42 and eight executed actions per chunk. We used the evaluator’s success flag to identify completed episodes. We then visually inspected which can was transported into the basket first. The soup can has a blue-and-yellow label and the tomato sauce can has a red-and-green label. A failed rollout contributes to the success denominator and receives no order label.

The sheets below show all 92 successful rollouts. Each numbered triplet shows one episode at 24%, 46% and 57% of its duration, read from left to right. The episode numbers match the CSV and the original video filenames. The robot moves the soup can toward the basket while the tomato sauce can is still on the table.

- [Five-step VLANeXt-B-Long, 45 successful episodes](five-step.jpg)
- [One-step MeanFlow, 47 successful episodes](meanflow.jpg)

## What we can conclude

MeanFlow reproduced the only successful placement order observed from the five-step policy on this task. Both could still vary their grasp or path within that order. With a single order observed in the reference policy and a single rollout per starting state, preservation of multiple strategies remains untested. One-step Euler was evaluated on the separate [LIBERO-Plus robustness comparison](../libero-plus-long-one-step.json). Its order choices on these 50 standard starts remain unmeasured.

A test of diversity needs a task where the five-step reference demonstrably uses several successful strategies. Fix the task, strategy definitions and initial states, then vary the policy noise, using matched seeds across five-step Euler, one-step Euler and one-step MeanFlow. Report success over all attempts and the frequency of each strategy among successes, with uncertainty across starting states. The visual D3IL Avoiding task offers a published example with 24 valid routes. [When One Step Is Enough, §4.4](https://arxiv.org/pdf/2610.30735#page=7)
