# An earlier gripper contact as memory for a later pull

**Closed as a memory benchmark.** On 16 development validation trials, a single feedback law reached the goal 14 times. The full-history reader also succeeded 14 times, the compact contact summary 13 times and the four-slot selector 12 times. Both fingers made contact on every validation pull. The scripted probe tells a hand-coded policy when to record the evidence. We stopped before the online adaptation comparison. [Development results](initial_models.json)

The readers were fitted on 64 other trials. The [selection code](../../src/bounded_memory/methods/door_online.py#L130) chose the fixed feedback law by mean absolute fingertip displacement error and the router prior by sensor prediction loss on the same 16 trials used to report success. This makes the tie a development observation. The [independent source replication](../door_replication_20261212/plan.json) freezes those choices before generating 64 fresh trials.

On [64 fresh development trials](../door_replication_20261212/README.md), fixed feedback succeeded 54 times and full history succeeded 53 times. The replacement task asks what to retain in a room before the robot knows which objects will move. [Room rearrangement study](../room_rearrangement_20261211/README.md)

## Question

Can a short record of how a real simulated robot hand moved during an early pull improve its next action on the same door? Can the reader or selector then adapt when the distribution of hinge mechanics changes across episodes? This is the contact-and-control step towards RoboCasa’s open–carry–close task. The [previous hinge diagnostic](../door_memory_feasibility_20261210/README.md) applied torque directly to the door.

## Physical and information boundaries

The fixture is an unlocked robosuite door. Geometry-based inverse kinematics places a Panda hand around the handle at reset. The fingers close with their own actuators. Its seven arm motors apply Cartesian impedance and the commanded pull through contact. Door angle and physical parameters are reserved for initializing the scene, detecting contact failures, and scoring the physical outcome. The controller receives its own hand motion and issued commands. The learning run also uses visual change from a fixed camera. The standardized initial grasp removes approach and handle detection from this first task.

In each trial the robot makes an early test pull, returns its hand, holds briefly, and then chooses how to pull toward a goal. The episode runs continuously. Only separately executed methods or counterfactual calibration actions restore a shared simulator prefix. Development runs establish grasp quality, actuator authority and the available range of displacement. Held-out scenes do not tune these settings.

## Original comparison design

1. Compare tuned recent feedback with a stored contact response, observable full history and the best feasible controller in a separate evaluator. Verify that contact and an action-dependent change in the real door angle persist. Audit fingertip motion against the physical angle.
2. In the deployment comparison, the reader predicts observed outcomes for each candidate pull. The planner executes one candidate and scores its forecast before the controller observes the outcome or updates any weights. Use the same simulator interaction budget, initial models, physical states and random numbers across the frozen, selector-only, reader-only and joint updates. Count evaluation episodes at the level of independent deployment sequences, with no reset at the shift.
3. Physical goal attainment after a dynamics shift is the primary outcome. Check error in the observable predicted state and effort separately. If the recent or compact-response controller already solves the contact task, use it as the reference for the more complex cabinet task.
