# Can the robot infer the drawer from the task?

**Yes, on the 64 resets tested.** We verified the initial placement in the pinned [RoboMemArena evaluation package](https://github.com/OpenHelix-Team/RoboMemArena/tree/830a31ae7c08fb99f514843275cd264a2bf36f16/evaluation_benchmark). The cream cheese sat on the top drawer on all 32 seeds for each task. A policy that knows the requested operation can choose the target drawer without retrieving the earlier inspection. Actual grasping, opening and sequence completion still require a controller.

| Prompt objective | Static choice | Top drawer in physical contact with cream cheese | Correct choice |
|---|---|---:|---:|
| Task 4, occupied | Top | 32/32 | 32/32 |
| Task 5, empty | Middle | 32/32 | 32/32 |

The same 32 seeds were reused across tasks. Each task had 32 distinct cream-cheese centers and one butter center. After ten settling commands the cheese center was always within 17.55 mm vertically of the top site and at least 51.18 mm from the middle site. The only contacting body was the top drawer. The general containment predicate returned both top and middle for every seed. That unexpected ambiguity was visible on the separate smoke seed, so we added the collision check before running the 64 resets. Both the physical contact and nearest-height tests agree. The [stage rules](https://github.com/OpenHelix-Team/RoboMemArena/blob/830a31ae7c08fb99f514843275cd264a2bf36f16/evaluation_benchmark/scripts/task2_26_reference_stage.py#L778-L807) require returning to the top for task 4 and accept the middle or bottom for task 5 at the reopening stage.

This diagnoses one shortcut in these two tasks. No robot policy was scored, and the result says nothing about the other 24 tasks or a full benchmark score. Use these as controls for the value of history in identifying the destination.

[Prespecified design](protocol.md) · [Release, digests and all measurements](drawer_reset.json) · [Simulator audit](../../scripts/evaluate/arena_drawer_reset.py)

## Reproduction

Extract the release's evaluation_benchmark directory to build/rma_local/RoboMemArena-830a31ae7c08fb99f514843275cd264a2bf36f16, or pass its location with --benchmark. Use Python 3.10, MuJoCo 2.3.7, robosuite 1.4.0, the pinned LIBERO fork, NumPy, SciPy, Pillow, OpenCV, ImageIO and tqdm. Run from a clean checkout containing the protocol and no previous output.

```sh
python -B scripts/evaluate/arena_drawer_reset.py --smoke
python -B scripts/evaluate/arena_drawer_reset.py
PYTHONPATH=src python -B -m unittest discover -s tests -p test_arena_stream.py
```

The [bounded archive](../../src/bounded_memory/methods/arena_stream.py) charges each historical candidate even when temporal merging hides it, and forgets deleted records. The native reference reconstructs its input from an uncapped archive before applying the read cap. Ten local tests passed, including comparison with the pinned planner on mocked keyframe predictions. They check storage and selection semantics. The released VLA and VLM have yet to run.

The [Torch preflight](../robomemarena_preflight/27215575.json) completed under Slurm job 27215575. It verified public metadata and the pinned source subset. The two tasks share approximately 30 GB of released model assets. The probed environment lacked JAX, Flax, MuJoCo and robosuite. No weights were downloaded and no score is attributed to the released controller. Given the static drawer shortcut, we used the separate [physical command study](../fetch_critic_20261219/protocol.md) for the matched retention comparison.
