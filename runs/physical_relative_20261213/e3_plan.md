# Paired relative rotation, E3 continuation

Conditional on the F1 pass and at least 10 points between the best early control and the physical ceiling. Recorded after observing F1 and the early compact controls, before the E3 continuation. The full protocol, goals, intervention distinction, action budgets, paired family resampling, seeds and gates in [the initial plan](plan.md) stand.

## Streaming reference

Use the finite overwrite class from [the existing design](../physical_qualification_20261212/redesign.md). Each station has a fixed address holding the last accepted candidate. A candidate consists of the two adjacent RGB-derived poses and the intervening applied command, eight float32 fields, 32 bytes. Always accept the first. For each subsequent candidate through the last prefix frame, encode three observable bits.

1. Current response exceeds the retained response, using translation in pixels plus 50 times the absolute wrapped turn in radians.
2. Current and retained turns have strictly opposite signs.
3. The current and retained command locations in their respective starting object coordinates are less than 32 pixels apart.

The bit weights are 4, 2 and 1. Overwrite if that bit index is set in the shared eight-bit policy mask. Use the same fixed mask for both objects. No clock, per-trajectory policy bits or extra history is stored. This is a feasible causal reference within 256 deterministic update rules. The possible records across masks are cached only for offline enumeration.

For each seed train a single world model on the first 48 training family pairs, deduplicating identical selected records for each trajectory and weighting by the fraction of masks yielding that record. Use the initial 192-tree response regression with the same independent-distribution planner, including leaf weights. Model inputs are recent features, the retained local displacement and command, turn, and relative displacement and heading to the recent pose. Choose the mask maximizing success across the remaining 16 training pairs and all goals, ties by lowest mask. For hindsight choose a mask separately for each goal on the same inner split, still shared across both stations. Refit the pooled world model on all 64 training pairs and keep the selected masks fixed on development. Report also first, last and maximum-response update rules using the same pooled model. Hindsight sees only the goal early. Neither reference sees future outcomes when writing.

## Additional controls

Include an eight-unit float32 GRU per station trained only on the 64 training pairs. Use the previous response inputs and training schedule, 80 epochs of AdamW at 0.003, batch size 64, gradient norm clipping at 1. Minimize squared error on all 16 sine, cosine and violation vectors. Fit the same response forest and planner on its frozen eight floats and the common recent context. Compare with all original controls including the compact estimate and turn cache. The bounded models all use at most 64 persistent bytes.

Report the visual corrective controller separately for the same chosen IDs across every arm. Both robots withdraw together on the first visible relative error within two degrees or crossing the target by less than 60 degrees in the requested direction. Measure the relative turn using each station's RGB-derived heading change from its query. Starting at clock zero is permitted for zero targets. Use the preceding command minus 50 pixels in each push direction clipped to the arena for every remaining step. Each station gets exactly 32 commands. Share deterministic simulator prefixes across arms and verify full-length endpoints against the archive. This is a separate execution regime with the same 16 initial plans and no new search.

## Decision

Primary gate on open-loop development as predeclared. Track recovery, causal minus strongest simple and hindsight minus causal. Report closed-loop metrics separately, including strongest simple after correction. Require all applicable thresholds before any further qualification. No claim of global optimality. A failed reference means the task remains unqualified, with the source of failure recorded. No learned selector, F2 or confirmation.
