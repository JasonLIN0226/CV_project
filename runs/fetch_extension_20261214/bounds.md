# What remains available to a better selector?

This exploratory follow-up was specified after seeing the eight-record development comparison. The outcome-selected shared pair initially leaves 11.65 points over the strongest control. Test how much of this requires tailoring writes to the responses rather than simply picking a good combination of speeds, and whether the lead can survive a smaller number of calibration trials.

Keep the existing matched development bank and the same 16 suffixes, 15 late goals, feedback, training data, calibrated decoder and per-episode two-byte limit. At each prefix length from two to eight report six quantities.

- **Middle** chooses the two speeds closest to 0.65 as in the main screen. This is a feasible lower bound for the strongest competitor.
- **Causal** uses the frozen irreversible projection from the main screen.
- **Schedule ceiling** may use outcomes to choose any pair of indices but must reuse them for all nine siblings of the same fixture. These siblings have identical commands and order. Once chosen, each pair conveys the actual responses to the planner. This bounds rules using only the command list to pick indices.
- **History ceiling** may use the outcomes to choose indices shared by all siblings with byte-identical complete calibration observations (and therefore an identical writing problem). It also knows the fixture and has unbounded recall while choosing indices, so this is a relaxed upper bound. It cannot condition its pair on the actual post-write tap or late goal.
- **State ceiling** may tailor its chosen indices to each hidden state using all outcomes, with a common pair for its 15 orders.
- **Full** exposes all calibration records to the same frozen decoder.

For each baseline, use the fixed tie rule and exact same continuation outcomes as before. Report schedule, history, state and causal margins over middle. Bootstrap whole reset families as in the primary report. The upper bounds apply only to the stipulated two-probe format and its frozen decoder and planner, on this finite bank. They do not certify generalization. A lead below ten points even for a relaxed ceiling rules out a ten-point lead on this specific table. Prefix studies reuse calibration episodes and physical continuations with a common reset. Every pair is an unordered subset of observed tokens and the decoder's cost sum is permutation invariant. These shorter histories tell us about fewer interactions before reset, without changing the subsequent tap. The readout weights remain frozen.
