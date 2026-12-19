# Independent checks of the E4 probe schedules

Reconstruct the [physical sequence](length.md) from the collision fixtures and schedule RNG. Verify both 40-amplitude sets are unique internally, disjoint from the 16 joint drives, and interleaved once each. Check all five nested prefixes, profile pairing, integer range and its byte accounting. Report any prefix that never observes a particular puck.

Replay one additional individual probe per reset using independent seeds 29071 and 29072, excluding the generator's own repeat. Reuse the [independent two-puck reconstruction](collision_audit.md). Check both displacement channels exactly, active puck identity, contact, drive limits and exit status. Verify the table's longitudinal limit in every archived probe. Replay every recorded exit or longitudinal inconsistency in 3D as well. The stored motion has x coordinates only, so a complete audit of lateral movement and height across all shots is outside this sampled replay.

For each prefix, count affected physical trials, streams containing any exit after crossing the three profiles for each puck, and affected reset families. A single affected physical trial can reappear in three streams. Keep all earlier runs and the split definition unchanged.
