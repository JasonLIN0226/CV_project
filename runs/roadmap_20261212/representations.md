# G1 · What belongs in two historical slots?

## Development design fixed before fitting

Use the two AI2-THOR tasks from D, kitchens 1–16 for fitting and 21–25 for evaluation. The three possible terminal requests share a single stream and a single memory. Only the output index depends on the requested site. Fit three seeds per task (17, 29, 43). Score terminal Brier and restoration with the previously measured physical transitions. Keep every development room. Use the paired room bootstrap, averaging seeds and requests within room and enumerating all 3,125 resamples. The intervals condition on the fitted seeds. A success interval including zero is inconclusive.

**Primary question.** Can a continuous update improve verified restoration over discrete eviction when storage, visual observations, write clocks, network size and training are matched? Compare recurrence minus encoded eviction. Report other differences as exploratory. This is a comparison of trained memory systems under one frozen visual encoder. The terminal decoding head is trained with each system. It does not isolate selector performance under a fixed world model.

All six systems use the same 256 historical bytes, two 32-coordinate read tokens, four recent frames and a common write network. Only the expiring image and its immediately following recent image enter the network as observations. The first two writes fill the slots, then one write occurs at each of nine overflows. The successor is already visible, including at the earliest overflow. No probe outcomes, hidden state, earlier log, goal or future observations are inputs. Frame tags are the three site indicators, viewpoint sign and one frozen RGB world-model score. Each is a float32. Transit has zero indicators, sign and centered score.

- **RGB thumbnail.** Keep the 6 × 6 × 3 byte image and 20 bytes of tags. Read its nonoverlapping 2 × 2 color means. This stores pixels at reduced resolution along with the common visual score. A full 40 × 40 image would exceed the cap.
- **Encoded frame.** Store the same 27 color means in float32 with those tags. This is a deliberate equivalence check. Verify that replay from packed RGB and from the numerical token agrees, including every hard deletion.
- **Observation–action chunk.** Store two consecutive 16-float records. Each includes the visited site and camera waypoint, the visual score, nine spatial color values and two color statistics. The action is an observed camera visit. Neighboring chunks can overlap.
- **Learned compression.** Update each coordinate by a learned convex interpolation with the incoming token.
- **Recurrent state.** Apply a learned gated nonlinear update to both slots.
- **Hybrid.** Keep one exact encoded observation by discrete replacement and one recurrent slot.

Each system gets the same encodings and executes the same dense maps. Only the algebra combining their outputs differs. Discrete writes use a hard forward pass and a straight-through softmax gradient. Keep the final epoch after 30 passes over the same 768 streams per task, identical batches of 64, AdamW, learning rate 0.001, weight decay 0.0001 and gradient clipping at one. Use paired initial tensors. Learn a separate compact site-indexed state estimator from outcomes and include the historical 15-byte streaming baseline. Both exploit location structure and use fewer resources. Report their usage separately. Preserve actual training time and the shared vision cost. All results are exploratory and use development data only.

## Development outcome

[Paired results](representation_results.md) · [Per-room estimates](representation_results.json) · [Storage replay](g1_audit.json)

The primary recurrent system improved cabinet restoration by **3.24 percentage points** [1.06, 5.32] over trained encoded eviction. Its switch result was +4.54 [−1.48, 9.91], inconclusive. On cabinets the Brier change was +0.00010 [−0.03672, +0.04616]. More correct threshold decisions do not imply improved probability estimates. Chunks also helped cabinets by 3.84 points [2.59, 5.09]. The 15-byte learned site estimator reached 66.57% and the fixed map 66.76%, both above the recurrent cabinet result of 64.07% in point estimates. They have an explicit slot per known site. This task rewards that structural assumption.

Torch CPU jobs 26432005, 26432006 and 26432013 covered the tests, 42 fits and aggregation. During fitting the discrete pixel arm retains a differentiable copy for the straight-through gradient. A separate inference replay in 26432242 loaded all twelve paired discrete checkpoints and kept only the packed two-slot state between writes. The two encodings agreed exactly on 12,960 drops and 4,320 forecasts. The equality depends on the chosen pooling map. The comparison matches dense compute, bytes, timing of memory accesses and read tokens. Packing and nonlinear operations have different costs.
