Step 2 review records for session 20261202-235752, matches 1-6.

- track_decisions.py / track_verdicts.json: by-eye verdict for each of the 903
  non-own detector tracks (class slug, "x" not a unit, "?" unsure, "swarm",
  "Z" zoomed-out frame), named first by the SudhishNeel crop classifier.
- frame_order.json + frame_decisions.py: one frame per second of the merged,
  auto-checked frames, each checked whole by eye; BAD = some unit unboxed or
  misnamed. EMPTY_OK = sampled empty frames confirmed empty.
- Result: ../20261202-235752_train_m01-06.json, 178 frames where every unit
  is boxed (boxes in the 568x896 arena crop, classes from ../classes.txt).
