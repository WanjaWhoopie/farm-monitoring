# Model files (not committed here)

`backend/models/*` is gitignored on purpose, same as this project already does for
`backend/data/`. The adapters in `backend/custom_models/` (`vision_model.py`, `audio_model.py`,
and the `_detector.py` / `_behaviour.py` / `_audio.py` / `_fusion.py` helpers they use) expect
these files to exist locally, copied from the farm-monitoring repo's model-and-research work
(branch `main`), not from this WebApp branch:

```
backend/models/
  detector/
    pig_yolo11n_640.onnx     <- farm-monitoring/deploy/detector/pig_yolo11n_640.onnx
    config.json              <- farm-monitoring/deploy/detector/config.json
  behaviour/
    pig_behaviour_hgb.onnx   <- farm-monitoring/deploy/behaviour/pig_behaviour_hgb.onnx
    config.json              <- farm-monitoring/deploy/behaviour/config.json
  audio/
    effnet_b0_valence_fp32.onnx  <- farm-monitoring/audio_models/final_model/effnet_b0_valence_fp32.onnx
    config.json                   <- farm-monitoring/audio_models/final_model/config.json
  rules.json                 <- farm-monitoring/deploy/rules.json
```

If you have farm-monitoring checked out as a sibling folder, from the repo root:

```
cp ../farm-monitoring/deploy/detector/pig_yolo11n_640.onnx backend/models/detector/
cp ../farm-monitoring/deploy/detector/config.json backend/models/detector/
cp ../farm-monitoring/deploy/behaviour/pig_behaviour_hgb.onnx backend/models/behaviour/
cp ../farm-monitoring/deploy/behaviour/config.json backend/models/behaviour/
cp ../farm-monitoring/audio_models/final_model/effnet_b0_valence_fp32.onnx backend/models/audio/
cp ../farm-monitoring/audio_models/final_model/config.json backend/models/audio/
cp ../farm-monitoring/deploy/rules.json backend/models/
```

The behaviour model landed on farm-monitoring's `main` on 2026-12-03 (commit "Export the
box-geometry behaviour model as ONNX for the web app"); pull that branch up to date first if
`deploy/behaviour/` doesn't exist yet.

Known gaps in what these adapters can actually do, see the module docstrings for detail:

- **No call-segmentation component exists yet** (`deploy/event_record.md` calls it the
  "call detector", and it is not built anywhere in farm-monitoring). `audio_model.py` scores one
  uploaded file as exactly one call, so the `call`/`combined` fusion rules (which need 5+ calls in
  a window) cannot fire from a single-clip upload. Ask the audio team before relying on this for
  anything but a single-call sanity check.
- **The tracker is a simple greedy IoU matcher** (`_tracker.py`), not the ByteTrack used for
  farm-monitoring's own published identity-switch numbers. Good enough for one short upload's
  speed feature, not validated beyond that.
- **Fusion-rule baselines need real history.** A pen with no (or very little) upload history at a
  given hour of day cannot have any rule fire yet -- `baseline_status` in the result says so
  explicitly rather than guessing. This is inherent to the real rules (they need 7 days of normal
  data too), just more visible here since uploads are occasional, not continuous.
- **Image uploads only give a detection count**, no behaviour/activity budget (one frame has no
  motion to measure 9 box features from).
