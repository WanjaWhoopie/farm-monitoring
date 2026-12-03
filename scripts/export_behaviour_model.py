"""Export the box-geometry behaviour model as a standalone file for the handover.

The model in activity_budget.py (HistGradientBoostingClassifier on nine numbers from the box
track) is scored by leave-one-day-out and retrained inside every script. For deployment it is
trained once on every kept row of all seven recording days, on the 2 Hz label grid, and saved as
  deploy/behaviour/pig_behaviour_hgb.onnx    (skl2onnx, inputs 'features' float[N, 9],
                                              outputs 'label' string[N] and 'probabilities' float[N, 7])
  deploy/behaviour/pig_behaviour_hgb.joblib  (the scikit-learn object, same version as config.json says)
  deploy/behaviour/config.json               (feature order and formulas, class order, training set,
                                              expected accuracy, how to feed it detector tracks)
The ONNX file is checked against the scikit-learn object on every training row before saving.

Usage: python scripts/export_behaviour_model.py
"""
from __future__ import annotations

import datetime
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import sklearn
import skl2onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from activity_budget import (CLASSES7, H, ROOT, SEED, W, build_features, compute_sample_weight,  # noqa: E402
                             load_labels, make_model, set_seeds)

STEP = 3  # the 2 Hz label grid, the paper's protocol
OUT = ROOT / "deploy" / "behaviour"
FEATURES = ["cx", "cy", "w", "h", "log_area", "aspect", "speed_px_s", "nearest_pig_px", "max_overlap_other"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    set_seeds()
    labels = load_labels()
    grid = labels[labels["annotation_index"] % STEP == 0].reset_index(drop=True)
    feats = build_features(grid)
    assert list(feats.columns) == FEATURES
    kept = (grid["tier"] != "rejected") & grid["behavior"].isin(CLASSES7)
    X = feats.loc[kept, FEATURES].to_numpy(np.float32)
    y = grid.loc[kept, "behavior"].to_numpy()
    print(f"training rows {len(y)} of {len(grid)} on the grid, {int(np.isnan(X[:, 6]).sum())} with speed unknown (NaN)")

    model = make_model()
    model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    classes = [str(c) for c in model.classes_]
    train_acc = float((model.predict(X) == y).mean())
    print("class order in the model:", classes, "| training accuracy", round(train_acc, 3))

    onx = convert_sklearn(model, initial_types=[("features", FloatTensorType([None, len(FEATURES)]))],
                          options={id(model): {"zipmap": False}}, target_opset=15)
    onnx_path = OUT / "pig_behaviour_hgb.onnx"
    onnx_path.write_bytes(onx.SerializeToString())
    joblib.dump(model, OUT / "pig_behaviour_hgb.joblib")

    # the ONNX file must agree with the scikit-learn object, NaN rows included
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    lab, prob = sess.run(None, {"features": X})
    agree = float((np.asarray(lab).astype(str) == model.predict(X)).mean())
    max_dp = float(np.abs(prob - model.predict_proba(X)).max())
    nan_rows = np.isnan(X).any(1)
    agree_nan = float((np.asarray(lab)[nan_rows].astype(str) == model.predict(X[nan_rows])).mean()) if nan_rows.any() else 1.0
    print(f"ONNX vs scikit-learn: label agreement {agree:.4f} (rows with NaN {agree_nan:.4f}), max probability difference {max_dp:.2e}")
    assert agree > 0.999 and max_dp < 1e-3, "ONNX export does not reproduce the scikit-learn model"

    counts = pd.Series(y).value_counts().reindex(CLASSES7).to_dict()
    cfg = {
        "model": "HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=150, random_state=42), sample_weight='balanced', no feature scaling",
        "files": {"onnx": onnx_path.name, "joblib": "pig_behaviour_hgb.joblib"},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "skl2onnx": skl2onnx.__version__, "numpy": np.__version__},
        "onnx_io": {"input": "features, float32 [N, 9], the nine features in the order below, NaN allowed (see nan_policy)",
                    "outputs": {"label": "string [N], one of output_classes", "probabilities": "float32 [N, 7], columns in output_classes order"}},
        "output_classes": classes,
        "output_classes_note": "scikit-learn sorts classes alphabetically, so this is NOT the reporting order sleep, investigating, eat, standing, lying, walk, drink used in the README tables and the event record. Map by name, not by position.",
        "reporting_order": CLASSES7,
        "features": [
            {"name": "cx", "formula": "(x + width / 2) / 1280", "units": "fraction of frame width"},
            {"name": "cy", "formula": "(y + height / 2) / 720", "units": "fraction of frame height"},
            {"name": "w", "formula": "width / 1280", "units": "fraction of frame width"},
            {"name": "h", "formula": "height / 720", "units": "fraction of frame height"},
            {"name": "log_area", "formula": "ln(width * height)", "units": "natural log of raw pixel area, NOT normalised"},
            {"name": "aspect", "formula": "width / height", "units": "ratio of raw pixels"},
            {"name": "speed_px_s", "formula": "distance between the box centre 2 samples earlier and 2 samples later, divided by the elapsed seconds between them", "units": "raw pixels per second"},
            {"name": "nearest_pig_px", "formula": "smallest centre-to-centre distance to any other box in the same frame", "units": "raw pixels, inf if the pig is alone"},
            {"name": "max_overlap_other", "formula": "largest IoU with any other box in the same frame", "units": "0 to 1, 0 if alone"},
        ],
        "box_convention": "x, y = top-left corner, width, height, all in pixels of the 1280 x 720 frame; the same boxes the detector config produces after undoing the letterbox",
        "sample_grid": "2 boxes per pig per second (every third captured frame at 6.04 fps). Features are computed on this grid, so the speed window of 2 samples each way is about one second each way. Feed the model the same rate.",
        "speed_details": "per pig (track id), samples sorted by time; at the start and end of a track the window is clipped to the track, so the first and last samples use a shorter span; if either endpoint is a rejected row (training data only) or the elapsed time is 0, speed is NaN",
        "nan_policy": "speed_px_s may be NaN and must be passed as NaN, not 0; the model learned a branch for missing speed. The other eight features are never NaN. nearest_pig_px is inf for a lone pig, which the model treats as a very large distance.",
        "training_set": {"rows": int(len(y)), "days": sorted(grid["recording_date"].unique().tolist()), "clips": int(grid["clip_id"].nunique()),
                         "rule": "rows on the 2 Hz grid whose gate tier is stored or gated (not rejected) and whose label is one of the seven classes; all seven recording days, mislabelled clip 2019_11_11/000016 included because the box model never sees pixels",
                         "rows_per_class": {k: int(v) for k, v in counts.items()}},
        "accuracy": {"training_accuracy": round(train_acc, 3),
                     "expected_on_a_new_day": "macro-F1 about 0.31 to 0.36 per frame (leave-one-day-out, stored rows, 2 Hz grid: 0.360 over seven days, 0.314 under the six-day protocol), pen-level activity budget within about 9 percentage points; see README 'v2: nine numbers from the box track' and 'Fewer boxes per second'",
                     "note": "the training accuracy is not a performance figure; the model will do worse on a new day and far worse on a new pen or camera"},
        "feeding_detector_tracks": "build a table with one row per (track id, frame) from the detector's boxes, columns clip_id, pig_id = str(track id), annotation_index = frame, x, y, width, height, elapsed_seconds = frame / 6.04 (or the camera's timestamps), tier = 'stored'; keep frames where frame % 3 == 0; then activity_budget.build_features(table) gives the nine columns in order. scripts/detector_eval.py does exactly this.",
        "activity_budget": "share of predicted labels per pen over a window, e.g. 5 minutes, reindexed to reporting_order; see scripts/event_summary.py",
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"), "seed": SEED,
        "onnx_check": {"label_agreement_with_sklearn": round(agree, 4), "max_probability_difference": max_dp, "rows_checked": int(len(y))},
    }
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("saved to", OUT, "| onnx", round(onnx_path.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
