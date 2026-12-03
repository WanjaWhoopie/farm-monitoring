# Resource-aware multimodal monitoring for low-connectivity farms

AI4E group project (Group 1, Agriculture). We are building a pig-welfare monitor that runs small
vision and audio models on the farm and sends only a tiny summary per pen, so it works on a 2G
link or by SMS. Video and audio are developed as two separate branches, because no public dataset
has both recorded together. Rules on top of the two summaries will combine them.

The proposal asks three questions:

1. How accurate are small behaviour and distress models on recording days and teams they have
   never seen?
2. How much accuracy is lost when the models are compressed or fed fewer frames per second?
3. Can event summaries and alerts be delivered over a weak connection?

This README is the map of the repo. Each section says what was done, what came out, and where
the files are. If you only read one part, read the next section.

## Where we are (28 November 2026)

| Piece | What it shows | Key number | Files |
| --- | --- | --- | --- |
| v1 crop model (vision) | An image network on a cut-out of each pig. Below the trivial baseline. | macro-F1 0.286 on one test day | `Experiments/notebook_v1_kadima.ipynb` |
| v2 box model (vision) | Nine numbers from the box track, gradient-boosted trees, tested on every day in turn. | macro-F1 0.321 ± 0.057 over 7 held-out days, 0.360 at 2 boxes per second | `Experiments/notebook_v2_marimo.py`, `reports/v2_molab_2026-11-16/` |
| Activity budgets | Share of time per behaviour from the model's predictions versus the human labels. | pen-level error 9.2 points, no-model copy 11.9 | `scripts/activity_budget.py`, `reports/activity_budget_2026-11-16/` |
| Label gate audit | Checking by eye that the interpolated rows we keep are right. | 68 of 72 boxes correct, none wrong | `scripts/audit_gate.py`, `reports/gate_audit_2026-11-18*/` |
| Frame-rate ablation | The box model at 6, 2, 1 and 0.5 boxes per second. | 2 per second is best, 0.5 per second loses only 0.03 | `scripts/fps_ablation.py`, `reports/fps_ablation_2026-11-18/` |
| Detector and tracker | YOLO11n finds pigs, ByteTrack follows them. Trained on seven clips from five days, validated on 11 November, tested on the untouched 2 December clips. | test precision 0.98 to 0.99, 8 to 18 identity switches per five minutes, 69 ms per frame on CPU (37 ms as ONNX) | `scripts/detector_*.py`, `reports/detector_2026-11-23/` |
| Ablation on predicted boxes | The frame-rate ablation again, on the detector's boxes. | behaviour score within 0.02 across rates | `scripts/fps_ablation_tracks.py`, `reports/fps_ablation_tracks_2026-11-23/` |
| Mislabelled clip found | Clip 2019_11_11/000016's annotations do not match its video. | detector precision 0.13 on it, 0.97 to 1.00 everywhere else | `reports/detector_2026-11-23/excluded_mislabelled_clip/` |
| Event summary and bytes per day | The record a pen monitor sends, and what it costs to send. | 24 bytes per record, 6.9 kB per day, 50 SMS | `scripts/event_summary.py`, `reports/deployability_2026-11-19/` |
| Reproducibility | The v2 notebook re-run on a fresh machine. | every table identical | `reports/v2_molab_2026-11-18_rerun/` |
| Fusion rules and threshold sweep | Six hand-written rules on the event record, injected anomalies on simulated days, the alert threshold swept under two audio accuracies. | combined rule catches every sick pen at 0.4 false alarms a day, count rule within 5 minutes, none fire on the real windows | `scripts/fusion_rules.py`, `reports/fusion_rules_2026-11-28/` |
| Handover package | The detector and the behaviour model as ONNX, the event record spec and the rules file, for Edge Impulse profiling and the web dashboard, with a check script. | ONNX detector 10.6 MB, mAP50 0.994, 37 ms per frame on a laptop CPU, behaviour model 1.1 MB, 5 of 5 checks pass | `deploy/` |
| Audio branch | Call valence models on Soundwel, scored under three splits, three seeds. Final model EfficientNet-B0, exported to ONNX and tested at 8 bits. | macro-F1 0.74 by session, 0.53 on a new team, 8.5 ms per call on one CPU thread, 8-bit loses 0.15 | `Experiments/pigwatch-audio.ipynb`, `audio_models/final_model/`, `audio_results/` |

The one-line story so far. On video, nine numbers from the box track beat an image network, the
model gives useful pen-level activity budgets on days it has never seen, the detector finds pigs
on new days but loses their identities, and half a box per second is enough. On audio, the models
work within the recording teams they were trained on and drop to near chance on a new team.
Shrinking the audio model to 8-bit weights costs too much accuracy to be worth it. On the systems
side, one summary per pen every five minutes fits in a few SMS messages a day, and hand-written
rules on that summary catch injected anomalies with under one false alarm a day, with the combined
vision-and-audio rule working at a lower threshold than either signal alone.

## How to run things

Everything in `scripts/` runs from the repo root with `python scripts/<name>.py`. The packages are
in `requirements-probe.txt` plus `torch`, `ultralytics` and `marimo` for the detector and the
notebook. The exact versions used are in `reports/environment.json` and in each run's
`run_info.json`.

Data is not in the repo. The scripts expect:

- `data/raw/edinburgh/annotated/<day>/<clip>/` with `output.json` and `times.txt` for all 12 clips,
  and `color.mp4` for the clips you want to run video scripts on. `scripts/fetch_clips.py` downloads
  single clips from the Edinburgh archive. Example: `python scripts/fetch_clips.py 2019_11_11/000028`.
- `data/processed/vision/reconstructed_annotations.csv`, the label table (one row per pig per video
  frame, 172,800 rows). Every result below was computed from the copy with md5 fingerprint
  `0f2be06d97076cf6bace2ccb1d1f75ed`. Ask Wanjiru for that file, and check the fingerprint before
  trusting a rebuilt one.

| Command | Needs videos | Time | What it writes |
| --- | --- | --- | --- |
| `python scripts/activity_budget.py` | no | 2 min | budgets and their errors, `reports/activity_budget_<date>/` |
| `python scripts/fps_ablation.py` | no | 5 min | scores at four frame rates, `reports/fps_ablation_<date>/` |
| `python scripts/audit_gate.py --n 24` | yes | 1 min | three-frame audit sheets and a CSV to fill in |
| `python scripts/detector_data.py --split clip --val-clips <a,b,c>` | yes | 2 min | frames and labels in YOLO format under `data/processed/vision/yolo_pig/` |
| `python scripts/detector_train.py --data data/processed/vision/yolo_pig/split_clip.yaml --weights yolo11n.pt` | yes, GPU | 25 min | weights, tracks per clip, timings, `reports/detector_<date>/` |
| `python scripts/detector_eval.py --tracks reports/detector_<date>` | no | 1 min | detection, tracking and behaviour scores on predicted boxes |
| `python scripts/fps_ablation_tracks.py --tracks reports/detector_<date>` | no | 5 min | the frame-rate ablation on predicted boxes |
| `python scripts/event_summary.py` | no | seconds | example record, bytes-per-day table and figure |
| `python scripts/export_behaviour_model.py` | no | 1 min | the behaviour model as ONNX and joblib with its config, `deploy/behaviour/` |
| `python scripts/fusion_rules.py` | no | 3 min | the six rules, sweep tables, operating points, figure, `reports/fusion_rules_<date>/` |

The v2 notebook runs on molab or any marimo server with a GPU. Open
`Experiments/notebook_v2_marimo.py`, put your Kaggle username and key in a file called
`kaggle.env` next to it (two lines, `KAGGLE_USERNAME=...` and `KAGGLE_KEY=...`), upload the label
table to the work folder, and press Run all. The first cell downloads the videos from the Kaggle
mirror. Results land in `results/` inside the work folder. Locally, `pip install marimo` then
`marimo edit Experiments/notebook_v2_marimo.py`, with `AI4E_DATA` and `AI4E_WORK` pointing at the
data and work folders. The `kaggle.env` file is ignored by git. Never paste the key into a cell.

The audio notebook `Experiments/pigwatch-audio.ipynb` runs on Kaggle with the Soundwel zip
attached. It writes its tables into the notebook outputs.

## Data

Both sources are public.

| Branch | Dataset | Where to get it |
| --- | --- | --- |
| Vision | Edinburgh Pig Behaviour Video Dataset (University of Edinburgh). 12 annotated clips of five minutes, one pen, 8 pigs, 7 recording days in November and December 2019, with per-pig boxes and behaviour labels in `output.json` and capture timestamps in `times.txt`. | Dataset page: https://homepages.inf.ed.ac.uk/rbf/PIGDATA/ . The notebooks read the Kaggle mirror of the annotated subset: https://www.kaggle.com/datasets/jackbyte/edinburgh-pig-behaviour-annotated |
| Audio | Soundwel. 6,887 labelled pig calls from six recording teams, each with a context and a positive or negative valence label. | Zenodo record: https://zenodo.org/records/8252482 . Paper: Briefer et al., Scientific Reports 2022, https://doi.org/10.1038/s41598-022-07174-8 |

Things to know about the video data (details in `IMPLEMENTATION_NOTES.txt`):

- The video files claim 30 frames per second, but the timestamps show about 6 per second. Use
  `times.txt` for anything involving duration or speed.
- The annotators wrote down a box and a label only when something changed, on every third frame.
  The frames in between are filled in by interpolating the box and carrying the label forward, so a
  filled-in row is not a new human label. Annotation slot `f` is video frame `3*f`.
- We keep a filled-in row only if it passes a gate. The box must overlap both neighbouring human
  boxes by at least half, the gap between them must be at most 20 frames, and a carried label may
  run for at most 10 steps. This keeps 39,180 of the 160,154 filled-in rows. We audited 72 kept
  rows by eye and found 68 boxes correct, 4 doubtful and none wrong.
- Clip `2019_11_11/000016` is mislabelled in the archive. Its annotation file, including the
  human-placed boxes, puts the pigs on empty floor while the video shows them elsewhere, and no
  time offset makes the two agree. The label table reproduces the annotation file exactly, so the
  fault is in the source. Anything that pairs pixels with labels (detector validation, pig
  cut-outs, image embeddings) must leave this clip out. Label-only work, such as the box model,
  is still consistent for it. The detector's boxes on it are kept in
  `reports/detector_2026-11-23/excluded_mislabelled_clip/` as evidence.
- Two label tables with the same row counts can still differ in where the boxes sit, and that
  changes every number. Each run therefore records the md5 fingerprint of the table it used in
  `run_info.json`.
- Of the 16 behaviour labels, we score seven (sleep, investigating, eat, standing, lying, walk,
  drink). The other nine are too rare to score day by day. Sleep and investigating alone make up
  over half of all rows, which is why every score below is macro-F1 rather than accuracy.

### Data accounting

Every count, with its unit, so nobody has to guess what a number refers to.

| Count | Unit | What it is |
| --- | --- | --- |
| 172,800 | label rows | 12 clips x 8 pigs x 1,800 video frames, one row per pig per frame |
| 12,646 | label rows | a human placed the box and the label (every third frame, when something changed) |
| 43,232 | label rows | box interpolated between two human boxes, label carried forward |
| 116,922 | label rows | after a pig's last human box in the clip, box and label carried forward |
| 57,600 | label rows | the 2-per-second grid, 12 x 8 x 600, where every human label sits |
| 39,180 | label rows | filled-in rows kept by the gate (used for training only) |
| 120,974 | label rows | filled-in rows rejected by the gate (never used) |
| 600 | video frames | exported per clip for the detector, one per grid slot |
| 6,887 | calls | Soundwel, one WAV file per call |
| 6,150 | calls | calls with all ten supplied acoustic features. The other 737, all from one team, lack them, so the feature-based models use 6,150 and the spectrogram models use all 6,887 |

The 16 behaviour labels, their counts on the 2-per-second grid, and what we do with each:

| Label | Rows | Scored as | Merged group | Why |
| --- | --- | --- | --- | --- |
| sleep | 16,392 | sleep | resting | frequent, welfare-relevant (inactivity) |
| investigating | 14,296 | investigating | exploring | frequent, the normal active state |
| eat | 7,093 | eat | feeding | frequent, feeding is a core welfare measure |
| standing | 6,263 | standing | stationary | frequent still posture |
| lying | 5,088 | lying | resting | frequent still posture, awake |
| walk | 4,306 | walk | locomotion | frequent, locomotion |
| fight | 1,367 | not scored | none | welfare-relevant but absent on some days, so it cannot be scored day by day. Candidate for an event flag |
| drink | 962 | drink | drinking | rare but happens in one place, so it is learnable |
| nose-to-nose, sitting, play with toy, run, nose-poke elsewhere | 75 to 929 | not scored | none | too rare for a per-day score |
| jump on top of, other, chase | 1 to 6 | not scored | none | almost never occur |

The merged groups follow the Welfare Quality grouping of pig activity into resting, stationary,
locomotion, feeding, drinking and exploring. Audio valence is a label derived from the context a
call was recorded in. Isolation, restraint and castration calls are negative, reunion, running and
enrichment calls are positive. It is a proxy for emotional state, not a welfare diagnosis.

## Layout

```
AI4E_Project_Proposal_Submitted.pdf   the proposal
AI4E_Proposal_template/               LaTeX template for the final paper
IMPLEMENTATION_NOTES.txt              what the data probe found and the implementation plan (9 Nov 2026)
requirements-probe.txt                packages for the scripts
scripts/
  fetch_data_probe.py, preprocess_*.py, verify_data_probe.py, plot_data_probe.py
                                      the first data probe: a small bounded download, checks and a summary figure
  fetch_clips.py                      downloads named clip videos from the Edinburgh archive
  activity_budget.py                  the v2 box model and its activity budgets, run locally (also a library for the others)
  audit_gate.py                       three-frame audit sheets for checking kept interpolated rows by eye
  fps_ablation.py                     the box model at 6, 2, 1 and 0.5 boxes per second
  detector_data.py                    exports frames and labels in the detector's format
  detector_train.py                   fine-tunes the detector, runs the tracker, times inference
  detector_eval.py                    scores predicted boxes and tracks, and the behaviour model on them
  fps_ablation_tracks.py              the frame-rate ablation on the predicted track
  event_summary.py                    the per-window event record and bytes per day
  fusion_rules.py                     the six fusion rules, injected anomalies and the threshold sweep
  export_behaviour_model.py           trains the box model on all days and exports it to deploy/behaviour/
Experiments/
  notebook_v1_kadima.ipynb            v1 (Kaggle): image network on a cut-out of each pig, one fixed test day
  notebook_v2_improved.ipynb          v2 (Jupyter draft)
  notebook_v2_marimo.py               v2 as a marimo notebook, the version that runs on molab (current)
  pigwatch-audio.ipynb                the audio branch (Paul): Soundwel preprocessing, baselines, EfficientNet and PANNs
  gated_audit_sheet.png               the first audit sheet (whole frames, superseded by the three-frame sheets)
reports/
  environment.json                    package versions
  *_probe_summary.json, verification.json, data_probe_findings.png   outputs of the first data probe
  acoustic_baseline.json              the probe's audio baseline under three splits
  v2_molab_2026-11-16/                v2 results (run2_rebuilt_csv/ is the reference run)
  v2_molab_2026-11-18_rerun/          the repeat run that matched the reference exactly
  activity_budget_2026-11-16/         budgets, errors per behaviour, figure
  gate_audit_2026-11-18/              24 audited rows from one clip, 23 correct
  gate_audit_2026-11-18_all_clips/    48 audited rows from all 12 clips, 45 correct, 3 doubtful
  fps_ablation_2026-11-18/            frame-rate ablation on human boxes
  detector_2026-11-18/                the first detector, trained on one clip (kept for comparison)
  detector_2026-11-23/                the six-day detector: weights (best.pt), training curves, one track file per clip, detector_eval.csv
  fps_ablation_tracks_2026-11-18/     frame-rate ablation on the one-clip detector's boxes
  fps_ablation_tracks_2026-11-23/     frame-rate ablation on the six-day detector's boxes
  deployability_2026-11-19/           example event record, bytes-per-day table and figure
  fusion_rules_2026-11-28/            sweep tables, operating points, an example sick-pen day, figure
deploy/                               the handover package (see Handover below)
  detector/pig_yolo11n_640.onnx       the six-day detector as ONNX, with config.json beside it
  event_record.md                     the event record, field by field, JSON and 24-byte binary
  rules.json                          the six rules, their thresholds and the severity levels
  check_handover.py                   five checks that the package works without the training code
  behaviour/pig_behaviour_hgb.onnx    the box-geometry behaviour model trained on all days, with config.json and a joblib copy
audio_models/
  final_model/                        the final audio model (Paul): EfficientNet-B0 weights, ONNX export, preprocessing config
  MobileNetV2.pth                     the PANNs MobileNetV2 weights used for the comparison
audio_results/                        per-fold result tables for every audio model, quantization and calibration runs,
                                      table1_model_comparison.csv and table2_deployment.csv as summaries
```

Every results folder has a `run_info.json` that says when it was made, with which seed, which
input file and which package versions.

## Vision branch, step by step

### v1: an image network on pig cut-outs

v1 cut each pig out of the frame and trained MobileNetV3-Small to name the behaviour from that
cut-out alone. It reached macro-F1 0.286 on a single test day. Always guessing the commonest
behaviour does better on accuracy. The lesson was that a single still picture of a pig does not
say much about what it is doing.

### v2: nine numbers from the box track

v2 replaces the cut-out with nine numbers from the box track. Where the box is, its size and
shape, how fast it moves, how far it is from the nearest other pig and how much it overlaps it.
It keeps interpolated rows that pass the gate instead of throwing them all away. It tests every
day in turn, training on six days and testing on the seventh, seven times, so each score comes
with a spread across days. Two trivial baselines sit next to every model.

Macro-F1 is a 0 to 1 score where every behaviour counts equally however rare it is. A model cannot
look good by getting only the common behaviours right.

Reference run, 16 November 2026, scored on human-placed rows, averaged over the 7 test days. The ±
is the spread from day to day.

| Model | 7 behaviours | 6 merged groups |
| --- | --- | --- |
| Always guess the commonest behaviour | 0.069 | 0.082 |
| Random guessing in proportion to how common each is | 0.124 | 0.151 |
| Nine box numbers, gradient-boosted trees | 0.321 ± 0.057 | 0.387 |
| Pretrained image network as a fixed feature extractor, logistic regression | 0.320 ± 0.083 | 0.406 |
| Both together | **0.344 ± 0.094** | **0.434** |

The nine box numbers do as well as the pretrained image network, and the two together do best.
The still postures (lying, sleeping, standing) are the weak classes for every model, because a box
that does not move looks the same for all three. These numbers use boxes placed by people. The
section on the detector shows what changes when the boxes are predicted.

Per class, for the box model under the six-day protocol the paper will use (2 December excluded,
every other day held out in turn, human-labelled rows on the 2-per-second grid):

| Behaviour | Precision | Recall | F1 | Human-labelled rows |
| --- | --- | --- | --- | --- |
| walk | 0.55 | 0.67 | 0.61 | 2,464 |
| investigating | 0.53 | 0.41 | 0.46 | 3,638 |
| drink | 0.32 | 0.45 | 0.37 | 163 |
| eat | 0.40 | 0.26 | 0.32 | 467 |
| standing | 0.26 | 0.30 | 0.28 | 1,672 |
| sleep | 0.23 | 0.30 | 0.26 | 498 |
| lying | 0.17 | 0.17 | 0.17 | 584 |

Walking is the strongest class and drinking is found despite being small, because it happens in
one place. The confusion matrix is in `reports/v2_sixday_confusion_2026-11-23.csv`. Under this
protocol the mean macro-F1 is 0.314 ± 0.070 and the pen budget error 9.3 points against 12.2 for
no model.

### Activity budgets

The deployed system does not report a label per frame. It reports an activity budget, the share of
time a pig or the pen spends in each behaviour over a period. That is what a farmer reads and what
the alert rules compare against normal. `scripts/activity_budget.py` checks how close budgets built
from the model's predictions come to budgets built from the human labels. The period is one
five-minute clip and the unit is one pig, so 12 clips times 8 pigs gives 96 budgets. The score is
the mean absolute difference in percentage points between predicted and true share, averaged over
the seven behaviours. Lower is better.

| Budget built from | Per pig and clip | Per clip, pen level |
| --- | --- | --- |
| Always investigating | 19.3 | 19.3 |
| Average budget of the training days, copied over | 16.6 | 11.9 |
| Box model predictions | **11.8** | **9.2** |
| Box model, majority vote over 2 s | 11.9 | 9.2 |

Eating and drinking budgets are within 2 to 4 points of the truth. Sleeping (18 points off) and
investigating (22 points off) are the weak ones. The model splits still time between sleeping,
lying, standing and investigating, so a clip that is really 88% sleep comes out as 33% sleep.
Smoothing the predictions over two seconds helps the per-frame score (0.323 to 0.339) but not the
budgets, which already average over the whole clip. Per-behaviour errors and a figure are in
`reports/activity_budget_2026-11-16/`.

### Fewer boxes per second

A system on a farm will not run at full frame rate. `scripts/fps_ablation.py` thins the box track
to 2, 1 and 0.5 boxes per pig per second (the camera captured 6), recomputes the nine numbers,
retrains the model and rebuilds the budgets at each rate. The gate is computed once at full rate,
so only the rate changes.

| Boxes per second | Per-frame macro-F1 | Pen budget error (points) | Boxes per pig per minute |
| --- | --- | --- | --- |
| 6 (full rate) | 0.323 ± 0.051 | 9.2 | 362 |
| 2 | **0.360 ± 0.064** | **8.3** | 121 |
| 1 | 0.338 ± 0.069 | 8.4 | 60 |
| 0.5 | 0.332 ± 0.039 | 8.5 | 30 |

Two things stand out. First, 2 boxes per second beats the full rate. The human labels sit on every
third frame, so the full-rate track repeats each box twice before it jumps, which makes the speed
feature a train of small steps. At 2 per second every box is a real one. Second, going from 2 to
0.5 per second cuts the data twelve-fold and costs about 0.03 in per-frame score and almost nothing
in the budgets. Walking and drinking suffer most at 0.5 per second, because they are short events.
For the budget use case, half a box per second is enough. Figure and tables are in
`reports/fps_ablation_2026-11-18/`.

### Finding the pigs: detector and tracker

Everything above used the human-drawn boxes. A farm system has to find the pigs itself.
`scripts/detector_train.py` fine-tunes a small detector (YOLO11n, 2.6 million parameters, starting
from weights pretrained on everyday photos), and `scripts/detector_eval.py` measures how much is
lost when the nine numbers come from predicted boxes instead of human ones.

The split follows the six-day protocol the paper uses. Training frames come from the seven clips
of 5, 15, 22 and 28 November and 10 December (4,200 frames on the 2-per-second grid). The two
sound clips of 11 November pick the epoch (1,200 frames). The two clips of 2 December are never
used for training or model choice and give the test numbers. Clip 2019_11_11/000016 is left out
of everything because its labels do not match its video (see Data).

Detection on the 1,200 validation frames gives mAP50 0.995 and precision and recall both 0.99.
Training took 53 minutes on a laptop GPU and stopped itself at epoch 21 (best epoch 11). One frame
takes about 20 ms on the GPU and 69 ms on the CPU on an idle machine (best of three repeats), so a
laptop CPU alone manages about 14 frames per second, far more than the 2 per second the pipeline
needs. The same model exported to ONNX runs at 37 ms per frame on the CPU with onnxruntime. There
will be no Raspberry Pi number, since the board was not available, so an Edge Impulse profile
stands in for it (see Handover).

ByteTrack then follows each box from frame to frame and gives it a track id. The table scores each
clip on the 2-per-second grid. Predicted boxes are matched one to one to human boxes (overlap at
least 0.5). The box model, trained on human boxes of the other days at the same rate, is run on the
predicted track, and its score sits beside the same model on that clip's human boxes.

| Clip | Role | Precision | Recall | Id switches in 5 min | Track ids per pig | Macro-F1, human boxes | Macro-F1, predicted boxes | Pen budget error, human | Pen budget error, predicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2019_12_02/000005 | test, untouched | 0.993 | 0.997 | 8 | 1.4 | 0.354 | 0.343 | 4.9 | 7.5 |
| 2019_12_02/000208 | test, untouched | 0.978 | 0.988 | 18 | 3.0 | 0.456 | 0.424 | 6.8 | 6.4 |
| 2019_11_11/000028 | validation | 0.968 | 0.992 | 27 | 2.4 | 0.288 | 0.349 | 3.4 | 5.6 |
| 2019_11_11/000036 | validation | 0.978 | 0.991 | 29 | 2.0 | 0.397 | 0.309 | 5.6 | 5.1 |
| seven training clips | training | 0.97 to 1.00 | 0.97 to 1.00 | 0 to 40 | 1.0 to 5.5 | | | | |
| 2019_11_11/000016 | mislabelled, excluded | 0.132 | 0.145 | | | | | | |

What this says:

- Finding pigs on a new day works. On the untouched test day precision and recall are 0.98 to
  1.00, and a box counts as right only when it overlaps the human one by at least half.
- Keeping identities is much better than with the one-clip detector. A pig now changes track id
  8 to 29 times in five minutes instead of 60 to 90, and collects 1 to 3 ids instead of 4 to 6.
  Per-pig histories over minutes are within reach, over a whole clip not yet.
- The behaviour score on predicted boxes stays within 0.06 of the score on human boxes, up on one
  clip and down on three, so the box model does not depend on perfect boxes. The pen budget error
  moves by at most 2.6 points and improves on two clips.
- The mislabelled clip is the only one the detector fails on, which is how the mislabelling was
  found.

The human-box scores here differ from the per-day numbers in the notebook because this model is
trained at 2 per second and scored one clip at a time. Outputs, including the one-clip detector
from 18 November for comparison, are in `reports/detector_2026-11-23/` and `reports/detector_2026-11-18/`.

### The frame-rate ablation on predicted boxes

`scripts/fps_ablation_tracks.py` repeats the frame-rate ablation with the detector's boxes in place
of the human ones. Means over the four clips the six-day detector never trained on (the two
validation clips of 11 November and the two test clips of 2 December):

| Boxes per second | Precision | Recall | Id switches in 5 min | Macro-F1, human boxes | Macro-F1, predicted track | Pen budget error, human | Pen budget error, predicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6 (full rate) | 0.977 | 0.991 | 39 | 0.329 | 0.358 | 5.6 | 7.5 |
| 2 | 0.979 | 0.992 | 21 | 0.374 | 0.356 | 5.2 | 6.2 |
| 1 | 0.979 | 0.991 | 13 | 0.349 | 0.364 | 6.0 | 6.6 |
| 0.5 | 0.978 | 0.991 | 9 | 0.318 | 0.314 | 6.0 | 6.9 |

On the two untouched test clips alone, the predicted-track macro-F1 is 0.39, 0.38, 0.38 and 0.37
at 6, 2, 1 and 0.5 boxes per second, and the pen budget error 8.5, 6.9, 8.0 and 8.2 points.

Finding pigs does not depend on the rate, because each frame is detected on its own. The behaviour
score on the predicted track stays within 0.05 of itself across the four rates and within 0.04 of
the human-box score at every rate. The pen budget from the predicted track is 6 to 8 points at
every rate, well under the 12 points of the no-model baseline, and 2 boxes per second is the best
rate for budgets as it was on human boxes. Identity switches fall with the rate mostly because
there are fewer frames at which to switch. Half a box per second is enough for budgets. Per-clip
numbers and the figure are in `reports/fps_ablation_tracks_2026-11-23/`. The same ablation on the
one-clip detector is in `reports/fps_ablation_tracks_2026-11-18/`.

## Audio branch

The audio notebook (`Experiments/pigwatch-audio.ipynb`, by Paul) classifies each Soundwel call as
positive or negative valence. Calls are resampled to 32 kHz, centred in a one-second window and
turned into 64-band log-mel spectrograms (the exact recipe is in
`audio_models/final_model/config.json`). Three kinds of model are compared. Gradient boosting on
seven of the ten acoustic features that come with the corpus, small image networks trained from
scratch on the spectrograms (EfficientNet-B0 and the lighter EfficientNet-Lite0), and the
pretrained PANNs networks (MobileNetV2 and Cnn14), either fine-tuned or frozen with a logistic
regression on top.

The split matters more than the model. Calls from one recording session or one recording team are
alike, so a random split lets the model recognise the setup rather than the valence. Every model is
therefore scored three ways. Random five-fold (optimistic), five folds grouped by session, and
leave-one-recording-team-out, which is what a new farm looks like. The two main models were run
with three seeds, the rest once.

| Model | Random split | Grouped by session | Recording team held out |
| --- | --- | --- | --- |
| Call type only, no audio (gradient boosting) | | 0.56 | 0.53 |
| Gradient boosting on seven acoustic features, 3 seeds | 0.83 | 0.67 | 0.52 |
| EfficientNet-B0 on log-mel spectrograms, 3 seeds | 0.82 | 0.74 | 0.53 |
| EfficientNet-Lite0 on log-mel spectrograms | | 0.69 | |
| PANNs MobileNetV2, frozen, logistic regression on top | 0.80 | 0.69 | 0.50 |
| PANNs MobileNetV2, fine-tuned | 0.77 | 0.66 | 0.49 |
| PANNs Cnn14, frozen, logistic regression on top | 0.74 | 0.64 | 0.51 |
| PANNs Cnn14, fine-tuned | | 0.66 | |

Scores are macro-F1, mean over folds (and seeds). Full per-fold tables are in `audio_results/`,
with `table1_model_comparison.csv` as the summary. EfficientNet-B0 is the final model. Within
seen teams it is the best by a clear margin. On a held-out team every model sits between 0.49 and
0.53, and the call-type label alone, with no audio at all, gets 0.53. The held-out score also
varies a lot by team. For EfficientNet-B0 it is about 0.68 on IASPA and 0.44 to 0.52 on the other
three. The audio branch works within the conditions it was trained on and does not yet transfer to
a new recording setup. That is the same pattern the vision branch shows across days, and it is the
honest result for research question 1.

Two more experiments point at the deployment questions.

**A few local labels help some teams.** Calibrating the EfficientNet-B0 model on 10 to 100
labelled calls from the held-out team lifts NMBU from 0.38 to 0.54 with 10 calls and 0.57 with
100 (the ceiling with all local labels is 0.58), and IASPA from 0.64 to 0.69. ETHZ and FBN do not
move. So a new farm would need a small labelled sample, and even then only some setups recover
(`audio_results/results_local_calibration.csv`).

**8-bit weights cost too much on audio.** The final model was exported to ONNX and quantized to
INT8 in several settings (`audio_results/results_quantization*.csv`, summary in
`table2_deployment.csv`). Scores are grouped by session, timing is one CPU thread per call.

| Model | Macro-F1 | Size | Time per call |
| --- | --- | --- | --- |
| EfficientNet-B0, 32-bit ONNX | 0.74 | 16.0 MB | 8.5 ms |
| EfficientNet-B0, 8-bit, best setting | 0.59 | 4.8 MB | 14.4 ms |
| EfficientNet-Lite0, 32-bit ONNX | 0.69 | 13.5 MB | 7.9 ms |
| EfficientNet-Lite0, 8-bit, best setting | 0.58 | 4.0 MB | 6.4 ms |

Quantizing shrinks the file by three to four times but loses 0.1 to 0.15 of macro-F1, and on the
laptop CPU the 8-bit EfficientNet-B0 is slower, not faster. For now the 32-bit ONNX file is the
one to put on the farm computer. At 8.5 ms per one-second call it is far from being the
bottleneck. The files are in `audio_models/final_model/` (PyTorch weights, ONNX export and the
preprocessing config).

## What leaves the farm: event summaries and bytes per day

The point of running the models on the farm is that only a small record has to leave it.
`scripts/event_summary.py` defines that record and costs it. One record per pen per time window
holds when and how long the window was, how many pigs the detector saw, the share of time in each
of the seven behaviours, how much the pigs moved, two audio fields (call count and share of
negative-valence calls, empty here because these pens have no paired audio), and any flags. The
example in `reports/deployability_2026-11-19/` is filled from the real outputs for one clip.

The same record encoded four ways. Readable JSON is 391 bytes, compact JSON 286, compressed 218,
and a fixed binary layout 24 bytes. Five binary records fit in one SMS.

Bytes per day for one pen, 24 hours, by what is sent:

| What is sent | Bytes per day | Hours on a 2G link | SMS per day |
| --- | --- | --- | --- |
| Raw video as recorded (mean of the 12 clips) | 73 GB | 4,078 | 524 million |
| Raw audio, 16 kHz 16-bit | 2.8 GB | 154 | 20 million |
| Audio compressed (Opus, 24 kbit/s) | 259 MB | 14 | 1.9 million |
| Box stream, CSV at 6 per second | 508 MB | 28 | 3.6 million |
| Box stream, binary, 2 per second | 11 MB | 0.6 | 82 thousand |
| Event summary, compact JSON every 5 min | 82 kB | under a minute | 589 |
| Event summary, 24-byte binary every 5 min | 6.9 kB | seconds | 50 |
| Event summary, 24-byte binary every hour | 576 B | seconds | 5 |

Assumptions, all in the script. A 2G link moves 5,000 bytes per second, an SMS carries 140 bytes
of payload, audio is 16 kHz 16-bit or Opus at 24 kbit/s. Video and box sizes are measured from the
real files. Raw video needs a link busy for 170 days to send one day. The box stream still needs a
fast link. The event summary fits in a handful of SMS messages a day with no data link at all. That
is the case for running the models on the farm.

## Fusion rules on the event record

No public dataset has video and audio of the same pigs, so fusion cannot be learned from data and
cannot be tested on real paired recordings. What we can do is write the rules by hand on the event
record, build a normal daily rhythm around our real windows, inject anomalies into simulated days
and sweep the alert threshold. `scripts/fusion_rules.py` does that. Results are in
`reports/fusion_rules_2026-11-28/` and the figure is `fusion_sweep_figure.png` there.

How it works, step by step.

1. Real windows. The six-day detector's tracks and the behaviour model's predicted budgets give
   11 real event records, one per clip, with the mislabelled clip left out. They are daytime only.
2. A daily rhythm. Simulated days of 288 windows. Each window is a real record bent to a smooth
   day and night rest curve (rest share 0.85 at 2 am, 0.45 at 2 pm) with noise, a feeding peak at
   7 am and 4 pm, a call-rate curve, and a valence detector with the balanced accuracy of Paul's
   final model. That is 0.76 when calibrated on the farm (grouped cross-validation) and 0.61 on
   a new farm (leave-one-team-out). Every assumption is listed in `run_info.json`.
3. A baseline band. Median and robust spread per field and hour of day over seven normal days,
   the normal rhythm a pen monitor would learn in its first week. Every field is then a z-score
   against its band.
4. Six rules, each with persistence (the condition must hold in 2 of the last 3 windows) and a
   quality gate (when fewer than four pigs are seen only the count rule may fire).

| Rule | Fires when | Modality |
| --- | --- | --- |
| movement | active share (investigating, eat, walk, drink) below its band | vision |
| rest | sleep plus lying above its band | vision |
| call | share of negative calls above its band, with at least 5 calls in the window | audio |
| combined | movement and call in the same window | both |
| count | pigs seen below its band | vision |
| feeding | eat share below its band during a feeding hour | vision |

Three severity levels sit on top. Watch is any one of movement, rest, feeding or call. Alert is
the combined rule, or one vision rule sustained for 30 minutes. Urgent is the count rule. Alerts
and urgents are sent at once, watches go in the daily summary. Audio alone can raise a watch or
promote a vision watch to an alert, never raise an alert by itself. That turns the 0.53 held-out
audio score into a design rule.

5. Injected anomalies and the sweep. Nine anomaly types on test days. Lethargy, distress and a
   sick pen (both together), each sudden and as a three-hour ramp, plus a missing pig, a camera
   fault and a feeder failure. Onset at a random time between 6 am and 6 pm. For each rule and
   each threshold z from 1 to 5 the script records the detection rate on the anomalies that rule
   is meant to catch, the median lag to the first alert, and false-alarm episodes per normal day
   (60 normal days, 40 days per anomaly type, seed 42).

The operating point of a rule is the smallest z that gives at most one false alarm per day.

| Rule | z | False alarms per day | Detection rate | Median lag |
| --- | --- | --- | --- | --- |
| movement | 2.0 | 0.43 | 0.99 | 56 min |
| rest | 2.0 | 0.82 | 0.98 | 51 min |
| call, calibrated audio | 2.5 | 0.25 | 1.00 | 84 min |
| call, new-farm audio | 2.0 | 0.72 | 0.60 | 145 min |
| combined | 1.0 | 0.43 | 1.00 | 50 min |
| count | 1.5 | 0.20 | 1.00 | 5 min |
| feeding | 1.0 | 0.60 | 0.78 | 235 min |

What the sweep says.

- The combined rule runs at a much lower threshold than either of its parts (z 1 against 2 to
  2.5) for the same false-alarm rate, and still catches every sick pen. That is the one place
  where fusion changes the answer, and it holds with new-farm audio too.
- Audio on its own is the weakest signal. With new-farm accuracy the call rule misses 40 percent
  of distress days and takes two and a half hours. Calibrated on the farm it catches all of them
  in under an hour and a half.
- The count rule is the fastest and cleanest. A missing pig or a dead camera shows within one
  window.
- The feeding rule only sees a failure at the next feeding time, which is the four-hour lag, and
  it misses the days where the onset falls after the last feed.
- Rest and movement catch the same events, and rest raises more false alarms. One of them is
  enough.
- At the operating thresholds none of the six rules fires on any of the 11 real windows.

Limits, stated plainly. The daily rhythm, the call rate, the feeding peak and the anomaly shapes
are assumptions, not measurements. Eleven real windows are too few to learn a baseline from, so
the simulation supplies it. The numbers above show the shape of the trade-off between catching
anomalies and false alarms, and which rules need which modality. They are not a measured
detection rate on a farm, and the paper says so.

## Reproducibility

`Experiments/notebook_v2_marimo.py` fixes every source of randomness from one seed (42). Each run
writes `results/run_info.json` with the seed, the label file's fingerprint and row count, the gate
thresholds, the row counts of each kind, the package versions and the hardware.

Checked on 18 November 2026. The notebook was run again from scratch on a fresh molab sandbox, on
a different GPU with newer libraries and freshly downloaded videos, and every table came out
identical to the reference run of 16 November, to the last decimal. The two runs' tables and
manifests are in `reports/v2_molab_2026-11-16/run2_rebuilt_csv/` and
`reports/v2_molab_2026-11-18_rerun/`, with the comparison in the latter's `reproducibility_check.md`.

A second, independent implementation of the box model by a teammate, on six days with 2 December
held out, lands in the same place (macro-F1 0.28 versus our 0.31 on the same rows, pen budget 10.4
versus 9.3 points, both against 12.2 for no model). It is on the branch
`report/behaviour-experiments-2026-11-20` and will be merged after review.

## Handover: Edge Impulse and the web dashboard

The department could not supply a Raspberry Pi (email of 23 November 2026). The edge profiling
moves to Edge Impulse, and anything that needed the board goes in the paper as a limitation. The
`deploy/` folder holds what the two people building on this work need. Nothing in it needs the
videos, the training data or a GPU.

For the Edge Impulse profile (model size, memory and expected latency on a target).

- Detector. `deploy/detector/pig_yolo11n_640.onnx`, 10.6 MB, with `config.json` beside it
  giving the input shape, the preprocessing, the output layout and the accuracy it reproduces
  (mAP50 0.994, the same as the PyTorch weights). Upload it through "Bring your own model", pick
  a Linux target such as Raspberry Pi 4 or 5, and record the estimated latency and RAM. Try the
  INT8 option there as well, since the detector's 8-bit accuracy is the one number we could not
  measure ourselves.
- Audio model. `audio_models/final_model/effnet_b0_valence_fp32.onnx`, 16 MB, with its
  preprocessing in the `config.json` next to it. Input 1 x 1 x 64 x 101 named `mel`, output two
  logits named `logits`. Apply softmax, index 1 is negative valence. Profile the 32-bit file only. Our own INT8 test lost 0.15 of macro-F1 (see Audio
  branch).
- Behaviour model. `deploy/behaviour/pig_behaviour_hgb.onnx`, 1.1 MB, the gradient-boosted
  trees that turn nine box numbers into one of the seven behaviours, trained once on every kept
  row of all seven days on the 2 Hz grid (18,018 rows) and exported with skl2onnx. The
  `config.json` beside it gives the nine features in order with their formulas, the class order
  of the output (alphabetical, not the reporting order, so map by name), the NaN rule for speed,
  and how to build its input table from the detector's tracks. A joblib copy and the
  scikit-learn version are there for anyone who prefers Python. It is small enough that
  profiling it is optional.
- What to write down from each profile. Target, RAM, flash, estimated ms per inference, and
  whether INT8 was offered. Those numbers replace the laptop timings in this README and go in the
  paper's deployability table.

For the web dashboard.

- The device sends one event record per pen per five minutes and nothing else. Its fields, the
  24-byte binary form for SMS and what to draw are in `deploy/event_record.md`. Real example
  records are in `reports/deployability_2026-11-19/summaries_all_clips.jsonl`.
- The rules the device applies and their thresholds are in `deploy/rules.json`. The dashboard
  does not run the rules. It shows the flags and the severity the device sends, and the file says
  what each flag means.
- The activity budget the record carries comes from the behaviour model above applied to the
  detector's tracks, as `scripts/detector_eval.py` does. `deploy/behaviour/config.json` says
  how to compute its nine inputs the same way.
- `pip install pandas` is enough to read the examples.

Before building on the package, run `python deploy/check_handover.py` from the repository root.
It decodes one real frame through the detector ONNX using only the steps in `config.json` and
compares the boxes with the human labels and with the ultralytics decoder, loads the audio ONNX
and checks the preprocessing recipe gives the documented shape, round-trips the 24-byte record
with flags and severity, checks `rules.json` against the sweep's operating points, and runs one clip through the
behaviour ONNX against its scikit-learn copy. It should print 5 of 5 checks passed. Run on 3
December 2026: all five pass, the hand-decoded boxes match the ultralytics decoder exactly and
all eight pigs in the test frame.

Untested on hardware, to be listed as limitations in the paper. Detector INT8 accuracy and speed,
latency and power on a single-board computer, solar uptime for the three kit sizes, and SMS
delivery latency on a real network.

## What is next

The instructor's evaluation of 23 November and our point-by-point response are in
`reports/instructor_feedback_response_2026-11-23.md`. The items below reflect it.

1. Decide which fusion rules go in the paper table. Four (movement, call, combined, count) or all
   six. The script evaluates all six either way.
2. Edge Impulse profiles for both ONNX models (see Handover). These replace the Raspberry Pi
   measurements and give the detector's 8-bit numbers.
3. Systems track on the laptop. Delivery under emulated 2G and 4G links, SMS fallback latency,
   solar uptime for three kit sizes.
4. Fewer identity switches (tune the tracker, or use the fact that the pen always holds eight
   pigs).
5. Tell the group about the mislabelled clip 2019_11_11/000016, which affects any result that
   pairs its pixels with its labels.
6. Figures frozen 4 December, final presentation on 7 or 9 December, paper on 14 December.
