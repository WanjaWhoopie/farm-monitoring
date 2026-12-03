# Testing guide: confirm the pipeline works

What you are confirming, end to end:

```
video upload ──> detector (YOLO11n) ──> tracker ──> 9 box features ──> behaviour model ──> pen activity budget ─┐
                                                                                                                ├─> one window ──> fusion rules ──> severity ──> alert
audio upload ──> spectrogram ──> valence model (EfficientNet-B0) ──> calls + negative-valence share ───────────┘
image upload ──> detector ──> pig count ───────────────────────────────────────────────────────────> (count rule)
```

There are three ways to test, from fastest to most visual. Do the first, then the third for the demo.

## 0. Setup

1. Model files must be in `backend/models/` (they are git-ignored). Follow `backend/models/README.md`.
2. Start the app: `start_windows.bat` (or `bash start_mac_linux.sh`), then open <http://127.0.0.1:8000>.
   If port 8000 is busy, start it on another port and use that port everywhere below, e.g.
   `cd backend` then `python -m uvicorn app.main:app --host 127.0.0.1 --port 8001`.
3. `backend/.env` must contain `PIGSENSE_VISION_ADAPTER=custom_models.vision_model` and
   `PIGSENSE_AUDIO_ADAPTER=custom_models.audio_model` (copied from `.env.example`).
   Check: <http://127.0.0.1:8000/api/status> shows `"status":"ready"` for both.

Test files live in `backend/tests/assets/`:

| File | What it is | Expected result |
| --- | --- | --- |
| `pig_pen_8_pigs.jpg` | One real frame, 8 pigs visible | 8 detections |
| `pig_pen_2_pigs.png` | A crop of that frame showing 2 pigs ("the camera sees fewer pigs") | 2 detections |
| `pig_clip_25s.mp4` | 25 s of real footage, same pen, stored with its **true** frame rate (6.04 fps) | ~9 tracks, a box every 0.5 s, budget sums to 100% |
| `pig_call.wav` | One real pig call (Soundwel, isolation context) | P(negative) about 0.10 |

## 1. Automated check (about 1 minute)

With the server running, from the `backend` folder:

```powershell
python scripts/smoke_test.py                       # default http://127.0.0.1:8000
python scripts/smoke_test.py --base http://127.0.0.1:8001
python -m pytest -q                                # the repo's own tests incl. video timing (run from the repo root)
```

The smoke test prints `[PASS]`/`[FAIL]` per check (28 checks) and exits non-zero on any failure. It uses a fresh
pen name each run, so repeated runs never interfere. Every check is one of the manual steps below.

## 2. Manual walkthrough in the app

Open **AI Analysis** in the sidebar. For each step, choose the **Image / Video / Audio** tab, click
**browse your computer**, pick the file, set the **Pen / location label**, and click **Run AI analysis**.

### A. Detection (image)
Pen `Test A`, file `pig_pen_8_pigs.jpg`.
Expect: 8 green boxes drawn on the photo, **pig count 8**, each box at 79% or above.

### B. Tracking + behaviour (video), the main demo
Pen `Test B`, file `pig_clip_25s.mp4`. Wait about 20 s.
Expect, in the result panel:
- The video plays with **coloured boxes over every pig**, each labelled `#<track id> <behaviour>`.
  Press play and the boxes follow the pigs; the colour of a track stays the same.
- **Tracked pigs table**: one row per track, with frames followed and time span. You will see about **9 tracks for 8 pigs**:
  one pig can be lost for a moment and re-found under a new id (the table shows when each track starts and ends). That is the
  simplified tracker's known limit, shown on purpose, not hidden.
- **Pen activity budget**: seven bars (sleep, investigating, eat, standing, lying, walk, drink) adding up to 100%.
  It is the share of pig-time: every detected pig in every sampled frame counts once, as in farm-monitoring's
  `detector_eval.py`. (Averaging per-track shares instead would let a lost-and-refound pig's short fragments count as whole pigs.)
- **Fusion rules: not evaluated yet**. A brand-new pen has no history, so no rule can fire. That is correct.

### C. Audio (valence)
Pen `Test C`, file `pig_call.wav`.
Expect: `P(negative valence)` about 0.10 and the note that one clip is one call, so the call rule (needs 5 or more calls in
a window) cannot fire by itself. The file comes from an isolation context, which the dataset labels negative, but the
audio model transfers poorly across recording teams (about 0.5 macro-F1 on a new team, see the main README). One call proves the
pipeline runs, not that the model is right.

### D. Video and audio fuse into one window
Use the **same pen** for both, within the same 5-minute slot of the clock (slots end at :00, :05, :10, ...; if you
cross one, the two uploads land in separate windows): upload `pig_clip_25s.mp4`, then `pig_call.wav`, pen `Test D`.
Then check the stored window (this is the proof both modalities landed in one record):

```powershell
Get-Content backend\data\pen_windows\Test_D.json
```

Expect **one** entry containing both vision fields (`pigs_seen`, `motion_px_s`, `sleep`, `eat`, ...) and audio fields
(`calls`, `neg_valence`). Uploading them at the same instant also works (they are serialized per pen by a lock).
A second video (or second image) in the same 5 minutes starts the **next** window instead of overwriting the first.

### E. The rules fire, from real uploads (the alert demo)
Pen `Test E` for every step.

1. Click **Seed demo baseline for this pen**. This writes 240 synthetic *normal* windows (the week of history the rules need
   by design). It never fakes a rule firing. A toast confirms it.
2. Upload `pig_pen_8_pigs.jpg`. Expect: **Fusion rules: normal**, nothing fired (8 pigs matches the baseline).
3. Upload `pig_pen_2_pigs.png` (first time). Expect: pig count 2, **nothing fired yet**. The rule needs the condition in
   2 of the last 3 windows, so one odd reading is not an alarm.
4. Upload `pig_pen_2_pigs.png` again. Expect: **Fusion rules: urgent, fired: count**, and the guidance
   "Fewer pigs seen than expected".
5. Open **Farmer alerts**: a new **urgent** entry "Fewer pigs seen than expected" for `Test E`.

Why only `count` can be shown this way: it is the one rule a real upload can trigger cleanly. `movement`, `rest` and
`feeding` depend on the behaviour model, which is weakest on still postures (it often calls resting pigs "eat" or
"investigating"). `call` and `combined` need 5 or more calls in a window, which needs a call detector that does not exist yet.
Both are real limits of the models, listed below, not of the wiring.

### F. Event summary and the send step (the last step)
Every upload shows an **Event summary** card: the plain-text message a farmer would get, the **24-byte record** as hex
(the only thing that leaves the farm, per farm-monitoring's `deploy/event_record.md`), and the delivery rule from `rules.json`
(severity 2-3 "send at once", severity 1 "daily summary", severity 0 "routine record").

1. Upload the video, then the audio, for the **same pen** (step D). The card on the last result is one summary covering
   pigs seen, the top three behaviours, and the audio call count with its negative share.
2. For an urgent one, run step E: after the second 2-pig upload the card says **URGENT**, "Fewer pigs seen than expected",
   "send at once".
3. Click **Send latest summary for this pen**. With the default settings the answer is **Not sent (dry run)** and nothing
   leaves the machine. The status line under the button always says which delivery mode is active before you click.
4. The same data is available at `/api/event-summary?pen_id=<pen>` (JSON record, `binary_hex`, `binary_base64`, `message`).

**To send a real SMS through httpSMS** (your Android phone + SIM is the gateway): create an httpSMS account, install its app
on the phone and sign in, copy the API key, then put this in `backend/.env` and restart:

```
PIGSENSE_SUMMARY_PROVIDER=httpsms
PIGSENSE_HTTPSMS_KEY=<your key>
PIGSENSE_HTTPSMS_FROM=+250780000000     # the gateway phone's own number
PIGSENSE_HTTPSMS_TO=+250788123456       # a different phone that receives the summary
```

The status line then says "Clicking sends a real SMS" and asks you to confirm. "Submitted" means httpSMS accepted it, not that
the phone delivered it; the gateway phone must be on, with signal and credit. Every send attempt is logged at
`/api/notifications/log` as `summary-httpsms`. `PIGSENSE_SUMMARY_PROVIDER=twilio` uses the existing Twilio settings instead;
the existing Twilio/email alert code is not touched by any of this.

### G. Large files
Videos up to **500 MB** are accepted (the original cap was 100 MB). A real 5-minute clip (about 213 MB) works but takes
a few minutes on CPU.

## 3. Resetting

- One pen: delete `backend\data\pen_windows\<pen name with spaces as _>.json`, or click **Seed demo baseline** again
  (it overwrites that pen's history).
- Everything: delete `backend\data\pen_windows\*.json`. Uploaded files and results are in `backend\data\` and the
  **History** page.

## 4. Known limits (by design, say them in the demo)

| Limit | Why |
| --- | --- |
| `call` / `combined` cannot fire from an upload | One audio file is scored as one call; the rule needs 5 or more. No call segmenter exists in farm-monitoring yet. |
| Resting pigs are often classified as `eat` / `investigating` | The 9-feature box model cannot separate lying, sleeping and standing well (macro-F1 about 0.32, documented in the main README). |
| About 9 tracks for 8 pigs | The tracker is a simple greedy IoU matcher, not ByteTrack (`custom_models/_tracker.py`). |
| New pens have no baseline | Rules compare against the pen's own history (7 days on a real farm). The seed button supplies synthetic normal history for demos only. |
| Windows are per observation | A window is one video/image plus at most one audio clip. On a device sending one record per 5 minutes this is identical to 5-minute windows. |
| Video timing | Behaviour features need real time (a box every 0.5 s). The app trusts the file's frame rate unless `PIGSENSE_SOURCE_FPS` is set, so mislabelled footage must be configured. |
| Sending is manual and latest-window only | The Send button sends the newest window's message. Auto-send and batching severity-1 windows into a daily summary are not built. The SMS carries the readable message; the 24-byte record is shown (hex/base64) but not yet sent over SMS. |
| Detector threshold | The webapp uses 0.25 (the validated value). The Edge Impulse C++ export used 0.8; accuracy numbers elsewhere are at 0.25. |

## 5. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `/api/status` shows `missing` or `not_configured` | `backend/.env` adapters not set, or the server was started before you created `.env`. Restart it. |
| Result lacks tracks / new UI missing | The server or browser is running old code. Restart the server and hard-refresh (Ctrl+F5). |
| `FileNotFoundError` for an `.onnx` file | Copy the model files per `backend/models/README.md`. |
| Port 8000 already in use | Use another port and pass `--base http://127.0.0.1:<port>` to the smoke test. |
| Speed / walk share look too high on dataset footage | The file's frame rate is wrong (the research clips claim 30 fps, truth is 6.04). Set `PIGSENSE_SOURCE_FPS=6.04` in `backend/.env` and restart. The result shows `source fps` and `fps source` so you can see which was used. A camera that writes its true frame rate needs nothing. |
| Send says "not configured" | `PIGSENSE_SUMMARY_PROVIDER` is `httpsms` but a setting is missing or a number is not like `+250788123456`. The status line lists what is missing. |
| Console shows `demoRAF is not defined` | Existing bug in the scripted demo page's unload handler. Harmless, unrelated to the models. |
| A rule "should" have fired but did not | Check `baseline_status` in the result: a field with no baseline at this hour of day cannot be scored. |

## 6. Five-minute demo order

1. **Image**: 8 pigs detected (A).
2. **Video**: press play, point at the boxes and track ids, the budget bars, and the track table with the identity switch (B).
3. **Audio**: one call scored, say why the call rule is inert (C).
4. **Fusion**: show the single stored window with both modalities (D).
5. **Rules**: seed, upload normal, upload the 2-pig image twice, show the urgent alert (E).
6. **Summary and send**: show the Event summary card (message + 24-byte record), click Send (dry run, or a real SMS if httpSMS is set up) (F).
7. Finish on the limits table: what is wired and tested versus what needs one more component.
