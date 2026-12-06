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

The smoke test prints `[PASS]`/`[FAIL]` per check (30 checks) and exits non-zero on any failure. It uses a fresh
pen name each run, so repeated runs never interfere. Every check is one of the manual steps below.

## 2. Manual walkthrough in the app

Open **AI Analysis** in the sidebar. For each step, choose the **Image / Video / Audio** tab, click
**browse your computer**, pick the file, set the **Pen / location label**, and click **Run AI analysis**.

### A. Detection (image)
Pen `Test A`, file `pig_pen_8_pigs.jpg`.
Expect: 8 green boxes drawn on the photo, **pig count 8**, each box at 79% or above.

### B. Tracking + behaviour (video), the main demo
Pen `Test B`, file `pig_clip_25s.mp4`. Wait about 20 s. The app reads the file's own frame rate, which is right for this
clip (stored at its true 6.04 fps). There is no frame-rate control.
Expect, in the result panel (three tabs: **Summary**, **Pigs**, **Details**; Summary opens first):
- Three tiles on top: **Pigs seen**, **Main activity** (the biggest share of the activity budget) and **Alert level**.
- The video plays with **coloured boxes over every pig**, each labelled `#<track id> <behaviour>`.
  Press play and the boxes follow the pigs; the colour of a track stays the same. **Full screen** keeps the boxes.
- **Pigs tab, tracked pigs table**: one row per track, with frames followed and time span. You will see about **9 tracks for 8 pigs**:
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

1. Nothing to click. With `PIGSENSE_AUTO_SEED_BASELINE=1` in `backend/.env`, the first upload for a new pen writes 240
   synthetic *normal* windows (the week of history the rules need by design). It never fakes a rule firing.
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
   leaves the machine.
4. The same data is available at `/api/event-summary?pen_id=<pen>` (JSON record, `binary_hex`, `binary_base64`, `message`).

**To send a real SMS through httpSMS** (your Android phone + SIM is the gateway): create an httpSMS account, install its app
on the phone and sign in, copy the API key, then put this in `backend/.env` and restart:

```
PIGSENSE_SUMMARY_PROVIDER=httpsms
PIGSENSE_HTTPSMS_KEY=<your key>
PIGSENSE_HTTPSMS_FROM=+250780000000     # the gateway phone's own number
PIGSENSE_HTTPSMS_TO=+250788123456       # a different phone that receives the summary
```

The line under the Send button then says "Clicking sends a real SMS" and the browser asks you to confirm. "Submitted" means httpSMS accepted it, not that
the phone delivered it; the gateway phone must be on, with signal and credit. Every send attempt is logged at
`/api/notifications/log` as `summary-httpsms`. `PIGSENSE_SUMMARY_PROVIDER=twilio` uses the existing Twilio settings instead;
the existing Twilio/email alert code is not touched by any of this.

### G. Large files
Videos up to **500 MB** are accepted (the original cap was 100 MB). A real 5-minute clip (about 213 MB) works but takes
a few minutes on CPU.

### H. Two whole clips with opposite behaviour (contrast)
Question: when the pigs really behave differently, does the pen budget move the right way? A 25-second excerpt is too
short to show it; two whole 5-minute clips are not. The dataset files claim 30 fps but were captured at 6.04 fps, so set
`PIGSENSE_SOURCE_FPS=6.04` in `backend/.env` first (the app has no frame-rate control), or run it hands-off against a
running server, which passes the rate itself:

```
python backend\scripts\contrast_demo.py --base http://127.0.0.1:8001 ^
    --clip <annotated>\2019_12_02\000005 --clip <annotated>\2019_12_02\000208
```

Each clip takes about 2 to 5 minutes on CPU. Measured result (share of pig-time, pooled over all pigs and frames):

| Clip | Source | rest | active | eat |
| --- | --- | --- | --- | --- |
| 2019_12_02/000005 | human labels | 0.42 | 0.57 | 0.27 |
| | model | 0.15 | 0.73 | 0.29 |
| 2019_12_02/000208 | human labels | 0.01 | 0.95 | 0.39 |
| | model | 0.04 | 0.82 | 0.41 |

Change from the first clip to the second: rest model -0.12 vs human -0.41; active model +0.09 vs human +0.38; eat model +0.12
vs human +0.12. **The direction is right on all three; the size is compressed (about a quarter to a third for rest and
active, full size for eating).** Say it that way in the demo. A clearer pair would use 2019_11_11/000028 (mostly asleep)
against 000208; it has not been downloaded.

### I. Camera and microphone (a screen playing pig footage in front of the camera)
On **AI Analysis**, the **Video** tab has **Record from your camera** and the **Audio** tab has **Record from your microphone**.
A recording simply becomes the selected file, then **Run AI analysis** treats it exactly like an upload, so you get the same
tracking overlay, tracked-pigs table, activity budget, fusion rules and Event summary.

1. Play the pig footage full screen on another device (a phone or laptop) and aim the computer's camera at it.
2. Video tab: pick the camera and a clip length (20 / 30 / 60 s or until you stop), keep **Also record sound** ticked, click
   **Start camera**, then **Stop recording** (or wait). Allow camera and microphone access when the browser asks.
3. Click **Run AI analysis**. The video is analysed first; the same recording's sound is then analysed on the same pen
   ("Sound from the same recording") and the Event summary updates to hold both.
4. The pen label works as for any upload. Clips are sampled by each frame's own timestamp (a browser
   recording has no fixed frame rate), so `PIGSENSE_SOURCE_FPS` does not apply to them.

What to know before relying on it:
- The browser needs `localhost` or HTTPS, and **FFmpeg must be on the PATH** so the sound can be decoded (`ffmpeg -version`).
- A phone screen filmed by a webcam is a degraded copy: lower resolution, moire, glare, and the detector's confidence and the
  behaviour labels drop. Fill the camera view with the footage and avoid reflections. A real pen camera is the intended input.
- **Sound is not identical to the file.** One recording's sound is scored as one call, and room sound, speaker quality and
  compression change the score. Measured: the same call scored P(negative) 0.10 as a file but 0.74 after being looped, compressed
  and re-recorded. Say so in the demo; use the audio **file** upload for the clean, repeatable number.
- Voice processing (noise suppression, echo cancellation, auto gain) is switched off for recording, because it is made for speech.
- Tested here with the browser's own recorder fed from the real footage and a real call (camera and microphone permission is
  blocked in the tool's browser pane), not with physical camera hardware. Do one run on your own machine before the demo.

### J. Live monitoring (real time, not an upload)
The **Live cameras & audio** page watches a camera continuously. It is the real-time counterpart of section B: while the
camera shows the live picture, it records back-to-back clips (10, 15, 30 or 60 s; default 15 s) and sends each finished clip
through exactly the same analysis as an upload, so every clip yields the tracking overlay, tracked pigs, activity budget,
fusion-rule status and Event summary (with the same dry-run **Send** button).

1. Open **Live cameras & audio**, choose the **Camera source** (the computer or USB camera, or a saved IP camera) and the
   **Pen/location**, then **Start camera**. Allow camera access when asked.
2. Leave **Keep analysing the camera in clips of ...** ticked. The tag on the picture counts the clip being recorded
   ("RECORDING CLIP 0:07 / 0:15"). When a clip ends the next starts at once and the finished one is analysed alongside it.
   If analysis is slower than the clip length, only the newest waiting clip is kept (the panel says how many were skipped).
3. The right-hand panel shows the latest analysed clip. Press play on it to see each pig's box, track id and behaviour.
   **Record & analyse a clip now** ends the current clip early; **Count pigs in one frame now** is the quick still-frame check.
4. **Start microphone** records 7-second sounds and scores each as one call on the same pen. A sound and a clip close in time
   fuse into one window; the Event summary then reads, for example, "Activity ... 1 call(s), 76% negative".
5. The picture is real time but the result is not: expect roughly the clip length plus 5 to 10 s of analysis before the panel
   updates. There are no live boxes drawn on the moving picture itself (boxes appear when you play the analysed clip).

Same cautions as I (FFmpeg for sound, screen-filmed footage is degraded, a re-recorded sound scores differently from the file).
Camera and microphone stop when the browser tab is hidden, by design, so keep the tab in front while monitoring.

## 3. Resetting

- One pen: delete `backend\data\pen_windows\<pen name with spaces as _>.json` (it is re-seeded on its next analysis).
- Everything (clean demo): stop the server, then delete the contents of `backend\data\` except `uploads\.gitkeep`
  (database, uploaded files, `pen_windows\`, results). `History` is then empty.

## 4. Known limits (by design, say them in the demo)

| Limit | Why |
| --- | --- |
| `call` / `combined` cannot fire from an upload | One audio file is scored as one call; the rule needs 5 or more. No call segmenter exists in farm-monitoring yet. |
| Resting pigs are often classified as `eat` / `investigating` | The 9-feature box model cannot separate lying, sleeping and standing well (macro-F1 about 0.32, documented in the main README). |
| Changes in behaviour show smaller than they are | Section H: the budget moves the right way between a restful and a busy clip, but by roughly a quarter to a third of the true change for rest/active. Read it as a direction, not a measurement. |
| About 9 tracks for 8 pigs (more on busy clips: 69 tracks on a crowded 5-minute clip) | The tracker is a simple greedy IoU matcher, not ByteTrack (`custom_models/_tracker.py`). |
| New pens have no baseline | Rules compare against the pen's own history (7 days on a real farm). `PIGSENSE_AUTO_SEED_BASELINE=1` supplies synthetic normal history for demos only. |
| Windows are per observation | A window is one video/image plus at most one audio clip. On a device sending one record per 5 minutes this is identical to 5-minute windows. |
| Video timing | Behaviour features need real time (a box every 0.5 s). The app trusts the file's own frame rate unless `PIGSENSE_SOURCE_FPS` is set, so mislabelled footage must be configured. |
| Sending is manual and latest-window only | The Send button sends the newest window's message. Auto-send and batching severity-1 windows into a daily summary are not built. The SMS carries the readable message; the 24-byte record is shown (hex/base64) but not yet sent over SMS. |
| Detector threshold | The code default is 0.25 (the value the model was evaluated at); `.env.example` sets 0.6 for the demo (best balance on the held-out clip). The Edge Impulse C++ export used 0.8. Accuracy numbers elsewhere are at 0.25. |

## 5. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `/api/status` shows `missing` or `not_configured` | `backend/.env` adapters not set, or the server was started before you created `.env`. Restart it. |
| Result lacks tracks / new UI missing | The server or browser is running old code. Restart the server and hard-refresh (Ctrl+F5). |
| `FileNotFoundError` for an `.onnx` file | Copy the model files per `backend/models/README.md`. |
| Port 8000 already in use | Use another port and pass `--base http://127.0.0.1:<port>` to the smoke test. |
| Speed / walk share look too high on dataset footage | The file's frame rate is wrong (the raw research clips claim 30 fps, truth is 6.04). Set `PIGSENSE_SOURCE_FPS=6.04` in `backend/.env` and restart. The result's Details tab shows `source fps` and `fps source` ("override" or "file"). A camera that writes its true frame rate needs nothing. |
| Send says "not configured" | `PIGSENSE_SUMMARY_PROVIDER` is `httpsms` but a setting is missing or a number is not like `+250788123456`. The message after clicking Send lists what is missing. |
| Camera or microphone button does nothing / "permission denied" | Allow camera and microphone for `localhost` in the browser's site settings; use `http://localhost` or HTTPS, not a LAN address. |
| Sound from a recording fails to analyse | FFmpeg is missing from the PATH. Install it and restart the server. |
| A rule "should" have fired but did not | Check `baseline_status` in the result: a field with no baseline at this hour of day cannot be scored. |

## 6. Five-minute demo order

1. **Image**: 8 pigs detected (A).
2. **Video**: press play, point at the boxes and track ids, the budget bars, and the track table with the identity switch (B).
3. **Audio**: one call scored, say why the call rule is inert (C).
4. **Fusion**: show the single stored window with both modalities (D).
5. **Rules**: upload normal, upload the 2-pig image twice, show the urgent alert (E).
6. **Summary and send**: show the Event summary card (message + 24-byte record), click Send (dry run, or a real SMS if httpSMS is set up) (F).
7. Optional: open Live cameras & audio, point the camera at a screen playing pig footage, and show the same panels arriving clip by clip (J).
8. Finish on the limits table: what is wired and tested versus what needs one more component.

## 7. The app map: what is used and what was removed

| Page | What it is for |
| --- | --- |
| **Overview** | Upload counts, recent activity, whether the vision and audio adapters are ready; shortcuts to AI Analysis and Farmer alerts |
| **AI Analysis** | The main page. Image / video / audio upload or one-off **camera / microphone recording**, pen label, and the results in three tabs: Summary (tracking video, spectrogram, activity budget, alert rules, **Event summary and Send**), Pigs, Details |
| **History** | Reopen any past result, including its overlay and summary |
| **Farmer alerts** | The alert inbox (where the urgent "fewer pigs" alert lands), message preview, email / Twilio connection status |
| **Live cameras & audio** | Real-time monitoring: live camera (computer, USB or saved IP camera) recorded in continuous clips, each analysed like an upload, plus the microphone on the same pen (section J) |
| **Model connections** | Status cards showing whether each adapter is ready, plus the "do not expose this publicly" note |

Removed from the app (still in the git history if ever wanted): the **Live farm demo** page (scripted scenarios over
documentary footage, with simulated analytics), the AI-generated fallback image, and the demo-footage downloader. The **Live
cameras & audio** page stays; it used to send one still frame every 8 s (so no tracking, budget or fusion) and now records clips
that go through the upload analysis (section J). The one synthetic thing left is the demo baseline (`PIGSENSE_AUTO_SEED_BASELINE`): it writes a week of normal history for a new pen so the rules have
something to compare with. It never makes a rule fire; real rules fire only on what a recording looks like against it.
