# PigSense demo: files and recording guide

The word-for-word narration is in `DEMO_SCRIPT.md`.

Everything for the recording is in this folder. The "you will see" lines are measured results from a rehearsal of this exact
sequence on 5 Dec 2026 with the detector threshold at 0.6 (the value chosen from a sweep against human-drawn boxes).

## The point of the demo (from the proposal)

The proposal's end goal: an **offline-first, resource-aware multimodal pipeline**. Vision and audio models run locally, the pen is
reduced to a **compact summary**, and an **alert reaches the farmer by SMS** even where the network is weak. Its three questions:

1. Can lightweight models recognise behaviour (video) and distress (audio) on unseen data?
2. What do model size, speed and accuracy cost when compressed?
3. Can an event-based design deliver summaries and alerts on a low-bandwidth link?

The app can show **1 and 3 live** (video + audio in, a 24-byte event, an SMS out). Question 2 and the network and solar tests are
research results: show them from the report or slides, not from the app (see "What not to claim").

## Files in this folder

| File | Upload on (AI Analysis tab) | What it is |
| --- | --- | --- |
| `1_video_pig_pen_25s.mp4` | **Video** tab, the main drop zone | 25 s of real Edinburgh pen footage, 8 pigs, true 6.04 fps |
| `2_audio_pig_call.wav` | **Video** tab, **Add a sound recording** button (so it goes in with the video) | One real pig call, calm (10% chance of distress) |
| `3_image_fewer_pigs_simulated_anomaly.png` | **Image** (upload twice) | The same pen cropped to 2 pigs. **A simulated anomaly**, say so on camera |
| `optional_image_8_pigs.jpg` | **Image** | Single frame, 8 pigs. Only for a quick "detection" aside; images give no activity budget |

Source copies live in `backend\tests\assets\` (also used by the tests; do not delete them).

## Before you press record

1. Start the app on a free port: `start_windows.bat 8001` and open <http://127.0.0.1:8001>.
2. `backend\.env` has `PIGSENSE_DETECTOR_CONF=0.6`. After the video runs, the results show a **Detector threshold 0.6** tile.
3. **Start from empty data** every take: close the app and delete `backend\data\pigsense.db`, `backend\data\uploads` and
   `backend\data\pen_windows` (currently clean). The Overview should show 0 uploads. Or use a new pen name each take.
4. Open the sidebar page **Model connections**: both adapters should say ready.
5. SMS (decide now):
   - **Real SMS (best for the recording):** Android phone with a SIM and the httpSMS app; put the provider values in
     `backend\.env` (`PIGSENSE_SUMMARY_PROVIDER=httpsms`, `PIGSENSE_HTTPSMS_KEY`, `PIGSENSE_HTTPSMS_FROM`, `PIGSENSE_HTTPSMS_TO`),
     restart, and check the Event summary status line says "Clicking sends a real SMS". Keep the receiving phone in frame.
   - **Dry run (nothing configured):** Send shows "Not sent (dry run)" and the exact text. Say it is a dry run.
   Real SMS was never sent from this machine; test it once before recording.
6. Use **one pen label for the whole take**, e.g. `Demo Pen 1`, typed once in **Pen / location label**.

## The recording (about 5 to 6 minutes)

| # | Scene | Do | You will see | Say |
| --- | --- | --- | --- | --- |
| 1 | The problem | Overview page, then Model connections | Both models ready, "Running locally" | "Smallholder farms have weak connectivity and no one watching overnight. This runs on the farm, no cloud." |
| 2 | Video and sound together | **Video** tab: upload file 1 in the drop zone, click **Add a sound recording** and pick file 2, then **Run AI analysis** (10 to 20 s). Press play on the video; use **Full screen** on the video to zoom (the boxes stay on) | Boxes with track ids and behaviour labels over the video; key figures (Pigs seen 8, Main activity investigating 44%, Alert level normal); the **Summary** tab already holds the alert rules, event summary, the spectrogram (what the model heard, with a line that moves as you play the sound) and the activity budget; **Pigs** tab: tracked-pigs table (9 tracks for 8 pigs); **Details** tab: detector threshold 0.6 | "One upload holds both what the camera saw and what the microphone heard: pigs tracked, behaviour classified, and the call judged calm or distressed." |
| 3 | Event summary | Stay on the **Summary** tab (no scrolling or tab switching needed) | `PigSense Demo Pen 1 <time>: NORMAL`, "Nothing unusual for this pen. Pigs seen: 8. Activity: investigating 44%, eat 30%, drink 9%. 1 call(s), 10% negative." and "24-byte record ... the same data as JSON is N bytes" | "The whole 25 seconds of video and sound becomes one text message and a 24-byte record. That is what crosses a weak link, not the video." |
| 4 | How the message is made | Stay on the summary | | "No AI writes this. The models produce numbers, the alert rules check them against the pen's normal, and a fixed template turns the numbers into the message." |
| 5 | Live path (optional) | **Live cameras & audio**, play the video on another device, point the camera at it, Start | Each clip is analysed like an upload; counts and tracks appear | "Same pipeline on a live feed, not just files." Rehearse once first; no real camera was tested here. |
| 6 | An anomaly (simulated) | **Image** tab, upload file 3, Run. Then upload file 3 again, Run | First run: Pigs seen 2, still NORMAL. Second: **URGENT**, rule fired: count, "Fewer pigs seen than expected. Pigs seen: 2... Please check the pen.", delivery "send at once", a Farmer alert is created | "I cropped the pen to 2 pigs to simulate a problem; the detector is right about what it sees. One low reading is not enough, the rule needs 2 of the last 3 windows, so it does not cry wolf. The second one fires." |
| 7 | Delivery | Click **Send latest summary for this pen**, confirm | Real: "Submitted" and the SMS arrives on the phone. Dry run: "Not sent (dry run)" with the same text | "Last step: the alert reaches the farmer's phone as a plain SMS." |
| 8 | Inbox | **Farmer alerts** | The urgent alert with its message preview | "Same event, kept in the inbox." |
| 9 | Close | Back to Overview or slides | | "Models on the farm, a 24-byte event instead of video, an SMS the farmer can act on." Then show the results from the report (below). |

## What not to claim

- The anomaly in scene 6 is **simulated** (cropped image), the same idea as the proposal's injected anomalies. Do not present it as
  a real incident.
- A new pen is given stand-in normal history automatically on its first analysis (`PIGSENSE_AUTO_SEED_BASELINE=1`), not a week of real data.
- The app does **not** show store-and-forward queuing, tc-netem delivery tests, solar uptime or Pi power. Those are report
  results; show them from the report.
- Pi 4 profiling (Edge Impulse, unoptimised float32): about 3.6 s per frame on CPU and 0.6 s with the accelerator. Quote it
  from `deploy/detector/config.json` in the research repo, not from the app, and say INT8 was not available for the upload.
- Behaviour labels are rough on resting pigs; the budget moves the right way but smaller than the truth.
- The tracker can show more tracks than pigs (9 for 8): a lost-and-refound pig gets a new id. Pigs seen (8) is the headcount.
- Detector accuracy: at 0.6 on the held-out clip, precision 0.996 and recall 0.993 (the default 0.25 gives 0.980 and 0.996).
  The 0.8 value from the Edge Impulse export misses about 2 of 8 pigs per frame and is not recommended.

## If something goes wrong

- Port 8000 is used by another project here, so use 8001.
- A stale page after edits: hard refresh (Ctrl+F5).
- Video analysis slow the first time: the models load on first use; rerun.
- Real SMS says "not configured": the `.env` values are missing or the app was not restarted.
