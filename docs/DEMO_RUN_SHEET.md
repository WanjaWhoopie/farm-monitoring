# Demo run sheet (record from this)

Everything below was rehearsed end to end through the same endpoints the app uses; the "what you will see" lines are the
measured results, not guesses.

## 0. Before you press record

1. Start the app. Port 8000 on this machine is used by another project (`hub.main`), so use 8001:
   `start_windows.bat 8001`, then open <http://127.0.0.1:8001>. (First run installs the packages; that takes a few minutes.)
2. Check the sidebar page **Model connections** shows both adapters as ready.
3. Start from empty data. Close the app, then delete `backend\data\pigsense.db`, `backend\data\uploads` and
   `backend\data\pen_windows`. The Overview should show 0 uploads. Use the **same clean start before every take**, or use a new
   pen name each time (the alert inbox and uploads list keep everything otherwise).
4. SMS: decide dry run or real (section 3). Dry run needs nothing.

## 1. The files (all in `backend\tests\assets\`)

Full folder: `C:\Users\kadim\Desktop\Codes\farm-monitoring-webapp\backend\tests\assets\`

| Order | File | Upload on (AI Analysis tab) | What it is |
| --- | --- | --- | --- |
| 1 | `pig_pen_8_pigs.jpg` | **Image** | One real frame, 8 pigs |
| 2 | `pig_clip_25s.mp4` | **Video** | 25 s of real footage (true 6.04 fps stored), leave Frame rate on "Use the file's own frame rate" |
| 3 | `pig_call.wav` | **Audio** | One real pig call |
| 4 and 5 | `pig_pen_2_pigs.png` (twice) | **Image** | The same pen with only 2 pigs in view ("the camera sees fewer pigs") |

Every message starts with a header line, `PigSense <pen> <time>: NORMAL` (or URGENT), then the text shown below.

Use **one pen label for the whole run**, for example `Demo Pen 1`, typed once in **Pen / location label**. The label is what
ties the uploads into one pen's history.

## 2. The run, step by step

| Step | Do this | You will see | Say |
| --- | --- | --- | --- |
| A | AI Analysis, set the pen, click **Seed demo baseline for this pen** | Message: "Seeded 240 normal windows" | "A real farm has a week of history; this stands in for it so the rules have something to compare with. It never makes a rule fire." |
| B | **Image**, upload file 1, **Run AI analysis** | 8 detections drawn on the picture. SMS text: `Nothing unusual for this pen. Pigs seen: 8. No audio this window.` | "Detection and counting." |
| C | **Video**, upload file 2, run (about 10 to 20 s). Press play | Boxes with track ids and behaviours over the playing video; tracked-pigs table; activity budget (investigating 44%, eat 30%, drink 9%); SMS text with the activity line | "Tracking and the pen activity budget." |
| D | **Audio**, upload file 3, run | Valence 0.099 (calm), 1 call. The Event summary now reads `... Activity: investigating 44%, eat 30%, drink 9%. 1 call(s), 10% negative.` | "Sound joins the same window as the video: one summary holding both." |
| E | **Image**, upload file 4 (2 pigs), run | Pigs seen: 2, **still NORMAL** | "One low reading is not enough. The rule needs two of the last three windows." |
| F | **Image**, upload file 4 again, run | Fusion rules: **urgent**, fired: count. SMS text: `PigSense Demo Pen 1 <time>: URGENT` then `Fewer pigs seen than expected. Pigs seen: 2. No audio this window. Please check the pen.` Delivery: send at once. A Farmer alert is created | "The rule fires, and the summary is what the farmer gets." |
| G | Click **Send latest summary for this pen** | Dry run: "Not sent (dry run)". Real SMS: see section 3 | "Last step: the summary goes out." |
| H | Open **Farmer alerts** | The urgent "Fewer pigs seen than expected" alert, with its message preview | "Same event in the inbox." |

Optional: **Live cameras & audio** (point the camera at a screen playing pig footage). Each clip is analysed like an upload;
see `TESTING_GUIDE.md` section J. Not tested here with a real camera, so rehearse it once first.

## 3. The SMS step

The sending is built and tested (dry run by default). Real delivery needs your own account details in `backend\.env`
(never in chat). Two options:

**A. httpSMS (an Android phone with a SIM acts as the sender)**
1. Install the httpSMS app on the Android phone, sign in at httpsms.com, and copy your API key.
2. Add to `backend\.env`, using phone numbers with the country code (like `+250788123456`):
   ```
   PIGSENSE_SUMMARY_PROVIDER=httpsms
   PIGSENSE_HTTPSMS_KEY=your key
   PIGSENSE_HTTPSMS_FROM=the gateway phone's number
   PIGSENSE_HTTPSMS_TO=the phone that should receive the summary (a different phone)
   ```
3. Restart the app. Under the Event summary the status line should say "Clicking sends a real SMS". Clicking Send asks you to
   confirm, then shows "Submitted". The phone must be on with signal and credit; "Submitted" means httpSMS accepted it.

**B. Twilio (the existing setup, untouched)**: set `PIGSENSE_SUMMARY_PROVIDER=twilio` plus the existing `PIGSENSE_TWILIO_SID`,
`PIGSENSE_TWILIO_TOKEN`, `PIGSENSE_TWILIO_FROM` and `PIGSENSE_NOTIFY_SMS_TO`.

Right now none of these are set, so Send is a dry run. The text that would be sent is exactly the "SMS text" shown at each step.

## 4. Known rough edges to avoid or explain on camera

- Step E says "Nothing unusual" while showing 2 pigs. That is the persistence rule working (one reading is never enough),
  but the wording reads oddly. Say so, or ask for the wording to be changed to "pig count low, watching".
- The tracker may show more tracks than pigs (9 for 8). A lost-and-refound pig gets a new id; the page says so.
- Behaviour labels are rough on resting pigs; the budget moves the right way but smaller than the truth (guide section H).
- Press play on the video yourself; the overlay follows the playhead.
