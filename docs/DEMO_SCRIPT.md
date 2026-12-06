# PigSense demo script (about 5 minutes)

Spoken lines are in quotes. Actions are in brackets. Setup is in `DEMO_GUIDE.md`: fresh data, one pen name (`Demo Pen 1`),
app open on <http://127.0.0.1:8001>, the phone in frame if you use a real SMS.

## 1. The problem (0:00 to 0:30)

[Overview page, then Model connections.]

"Many small farms have a weak connection and nobody watching the pens overnight. PigSense runs entirely on the farm.
Here both models, the pig detector and the sound model, are loaded and running locally. Nothing goes to a cloud."

## 2. One upload: what the camera saw and what the microphone heard (0:30 to 2:00)

[AI Analysis, Video tab. Pen name `Demo Pen 1`. Drop in the 25-second video, click **Add a sound recording**, pick the pig call,
click **Run AI analysis**. While it runs:]

"This is 25 seconds of real pen footage and one recorded pig call. I am sending them together, so the result describes the
pen at that moment, not two separate files."

[Result appears. Press play on the video. Point at the boxes.]

"Each pig is found and followed, with a number and what it is doing: investigating, eating, drinking. The headline numbers:
eight pigs seen, mostly investigating, alert level normal."

[Click **Full screen** on the video, play a few seconds, exit.]

"The tracking stays on when I zoom in."

[Point at the spectrogram on the Summary tab, press play on its player.]

"This is what the sound model heard: a one-second picture of the call, pitch going up, time to the right. The line follows the
audio. The model says this call sounds calm, about 10% chance of distress."

[Point at the activity bars.]

"And the share of the pigs' time on each behaviour: the pen's activity budget."

## 3. The event summary (2:00 to 3:00)

[Stay on Summary. Point at the event summary card.]

"All of that becomes one short message: the pen, the time, NORMAL, the pigs seen, the activity, the number of calls and how
many sounded negative. Next to it is a 24-byte record carrying the same data. As JSON it would be hundreds of bytes, and the
video was megabytes. That small record is what has to cross a weak link."

"No AI writes this text. The models produce numbers, the alert rules compare them with what is normal for this pen, and a
fixed template turns the result into the message."

## 4. An alert (3:00 to 4:15)

[Image tab. Upload the 2-pig image. Run. Then upload it again and Run.]

"To show an alert I cropped the pen to two pigs. This is a simulated problem, and the detector is right about what it sees."

[First run: normal.]

"One low reading is not enough. The rule needs two of the last three windows, so it does not raise a false alarm."

[Second run: URGENT, count rule.]

"The second reading confirms it. Fewer pigs than expected, urgent, send at once, and the message says to check the pen."

## 5. Delivery (4:15 to 4:50)

[Click **Send latest summary for this pen**, confirm.]

"The last step is the farmer's phone. It is a plain text message, so it works on any phone with signal."

[Real: show the phone. Dry run: say "this is a dry run, here is the exact text that would be sent".]

[Farmer alerts page.]

"The same event is kept in the inbox."

## 6. Close (4:50 to 5:15)

"Models running on the farm, a 24-byte event instead of video, and an SMS the farmer can act on. The model size, speed and
compression results and the low-bandwidth tests come from the research report." [Show those from the report or slides.]

## Do not say

- That the 2-pig alert is a real incident: it is simulated.
- That the app shows store-and-forward queuing, network tests or solar results: those come from the report.
- That the pen history is a real week: a new pen gets stand-in normal history automatically.
