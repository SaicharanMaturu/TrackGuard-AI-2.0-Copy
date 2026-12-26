# OBS Studio Recording Setup Guide — TrackGuard AI 2.0

*Goal: clean 1080p 30 FPS screen capture + crisp voiceover with zero dropped frames or corrupted files.*

---

## 1. Scenes & Sources (Do This Once)
1. Open **OBS Studio** -> **Scenes** (`+` if empty, name it `RSKD Walkthrough`).
2. Under **Sources**:
   - Click `+` -> **Display Capture** -> pick your `1920x1080` monitor -> keep `Capture Cursor` checked.
   - Click `+` -> **Audio Input Capture** -> select your physical headset or laptop microphone explicitly (do not rely on `Default` if you have multiple mics).
3. In the **Audio Mixer** panel:
   - **Mute `Desktop Audio`** (prevents Windows notification chimes or background audio from bleeding into your recording).
   - Keep **Mic/Aux** unmuted.
   - Optional quick cleanup filter on Mic: click the `...` gear next to Mic -> **Filters** -> `+` **Noise Suppression (RNNoise / Good Quality)** to eliminate laptop fan hum.

---

## 2. Video & Output Settings (`File -> Settings`)
- **Video:**
  - Base (Canvas) Resolution: **`1920x1080`**
  - Output (Scaled) Resolution: **`1920x1080`** (1:1 crisp code text!)
  - Common FPS Values: **`30`**
- **Output -> Recording:**
  - Recording Format: **`Matroska Video (.mkv)`** *(Recommended so a sudden crash or freeze never corrupts the file; remux to `.mp4` right afterward in 2 seconds!)*
  - Video Encoder: **`x264`** or **`Hardware (QSV / NVENC)`**
  - Rate Control: **`CRF` (`18–20`)** or `CBR` (`6000–8000 Kbps`) — ensures razor-sharp VS Code text and small track ID boxes.
  - Recording Path: save to a spacious folder such as `D:\temp\recordings\` (make sure you have `>= 1 GB` free).
- **Hotkeys (Optional Comfort):**
  - `Ctrl + F9` -> **Start Recording**
  - `Ctrl + F10` -> **Stop Recording** (lets you start/stop cleanly without OBS flashing in the first/last frames).

---

## 3. Audio Level Calibration (30 Seconds Before Main Take)
1. Position your microphone `15–20 cm` off to the side of your mouth (reduces plosive pops on `P` / `T` sounds).
2. Speak two test sentences at your normal presentation volume (`"Hi, I'm Saicharan, and this is TrackGuard AI 2.0"`).
3. Watch the OBS **Mic/Aux meter**:
   - Ideal speech peaks sit solidly in the upper **green / lower yellow band (`-12 dB` to `-6 dB`)**.
   - Never let loud words slam into the **red (`0 dB` clipping)**. Lower Windows/OBS mic gain slightly if clipping occurs.

---

## 4. Two-Step Verification (Test Clip -> Final Remux & Check)
1. **15-Second Sanity Test:** Record 15s switching Terminal -> Browser -> VS Code, stop, and play back the video to confirm crisp readable font size, clean cursor visibility, and balanced audio.
2. **After Recording Full ~7-Minute Take:**
   - Convert `.mkv` -> `.mp4`: in OBS click **`File` -> `Remux Recordings`** -> select your `.mkv` -> **`Remux`** (lossless, takes `< 3` seconds).
   - Open the final `.mp4` in a media player and scrub-check **3 points**: `0:15` (Docker/health voiceover), `2:00` (annotated playback & IDs), and `6:30` (`pytest -q` & outro). Verify audio stays synced and total duration sits strictly between **`5:00` and `8:00`**.
3. **Upload Settings:** Upload to YouTube (or Google Drive) as **Unlisted** ("Anyone with the link can view — no sign-in required") and test the URL in an **Incognito/Private** browser window before submitting!
