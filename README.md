# Project 8 — The Wake-Up Alarm

ENGR-126 · Vibe Coding with AI · VCU College of Engineering

A webcam program that tells a normal blink apart from eyes that stay closed.
If your eyes stay closed for about 3 seconds it plays three beeps and a woman's
voice saying "wake up, wake up, wake up", repeating louder each round, and
stops the moment your eyes open.

> **Classroom prototype only.** Test it sitting at a desk. It is not a safety
> device and must never be used while driving a vehicle.

## Files

| File | What it is |
|---|---|
| `wake_up_alarm.py` | The program. Settings are at the top. |
| `setup_once.py` | One-time downloader for the face model and Piper voice. |
| `requirements.txt` | The packages to install. |
| `models/`, `voices/`, `sounds/` | Created automatically by `setup_once.py`. |

## Setup in PyCharm (one time, needs internet)

1. **File → New Project**, name it `wake_up_alarm`, and choose a **Python 3.12**
   interpreter (Project venv). Python 3.13 may also work, but 3.12 is the safe
   choice for MediaPipe on Windows.
2. Copy `wake_up_alarm.py`, `setup_once.py` and `requirements.txt` into the
   project folder.
3. Open the **Terminal** tab at the bottom of PyCharm and run:

   ```
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python setup_once.py
   ```

   The last command downloads about 70 MB and creates
   `sounds/wake_up_voice.wav` with Piper.

**Reusing your Project 5 Piper voice:** copy that voice's `.onnx` and
`.onnx.json` files into a `voices` folder inside this project and set
`VOICE_NAME` at the top of `wake_up_alarm.py` to the file name without `.onnx`.
`setup_once.py` will skip the voice download and use your files.

## Run it (no internet needed)

Right-click `wake_up_alarm.py` → **Run 'wake_up_alarm'**, or type
`python wake_up_alarm.py` in the Terminal. Turn the laptop volume up.

Click the video window first, then:

| Key | Action |
|---|---|
| `C` | Calibrate to your eyes (keep them open for 2 seconds) |
| `Q` or `Esc` | Quit |

## Test checklist

| Test | Expected |
|---|---|
| Blink normally 10 times | No alarm |
| Close eyes for 1–2 seconds | Yellow bar fills partway, no alarm |
| Close eyes for 3+ seconds | Three beeps, then the voice |
| Keep eyes closed | Warning repeats: 15%, 30%, 50%, 75%, 100% volume |
| Open eyes | Sound stops at once |
| Turn Wi-Fi off and run again | Works the same |

## If something goes wrong

| Problem | Fix |
|---|---|
| `pip` cannot find `mediapipe` | Your Python is too new. Use Python 3.12 for the project interpreter. |
| "face model file is missing" | Run `python setup_once.py` with internet. |
| "BEEPS ONLY" warning | The Piper voice did not load. Run `python setup_once.py`; read the reason it prints. |
| Alarm goes off with eyes open, or never goes off | Press `C` to calibrate, or change `EAR_THRESHOLD` (try 0.15–0.25). Glasses glare and dim rooms lower the EAR. |
| "Could not open the webcam" | Close Zoom/Teams/Camera, check Windows camera privacy settings, or set `CAMERA_INDEX = 1`. |
| No sound | Check the Windows output device and volume. The first round is quiet on purpose. |
