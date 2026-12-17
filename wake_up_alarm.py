"""
==============================================================================
ENGR-126 - Vibe Coding with AI - VCU College of Engineering
PROJECT 8 - KEEPING A SLEEPY DRIVER AWAKE: "THE WAKE-UP ALARM"
==============================================================================

WHAT THIS PROGRAM DOES
    1. Opens the laptop webcam.
    2. Uses MediaPipe face tracking to find the eyes.
    3. Measures how "open" the eyes are (the Eye Aspect Ratio, or EAR).
    4. A normal blink (a fraction of a second) is ignored.
    5. If the eyes stay closed for about 3 seconds WITHOUT a break:
           beep, beep, beep, then a woman's voice: "wake up, wake up, wake up"
       ...repeated over and over, LOUDER each time...
    6. The instant the eyes are seen open again, the alarm stops.

IMPORTANT SAFETY NOTE
    This is a CLASSROOM PROTOTYPE that is tested sitting at a desk.
    It is NOT a safety device and must NEVER be used while driving a vehicle.

HOW TO RUN (short version - the README has the full steps)
    1. pip install -r requirements.txt
    2. python setup_once.py        (one time, needs internet)
    3. python wake_up_alarm.py     (works offline from now on)

KEYS WHILE THE VIDEO WINDOW IS SELECTED
    Q or ESC = quit        C = calibrate to YOUR eyes (keep them open)
==============================================================================
"""

import math
import subprocess
import sys
import time
import wave
from pathlib import Path

import cv2                 # OpenCV: webcam + drawing on the video window
import mediapipe as mp     # MediaPipe: finds the face landmarks
import numpy as np         # NumPy: sound is just a long list of numbers
import sounddevice as sd   # Plays those numbers through the speakers

# ============================================================================
# SETTINGS - everything you might want to change is right here
# ============================================================================

# ---- Camera ----------------------------------------------------------------
CAMERA_INDEX = 0            # 0 = built-in webcam. Try 1 if you have two cameras.
FRAME_WIDTH = 640           # A small picture keeps the program fast.
FRAME_HEIGHT = 480

# ---- Drowsiness rules ------------------------------------------------------
EYES_CLOSED_SECONDS = 3.0   # Eyes must stay closed this long to start the alarm.
EAR_THRESHOLD = 0.20        # EAR below this number = "eyes closed".
                            # (Press C in the program to set this for your eyes.)
OPEN_FRAMES_TO_CONFIRM = 2  # Eyes must look open for this many video frames in
                            # a row before we believe it. 2 frames is about
                            # 1/15 of a second, so it still feels instant, but
                            # one glitchy frame cannot fool the program.

# ---- Calibration (the C key) -----------------------------------------------
CALIBRATION_SECONDS = 2.0   # How long to measure your open eyes.
CALIBRATION_FACTOR = 0.72   # New threshold = 72% of your normal open-eye EAR.

# ---- Alarm sound -----------------------------------------------------------
BEEP_COUNT = 3              # Three beeps...
BEEP_FREQUENCY_HZ = 1000    # ...at this pitch...
BEEP_SECONDS = 0.20         # ...each this long...
BEEP_GAP_SECONDS = 0.12     # ...with this much silence between them.
PAUSE_AFTER_VOICE_SECONDS = 0.30   # Short breath before the warning repeats.

# The alarm gets louder every time it repeats. 1.0 = full volume.
# Round 1 plays at 15%, round 2 at 30% ... and it stays at 100% after that.
VOLUME_STEPS = [0.15, 0.30, 0.50, 0.75, 1.00]

# ---- Piper voice -----------------------------------------------------------
VOICE_TEXT = "Wake up! Wake up! Wake up!"
VOICE_NAME = "en_US-amy-medium"     # "Amy" is a woman's voice.
                                    # Using a different Piper voice from
                                    # Project 5? Copy its .onnx and .onnx.json
                                    # files into the voices folder and put its
                                    # name here.

# ---- Files and folders (all inside the project folder) ----------------------
PROJECT_FOLDER = Path(__file__).resolve().parent
MODELS_FOLDER = PROJECT_FOLDER / "models"
VOICES_FOLDER = PROJECT_FOLDER / "voices"
SOUNDS_FOLDER = PROJECT_FOLDER / "sounds"

FACE_MODEL_FILE = MODELS_FOLDER / "face_landmarker.task"        # MediaPipe
VOICE_MODEL_FILE = VOICES_FOLDER / f"{VOICE_NAME}.onnx"         # Piper voice
VOICE_CONFIG_FILE = VOICES_FOLDER / f"{VOICE_NAME}.onnx.json"   # Piper voice
VOICE_WAV_FILE = SOUNDS_FOLDER / "wake_up_voice.wav"            # made by Piper

# ---- Eye landmark numbers --------------------------------------------------
# MediaPipe gives 478 numbered dots on the face. These six dots outline each
# eye, in this order:
#     [outer corner, top-1, top-2, inner corner, bottom-2, bottom-1]
RIGHT_EYE_POINTS = [33, 160, 158, 133, 153, 144]
LEFT_EYE_POINTS = [362, 385, 387, 263, 373, 380]

# ---- Colors for drawing (OpenCV uses Blue, Green, Red order) ----------------
GREEN = (0, 200, 0)
YELLOW = (0, 220, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

WINDOW_TITLE = "Wake-Up Alarm - CLASSROOM PROTOTYPE (not for driving)"


# ============================================================================
# PART 1 - MEASURING THE EYES
# ============================================================================

def eye_aspect_ratio(eye_points):
    """
    Return the Eye Aspect Ratio (EAR) for one eye.

    eye_points is a list of six (x, y) pixel positions:

                p2    p3
          p1 *            * p4        EAR =  (p2-p6 height) + (p3-p5 height)
                p6    p5                     -------------------------------
                                                  2 x (p1-p4 width)

    An open eye is "tall", so EAR is around 0.25 to 0.35.
    A closed eye is "flat", so EAR drops to around 0.10 or lower.
    Because it is a RATIO (height divided by width), it barely changes when
    you lean closer to or farther from the camera.
    """
    p1, p2, p3, p4, p5, p6 = eye_points
    height_1 = math.dist(p2, p6)
    height_2 = math.dist(p3, p5)
    width = math.dist(p1, p4)
    if width == 0:
        return 0.0
    return (height_1 + height_2) / (2.0 * width)


def landmarks_to_pixels(face_landmarks, point_numbers, frame_width, frame_height):
    """
    MediaPipe reports each landmark as a fraction of the picture
    (0.0 = left/top edge, 1.0 = right/bottom edge).
    Multiply by the picture size to get real pixel positions.
    """
    pixels = []
    for number in point_numbers:
        landmark = face_landmarks[number]
        pixels.append((landmark.x * frame_width, landmark.y * frame_height))
    return pixels


def create_face_tracker():
    """Load the MediaPipe Face Landmarker model from the models folder."""
    if not FACE_MODEL_FILE.exists():
        print()
        print("ERROR: The MediaPipe face model file is missing:")
        print(f"       {FACE_MODEL_FILE}")
        print("FIX:   Run setup_once.py one time (with internet), then try again.")
        sys.exit(1)

    # We read the file ourselves and hand MediaPipe the bytes. This avoids a
    # Windows problem where MediaPipe cannot open a model file whose folder
    # path contains spaces or accented letters.
    model_bytes = FACE_MODEL_FILE.read_bytes()

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,  # we feed it a video
        num_faces=1,                                     # only watch one person
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


# ============================================================================
# PART 2 - DECIDING "BLINK" OR "DROWSY"
# ============================================================================

class DrowsinessDetector:
    """
    Keeps track of how long the eyes have been closed.

    The idea in one sentence: start a stopwatch when the eyes close, throw the
    stopwatch away when they open, and raise the alarm if the stopwatch ever
    reaches EYES_CLOSED_SECONDS.

    A blink lasts about 0.1 to 0.4 seconds, so a blink never gets close to 3.0.
    """

    def __init__(self):
        self.threshold = EAR_THRESHOLD   # can be changed by calibration
        self.closed_since = None         # clock time when the eyes closed
        self.open_frames = 0             # how many open frames in a row
        self.alarm_on = False            # True while the alarm should sound

    def update(self, ear, now):
        """
        Call this once per video frame.

        ear = the Eye Aspect Ratio for this frame, or None if no face was found
        now = the current clock time in seconds

        Returns one of: "NO FACE", "EYES OPEN", "EYES CLOSED", "ALARM"
        """
        # ---- Case 1: no face in the picture --------------------------------
        if ear is None:
            # We cannot see the eyes, so we cannot claim they are closed.
            # Reset the stopwatch. If the alarm is ALREADY sounding we leave
            # it on, because the rule is: only open eyes can stop the alarm.
            self.closed_since = None
            self.open_frames = 0
            return "ALARM" if self.alarm_on else "NO FACE"

        # ---- Case 2: eyes look closed --------------------------------------
        if ear < self.threshold:
            self.open_frames = 0
            if self.closed_since is None:
                self.closed_since = now          # start the stopwatch
            if now - self.closed_since >= EYES_CLOSED_SECONDS:
                self.alarm_on = True             # closed too long!
            return "ALARM" if self.alarm_on else "EYES CLOSED"

        # ---- Case 3: eyes look open ----------------------------------------
        self.open_frames += 1
        if self.open_frames >= OPEN_FRAMES_TO_CONFIRM:
            self.closed_since = None             # throw the stopwatch away
            self.alarm_on = False                # and silence the alarm
        if self.alarm_on:
            return "ALARM"
        return "EYES OPEN" if self.closed_since is None else "EYES CLOSED"

    def seconds_closed(self, now):
        """How long the eyes have been closed so far (0 if they are open)."""
        if self.closed_since is None:
            return 0.0
        return now - self.closed_since


# ============================================================================
# PART 3 - THE SOUND: PIPER VOICE + BEEPS
# ============================================================================

def make_voice_wav_with_piper():
    """
    Ask Piper to speak VOICE_TEXT and save it as a WAV file.

    Piper runs completely on this laptop (no internet). We only need to do
    this ONE time: after that the saved WAV file is simply replayed, which
    makes the alarm start instantly instead of waiting for speech to be made.
    """
    if not VOICE_MODEL_FILE.exists() or not VOICE_CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Piper voice files not found in {VOICES_FOLDER}. "
            f"Run setup_once.py (with internet) to download them."
        )

    SOUNDS_FOLDER.mkdir(exist_ok=True)

    # This is the same as typing in the PyCharm Terminal:
    #     python -m piper --model voices/en_US-amy-medium.onnx
    #                     --output_file sounds/wake_up_voice.wav
    # and then typing the sentence. sys.executable means "the same Python
    # that is running this program", so it uses your PyCharm project's Piper.
    command = [
        sys.executable, "-m", "piper",
        "--model", str(VOICE_MODEL_FILE),
        "--output_file", str(VOICE_WAV_FILE),
    ]
    result = subprocess.run(
        command, input=VOICE_TEXT, text=True, encoding="utf-8",
        capture_output=True,
    )
    if result.returncode != 0 or not VOICE_WAV_FILE.exists():
        raise RuntimeError(f"Piper could not create the voice file:\n{result.stderr}")


def load_wav_as_numbers(wav_path):
    """
    Read a WAV file and return (samples, sample_rate).

    samples is a NumPy array of numbers between -1.0 and +1.0.
    sample_rate is how many of those numbers are played per second.
    """
    with wave.open(str(wav_path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        if wav_file.getsampwidth() != 2:
            raise ValueError("Expected a 16-bit WAV file (Piper makes 16-bit files).")
        raw_bytes = wav_file.readframes(wav_file.getnframes())

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)   # stereo -> mono

    # Make the loudest moment exactly full volume, so that VOLUME_STEPS means
    # the same thing for the voice as it does for the beeps.
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak > 0:
        samples = samples / peak
    return samples.astype(np.float32), sample_rate


def make_beep(sample_rate):
    """Build one beep: a pure tone (sine wave) with soft edges so it won't click."""
    sample_count = int(sample_rate * BEEP_SECONDS)
    times = np.arange(sample_count) / sample_rate
    beep = np.sin(2 * np.pi * BEEP_FREQUENCY_HZ * times)

    fade_length = max(1, int(sample_rate * 0.01))        # 1/100 of a second
    fade = np.linspace(0.0, 1.0, fade_length)
    beep[:fade_length] *= fade                           # fade in
    beep[-fade_length:] *= fade[::-1]                    # fade out
    return beep.astype(np.float32)


def silence(sample_rate, seconds):
    """A stretch of silence (all zeros)."""
    return np.zeros(int(sample_rate * seconds), dtype=np.float32)


def build_alarm_clip():
    """
    Build ONE full round of the warning as a single sound clip:

        beep - beep - beep - "wake up, wake up, wake up" - short pause

    Returns (clip, sample_rate, voice_is_included).
    """
    voice = None
    sample_rate = 22050            # used only if the voice cannot be loaded

    try:
        if not VOICE_WAV_FILE.exists():
            print("Creating the voice recording with Piper (first run only)...")
            make_voice_wav_with_piper()
        voice, sample_rate = load_wav_as_numbers(VOICE_WAV_FILE)
    except Exception as problem:
        # Do not crash the whole demo because of the voice. Fall back to
        # beeps only and say clearly what is wrong.
        print()
        print("WARNING: The Piper voice could not be loaded, so the alarm will")
        print("         use BEEPS ONLY until this is fixed.")
        print(f"         Reason: {problem}")
        print("         Fix: run setup_once.py one time with internet.")
        print()

    pieces = []
    for _ in range(BEEP_COUNT):
        pieces.append(make_beep(sample_rate))
        pieces.append(silence(sample_rate, BEEP_GAP_SECONDS))
    if voice is not None:
        pieces.append(voice)
    pieces.append(silence(sample_rate, PAUSE_AFTER_VOICE_SECONDS))

    return np.concatenate(pieces), sample_rate, voice is not None


class AlarmPlayer:
    """
    Plays the alarm clip again and again, a little louder each round,
    until stop() is called.
    """

    def __init__(self, clip, sample_rate):
        self.clip = clip
        self.sample_rate = sample_rate
        self.clip_seconds = len(clip) / sample_rate
        self.playing = False
        self.round_number = 0          # how many rounds have started
        self.round_ends_at = 0.0       # clock time when the current round ends

    def current_volume(self):
        """Volume of the round that is playing now (0.0 when silent)."""
        if not self.playing or self.round_number == 0:
            return 0.0
        step = min(self.round_number, len(VOLUME_STEPS)) - 1
        return VOLUME_STEPS[step]

    def update(self, alarm_should_sound, now):
        """Call once per video frame. Starts, repeats or stops the sound."""
        if not alarm_should_sound:
            self.stop()
            return

        # Start the first round, or the next round once the last one finished.
        if not self.playing or now >= self.round_ends_at:
            self.playing = True
            self.round_number += 1
            volume = self.current_volume()
            # Multiplying every number in the clip by the volume makes it
            # quieter (0.15) or full strength (1.0). sd.play() returns right
            # away, so the video keeps running while the sound plays.
            sd.play(self.clip * volume, self.sample_rate)
            self.round_ends_at = now + self.clip_seconds

    def stop(self):
        """Cut the sound off immediately and reset the volume for next time."""
        if self.playing:
            sd.stop()
            self.playing = False
            self.round_number = 0


# ============================================================================
# PART 4 - DRAWING ON THE VIDEO WINDOW
# ============================================================================

def draw_text(frame, text, position, color=WHITE, scale=0.6, thickness=2):
    """Draw text with a black outline so it is readable on any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, position, font, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, position, font, scale, color, thickness, cv2.LINE_AA)


def draw_eye(frame, eye_points, color):
    """Outline one eye. eye_points must already be mirrored to match the frame."""
    outline = np.array(eye_points, dtype=np.int32)
    cv2.polylines(frame, [outline], isClosed=True, color=color, thickness=1)
    for x, y in eye_points:
        cv2.circle(frame, (int(x), int(y)), 2, color, -1)


def draw_screen(frame, status, ear, detector, alarm, now, message):
    """Draw all the information on top of the camera picture."""
    height, width = frame.shape[:2]

    # ---- Status line (top left) --------------------------------------------
    status_colors = {"EYES OPEN": GREEN, "EYES CLOSED": YELLOW,
                     "ALARM": RED, "NO FACE": WHITE}
    draw_text(frame, status, (10, 30), status_colors[status], scale=0.9)

    # ---- EAR numbers --------------------------------------------------------
    ear_text = "EAR: --" if ear is None else f"EAR: {ear:.2f}"
    draw_text(frame, f"{ear_text}   (closed below {detector.threshold:.2f})", (10, 58))

    # ---- Stopwatch bar: fills up as the eyes stay closed --------------------
    seconds = min(detector.seconds_closed(now), EYES_CLOSED_SECONDS)
    bar_left, bar_top, bar_width, bar_height = 10, 70, 220, 14
    filled = int(bar_width * seconds / EYES_CLOSED_SECONDS)
    bar_color = RED if status == "ALARM" else YELLOW
    cv2.rectangle(frame, (bar_left, bar_top),
                  (bar_left + bar_width, bar_top + bar_height), WHITE, 1)
    if filled > 0:
        cv2.rectangle(frame, (bar_left, bar_top),
                      (bar_left + filled, bar_top + bar_height), bar_color, -1)
    draw_text(frame, f"closed {seconds:.1f} / {EYES_CLOSED_SECONDS:.1f} s",
              (bar_left + bar_width + 10, bar_top + 13), scale=0.5, thickness=1)

    # ---- Big warning while the alarm is sounding ----------------------------
    if status == "ALARM":
        if int(now * 4) % 2 == 0:                       # flash 2 times a second
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), RED, 12)
        draw_text(frame, "WAKE UP!", (width // 2 - 150, height // 2), RED,
                  scale=2.0, thickness=4)
        volume_percent = int(alarm.current_volume() * 100)
        draw_text(frame, f"Alarm round {alarm.round_number}   volume {volume_percent}%",
                  (width // 2 - 150, height // 2 + 40), WHITE)

    # ---- Temporary message (used by calibration) ----------------------------
    if message:
        draw_text(frame, message, (10, height - 40), YELLOW)

    # ---- Help line + safety label (always visible) --------------------------
    draw_text(frame, "Q = quit   C = calibrate   |   CLASSROOM PROTOTYPE - NOT FOR DRIVING",
              (10, height - 12), WHITE, scale=0.45, thickness=1)


# ============================================================================
# PART 5 - THE MAIN PROGRAM
# ============================================================================

def open_camera():
    """Open the webcam and return it. Exits with a clear message on failure."""
    # On Windows, the "DirectShow" backend opens the camera much faster.
    if sys.platform.startswith("win"):
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(CAMERA_INDEX)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not camera.isOpened():
        print()
        print("ERROR: Could not open the webcam.")
        print("FIX:   Close Zoom/Teams/Camera app, check Windows camera privacy")
        print("       settings, or change CAMERA_INDEX at the top of this file.")
        sys.exit(1)
    return camera


def main():
    print("=" * 70)
    print(" THE WAKE-UP ALARM  -  ENGR-126 Project 8")
    print(" CLASSROOM PROTOTYPE ONLY. Test it at a desk.")
    print(" This is NOT a safety device. NEVER use it while driving.")
    print("=" * 70)

    # ---- Get everything ready ----------------------------------------------
    face_tracker = create_face_tracker()
    clip, sample_rate, has_voice = build_alarm_clip()
    alarm = AlarmPlayer(clip, sample_rate)
    detector = DrowsinessDetector()
    camera = open_camera()

    print("Voice:", f"Piper ({VOICE_NAME})" if has_voice else "NOT LOADED (beeps only)")
    print("Running. Click the video window, then press Q to quit or C to calibrate.")
    print("Tip: turn your laptop volume up so you can hear the quiet first round.")

    start_time = time.monotonic()
    last_timestamp_ms = -1
    calibration_ends_at = None     # None = not calibrating right now
    calibration_values = []
    message = ""
    message_ends_at = 0.0

    try:
        while True:
            # ---- 1. Grab one picture from the webcam ------------------------
            success, frame = camera.read()
            if not success:
                print("Could not read from the webcam. Stopping.")
                break

            now = time.monotonic()    # a clock that only ever moves forward
            frame_height, frame_width = frame.shape[:2]

            # ---- 2. Ask MediaPipe to find the face --------------------------
            # OpenCV pictures are Blue-Green-Red; MediaPipe wants Red-Green-Blue.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # MediaPipe's video mode needs a time stamp (in milliseconds) that
            # is always bigger than the one before it.
            timestamp_ms = max(int((now - start_time) * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            result = face_tracker.detect_for_video(mp_image, timestamp_ms)

            # ---- 3. Measure the eyes ----------------------------------------
            ear = None
            right_eye = left_eye = None
            if result.face_landmarks:
                face = result.face_landmarks[0]
                right_eye = landmarks_to_pixels(face, RIGHT_EYE_POINTS, frame_width, frame_height)
                left_eye = landmarks_to_pixels(face, LEFT_EYE_POINTS, frame_width, frame_height)
                # Average both eyes so a wink or one shadowed eye matters less.
                ear = (eye_aspect_ratio(right_eye) + eye_aspect_ratio(left_eye)) / 2.0

            # ---- 4. Blink or drowsy? Then start/stop the sound --------------
            status = detector.update(ear, now)
            alarm.update(detector.alarm_on, now)

            # ---- 5. Calibration (only while the C key timer is running) -----
            if calibration_ends_at is not None:
                if ear is not None:
                    calibration_values.append(ear)
                message = "Calibrating... keep your eyes OPEN and look at the screen"
                message_ends_at = now + 0.5
                if now >= calibration_ends_at:
                    calibration_ends_at = None
                    if len(calibration_values) >= 10:
                        # The median is the "middle" value, so a blink during
                        # calibration does not spoil the result.
                        open_ear = float(np.median(calibration_values))
                        detector.threshold = round(open_ear * CALIBRATION_FACTOR, 3)
                        message = (f"Calibrated: open EAR {open_ear:.2f} -> "
                                   f"threshold {detector.threshold:.2f}")
                        print(message)
                    else:
                        message = "Calibration failed: no face seen. Try again."
                    message_ends_at = now + 4.0

            # ---- 6. Draw and show the picture -------------------------------
            # Flip it like a mirror so moving left looks like moving left.
            frame = cv2.flip(frame, 1)
            if right_eye and left_eye:
                eye_color = RED if status == "ALARM" else (
                    YELLOW if status == "EYES CLOSED" else GREEN)
                for eye in (right_eye, left_eye):
                    mirrored = [(frame_width - 1 - x, y) for x, y in eye]
                    draw_eye(frame, mirrored, eye_color)

            draw_screen(frame, status, ear, detector, alarm, now,
                        message if now < message_ends_at else "")
            cv2.imshow(WINDOW_TITLE, frame)

            # ---- 7. Keyboard ------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):          # 27 = ESC key
                break
            if key in (ord("c"), ord("C")) and calibration_ends_at is None:
                calibration_values = []
                calibration_ends_at = now + CALIBRATION_SECONDS

            # Also quit if the window's X button was clicked.
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        # ---- Always clean up, even if something went wrong -------------------
        alarm.stop()
        camera.release()
        face_tracker.close()
        cv2.destroyAllWindows()
        print("Wake-Up Alarm closed.")


if __name__ == "__main__":
    main()
