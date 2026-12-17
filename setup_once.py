"""
==============================================================================
PROJECT 8 - THE WAKE-UP ALARM: ONE-TIME SETUP
==============================================================================
Run this file ONE time while you are connected to the internet.

It does three things:
    1. Downloads the MediaPipe face model  -> models/face_landmarker.task
    2. Downloads the Piper woman's voice   -> voices/en_US-amy-medium.onnx
                                              voices/en_US-amy-medium.onnx.json
    3. Uses Piper (on this laptop) to say "Wake up! Wake up! Wake up!"
       and saves it                        -> sounds/wake_up_voice.wav

After this finishes, wake_up_alarm.py never needs the internet again.
Files that already exist are skipped, so it is safe to run this twice.
==============================================================================
"""

import sys
import urllib.request

# Reuse the folder names and voice name from the main program, so there is
# only ONE place to change them.
import wake_up_alarm as app

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def piper_voice_url(voice_name, file_ending):
    """
    Build the download address for a Piper voice file.

    Piper voices are named like  en_US-amy-medium
                                 |     |   |
                                 |     |   +-- quality
                                 |     +------ speaker name
                                 +------------ language_REGION
    and are stored online in folders that follow the same pattern.
    """
    language_region, speaker, quality = voice_name.split("-")
    language = language_region.split("_")[0]
    return (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        f"{language}/{language_region}/{speaker}/{quality}/{voice_name}{file_ending}"
    )


def download(url, destination):
    """Download one file, unless we already have it."""
    if destination.exists() and destination.stat().st_size > 0:
        print(f"  Already have {destination.name} - skipping.")
        return
    destination.parent.mkdir(exist_ok=True)
    print(f"  Downloading {destination.name} ...")
    # Download to a temporary name first, so a download that is interrupted
    # halfway never leaves a broken file behind.
    temporary = destination.with_name(destination.name + ".part")
    urllib.request.urlretrieve(url, temporary)
    temporary.replace(destination)
    print(f"  Saved ({destination.stat().st_size / 1_000_000:.1f} MB).")


def main():
    print("STEP 1 of 3 - MediaPipe face model")
    download(FACE_MODEL_URL, app.FACE_MODEL_FILE)

    print("STEP 2 of 3 - Piper voice:", app.VOICE_NAME)
    download(piper_voice_url(app.VOICE_NAME, ".onnx"), app.VOICE_MODEL_FILE)
    download(piper_voice_url(app.VOICE_NAME, ".onnx.json"), app.VOICE_CONFIG_FILE)

    print("STEP 3 of 3 - Creating the spoken warning with Piper")
    if app.VOICE_WAV_FILE.exists():
        print(f"  Already have {app.VOICE_WAV_FILE.name} - skipping.")
        print("  (Delete that file and run setup again to re-record it.)")
    else:
        app.make_voice_wav_with_piper()
        print(f"  Saved {app.VOICE_WAV_FILE.name}.")

    print()
    print("Setup finished. You can now run wake_up_alarm.py with no internet.")


if __name__ == "__main__":
    try:
        main()
    except Exception as problem:
        print()
        print("SETUP DID NOT FINISH.")
        print("Reason:", problem)
        print("Check your internet connection and that you ran:")
        print("    python -m pip install -r requirements.txt")
        sys.exit(1)
