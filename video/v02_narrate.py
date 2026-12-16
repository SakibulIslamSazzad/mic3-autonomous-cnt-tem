import json
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

# --- settings ---
MODEL = "tts/kokoro-v1.0.onnx"   # kokoro-onnx GitHub release files
VOICES = "tts/voices-v1.0.bin"
OUT = "work/video/"
VOICE = "am_michael"
SPEED = 1.22
LEAD_S = 0.5        # silence before speech in each scene
TAIL_S = 0.7        # silence after speech before the cut
MIN_S = [8, 13, 14, 13, 9]
LINES = [
    "Hi, I'm Sakibul Islam Sazzad. For challenge three point six, I estimate carbon nanotube "
    "diameter distributions with an autonomous T E M, as fast as possible.",
    "The agent surveys at twenty thousand times to find tubes, zooms to fifty thousand times, and "
    "reads each tube's outer diameter from its wall and fringe profile. It measures about eighty "
    "five tubes per sample in two minutes.",
    "But each sample comes with its reactor log. A simple model of the log predicts the whole "
    "distribution at zero microscope time, with a Wasserstein error of zero point five five "
    "nanometers. A fusion learned on training samples gives the measurements no weight.",
    "The reason: imaging works well for single populations of thick tubes, but in thin single walled "
    "mixtures, bundles and soot dominate the measured lines.",
    "So use what the lab already knows first, and image only where the measurement can be trusted. "
    "Code on GitHub. Thanks!",
]

# --- synthesize each scene, pad, record the scene length ---
kok = Kokoro(MODEL, VOICES)
plan = []
for i, text in enumerate(LINES):
    audio, sr = kok.create(text, voice=VOICE, speed=SPEED, lang="en-us")
    speech_s = len(audio) / sr
    scene_s = max(MIN_S[i], round(LEAD_S + speech_s + TAIL_S, 2))
    pad_head = np.zeros(int(LEAD_S * sr), np.float32)
    pad_tail = np.zeros(int(scene_s * sr) - len(audio) - len(pad_head), np.float32)
    clip = np.concatenate([pad_head, audio.astype(np.float32), pad_tail])
    sf.write(OUT + "voice%02d.wav" % i, clip, sr)
    plan.append({"scene": i, "speech_s": round(speech_s, 2), "scene_s": scene_s})
    print(plan[-1])
total = sum(p["scene_s"] for p in plan)
json.dump(plan, open(OUT + "voice_plan.json", "w"), indent=1)
print("total seconds:", round(total, 1))
