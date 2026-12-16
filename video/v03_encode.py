import json
import os
import subprocess

# --- settings ---
WORK = "work/video/"
OUT = "video/mic3_autonomous_cnt_tem_video.mp4"
FPS = 30
ENC = ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"]

# --- one video file per scene, length from the narration plan ---
voice = json.load(open(WORK + "voice_plan.json"))
names = []
for v in voice:
    i = v["scene"]
    tmp = WORK + "part%02d_tmp.mp4" % i
    out = WORK + "part%02d.mp4" % i
    vf = "format=yuv420p,loop=-1:1,trim=duration=%.2f,fade=in:st=0:d=0.3" % v["scene_s"]
    cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-framerate", str(FPS),
           "-i", WORK + "scene%02d.png" % i, "-vf", vf] + ENC + [tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    names.append("file 'part%02d.mp4'" % i)
open(WORK + "list.txt", "w").write("\n".join(names) + "\n")

# --- voice track ---
wavs = [WORK + "voice%02d.wav" % v["scene"] for v in voice]
args = []
for w in wavs:
    args += ["-i", w]
filt = "".join("[%d:a]" % k for k in range(len(wavs))) + "concat=n=%d:v=0:a=1[a]" % len(wavs)
subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error"] + args +
               ["-filter_complex", filt, "-map", "[a]", WORK + "voice.wav"], check=True)

# --- join and add sound ---
subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                "-i", WORK + "list.txt", "-c", "copy", WORK + "silent.mp4"], check=True)
subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", WORK + "silent.mp4",
                "-i", WORK + "voice.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "160k", "-shortest", OUT], check=True)
print("saved", OUT)
