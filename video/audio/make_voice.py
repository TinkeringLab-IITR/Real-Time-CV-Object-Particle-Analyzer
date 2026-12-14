"""Voiceover lines for the Micra launch video, spoken by a Microsoft Edge neural voice (edge-tts).

Each line has the time it starts (seconds, same clock as ../src/timeline.ts) and the latest time it may end.
Run:  python make_voice.py   ->  ../out/vo/NN.mp3 and ../out/vo/lines.json (start, duration, text)
The script text is sent to Microsoft's read-aloud service; nothing else leaves this computer.
"""
import asyncio, json, os, subprocess, sys
import edge_tts

VOICE = sys.argv[1] if len(sys.argv) > 1 else 'en-US-AndrewMultilingualNeural'
RATE = '+4%'

# (start, must end by, text)
LINES = [
    (0.6, 4.1, "Particle size decides everything."),
    (4.7, 8.3, "Measuring it usually takes a lab. Not anymore."),
    (10.3, 14.3, "This is Micra. Every particle, measured live."),
    (14.9, 21.5, "Micra is a particle size analyzer that runs entirely in your browser. No upload. No install."),
    (21.9, 24.0, "Drop in a microscope image."),
    (24.4, 28.8, "A model outlines every particle, and sizes it in microns."),
    (29.2, 33.6, "Even touching beads are separated and measured one by one."),
    (33.9, 36.0, "Or play a video."),
    (36.4, 45.5, "Each frame is analysed as it arrives, and the size distribution builds live, from one hundred and fifty, to five hundred micron beads."),
    (46.0, 52.7, "Particles that have not moved are skipped, so nothing is counted twice."),
    (53.2, 56.8, "An F1 score of zero point nine four six."),
    (57.2, 60.8, "A median size error under two point six percent."),
    (61.2, 64.7, "And zero kilobytes of your data uploaded."),
    (65.1, 67.2, "So how does it work?"),
    (67.6, 79.1, "Six steps. Capture the frame. Clean the noise. Segment the particles. Filter out the ones cut by the border. Measure each one. And build the distribution."),
    (79.6, 88.7, "It finds sixty-one percent more particles than classical OpenCV. And a built-in self-test lets you check it yourself."),
    (89.1, 93.5, "Built with YOLO, ONNX Runtime, and WebGPU."),
    (95.4, 104.0, "Micra. Every particle, measured live. Try it now, at micra two, dot vercel, dot app."),
]


def duration(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path], capture_output=True, text=True)
    return float(out.stdout.strip())


async def main():
    os.makedirs('../out/vo', exist_ok=True)
    report = []
    for i, (start, end, text) in enumerate(LINES):
        path = f'../out/vo/{i:02d}.mp3'
        await edge_tts.Communicate(text, VOICE, rate=RATE).save(path)
        d = duration(path)
        report.append({'i': i, 'start': start, 'dur': round(d, 2), 'room': round(end - start, 2), 'over': round(max(0, start + d - end), 2), 'text': text})
        print(f"{i:02d}  {start:6.1f}  {d:5.2f} s of {end - start:4.1f}  {'OVER ' + str(round(start + d - end, 2)) if start + d > end else 'ok'}")
    json.dump({'voice': VOICE, 'rate': RATE, 'lines': report}, open('../out/vo/lines.json', 'w'), indent=1)


asyncio.run(main())
