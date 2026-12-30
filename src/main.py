"""Unified CLI entrypoint for Real-Time CV Object & Particle Analyzer (Weeks 1-4)."""

from pathlib import Path
import subprocess
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

COMMANDS = {
    "week1": ("week1_demo.py", "Week 1: webcam/video/image capture, preprocessing & contours"),
    "week2": ("week2_demo.py", "Week 2: Watershed touching-particle separation & real-time tracking"),
    "week3": ("week3_analyzer.py", "Week 3: mm calibration, noise filtering, D10/D50/D90 stats & CSV/JSON"),
    "benchmark": ("lighting_benchmark.py", "Week 4: 6-condition lighting stress-test benchmark"),
    "record-demo": ("record_demo.py", "Week 4: record 720p multi-scene showcase demo MP4 + preview"),
    "ui": ("app_streamlit.py", "Week 3/4: launch interactive Streamlit web interface"),
}


def _print_help() -> None:
    print("Real-Time CV Object & Particle Analyzer — Unified CLI")
    print("Usage: python3 src/main.py <command> [args...]\n")
    print("Available commands:")
    for name, (_, desc) in COMMANDS.items():
        print(f"  {name:<14} {desc}")
    print("\nExamples:")
    print("  python3 src/main.py week3 --input data/sample_coins.jpg --ref-mm 28.0 --headless")
    print("  python3 src/main.py benchmark --save-output outputs/week4")
    print("  python3 src/main.py record-demo --save-output outputs/week4")
    print("  python3 src/main.py ui")


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _print_help()
        return 0

    cmd = args[0]
    rest = args[1:]
    if cmd not in COMMANDS:
        print(f"Unknown command: {cmd}\n", file=sys.stderr)
        _print_help()
        return 2

    script_name, _ = COMMANDS[cmd]
    script_path = SRC_DIR / script_name
    if cmd == "ui":
        return subprocess.call(["streamlit", "run", str(script_path), *rest])

    return subprocess.call([sys.executable, str(script_path), *rest])


if __name__ == "__main__":
    raise SystemExit(main())
