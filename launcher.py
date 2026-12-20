"""
One entry point for both ways of running the project:

    python launcher.py                  # the dashboard (Streamlit on port 8501)
    python launcher.py --mode train     # a fresh training run without the dashboard (the dashboard's Start Train)
    python launcher.py --mode train --resume   # finish the run of the autosave (the dashboard's Resume)
    python launcher.py --mode play ...  # tools/play.py, watch trained weights play (the dashboard's Play)

Also the entry point of a PyInstaller build, which is why the dashboard is found via resolve_path.
"""
import argparse
import multiprocessing
import os
import sys


def resolve_path(relative_path: str) -> str:
    """A bundled file: inside PyInstaller's _MEIPASS when frozen, else relative to this file."""
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def main():
    # Needed for torch's 'spawn' actor processes inside a frozen PyInstaller binary
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="Factorio RL Unified Launcher")
    parser.add_argument(
        "--mode",
        choices=["ui", "train", "play"],
        default="ui",
        help="'ui' starts the Streamlit dashboard, 'train' runs train_dqn, 'play' runs tools/play.py "
             "(its own options follow, e.g. --weights).",
    )
    args, rest = parser.parse_known_args()

    if args.mode == "train":
        import train_dqn
        train_dqn.main(resume="--resume" in rest)
    elif args.mode == "play":
        sys.path.insert(0, resolve_path("tools"))
        import play
        play.main(rest)
    else:
        from streamlit.web import cli as stcli
        sys.argv = [
            "streamlit",
            "run",
            resolve_path(os.path.join("dashboard", "StreamlitUpdate.py")),
            "--global.developmentMode=false",
            "--server.port=8501",
            "--server.headless=false",
        ]
        sys.exit(stcli.main())


if __name__ == "__main__":
    main()
