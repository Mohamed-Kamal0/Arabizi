"""Launch the local UI after loading native inference libraries on the main thread."""
from pathlib import Path
import os
import runpy
import sys

import torch
from predict import DEFAULT


def main():
    if not DEFAULT.is_file():
        raise FileNotFoundError(f"Restore the supplied checkpoint at {DEFAULT}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    sys.argv = ["streamlit", "run", str(root / "code" / "app.py"),
                "--server.address=127.0.0.1", *sys.argv[1:]]
    runpy.run_module("streamlit", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
