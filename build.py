#!/usr/bin/env python3
import subprocess, sys
cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--windowed",
       "--name", "puppy-vector", "--collect-all", "vectorcore", "puppy_vector.py"]
print("Running:", " ".join(cmd)); raise SystemExit(subprocess.call(cmd))
