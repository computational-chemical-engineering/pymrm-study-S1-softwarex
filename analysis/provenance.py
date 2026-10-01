"""Write results/PROVENANCE.json: git commit, dirty flag, pymrm version, host, date."""
import datetime
import json
import os
import socket
import subprocess
import sys


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def pymrm_version():
    try:
        out = subprocess.run([sys.executable, "-c", "import pymrm; print(pymrm.__version__)"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return out or "unavailable"
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


path = sys.argv[1] if len(sys.argv) > 1 else "results/PROVENANCE.json"
prov = {
    "commit": git("rev-parse", "HEAD") or "unknown",
    "dirty": bool(git("status", "--porcelain")),
    "pymrm_version": pymrm_version(),
    "host": socket.gethostname(),
    "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
}
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
with open(path, "w") as f:
    json.dump(prov, f, indent=2)
    f.write("\n")
print(f"wrote {path}: {prov}")
