"""Write results/PROVENANCE.json: git commit, dirty flag, pymrm version, host, CPU, Python and
library versions, date."""
import datetime
import json
import os
import platform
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


def library_versions():
    code = ("import importlib.metadata as m\n"
            "for p in ('pymrm', 'numpy', 'scipy', 'numba', 'matplotlib'):\n"
            "    try: print(p, m.version(p))\n"
            "    except m.PackageNotFoundError: print(p, 'absent')")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        return dict(line.split() for line in out.splitlines())
    except (OSError, subprocess.CalledProcessError):
        return {}


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


path = sys.argv[1] if len(sys.argv) > 1 else "results/PROVENANCE.json"
prov = {
    "commit": git("rev-parse", "HEAD") or "unknown",
    "dirty": bool(git("status", "--porcelain")),
    "pymrm_version": pymrm_version(),
    "host": socket.gethostname(),
    "cpu": cpu_name(),
    "python": platform.python_version(),
    "libraries": library_versions(),
    "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
}
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
with open(path, "w") as f:
    json.dump(prov, f, indent=2)
    f.write("\n")
print(f"wrote {path}: {prov}")
