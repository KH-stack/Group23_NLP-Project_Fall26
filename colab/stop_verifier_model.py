"""Stop only the llama server started by the verifier launcher."""
import argparse
import os
import signal
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="/content/verifier_models")
    args = p.parse_args()
    pid_file = Path(args.cache) / "server.pid"
    pid = int(pid_file.read_text(encoding="utf-8"))
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if b"serve" not in cmdline or b"--alias" not in cmdline or os.getpgid(pid) != pid:
        raise RuntimeError("PID does not identify the verifier server")
    os.killpg(pid, signal.SIGTERM)
    pid_file.unlink()
    print("Stopped verifier server", pid)
