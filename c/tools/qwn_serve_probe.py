"""Manual reproduce harness for the qwnrun --serve second-request failure.

The e2e test leaves stderr unread, which hides the failure reason and can block
the child once the 4 KiB pipe fills. This harness drains stderr in a thread and
reports exactly where the process stops.
"""
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = str(ROOT / "c" / "qwnrun.exe")
MODEL = str(ROOT / "experiments" / "results" / "4B_hyper_vsq2.qwn")


def main():
    proc = subprocess.Popen([EXE, MODEL, "--serve"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err = []
    threading.Thread(target=lambda: [err.append(l) for l in iter(proc.stderr.readline, b"")],
                     daemon=True).start()

    def read_until(marker, budget=120.0):
        deadline = time.time() + budget
        seen = []
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                return seen, False
            seen.append(line)
            if line.startswith(marker) or marker in line:
                return seen, True
        return seen, False

    prompts = [("req-1", b"Hello Qwanto"), ("req-2", b"Explain SIMD acceleration in Qwanto")]
    for index, (rid, prompt) in enumerate(prompts, 1):
        body = (f"SUBMIT {rid} 0 {len(prompt)} 8 0.000000 1.000000\n").encode() + prompt + b"\n"
        proc.stdin.write(body)
        proc.stdin.flush()
        seen, done = read_until(("DONE " + rid).encode())
        tail = b"".join(seen)[-160:].decode("utf-8", "replace").replace("\n", " | ")
        print(f"request {index} done={done} tail={tail}", flush=True)
        if not done:
            break
    print("exit_code:", proc.poll(), flush=True)
    proc.kill()
    print("STDERR tail:", b"".join(err).decode("utf-8", "replace")[-2500:], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
