"""Launch one process group and stop only that owned group on shutdown."""
import os
import signal
import subprocess
import sys
import time


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Expected child command')
    requested = [False]
    def stop(_signum, _frame):
        requested[0] = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    child = subprocess.Popen(sys.argv[1:], start_new_session=True)
    print(f'GUI_CHILD_PID={child.pid}', flush=True)
    stopping = None
    while child.poll() is None:
        if requested[0] and stopping is None:
            stopping = time.monotonic()
            try: os.killpg(child.pid, signal.SIGINT)
            except ProcessLookupError: pass
        if stopping is not None:
            elapsed = time.monotonic()-stopping
            if elapsed > 6:
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            elif elapsed > 4:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
        time.sleep(.05)
    # A launcher can exit with descendants left behind. They belong to this group only.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        # Give descendants a chance to release devices after their launcher exits.
        time.sleep(.2)
    return child.returncode


if __name__ == '__main__':
    raise SystemExit(main())
