"""Ctrl-C (SIGINT) stops a job, also one that waits for messages.

Run: python -m charmrun.start tests/thin/sigint.py +p1   (and +p2)

Python runs the SIGINT handler (KeyboardInterrupt) only when the main thread runs
Python code, and a process waiting in the scheduler runs none, so SIGINT used to be
ignored by an idle or deadlocked job, and a busy one aborted (exit 134, a C stack
trace). The binding now runs Python's signal handlers from a timer while the
scheduler waits, and a KeyboardInterrupt that escapes ends the process with SIGINT.

PE 0 starts child jobs of this file, waits for them to be ready, sends SIGINT and
checks how each ended, and that no process of the child job is left:
 - idle (main returns without charm.exit), through charmrun.start: exit 130
 - busy (entry methods spinning), through charmrun.start: exit 130
 - idle, a single process run directly: killed by SIGINT
 - a SIGINT handler of the program's own that calls charm.exit(0): exit 0
 - a SIGINT handler that ignores Ctrl-C: still running after the first SIGINT;
   charmrun.start sends SIGTERM on the second (exit 143)
"""
import os
import select
import signal
import subprocess
import sys
import time
from charm4py import charm, Chare, Group

CHILD = sys.argv[sys.argv.index('--child') + 1] if '--child' in sys.argv else None


class Spinner(Chare):

    def spin(self):
        t = time.time()
        while time.time() - t < 0.05:
            pass
        self.thisProxy[self.thisIndex].spin()


def on_sigint(signum, frame):
    print('SIGINT HANDLER PE', charm.myPe(), flush=True)
    if CHILD == 'handler' and charm.myPe() == 0:
        charm.exit(0)


def child_main(args):
    if CHILD == 'busy':
        Group(Spinner).spin()
    print('SIGINT CHILD READY', flush=True)


def default_sigint():
    # the child must not inherit SIGINT ignored (a job started with & by a shell)
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def run_child(kind, launcher=True, signals=1):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('LCT_', 'LCI_', 'PMI_', 'PMIX_', 'SLURM_'))}
    me = os.path.abspath(__file__)
    if launcher:
        cmd = [sys.executable, '-m', 'charmrun.start', '+p2', me, '--child', kind]
    else:
        cmd = [sys.executable, me, '--child', kind]
    p = subprocess.Popen(cmd, env=env, preexec_fn=default_sigint, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    out = b''
    deadline = time.time() + 60
    while b'SIGINT CHILD READY' not in out and time.time() < deadline and p.poll() is None:
        if select.select([p.stdout], [], [], 0.5)[0]:
            out += os.read(p.stdout.fileno(), 65536)
    procs = [p.pid]
    if launcher:
        procs += [int(pid) for pid in subprocess.run(['pgrep', '-P', str(p.pid)],
                  stdout=subprocess.PIPE, text=True).stdout.split()]
    time.sleep(0.5)   # busy: let the entry methods run
    rc = None
    for n in range(signals):
        p.send_signal(signal.SIGINT)
        try:
            rc = p.wait(3 if n + 1 < signals else 10)
            break
        except subprocess.TimeoutExpired:
            pass
    if rc is None:
        for pid in procs:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        p.wait()
    out += p.stdout.read()
    time.sleep(0.5)
    left = []
    for pid in procs:
        try:
            os.kill(pid, 0)
            left.append(pid)
        except OSError:
            pass
    return rc, n + 1, left, out.decode(errors='replace')


def check(what, expected, kind, **kw):
    rc, n, left, out = run_child(kind, **kw)
    if rc != expected or left or (kind == 'busy' and 'KeyboardInterrupt' not in out):
        for pid in left:   # leave nothing spinning on a failed run
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        charm.abort('FAIL sigint: %s ended with %s after %d SIGINT (expected %s), processes '
                    'left: %s; its output:\n%s' % (what, rc, n, expected, left, out[-3000:]))
    print('PASS sigint: %s: %s after %d SIGINT' % (what, rc, n))


def main(args):
    check('idle job through charmrun.start', 128 + signal.SIGINT, 'idle')
    check('busy job through charmrun.start', 128 + signal.SIGINT, 'busy')
    check('idle single process', -signal.SIGINT, 'idle', launcher=False)
    check('job with a SIGINT handler that exits', 0, 'handler')
    check('job with a SIGINT handler that ignores it', 128 + signal.SIGTERM, 'stubborn',
          signals=2)
    charm.exit()


if CHILD in ('handler', 'stubborn'):
    signal.signal(signal.SIGINT, on_sigint)
charm.start(child_main if CHILD else main)
