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


# Children are started without preexec_fn, so that Popen runs no Python code between
# fork and exec (this process has the runtime's threads), in a session of their own.
# Nothing here waits or reads without a deadline. +skip_cpu_topology: the topology
# step looks up the host name, which takes 35 s per job on the macOS CI runners.
CHILD_ARGS = ['+skip_cpu_topology']
READY_WAIT = 90           # seconds for a child job to start
DEADLINE = time.time() + 240   # for the whole test (test_config.json: timeout 300)


def processes():
    """ (pid, ppid, pgid) of every process """
    out = subprocess.run(['ps', '-axo', 'pid=,ppid=,pgid='], stdout=subprocess.PIPE,
                         text=True, timeout=30).stdout
    return [tuple(int(x) for x in line.split()) for line in out.splitlines() if line.strip()]


def groups_of(root):
    """ process groups of root and its descendants (the launcher's job has its own) """
    procs = processes()
    tree, groups = {root}, {root}
    added = True
    while added:
        added = False
        for pid, ppid, pgid in procs:
            if ppid in tree and pid not in tree:
                tree.add(pid)
                groups.add(pgid)
                added = True
    return groups


def alive_in(groups):
    return [pid for pid, _, pgid in processes() if pgid in groups]


def kill_groups(groups):
    for g in groups:
        try:
            os.killpg(g, signal.SIGKILL)
        except OSError:
            pass


def read_until(p, out, until, marker=None):
    """ appends what the child prints to out (a bytearray) until the time `until`,
        the marker is seen, or the pipe closes; never blocks past `until` """
    fd = p.stdout.fileno()
    while time.time() < until and (marker is None or marker not in out):
        if not select.select([fd], [], [], max(0, min(0.5, until - time.time())))[0]:
            continue
        data = os.read(fd, 65536)
        if not data:
            return False
        out += data
    return True


def fail(what, text, out, groups):
    kill_groups(groups)   # leave nothing spinning on a failed run
    charm.abort('FAIL sigint: %s: %s; its output:\n%s'
                % (what, text, out.decode(errors='replace')[-3000:]))


def check(what, expected, kind, launcher=True, signals=1):
    print('sigint: starting check: ' + what, flush=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('LCT_', 'LCI_', 'PMI_', 'PMIX_', 'SLURM_'))}
    me = os.path.abspath(__file__)
    if launcher:
        cmd = [sys.executable, '-m', 'charmrun.start', '+p2', me, '--child', kind]
    else:
        cmd = [sys.executable, me, '--child', kind]
    cmd += CHILD_ARGS
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    groups = {p.pid}
    out = bytearray()
    read_until(p, out, min(DEADLINE, t0 + READY_WAIT), b'SIGINT CHILD READY')
    groups |= groups_of(p.pid)
    if b'SIGINT CHILD READY' not in out:
        fail(what, 'not ready after %.0f s (exit code %s)' % (time.time() - t0, p.poll()),
             out, groups)
    read_until(p, out, time.time() + 0.5)   # busy: let the entry methods run
    rc = None
    for n in range(signals):
        p.send_signal(signal.SIGINT)
        until = min(DEADLINE, time.time() + (3 if n + 1 < signals else 10))
        while rc is None and time.time() < until:
            read_until(p, out, min(until, time.time() + 0.2))
            rc = p.poll()
        if rc is not None:
            break
    read_until(p, out, time.time() + 2)   # the rest of its output
    time.sleep(0.5)
    left = alive_in(groups)
    if rc != expected or left or (kind == 'busy' and b'KeyboardInterrupt' not in out):
        fail(what, 'ended with %s after %d SIGINT (expected %s), processes left: %s'
             % (rc, n + 1, expected, left), out, groups)
    print('PASS sigint: %s: %s after %d SIGINT (%.1f s)' % (what, rc, n + 1, time.time() - t0),
          flush=True)


def main(args):
    check('idle job through charmrun.start', 128 + signal.SIGINT, 'idle')
    check('busy job through charmrun.start', 128 + signal.SIGINT, 'busy')
    check('idle single process', -signal.SIGINT, 'idle', launcher=False)
    check('job with a SIGINT handler that exits', 0, 'handler')
    check('job with a SIGINT handler that ignores it', 128 + signal.SIGTERM, 'stubborn',
          signals=2)
    charm.exit()


if CHILD and signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
    # inherited ignored (a job started with & by a shell): this test needs Ctrl-C
    signal.signal(signal.SIGINT, signal.default_int_handler)
if CHILD in ('handler', 'stubborn'):
    signal.signal(signal.SIGINT, on_sigint)
charm.start(child_main if CHILD else main)
