"""Tests of the pool of ready worker processes (charm4py/ray/_ready.py). It has no
counterpart in Ray's API, so these run on charm4py.ray only:

    python -m charmrun.start +p4 -m charm4py.ray.launch tests/ray_compat/ready_workers.py

The pool itself must not change what programs observe; to check that, run
contract.py and multinode.py with CHARM4PY_RAY_READY_WORKERS=2,
CHARM4PY_RAY_READY_MIN_MODULES=0 and CHARM4PY_RAY_READY_DELAY=0.1 as well."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback

SETTINGS = {'CHARM4PY_RAY_READY_WORKERS': '1', 'CHARM4PY_RAY_READY_MIN_MODULES': '1',
            'CHARM4PY_RAY_READY_DELAY': '0.3', 'CHARM4PY_RAY_READY_LATE_ENV': 'LATE_VAR',
            'CHARM4PY_RAY_READY_PRELOAD': 'ready_mod_extra, ready_mod_absent'}
# (read when the runtime starts, in processes that import this file first)
os.environ.update(SETTINGS)

import ray

MODULES = {
    # what the actor needs: a chain of imports, one of which reads the environment
    'ready_mod_a.py': 'import ready_mod_b\nimport wave, sndhdr_missing_ok\n',
    'sndhdr_missing_ok.py': 'import os\nAT_IMPORT = os.environ.get("KIND_VAR")\n'
                            'PID = os.getpid()\n',
    'ready_mod_b.py': 'import time\ntime.sleep(0.5)\nIMPORTED = time.time()\n',
    # only named in CHARM4PY_RAY_READY_PRELOAD
    'ready_mod_extra.py': '',
    # imported by the constructor, after it prepared the environment for it
    'ready_mod_late.py': 'import os\nAT_IMPORT = os.environ.get("SET_BY_CTOR")\n',
    # another class called Actor
    'other_actors.py': '''
class Actor:
    def info(self):
        import sys
        from charm4py.ray import _ready
        return _ready.given, 'ready_mod_a' in sys.modules
''',
    'ready_actors.py': '''
import os, sys, time
import ready_mod_a, ready_mod_b, sndhdr_missing_ok

class Actor:
    def __init__(self, exit_code=None):
        self.early = 'ready_mod_late' in sys.modules
        self.extra = 'ready_mod_extra' in sys.modules
        os.environ['SET_BY_CTOR'] = 'yes'
        import ready_mod_late
        self.late = ready_mod_late.AT_IMPORT
    def info(self):
        import ray
        from charm4py.ray import _ready
        ctx = ray.get_runtime_context()
        return dict(pid=os.getpid(), ready=_ready.given, early=self.early, late=self.late,
                    extra=self.extra,
                    at_import=sndhdr_missing_ok.AT_IMPORT, kind_var=os.environ.get('KIND_VAR'),
                    late_var=os.environ.get('LATE_VAR'), actor_id=ctx.get_actor_id(),
                    cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    gpus=ctx.get_accelerator_ids()['GPU'], imported=ready_mod_b.IMPORTED)
    def put_get(self, x):
        import ray
        return ray.get(ray.put(x))
    def exit(self, code):
        os._exit(code)
'''}


def make(env=None, **options):
    import ready_actors
    if env is not None:
        options['runtime_env'] = {'env_vars': env}
    return ray.remote(ready_actors.Actor).options(**options).remote()


def info(actor):
    return ray.get(actor.info.remote(), timeout=60)


def worker_processes():
    """PIDs of this job's worker processes (the driver's, the actors' and the ready
    ones): the children of the Charm4py processes, which are the driver's parent and
    its siblings."""
    out = subprocess.run(['ps', '-axo', 'pid=,ppid=,command='], capture_output=True,
                         text=True).stdout
    procs = {}
    for line in out.splitlines():
        pid, ppid, command = line.split(None, 2)
        procs[int(pid)] = (int(ppid), command)
    launcher = procs[os.getppid()][0]
    pes = {pid for pid, (ppid, _) in procs.items() if ppid == launcher}
    return {pid for pid, (ppid, command) in procs.items()
            if ppid in pes and 'charm4py.ray._worker_main' in command}


def settled(quiet=1.0):
    """The job's worker processes, once none started or ended for a while (the
    processes that earlier tests used have been replaced)."""
    last, since = worker_processes(), time.time()
    while time.time() - since < quiet:
        time.sleep(0.1)
        now = worker_processes()
        if now != last:
            last, since = now, time.time()
    return last


def new_idle(before, count=1, timeout=30):
    """Waits until ``count`` worker processes exist that were not there before and
    have had time to import; returns their PIDs."""
    end = time.time() + timeout
    while time.time() < end:
        new = worker_processes() - before
        if len(new) >= count:
            time.sleep(1.2)
            return new
        time.sleep(0.05)
    raise AssertionError('no ready process was started')


def learn(env, **options):
    """Creates the first actor of a kind; returns (its info, the ready process)."""
    before = settled()
    a = make(env, **options)
    first = info(a)
    assert not first['ready'], first
    ready = new_idle(before | {first['pid']})
    assert len(ready) == 1, ready
    ray.kill(a)
    return first, ready.pop()


def test_second_actor_is_ready():
    first, pid = learn({'KIND_VAR': 'one'})
    t = time.time()
    a = make({'KIND_VAR': 'one'})
    got = info(a)
    took = time.time() - t
    assert got['ready'] and got['pid'] == pid, (got, pid)
    assert got['imported'] < t, 'it imported its modules after it was created'
    assert took < 0.45, took       # (a new process sleeps 0.5 s in an import)
    assert got['actor_id'] != first['actor_id']
    # the same state as in a new process
    assert got['at_import'] == got['kind_var'] == first['at_import'] == 'one', got
    assert (got['early'], got['late']) == (first['early'], first['late']) == (False, 'yes'), got
    assert (first['extra'], got['extra']) == (False, True), got
    assert ray.get(a.put_get.remote([1, 'x'])) == [1, 'x']
    ray.kill(a)


def test_pool_is_refilled():
    _, pid = learn({'KIND_VAR': 'refill'})
    for _ in range(3):
        before = worker_processes()
        a = make({'KIND_VAR': 'refill'})
        got = info(a)
        assert got['ready'] and got['pid'] == pid, (got, pid)
        pid, = new_idle(before)
        ray.kill(a)


def test_more_actors_than_ready_processes():
    learn({'KIND_VAR': 'many'})
    actors = [make({'KIND_VAR': 'many'}) for _ in range(4)]
    got = [info(a) for a in actors]
    assert sum(g['ready'] for g in got) == 1, got
    assert len({g['pid'] for g in got}) == 4
    assert {g['at_import'] for g in got} == {'many'}
    for a in actors:
        ray.kill(a)


def test_other_environment_is_another_kind():
    learn({'KIND_VAR': 'x'})
    a = make({'KIND_VAR': 'y'})
    got = info(a)
    assert not got['ready'] and got['at_import'] == 'y', got
    b = make({'KIND_VAR': 'x', 'OTHER': '1'})
    assert not info(b)['ready']
    ray.kill(a)
    ray.kill(b)


def test_same_class_name_is_another_kind():
    import other_actors
    learn({'KIND_VAR': 'name'})
    a = ray.remote(other_actors.Actor).options(
        runtime_env={'env_vars': {'KIND_VAR': 'name'}}).remote()
    assert ray.get(a.info.remote(), timeout=60) == (False, False)
    ray.kill(a)


def test_late_variable():
    learn({'KIND_VAR': 'late'})
    a = make({'KIND_VAR': 'late', 'LATE_VAR': '5'})
    got = info(a)
    assert got['ready'] and got['late_var'] == '5', got
    ray.kill(a)


def test_gpu_actor():
    # charm4py.ray sets CUDA_VISIBLE_DEVICES: never in a process that already
    # imported modules without it
    env = {'KIND_VAR': 'gpu'}
    a = make(env, num_gpus=1)
    b = make(env, num_gpus=1)
    got = [info(a), info(b)]
    assert [g['cuda'] for g in got] == [g['gpus'][0] for g in got], got
    time.sleep(3)
    ray.kill(a)
    time.sleep(0.5)
    c = make(env)                      # the same variables, but no GPU
    assert not info(c)['ready'] and info(c)['cuda'] is None, info(c)
    # asked not to set it, as vLLM does
    ray.kill(b)
    env = dict(env, RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES='1')
    learn(env, num_gpus=1)
    d = make(env, num_gpus=1)
    got = info(d)
    assert got['ready'] and got['cuda'] is None and len(got['gpus']) == 1, got
    for x in (c, d):
        ray.kill(x)


def test_actor_in_ready_process_crashes():
    learn({'KIND_VAR': 'crash'})
    a = make({'KIND_VAR': 'crash'})
    assert info(a)['ready']
    try:
        ray.get(a.exit.remote(7), timeout=30)
    except ray.exceptions.RayActorError as e:
        assert 'code 7' in str(e), e
    else:
        raise AssertionError('the crash was not reported')


def test_idle_process_dies():
    _, pid = learn({'KIND_VAR': 'dies'})
    before = worker_processes()
    os.kill(pid, signal.SIGKILL)
    pid2, = new_idle(before)
    a = make({'KIND_VAR': 'dies'})
    got = info(a)
    assert got['ready'] and got['pid'] == pid2, (got, pid2)
    ray.kill(a)


def test_gives_up_after_failures():
    _, pid = learn({'KIND_VAR': 'fails'})
    for i in range(3):
        before = worker_processes()
        os.kill(pid, signal.SIGKILL)
        if i < 2:
            pid, = new_idle(before)
    time.sleep(1.5)
    assert not worker_processes() - before
    a = make({'KIND_VAR': 'fails'})
    got = info(a)
    assert not got['ready'] and got['at_import'] == 'fails', got
    ray.kill(a)


def test_shutdown_ends_worker_processes():
    before = worker_processes()
    learn({'KIND_VAR': 'shutdown'})
    ray.shutdown()
    end = time.time() + 10
    while len(worker_processes()) > 1 and time.time() < end:   # (the driver stays)
        time.sleep(0.1)
    assert len(worker_processes()) == 1, (worker_processes(), before)
    time.sleep(1)
    assert len(worker_processes()) == 1
    ray.init(num_cpus=16, num_gpus=2)
    learn({'KIND_VAR': 'shutdown'})
    a = make({'KIND_VAR': 'shutdown'})
    assert info(a)['ready']
    ray.kill(a)


def main():
    if not getattr(ray, '__charm4py__', False):
        sys.exit('ready_workers.py tests charm4py.ray only')
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_')]
    tests.sort(key=lambda t: t[0] == 'test_shutdown_ends_worker_processes')
    if sys.argv[1:]:
        tests = [t for t in tests if any(s in t[0] for s in sys.argv[1:])]
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        for name, text in MODULES.items():
            with open(os.path.join(d, name), 'w') as f:
                f.write(text)
        sys.path.insert(0, d)
        ray.init(num_cpus=16, num_gpus=2)
        for name, test in tests:
            t = time.time()
            try:
                test()
                print('PASS', name, '%.1fs' % (time.time() - t), flush=True)
            except Exception:
                failed += 1
                traceback.print_exc()
                print('FAIL', name, flush=True)
        ray.shutdown()
    print('%s ready workers: %d of %d tests' % ('FAIL' if failed else 'PASS',
                                                len(tests) - failed, len(tests)), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
