"""Ready worker processes: a pool of processes that have already imported what an
actor needs, so that creating the actor does not wait for a new process to start
and import it (for vLLM, most of an actor's startup).

Off by default. CHARM4PY_RAY_READY_WORKERS=N (or charm4py.ray.launch
--ready-workers N) keeps N idle processes per node for each kind of actor seen on
the node that is worth it.

A kind is learned from the first actor of its kind: the class, the
environment its runtime_env asks for and the job's sys.path. That actor's worker
reports the modules it had loaded when its constructor was about to run, that is
after its class and arguments were deserialized and before any code of the actor
ran. A ready process is started with the same environment and imports the same
modules in the same order, so it is in the state a new process would reach at
that point. Modules the actor imports later are left to it: its code may prepare
for such an import (vLLM sets UCX_RCACHE_MAX_UNRELEASED before it imports NIXL).
Those known not to need it can be named in CHARM4PY_RAY_READY_PRELOAD (comma
separated); every ready process imports them too, after the others.

The environment must match exactly, because modules may read it while they are
imported. Variables known to be read only later can be named in
CHARM4PY_RAY_READY_LATE_ENV (comma separated): they do not distinguish kinds, and
are set when the process is given to an actor. An actor whose
CUDA_VISIBLE_DEVICES charm4py.ray sets (it has GPUs and does not ask for
RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES) uses a ready process only if
CUDA_VISIBLE_DEVICES is named there.

The node's controller (see _control.py) plans: it knows how many ready processes
each PE of its node has, places an actor on a PE that has one of its kind, and
replaces the processes used once no actor has been placed for a while, so that
filling the pool does not compete with the startup it served. The processes
belong to the PEs (_RayWorker), since a worker is a child of its actor's PE."""

import collections
import os
import sys

given = False        # this process was a ready one and has its actor now

MAX_KINDS = 4        # kinds kept per node; the one unused for longest goes first
MAX_FAILURES = 3     # ready processes of a kind that may die before it is given up


def _number(name, default):
    try:
        return type(default)(os.environ.get(name) or default)
    except ValueError:
        raise ValueError(name + ' must be a number, not ' + repr(os.environ[name]))


def wanted():
    """Ready processes per node and kind; 0: the pool is off."""
    return max(0, _number('CHARM4PY_RAY_READY_WORKERS', 0))


def _late_names():
    names = os.environ.get('CHARM4PY_RAY_READY_LATE_ENV', '')
    return {n.strip() for n in names.split(',') if n.strip()}


def log(text):
    if os.environ.get('CHARM4PY_RAY_READY_VERBOSE'):
        import time
        print('charm4py.ray: ' + time.strftime('%H:%M:%S ') + text, file=sys.stderr,
              flush=True)


def worker_env(spec):
    """The environment variables of an actor's worker process: its runtime_env's,
    and the GPUs it was given."""
    env_vars = (spec['runtime_env'] or {}).get('env_vars') or {}
    env = {k: str(v) for k, v in env_vars.items()}
    gpus = spec['accelerator_ids'].get('GPU')
    noset = env.get('RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES',
                    os.environ.get('RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES'))
    if gpus and not noset:
        env['CUDA_VISIBLE_DEVICES'] = ','.join(gpus)
    return env


def split_env(env):
    """(what a ready process starts with, what it is given with its actor)."""
    late = _late_names()
    return ({k: v for k, v in env.items() if k not in late},
            {k: v for k, v in env.items() if k in late})


def kind_of(spec):
    """The kind of an actor: (class, environment, sys.path of its job)."""
    start, _ = split_env(worker_env(spec))
    return (spec['class_id'], tuple(sorted(start.items())),
            tuple((spec['job'] or {}).get('sys_path') or ()))


class Plan(object):
    """The ready processes of a node, kept by its controller."""

    def __init__(self, want, pes, start, drop, later):
        """``start(pe, kind, modules, count)`` has a PE start ready processes,
        ``drop(pe, kind)`` end its idle ones of a kind; ``later(seconds, callback)``
        schedules a callback."""
        self.want = want
        self.pes = list(pes)
        self.start = start
        self.drop = drop
        self.later = later
        self.delay = _number('CHARM4PY_RAY_READY_DELAY', 30.0)
        self.min_modules = _number('CHARM4PY_RAY_READY_MIN_MODULES', 200)
        self.kinds = collections.OrderedDict()   # kind -> record, least recent first
        self.declined = set()                    # kinds not worth it, or given up
        self.generation = 0                      # only the newest refill runs

    def place(self, kind, load):
        """An actor of this kind is being placed. Returns (the PE whose ready
        process it gets, or None; whether its worker should report its modules)."""
        self.refill_later()
        rec = self.kinds.get(kind)
        if rec is None:
            return None, kind not in self.declined
        self.kinds.move_to_end(kind)
        have = [pe for pe in self.pes if rec['count'][pe] > 0]
        if not have:
            return None, False
        pe = min(have, key=lambda p: (load[p], p))
        rec['count'][pe] -= 1
        return pe, False

    def learn(self, kind, modules, fresh):
        """The first actor of a kind reported its modules; ``fresh`` of them were
        loaded before it was given its class (by any worker)."""
        if kind in self.kinds or kind in self.declined:
            return
        if len(modules) - fresh < self.min_modules:
            self.declined.add(kind)
            return
        while len(self.kinds) >= MAX_KINDS:
            old, rec = self.kinds.popitem(last=False)
            for pe in +rec['count']:
                self.drop(pe, old)
        self.kinds[kind] = {'modules': modules, 'count': collections.Counter(),
                            'failures': 0}
        log('learned %s: %d modules' % (kind[0], len(modules)))
        self.refill_later()

    def lost(self, kind, pe):
        """A ready process died while it was idle, or was not there any more."""
        rec = self.kinds.get(kind)
        if rec is None:
            return
        rec['count'][pe] = max(0, rec['count'][pe] - 1)
        rec['failures'] += 1
        if rec['failures'] >= MAX_FAILURES:
            del self.kinds[kind]
            self.declined.add(kind)
            for p in +rec['count']:
                self.drop(p, kind)
            print('charm4py.ray: ' + str(MAX_FAILURES) + ' ready processes for ' + kind[0] +
                  ' died; no more are started', file=sys.stderr, flush=True)
            return
        self.refill_later()

    def close(self):
        """The runtime stops: no refill runs any more."""
        self.generation = None
        self.kinds.clear()

    def refill_later(self):
        if self.generation is None:
            return
        self.generation += 1
        self.later(self.delay, lambda g=self.generation: self._refill(g))

    def _refill(self, generation):
        if generation != self.generation:
            return   # an actor was placed since: wait for a quiet moment
        for kind, rec in self.kinds.items():
            missing = self.want - sum(rec['count'].values())
            add = collections.Counter()
            for _ in range(missing):
                pe = min(self.pes, key=lambda p: (rec['count'][p], p))
                rec['count'][pe] += 1
                add[pe] += 1
            for pe, count in add.items():
                self.start(pe, kind, rec['modules'], count)
