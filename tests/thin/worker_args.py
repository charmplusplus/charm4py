"""A finished coroutine's arguments are freed, whichever worker greenlet ran it.

Run: python -m charmrun.start tests/thin/worker_args.py +p2   (and +p1)

Coroutines run on pooled worker greenlets, which outlive the tasks they run. A
greenlet keeps the arguments it was started with until its run function returns,
so every worker used to keep the arguments of its first task (and the message
they were received in) until the program exited. Each PE here runs TASKS
coroutines that are all suspended at the same time, so that each gets a worker
of its own, twice: the first round starts new workers and the second reuses
them. After each round no argument may still be alive.
"""
import gc
import weakref
import numpy as np
from charm4py import charm, Chare, Future, Group, coro

TASKS = 4


class Payload:
    pass


class G(Chare):

    def __init__(self):
        self.refs = []
        self.gates = []

    @coro
    def task(self, payload, array, started, finished):
        self.refs += [weakref.ref(payload), weakref.ref(array)]
        gate = Future()
        self.gates.append(gate)
        started.send(None)
        gate.get()
        finished.send(None)

    def release(self):
        gates, self.gates = self.gates, []
        for gate in gates:
            gate.send(None)

    def alive(self):
        # how many of this round's arguments still exist, of how many
        gc.collect()
        refs, self.refs = self.refs, []
        return sum(r() is not None for r in refs), len(refs)


def main(args):
    g = Group(G)
    npes = charm.numPes()
    for name in ('new workers', 'reused workers'):
        started, finished = Future(npes * TASKS), Future(npes * TASKS)
        for pe in range(npes):
            for i in range(TASKS):
                g[pe].task(Payload(), np.arange(1000), started, finished)
        started.get()
        g.release()
        finished.get()
        for pe in range(npes):
            alive, total = g[pe].alive(ret=True).get()
            assert total == 2 * TASKS, (pe, total)
            if alive:
                charm.abort('FAIL worker_args: %s: %d of %d arguments of finished coroutines '
                            'are still alive on PE %d' % (name, alive, total, pe))
    print('PASS worker_args')
    charm.exit()


charm.start(main)
