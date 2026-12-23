"""Ray Core contract tests, run unchanged against real Ray (the oracle) and
against charm4py.ray. See tests/ray_compat/README.md.

    # oracle (real Ray 2.56.x)
    python tests/ray_compat/contract.py
    # Charm4py
    python -m charmrun.start +p4 -m charm4py.ray.launch tests/ray_compat/contract.py

Arguments select tests by substring. The last output line is a JSON summary.
Resources assumed: one node with 4 CPUs and 2 (logical) GPUs, set by ray.init."""

import json
import os
import socket
import sys
import time
import traceback

import numpy as np
import ray
from ray.util.placement_group import (placement_group, placement_group_table,
                                      remove_placement_group, get_current_placement_group)
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

BACKEND = 'charm4py' if getattr(ray, '__charm4py__', False) else 'ray-' + ray.__version__
NUM_CPUS = 4
NUM_GPUS = 2


# ------------------------------------------------------------------ helpers

class Fail(AssertionError):
    pass


def check(cond, msg=''):
    if not cond:
        raise Fail(msg)


def raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types as e:
        return e
    except Exception as e:
        raise Fail('expected ' + str(exc_types) + ', got ' + type(e).__name__ + ': ' +
                   str(e)[:300])
    raise Fail('expected ' + str(exc_types) + ', nothing was raised')


def eventually(fn, timeout=10.0, interval=0.1):
    deadline = time.time() + timeout
    while True:
        value = fn()
        if value or time.time() > deadline:
            return value
        time.sleep(interval)


# ------------------------------------------------------------------ remote code

@ray.remote
def add(x, y=10):
    return x + y


@ray.remote
def ident(x):
    return x


@ray.remote
def noop():
    pass


@ray.remote(num_returns=2)
def two():
    return 1, 2


@ray.remote
def three():
    return 1, 2, 3


@ray.remote
def boom():
    raise ValueError('bad')


@ray.remote
def returns_exception():
    return ValueError('just a value')


@ray.remote
def slow(t, value=None):
    time.sleep(t)
    return t if value is None else value


@ray.remote
def fib(n):
    if n < 2:
        return n
    return sum(ray.get([fib.remote(n - 1), fib.remote(n - 2)]))


@ray.remote
def read_env(name):
    return os.environ.get(name)


@ray.remote
def array_sum(a):
    return float(np.sum(a))


@ray.remote
def make_array(n):
    return np.arange(n, dtype=np.float64)


@ray.remote
def sum_of_arrays(count, n):
    # some of these large results are produced on this task's own PE, which is
    # also their owner (home) PE
    return sum(float(a.sum()) for a in ray.get([make_array.remote(n) for _ in range(count)]))


@ray.remote
def task_context():
    ctx = ray.get_runtime_context()
    return ctx.get_task_id(), ctx.get_actor_id(), ctx.get_node_id()


@ray.remote
def call_actor(handle, n):
    return ray.get([handle.incr.remote() for _ in range(n)])[-1]


@ray.remote
def make_counter(start):
    return [Counter.remote(start=start)]


@ray.remote
class Counter:
    def __init__(self, start=0, step=1):
        self.value = start
        self.step = step
        self.log = []

    def incr(self, by=None):
        self.value += self.step if by is None else by
        return self.value

    def get(self):
        return self.value

    def append(self, i):
        self.log.append(i)

    def get_log(self):
        return self.log

    def fail(self):
        raise ValueError('actor method failed')

    def sleep(self, t):
        time.sleep(t)
        return t

    def leave(self):
        ray.actor.exit_actor()

    def add_ref(self, x):
        self.value += x
        return self.value

    @ray.method(num_returns=2)
    def pair(self):
        return self.value, -self.value

    def context(self):
        ctx = ray.get_runtime_context()
        pg = get_current_placement_group()
        return {'node_id': ctx.get_node_id(), 'actor_id': ctx.get_actor_id(),
                'task_id': ctx.get_task_id(), 'gpus': ctx.get_accelerator_ids()['GPU'],
                'pg_id': ctx.get_placement_group_id(),
                'current_pg': pg.id.hex() if pg is not None else None}


@ray.remote
class Probe:
    """Process-level behavior of an actor."""

    def pid(self):
        return os.getpid()

    def env(self, name):
        return os.environ.get(name)

    def spin_forever(self):
        while True:
            time.sleep(0.05)

    def crash(self):
        os._exit(3)

    def sleep(self, t):
        time.sleep(t)
        return t


@ray.remote
class BadInit:
    def __init__(self):
        raise KeyError('constructor failed')

    def m(self):
        return 1


@ray.remote
class FakeVllmWorker:
    """The calls RayExecutorV2 makes on RayWorkerProc, without a model."""

    def __init__(self, vllm_config, rank, input_shm_handle, is_driver_worker,
                 is_driver_node=False):
        self.rank = rank
        self.config = vllm_config
        self.is_driver_worker = is_driver_worker
        self.is_driver_node = is_driver_node
        self.local_rank = None

    def get_node_and_physical_gpu_ids(self):
        ctx = ray.get_runtime_context()
        return ctx.get_node_id(), [int(x) for x in ctx.get_accelerator_ids()['GPU']]

    def create_dist_init_method(self):
        s = socket.socket()
        s.bind(('', 0))
        port = s.getsockname()[1]
        s.close()
        return 'tcp://' + ray.util.get_node_ip_address() + ':' + str(port)

    def initialize_worker(self, local_rank, env_vars, distributed_init_method,
                          driver_env_vars=None, assigned_physical_gpu_ids=None):
        for k, v in (driver_env_vars or {}).items():
            os.environ.setdefault(k, v)
        os.environ.update(env_vars)
        self.local_rank = local_rank
        self.init_method = distributed_init_method
        self.gpu_ids = assigned_physical_gpu_ids
        return None

    def wait_for_init(self):
        return {'status': 'READY', 'handle': ('mq', self.rank, self.local_rank)}

    def run(self, seconds):
        time.sleep(seconds)
        return 'finished'


# ------------------------------------------------------------------ tests

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@test
def test_is_initialized():
    check(ray.is_initialized())


@test
def test_init_twice():
    raises(RuntimeError, ray.init)
    ray.init(ignore_reinit_error=True)
    check(ray.is_initialized())


@test
def test_task_basic():
    check(ray.get(add.remote(1, 2)) == 3)


@test
def test_task_kwargs_and_defaults():
    check(ray.get(add.remote(1, y=5)) == 6)
    check(ray.get(add.remote(x=2)) == 12)
    check(ray.get(add.remote(y=1, x=2)) == 3)


@test
def test_task_num_returns():
    a, b = two.remote()
    check(ray.get([a, b]) == [1, 2])
    refs = three.options(num_returns=3).remote()
    check(isinstance(refs, list) and len(refs) == 3)
    check(ray.get(refs) == [1, 2, 3])
    # options() returns a copy; the original keeps num_returns=1
    check(ray.get(three.remote()) == (1, 2, 3))
    check(add.options(num_returns=0).remote(1) is None)


@test
def test_task_num_returns_mismatch():
    refs = three.options(num_returns=2).remote()
    raises(Exception, ray.get, refs[0])


@test
def test_direct_calls_raise():
    raises(TypeError, add, 1)
    raises(TypeError, Counter)
    c = Counter.remote()
    raises(TypeError, c.get)


@test
def test_invalid_options():
    raises(ValueError, add.options, bogus=1)
    raises(ValueError, Counter.options, bogus=1)


@test
def test_returns_none():
    check(ray.get(noop.remote()) is None)
    check(ray.get(ray.put(None)) is None)


@test
def test_put_get():
    value = {'a': [1, 2, 3], 'b': 'text'}
    check(ray.get(ray.put(value)) == value)
    refs = [ray.put(i) for i in range(10)]
    check(ray.get(refs) == list(range(10)))
    check(ray.get([]) == [])
    check(ray.get(ray.put(7), timeout=0) == 7)


@test
def test_put_objectref_raises():
    raises(TypeError, ray.put, ray.put(1))


@test
def test_get_invalid_type():
    raises(ValueError, ray.get, 5)
    raises(ValueError, ray.get, (ray.put(1),))


@test
def test_large_numpy():
    a = np.arange(1 << 20, dtype=np.float64)
    ref = ray.put(a)
    check(np.array_equal(ray.get(ref), a))
    check(ray.get(array_sum.remote(ref)) == float(a.sum()))
    check(ray.get(array_sum.remote(make_array.remote(1 << 18))) ==
          float(np.arange(1 << 18).sum()))


@test
def test_large_results_owned_by_tasks():
    n = 1 << 12
    expected = 8 * float(np.arange(n).sum())
    check(ray.get(sum_of_arrays.remote(8, n), timeout=30) == expected)
    check(ray.get([sum_of_arrays.remote(8, n) for _ in range(4)], timeout=30) ==
          [expected] * 4)


@test
def test_many_timed_gets():
    # each timeout stays scheduled until it would fire, long after its get
    # returned; there must be no limit on how many are pending at once
    for i in range(300):
        check(ray.get(add.remote(i, 1), timeout=60) == i + 1)
    ready, _ = ray.wait([add.remote(1, 1) for _ in range(200)], num_returns=200, timeout=60)
    check(len(ready) == 200)


@test
def test_ref_args():
    check(ray.get(ident.remote(ray.put(5))) == 5)
    inner = ray.put(9)
    out = ray.get(ident.remote([inner]))
    check(isinstance(out[0], ray.ObjectRef), 'refs nested in a list are not resolved')
    check(out[0] == inner and hash(out[0]) == hash(inner))
    check(ray.get(out[0]) == 9)


@test
def test_chained_and_nested_tasks():
    check(ray.get(add.remote(add.remote(1, 2), add.remote(3, 4))) == 10)
    check(ray.get(fib.remote(10)) == 55)


@test
def test_task_exception():
    e = raises(ray.exceptions.RayTaskError, ray.get, boom.remote())
    check(isinstance(e, ValueError), 'RayTaskError is an instance of the cause class')
    check('bad' in str(e))
    check(isinstance(e.cause, ValueError))


@test
def test_dependency_failure():
    e = raises(ray.exceptions.RayTaskError, ray.get, ident.remote(boom.remote()))
    check(isinstance(e, ValueError))


@test
def test_exception_as_value():
    value = ray.get(returns_exception.remote())
    check(isinstance(value, ValueError) and str(value) == 'just a value')


@test
def test_get_timeout():
    ref = slow.remote(1.5)
    t0 = time.time()
    e = raises(ray.exceptions.GetTimeoutError, ray.get, ref, timeout=0.2)
    check(isinstance(e, TimeoutError))
    check(time.time() - t0 < 1.2, 'timeout took too long')
    check(ray.get(ref) == 1.5)


@test
def test_wait_order_and_num_returns():
    refs = [slow.remote(2.0, 'slow'), ident.remote(1), ident.remote(2)]
    ready, not_ready = ray.wait(refs, num_returns=2, timeout=10)
    check(ready == [refs[1], refs[2]], 'ready refs keep input order')
    check(not_ready == [refs[0]])
    ray.get(refs)
    ready, not_ready = ray.wait(refs, num_returns=1)
    check(len(ready) == 1 and ready[0] in refs and len(not_ready) == 2)
    check(sorted(map(refs.index, ready + not_ready)) == [0, 1, 2])
    check([r for r in refs if r in not_ready] == not_ready, 'not_ready keeps input order')


@test
def test_wait_timeout():
    ref = slow.remote(1.5)
    t0 = time.time()
    ready, not_ready = ray.wait([ref], timeout=0.2)
    check(ready == [] and not_ready == [ref])
    check(time.time() - t0 < 1.2)
    ready, not_ready = ray.wait([ref], timeout=0)
    check(ready == [] and not_ready == [ref])
    put_ref = ray.put(3)
    ready, _ = ray.wait([put_ref], timeout=0)
    check(ready == [put_ref], 'a put object is ready at once')
    ray.get(ref)


@test
def test_wait_errors():
    r = ray.put(1)
    raises(ValueError, ray.wait, [r, r])
    raises(ValueError, ray.wait, [r], num_returns=2)
    raises(ValueError, ray.wait, [r], num_returns=0)
    raises(TypeError, ray.wait, r)
    raises(TypeError, ray.wait, (r,))
    check(ray.wait([]) == ([], []))


@test
def test_objectref_type():
    from ray.types import ObjectRef
    ref = add.remote(1, 1)
    check(isinstance(ref, ray.ObjectRef))
    # ray.types.ObjectRef is only a generic type for annotations
    check(not isinstance(ref, ObjectRef) and ObjectRef[int] is not None)
    check(isinstance(ref.hex(), str) and len(ref.hex()) == 56)
    check(ref == ref and len({ref, ref}) == 1)


@test
def test_actor_state():
    c = Counter.remote(start=5, step=2)
    check(isinstance(c, ray.actor.ActorHandle))
    for _ in range(3):
        c.incr.remote()
    check(ray.get(c.get.remote()) == 11)
    check(ray.get(c.incr.remote(by=100)) == 111)


@test
def test_actor_call_order():
    c = Counter.remote()
    for i in range(200):
        c.append.remote(i)
    check(ray.get(c.get_log.remote()) == list(range(200)))


@test
def test_actor_method_num_returns():
    c = Counter.remote(start=4)
    a, b = c.pair.remote()
    check(ray.get([a, b]) == [4, -4])


@test
def test_actor_ref_args():
    c = Counter.remote(start=ray.put(10))
    check(ray.get(c.add_ref.remote(ray.put(5))) == 15)
    check(ray.get(c.add_ref.remote(add.remote(1, 1))) == 17)


@test
def test_actor_handle_in_task():
    c = Counter.remote()
    check(ray.get(call_actor.remote(c, 5)) == 5)
    check(ray.get(c.get.remote()) == 5)


@test
def test_actor_created_in_task():
    [c] = ray.get(make_counter.remote(40))
    check(ray.get(c.incr.remote()) == 41)


@test
def test_actor_ready():
    c = Counter.remote()
    check(ray.get(c.__ray_ready__.remote()) is True)


@test
def test_named_actors():
    c = Counter.options(name='contract_named').remote(start=1)
    c.incr.remote()
    h = ray.get_actor('contract_named')
    check(isinstance(h, ray.actor.ActorHandle))
    check(ray.get(h.get.remote()) == 2)
    e = raises(ValueError, Counter.options(name='contract_named').remote)
    check('already taken' in str(e))
    same = Counter.options(name='contract_named', get_if_exists=True).remote()
    check(ray.get(same.get.remote()) == 2)
    raises(ValueError, ray.get_actor, 'contract_missing')
    ray.kill(c)

    def name_released():
        try:
            ray.get_actor('contract_named')
            return False
        except ValueError:
            return True
    # ray.kill returns before the actor is gone (in Ray too): the name is
    # released soon after, not necessarily before the next call
    check(eventually(name_released, 10), 'the name is still taken after ray.kill')


@test
def test_actor_method_exception():
    c = Counter.remote(start=3)
    e = raises(ray.exceptions.RayTaskError, ray.get, c.fail.remote())
    check(isinstance(e, ValueError))
    check(ray.get(c.get.remote()) == 3, 'actor survives a method exception')


@test
def test_actor_constructor_failure():
    a = BadInit.remote()
    e = raises(ray.exceptions.RayActorError, ray.get, a.m.remote(), timeout=30)
    check(isinstance(e, ray.exceptions.ActorDiedError))


@test
def test_kill():
    c = Counter.remote()
    check(ray.get(c.incr.remote()) == 1)
    ray.kill(c)

    def dead():
        # ray.kill is asynchronous in Ray: a call made right after it may still run
        try:
            ray.get(c.get.remote(), timeout=10)
            return False
        except ray.exceptions.RayActorError:
            return True
    check(eventually(dead, 20), 'calls fail after kill')
    raises(ValueError, ray.kill, ray.put(1))


@test
def test_kill_fails_pending_call():
    c = Counter.remote()
    ray.get(c.__ray_ready__.remote())
    pending = c.sleep.remote(2)
    time.sleep(0.3)
    ready, _ = ray.wait([pending], timeout=0)
    check(ready == [], 'still running')
    t0 = time.time()
    ray.kill(c)
    raises(ray.exceptions.RayActorError, ray.get, pending, timeout=10)
    check(time.time() - t0 < 1.5, 'the pending call fails promptly')


@test
def test_exit_actor():
    c = Counter.remote()
    raises(ray.exceptions.RayActorError, ray.get, c.leave.remote(), timeout=30)
    raises(ray.exceptions.RayActorError, ray.get, c.get.remote(), timeout=30)


@test
def test_actor_process_isolation():
    a, b = Probe.remote(), Probe.remote()
    pid_a, pid_b = ray.get([a.pid.remote(), b.pid.remote()])
    check(pid_a != os.getpid() and pid_b != os.getpid() and pid_a != pid_b,
          'every actor has its own process')
    env = Probe.options(runtime_env={'env_vars': {'CONTRACT_ONLY_IN_ACTOR': 'yes'}}).remote()
    check(ray.get(env.env.remote('CONTRACT_ONLY_IN_ACTOR')) == 'yes')
    check(os.environ.get('CONTRACT_ONLY_IN_ACTOR') is None, 'the driver is unaffected')
    check(ray.get(a.env.remote('CONTRACT_ONLY_IN_ACTOR')) is None,
          'other actors are unaffected')
    gpu = Probe.options(num_gpus=1).remote()
    visible = ray.get(gpu.env.remote('CUDA_VISIBLE_DEVICES'))
    check(visible in [str(i) for i in range(NUM_GPUS)], 'CUDA_VISIBLE_DEVICES=' + str(visible))
    for h in (a, b, env, gpu):
        ray.kill(h)


@test
def test_blocking_actors_run_concurrently():
    actors = [Probe.remote() for _ in range(3)]
    ray.get([h.pid.remote() for h in actors])
    t0 = time.time()
    check(ray.get([h.sleep.remote(1.0) for h in actors], timeout=10) == [1.0] * 3)
    check(time.time() - t0 < 2.0, 'took %.2fs' % (time.time() - t0))
    for h in actors:
        ray.kill(h)


@test
def test_kill_stops_running_code():
    a = Probe.remote()
    pid = ray.get(a.pid.remote())
    pending = a.spin_forever.remote()
    time.sleep(0.3)
    ray.kill(a)
    raises(ray.exceptions.RayActorError, ray.get, pending, timeout=10)

    def gone():
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
    check(eventually(gone, 10), 'the actor process exited')


@test
def test_actor_crash_detected():
    a = Probe.remote()
    ray.get(a.pid.remote())
    e = raises(ray.exceptions.RayActorError, ray.get, a.crash.remote(), timeout=30)
    check(isinstance(e, ray.exceptions.ActorDiedError))
    raises(ray.exceptions.RayActorError, ray.get, a.pid.remote(), timeout=30)


@test
def test_driver_threads():
    """vLLM's RayWorkerMonitor: a driver thread polls ray.wait with a timeout
    while the main thread keeps using Ray."""
    import threading
    w = Probe.remote()
    run_ref = w.sleep.remote(1.5)
    seen = {}

    def monitor():
        polls = 0
        while True:
            done, _ = ray.wait([run_ref], num_returns=1, timeout=0.2)
            polls += 1
            if done:
                seen['polls'] = polls
                seen['value'] = ray.get(done[0])
                return
    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    check([ray.get(add.remote(i, i)) for i in range(5)] == [0, 2, 4, 6, 8])
    t.join(timeout=10)
    check(not t.is_alive(), 'the monitor thread finished')
    check(seen.get('value') == 1.5 and seen['polls'] >= 2, str(seen))
    ray.kill(w)


@test
def test_runtime_context_driver():
    ctx = ray.get_runtime_context()
    node_ids = [n['NodeID'] for n in ray.nodes()]
    check(ctx.get_node_id() in node_ids)
    check(len(ctx.get_node_id()) == 56)
    check(ctx.get_actor_id() is None and ctx.get_task_id() is None)
    check(isinstance(ctx.get_job_id(), str))
    check(isinstance(ctx.namespace, str))
    check(ctx.get_accelerator_ids()['GPU'] == [])
    check(get_current_placement_group() is None)


@test
def test_runtime_context_task_and_actor():
    task_id, actor_id, node_id = ray.get(task_context.remote())
    check(task_id is not None and actor_id is None)
    check(node_id in [n['NodeID'] for n in ray.nodes()])
    c = Counter.remote()
    info = ray.get(c.context.remote())
    check(info['actor_id'] == c._actor_id.hex())
    check(info['task_id'] is not None)
    check(info['gpus'] == [] and info['pg_id'] is None and info['current_pg'] is None)


@test
def test_nodes_and_resources():
    nodes = ray.nodes()
    check(len(nodes) >= 1)
    for n in nodes:
        for key in ('NodeID', 'Alive', 'NodeManagerAddress', 'Resources'):
            check(key in n, key)
        check(n['Alive'] is True)
    total = ray.cluster_resources()
    check(total.get('CPU') == float(NUM_CPUS) and total.get('GPU') == float(NUM_GPUS),
          str(total))
    check(ray.util.get_node_ip_address() == nodes[0]['NodeManagerAddress'])
    from ray._private.state import available_resources_per_node
    per_node = available_resources_per_node()
    check(set(per_node) == set(n['NodeID'] for n in nodes))


@test
def test_actor_gpu_accounting():
    def free_gpus():
        return ray.available_resources().get('GPU', 0)
    check(eventually(lambda: free_gpus() == NUM_GPUS), 'all GPUs free at start')
    c = Counter.options(num_gpus=1).remote()
    info = ray.get(c.context.remote())
    check(len(info['gpus']) == 1)
    check(eventually(lambda: free_gpus() == NUM_GPUS - 1), 'one GPU in use')
    ray.kill(c)
    check(eventually(lambda: free_gpus() == NUM_GPUS), 'GPU released by kill')


@test
def test_placement_group_basic():
    pg = placement_group([{'CPU': 1}, {'CPU': 1}], strategy='PACK')
    check(ray.get(pg.ready(), timeout=30) == pg)
    check(pg.bundle_specs == [{'CPU': 1.0}, {'CPU': 1.0}])
    table = placement_group_table(pg)
    check(table['state'] == 'CREATED' and table['strategy'] == 'PACK')
    check(sorted(table['bundles_to_node_id']) == [0, 1])
    node_ids = [n['NodeID'] for n in ray.nodes()]
    check(all(n in node_ids for n in table['bundles_to_node_id'].values()))
    remove_placement_group(pg)


@test
def test_placement_group_validation():
    raises(ValueError, placement_group, [{'CPU': 1}], strategy='NOPE')
    raises(ValueError, placement_group, [])
    raises(ValueError, placement_group, [{}])


@test
def test_placement_group_infeasible_and_pending():
    big = placement_group([{'GPU': 100}])
    ready, _ = ray.wait([big.ready()], timeout=0.5)
    check(ready == [])
    raises(ray.exceptions.GetTimeoutError, ray.get, big.ready(), timeout=0)
    remove_placement_group(big)
    first = placement_group([{'GPU': NUM_GPUS}])
    ray.get(first.ready(), timeout=30)
    second = placement_group([{'GPU': 1}])
    ready, _ = ray.wait([second.ready()], timeout=0.5)
    check(ready == [], 'no GPU is free')
    remove_placement_group(first)
    check(ray.get(second.ready(), timeout=30) == second, 'ready once GPUs are released')
    remove_placement_group(second)


@test
def test_placement_group_actors():
    pg = placement_group([{'GPU': 1}] * NUM_GPUS, strategy='PACK')
    ray.get(pg.ready(), timeout=30)
    actors = [Counter.options(num_cpus=0, num_gpus=1, scheduling_strategy=
                              PlacementGroupSchedulingStrategy(pg, i)).remote()
              for i in range(NUM_GPUS)]
    infos = ray.get([a.context.remote() for a in actors])
    gpus = sorted(g for info in infos for g in info['gpus'])
    check(gpus == [str(i) for i in range(NUM_GPUS)], 'distinct GPUs: ' + str(gpus))
    check(all(info['pg_id'] == pg.id.hex() for info in infos))
    check(all(info['current_pg'] == pg.id.hex() for info in infos))
    remove_placement_group(pg)
    for a in actors:
        raises(ray.exceptions.RayActorError, ray.get, a.get.remote(), timeout=30)
    check(eventually(lambda: ray.available_resources().get('GPU', 0) == NUM_GPUS),
          'GPUs released')


@test
def test_fake_vllm_v2_lifecycle():
    """RayExecutorV2's startup, monitoring and shutdown sequence."""
    world = NUM_GPUS
    pg = placement_group([{'GPU': 1.0} for _ in range(world)], strategy='PACK')
    ray.get(pg.ready(), timeout=30)
    table = placement_group_table(pg)
    node_ip = {n['NodeID']: n['NodeManagerAddress'] for n in ray.nodes() if n['Alive']}
    driver_node = ray.get_runtime_context().get_node_id()
    bundles = [(i, table['bundles_to_node_id'][i]) for i, b in enumerate(pg.bundle_specs)
               if b.get('GPU')]
    bundles.sort(key=lambda b: (b[1] != driver_node, b[1]))
    check(all(node in node_ip for _, node in bundles))
    workers = []
    for rank, (bundle_index, node) in enumerate(bundles):
        workers.append(FakeVllmWorker.options(
            name='contract_vllm_worker_' + str(rank), num_cpus=0, num_gpus=1,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=bundle_index),
            runtime_env={'env_vars': {'CONTRACT_FAKE_VLLM': '1'}},
        ).remote(vllm_config={'model': 'fake'}, rank=rank, input_shm_handle=('shm', 0),
                 is_driver_worker=(rank == 0), is_driver_node=(node == driver_node)))
    ids = ray.get([w.get_node_and_physical_gpu_ids.remote() for w in workers])
    check(sorted(g for _, gs in ids for g in gs) == list(range(world)))
    init_method = ray.get(workers[0].create_dist_init_method.remote())
    check(init_method.startswith('tcp://'))
    node_workers = {}
    for i, (node, _) in enumerate(ids):
        node_workers.setdefault(node, []).append(i)
    ray.get([w.initialize_worker.remote(node_workers[ids[i][0]].index(i), {'X': '1'},
                                        init_method, {'Y': '2'},
                                        assigned_physical_gpu_ids=sorted(ids[i][1]))
             for i, w in enumerate(workers)])
    results = ray.get([w.wait_for_init.remote() for w in workers])
    check(all(r['status'] == 'READY' for r in results))
    run_refs = [w.run.remote(3.0) for w in workers]
    done, _ = ray.wait(run_refs, num_returns=1, timeout=0.5)
    check(done == [], 'workers are running')
    ray.kill(workers[1], no_restart=True)
    t0 = time.time()
    done, _ = ray.wait(run_refs, num_returns=1, timeout=5)
    check(done == [run_refs[1]], 'the monitor sees the killed worker: ' + str(done))
    check(time.time() - t0 < 2.5)
    raises(ray.exceptions.RayActorError, ray.get, run_refs[1], timeout=5)
    for w in workers:
        ray.kill(w)
    for w in workers:
        raises(ray.exceptions.RayActorError, ray.get, w.wait_for_init.remote(), timeout=5)
    remove_placement_group(pg)
    check(eventually(lambda: ray.available_resources().get('GPU', 0) == NUM_GPUS),
          'no leaked reservation')


@ray.remote
class FakeEngineCore:
    """vLLM's DPMoEEngineCoreActor: it runs on the CPU bundle of its placement
    group and creates its executor's worker on the GPU bundle."""

    def __init__(self, dp_rank):
        self.worker = FakeVllmWorker.options(
            name='contract_vllm_worker_dp' + str(dp_rank), num_cpus=0, num_gpus=1,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=get_current_placement_group(), placement_group_bundle_index=0),
        ).remote({'model': 'fake'}, dp_rank, None, True)
        _, self.gpus = ray.get(self.worker.get_node_and_physical_gpu_ids.remote())
        self.run_ref = self.worker.run.remote(600)

    def wait_for_init(self):
        return self.gpus

    def run(self):
        time.sleep(600)


@test
def test_fake_vllm_elastic_scaling():
    """CoreEngineActorManager's elastic scaling: engines are added by a thread
    and removed with their placement groups, again and again under the same
    names, while another thread watches every engine's run() with ray.wait."""
    import threading
    from ray._private.state import available_resources_per_node, total_resources_per_node
    engines, run_refs, unexpected, errors = [], [], [], []
    stop = threading.Event()

    def add_engines(new_size):
        to_create, new = new_size - len(engines), []
        total = total_resources_per_node()
        for node_id, free in available_resources_per_node().items():
            ip = [k for k in free if k.startswith('node:') and k != 'node:__internal_head__'
                  and '_group_' not in k][0]
            check(int(total[node_id]['GPU']) == NUM_GPUS)
            for _ in range(min(int(free.get('GPU', 0)), to_create - len(new))):
                rank = len(engines) + len(new)
                pg = placement_group([{'GPU': 1.0, ip: 0.001}, {'CPU': 1.0}],
                                     strategy='STRICT_PACK', name='contract_dp_rank_' + str(rank))
                new.append((pg, FakeEngineCore.options(
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=pg, placement_group_bundle_index=1)).remote(rank)))
        check(len(new) == to_create, 'not enough free GPUs')
        gpus = ray.get([e.wait_for_init.remote() for _, e in new], timeout=60)
        engines.extend(new)
        run_refs.extend([e.run.remote() for _, e in new])
        return gpus

    def in_thread(fn, *args):
        out = []

        def run():
            try:
                out.append(fn(*args))
            except BaseException as e:
                errors.append(e)
        t = threading.Thread(target=run)
        t.start()
        t.join(90)
        check(not errors and out, 'scaling failed: ' + repr(errors[:1]))
        return out[0]

    def monitor():
        while not stop.is_set():
            done, _ = ray.wait(list(run_refs), timeout=0.5)
            unexpected.extend(r for r in done if r in run_refs and not stop.is_set())

    first = in_thread(add_engines, 1)
    watcher = threading.Thread(target=monitor)
    watcher.start()
    try:
        for _ in range(3):
            second = in_thread(add_engines, 2)
            check(sorted(first[0] + second[0]) == [0, 1], 'each engine has its own GPU')
            ref = run_refs.pop()
            pg, engine = engines.pop()
            remove_placement_group(pg)
            raises(ray.exceptions.RayActorError, ray.get, ref, timeout=30)
            check(eventually(lambda: ray.available_resources().get('GPU', 0) == NUM_GPUS - 1),
                  'the removed engine\'s GPU is free again')
        check(not unexpected, 'the monitor saw a failure of an engine that was kept')
    finally:
        stop.set()
        watcher.join(10)
        for pg, engine in engines:
            ray.kill(engine)
            remove_placement_group(pg)
    check(eventually(lambda: ray.available_resources().get('GPU', 0) == NUM_GPUS),
          'no leaked reservation')


@test
def test_runtime_env_class_and_task_env_vars():
    from ray.runtime_env import RuntimeEnv
    env = RuntimeEnv(env_vars={'CONTRACT_TASK_ENV': 'x'})
    check(isinstance(env, dict) and env['env_vars'] == {'CONTRACT_TASK_ENV': 'x'})
    check(ray.get(read_env.options(runtime_env=env).remote('CONTRACT_TASK_ENV')) == 'x')
    # it does not leak into other tasks' workers
    check(ray.get([read_env.remote('CONTRACT_TASK_ENV') for _ in range(8)]) == [None] * 8)
    actor = Probe.options(runtime_env=RuntimeEnv(env_vars={'CONTRACT_TASK_ENV': 'y'})).remote()
    check(ray.get(actor.env.remote('CONTRACT_TASK_ENV')) == 'y')
    ray.kill(actor)


@ray.remote
def change_own_runtime_env():
    from ray.runtime_env import RuntimeEnv
    env = ray.get_runtime_context().runtime_env
    as_dict = env.to_dict()
    as_dict['env_vars']['CONTRACT_TASK_ENV'] = 'changed'
    kept = env['env_vars']['CONTRACT_TASK_ENV']
    env['env_vars']['CONTRACT_TASK_ENV'] = 'changed'
    again = ray.get_runtime_context().runtime_env['env_vars']['CONTRACT_TASK_ENV']
    return isinstance(env, RuntimeEnv), type(as_dict) is dict, kept, again


@test
def test_runtime_env_in_context():
    # vLLM calls runtime_env.to_dict() and masks the values in what it returns
    env = {'env_vars': {'CONTRACT_TASK_ENV': 'x'}}
    result = ray.get(change_own_runtime_env.options(runtime_env=env).remote())
    check(tuple(result) == (True, True, 'x', 'x'), result)
    check(ray.get_runtime_context().runtime_env.to_dict().get('env_vars', {}) == {})


@ray.remote
class CreatesOthers:
    NAMES = ('CONTRACT_A', 'CONTRACT_B', 'CONTRACT_C')

    def environments(self, in_thread=False):
        """What an actor and a task created by this one see, without and with a
        runtime_env of their own."""
        if in_thread:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(1) as pool:
                return pool.submit(self.environments).result()
        own = {'env_vars': {'CONTRACT_B': 'child', 'CONTRACT_C': 'c'}}
        actors = [Probe.remote(), Probe.options(runtime_env=own).remote()]
        seen = [[ray.get(a.env.remote(n)) for n in self.NAMES] for a in actors]
        for a in actors:
            ray.kill(a)
        seen.append(ray.get([read_env.remote(n) for n in self.NAMES]))
        seen.append(ray.get([read_env.options(runtime_env=own).remote(n) for n in self.NAMES]))
        return seen


@ray.remote
def creates_actor():
    a = Probe.remote()
    return ray.get(a.env.remote('CONTRACT_A'))


@ray.remote
def sleep_then(seconds, error=False):
    time.sleep(seconds)
    if error:
        raise ValueError('first')
    return seconds


@test
def test_get_raises_the_first_error():
    """ray.get of a list does not wait for the other objects once one is an
    error (they may never come: vLLM's engines wait for the one that failed)."""
    t0 = time.time()
    slow = sleep_then.remote(4)
    try:
        ray.get([slow, sleep_then.remote(0.3, True)])
        check(False, 'no error')
    except ValueError as e:
        check('first' in str(e))
    check(time.time() - t0 < 3, 'raised after %.1f s' % (time.time() - t0))
    check(ray.get(slow) == 4)


@test
def test_omp_num_threads_is_the_number_of_cpus():
    """A worker's libraries (torch) use as many threads as its task or actor has
    CPUs, at least 1, and not one per core, unless the user has set a number."""
    name, own = 'OMP_NUM_THREADS', {'env_vars': {'OMP_NUM_THREADS': '5'}}
    given = os.environ.get(name)
    for cpus, expected in ((None, '1'), (0, '1'), (1, '1'), (2, '2')):
        opts = {} if cpus is None else {'num_cpus': cpus}
        actor = Probe.options(**opts).remote()
        seen = ray.get([read_env.options(**opts).remote(name), actor.env.remote(name)], timeout=60)
        ray.kill(actor)
        check(seen == [given or expected] * 2, (cpus, seen))
    check(ray.get(read_env.options(num_cpus=2, runtime_env=own).remote(name), timeout=60) == '5')
    check(os.environ.get(name) == given, 'the driver keeps its own')


@ray.remote
def assigned_resources():
    return ray.get_runtime_context().get_assigned_resources()


@test
def test_assigned_resources_of_a_task():
    for cpus, expected in ((None, {'CPU': 1}), (0, {}), (2, {'CPU': 2})):
        opts = {} if cpus is None else {'num_cpus': cpus}
        seen = ray.get(assigned_resources.options(**opts).remote(), timeout=60)
        check(seen == expected, (cpus, seen))


@test
def test_runtime_env_is_inherited():
    """A task or actor gets the runtime_env of the one that creates it, under its
    own (vLLM's workers get their engine's variables this way)."""
    env = {'env_vars': {'CONTRACT_A': 'a', 'CONTRACT_B': 'b'}}
    actor = CreatesOthers.options(runtime_env=env).remote()
    expected = [['a', 'b', None], ['a', 'child', 'c']] * 2
    seen = ray.get(actor.environments.remote(), timeout=60)
    check(seen == expected, seen)
    seen = ray.get(actor.environments.remote(in_thread=True), timeout=60)
    check(seen == expected, seen)
    ray.kill(actor)
    check(ray.get(creates_actor.options(runtime_env=env).remote(), timeout=60) == 'a')
    # and it does not reach what the driver creates
    check(ray.get(creates_actor.remote(), timeout=60) is None)


@ray.remote
class StartsProcess:
    def ray_in_child(self):
        """Which ray a process started by this actor imports, and its sys.path."""
        import subprocess
        code = ('import json, sys, ray; '
                'print(json.dumps([getattr(ray, "__charm4py__", False), sys.path]))')
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        check(out.returncode == 0, out.stderr[-500:])
        return json.loads(out.stdout.splitlines()[-1])


@test
def test_runtime_env_python_path():
    """vLLM's end-to-end tests set PYTHONPATH in a runtime_env and start the
    engine process from an actor; that process must still get the same ray."""
    import tempfile
    path = os.path.realpath(tempfile.mkdtemp())
    actor = StartsProcess.options(runtime_env={'env_vars': {'PYTHONPATH': path}}).remote()
    same_ray, sys_path = ray.get(actor.ray_in_child.remote(), timeout=60)
    check(same_ray == getattr(ray, '__charm4py__', False), 'the child imported another ray')
    check(path in sys_path, sys_path)
    ray.kill(actor)
    os.rmdir(path)


@test
def test_state_list_nodes():
    from ray.util.state import list_nodes
    try:
        nodes = list_nodes()
    except Exception as e:
        if BACKEND != 'charm4py' and 'dashboard' in str(e).lower():
            return   # Ray's state API needs the dashboard, which the suite disables
        raise
    check(len(nodes) == len([n for n in ray.nodes() if n['Alive']]))
    node = nodes[0]
    check(node.node_id == ray.get_runtime_context().get_node_id())
    check(node.node_ip == ray.nodes()[0]['NodeManagerAddress'])
    check(node.state == 'ALIVE' and node.is_head_node)


@ray.remote
class Holder:
    def __init__(self):
        self.kept = None

    def make(self, n):
        return np.ones(n)

    def keep(self, refs):
        self.kept = refs   # nested references: borrowed, not resolved
        return len(refs)

    def drop(self):
        self.kept = None


@test
def test_objects_are_freed():
    """Objects nobody references any more are freed everywhere (charm4py only:
    it reads the object store's size)."""
    if BACKEND != 'charm4py':
        return
    counts = ray._object_counts

    def total():
        return sum(objects for objects, _ in counts())

    base = total()
    holder = Holder.remote()
    for i in range(20):
        ref = ray.put(np.zeros(50000))
        check(ray.get(array_sum.remote(ref)) == 0.0)
        check(ray.get(holder.make.remote(1000)).sum() == 1000)
        refs = [make_array.remote(2000) for _ in range(3)]
        check(ray.get(holder.keep.remote(refs)) == 3)
        del ref, refs
    # the actor still holds the last 3 arrays
    check(eventually(lambda: total() <= base + 3, timeout=20),
          'objects left: ' + str(total() - base))
    ray.get(holder.drop.remote())
    check(eventually(lambda: total() <= base, timeout=20),
          'objects left after drop: ' + str(total() - base))
    ray.kill(holder)


def _joined_job(address, results, finish, use_shutdown):
    """Runs in a process the driver starts: joins the cluster like vLLM's engine
    process does (ray.init with RAY_ADDRESS set), as a job of its own."""
    try:
        if address is not None:
            os.environ['RAY_ADDRESS'] = address
        ray.init()
        ctx = ray.get_runtime_context()
        actor = Counter.options(name='contract_joined', namespace='contract_joined',
                                num_cpus=0).remote(10)
        results.put(('ok', ctx.get_job_id(), ray.get(actor.incr.remote()),
                     ray.get(add.remote(1, 2)), ray.is_initialized()))
    except BaseException as e:
        results.put(('error', repr(e)))
    finish.wait(60)
    if use_shutdown:
        ray.shutdown()
    # otherwise the job ends when this process exits


def _check_joined_process(context, address, use_shutdown):
    import multiprocessing
    mp = multiprocessing.get_context(context)
    results, finish = mp.Queue(), mp.Event()
    proc = mp.Process(target=_joined_job, args=(address, results, finish, use_shutdown))
    proc.start()
    try:
        reply = results.get(timeout=120)
        check(reply[0] == 'ok', 'the joined process failed: ' + str(reply))
        _, job_id, value, task_value, initialized = reply
        check(job_id != ray.get_runtime_context().get_job_id(), 'a job of its own')
        check((value, task_value, initialized) == (11, 3, True), str(reply))
        # its named actor is visible to other jobs
        actor = ray.get_actor('contract_joined', namespace='contract_joined')
        check(ray.get(actor.incr.remote(), timeout=30) == 12)
    finally:
        finish.set()
        proc.join(60)
    check(proc.exitcode == 0, 'exit code ' + str(proc.exitcode))

    def actor_gone():
        try:
            ray.get_actor('contract_joined', namespace='contract_joined')
            return False
        except ValueError:
            return True
    # the job's actors end with it
    check(eventually(actor_gone, timeout=60), 'the joined job\'s actor outlives it')
    check(ray.get(add.remote(2, 2)) == 4, 'the driver\'s job is unaffected')


@test
def test_spawned_process_joins_cluster():
    """vLLM's engine process: started by the driver, ray.init() via RAY_ADDRESS."""
    _check_joined_process('spawn', ray.get_runtime_context().gcs_address, False)


@test
def test_joined_job_shutdown():
    _check_joined_process('spawn', ray.get_runtime_context().gcs_address, True)


@test
def test_forked_process_joins_cluster():
    """vLLM forks its engine process by default. Ray does not support forking a
    process in which Ray is initialized, so this runs on charm4py only."""
    if BACKEND != 'charm4py':
        return
    _check_joined_process('fork', None, False)


@test
def test_shutdown_and_reinit():
    ray.shutdown()
    check(not ray.is_initialized())
    ray.init(num_cpus=NUM_CPUS, num_gpus=NUM_GPUS, include_dashboard=False,
             log_to_driver=False)
    check(ray.is_initialized())
    check(ray.get(add.remote(2, 3)) == 5)


# ------------------------------------------------------------------ runner

def main(argv):
    ray.init(num_cpus=NUM_CPUS, num_gpus=NUM_GPUS, include_dashboard=False,
             log_to_driver=False)
    selected = [t for t in TESTS if not argv or any(a in t.__name__ for a in argv)]
    results = {}
    for t in selected:
        t0 = time.time()
        try:
            t()
            status, detail = 'PASS', ''
        except Exception as e:
            status = 'FAIL'
            detail = type(e).__name__ + ': ' + str(e)[:500]
            if not isinstance(e, Fail):
                detail += '\n' + traceback.format_exc()
        elapsed = time.time() - t0
        results[t.__name__] = status
        print('%-4s %-45s %6.2fs %s' % (status, t.__name__, elapsed, detail), flush=True)
    passed = sum(1 for s in results.values() if s == 'PASS')
    print('%s: %d/%d passed' % (BACKEND, passed, len(results)), flush=True)
    print('RESULTS ' + json.dumps({'backend': BACKEND, 'results': results}), flush=True)
    ray.shutdown()
    return 0 if passed == len(results) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
