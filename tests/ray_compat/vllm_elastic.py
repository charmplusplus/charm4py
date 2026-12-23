"""Repeated elastic scaling of a vLLM server on the Ray backend, 2 -> 4 -> 2
engines, on one node with 4 GPUs.

    git clone -b v0.35.0 --depth 1 --filter=blob:none --sparse <vllm> vt
    git -C vt sparse-checkout set tests; cd vt      # the server is started by vLLM's test code
    python -m charmrun.start +p4 -m charm4py.ray.launch .../vllm_elastic.py [CYCLES]
    python .../vllm_elastic.py [CYCLES]             # real Ray, which vLLM starts itself

SETTLE=seconds waits before every scale-up, so that a pool of ready worker processes
is full: charm4py.ray's (CHARM4PY_RAY_READY_WORKERS=2 and
CHARM4PY_RAY_READY_LATE_ENV=VLLM_ELASTIC_EP_SCALE_UP_LAUNCH), or with RAY_POOL=2 the
counterpart for Ray (see ray_ready_workers.py).

Model, server options, scaling request and traffic are those of vLLM's
tests/distributed/test_elastic_ep.py; that test scales up and down once per
server, this program CYCLES times. After each step every engine must answer a
request, and after scaling down two GPUs must lose most of their memory use.
vLLM's built-in load balancer needs two engines, so 1 is not a possible size.
Needs NIXL (nixl, nixl-cu13). Per cycle, in seconds unless noted:
    up, down        the scaling request, from sending it to its answer
    up/down_stall   part of it during which vLLM turned requests away
    release         end of scaling down until two GPUs use less than half of
                    what they did
    left_mib        memory still in use on those two GPUs after that (MiB)"""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time

SMALL, LARGE = 2, 4


def nvidia_smi(query):
    out = subprocess.run(['nvidia-smi', '--query-' + query, '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout
    return [[field.strip() for field in line.split(',')] for line in out.splitlines() if line]


def gpu_memory():
    return [int(used) for used, in nvidia_smi('gpu=memory.used')]


def gpu_users():
    """{GPU: [(process, MiB)]}, the processes that have memory on each GPU."""
    index = {uuid: int(i) for i, uuid in nvidia_smi('gpu=index,uuid')}
    users = {i: [] for i in sorted(index.values())}
    for uuid, pid, used in nvidia_smi('compute-apps=gpu_uuid,pid,used_memory'):
        try:
            with open('/proc/%s/comm' % pid) as f:
                name = f.read().strip()
        except OSError:
            name = 'gone'
        users[index[uuid]].append((name + ':' + pid, used))
    return users


def ask(server, rank, model):
    """The answer of one engine to a fixed prompt."""
    import requests
    r = requests.post(server.url_for('v1/completions'), timeout=120,
                      headers={'X-data-parallel-rank': str(rank)},
                      json={'model': model, 'prompt': 'The capital of France is',
                            'max_tokens': 16, 'temperature': 0})
    assert r.status_code == 200, (rank, r.status_code, r.text[:300])
    return r.json()['choices'][0]['text']


def scale(test, server, old, new):
    """vLLM's own scaling step under light traffic: (seconds, seconds stalled)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        test._scale_with_traffic(server, old, new, 'light')
    print(out.getvalue().strip(), flush=True)
    m = re.search(r'scale_seconds=([\d.]+) downtime_seconds=([\d.]+)', out.getvalue())
    return float(m.group(1)), float(m.group(2))


def main(argv):
    sys.path.insert(0, os.getcwd())
    import ray
    from tests.distributed import test_elastic_ep as test
    from tests.utils import RemoteOpenAIServer
    cycles = int(argv[0]) if argv else 3
    backend = 'charm4py' if getattr(ray, '__charm4py__', False) else 'ray'
    model, records, different = test.MODEL_NAME, [], 0
    t0 = time.time()
    with RemoteOpenAIServer(model, test._base_serve_args(SMALL, LARGE, True),
                            max_wait_seconds=1500) as server:
        startup = time.time() - t0
        reference = ask(server, 0, model)
        print('startup %.1f s, GPU memory %s MiB, answer %r' % (startup, gpu_memory(), reference),
              flush=True)
        ray_pool = int(os.environ.get('RAY_POOL') or 0)
        if ray_pool:
            ray.init(address='auto', log_to_driver=False)
        for i in range(cycles):
            rec = {}
            if ray_pool:
                from ray_ready_workers import prestart_like_actors
                # (a new engine's worker inherits the engine's variables)
                new = {'VLLM_ELASTIC_EP_SCALE_UP_LAUNCH': '1'}
                prestart_like_actors(ray_pool, {'DPMoEEngineCoreActor': new,
                                                'RayWorkerProc': new})
            time.sleep(float(os.environ.get('SETTLE') or 0))
            rec['up'], rec['up_stall'] = scale(test, server, SMALL, LARGE)
            answers = [ask(server, rank, model) for rank in range(LARGE)]
            used = gpu_memory()
            assert min(used) > max(used) / 2, 'an engine is missing: ' + str(used)
            rec['down'], rec['down_stall'] = scale(test, server, LARGE, SMALL)
            t0 = time.time()
            while sum(m < max(used) / 2 for m in gpu_memory()) < LARGE - SMALL:
                assert time.time() - t0 < 60, 'GPUs not released: ' + str(gpu_users())
                time.sleep(0.1)
            rec['release'] = round(time.time() - t0, 2)
            answers += [ask(server, rank, model) for rank in range(SMALL)]
            rec['left_mib'] = sorted(gpu_memory())[:LARGE - SMALL]
            different += sum(a != reference for a in answers)
            records.append(rec)
            print('CYCLE', i, json.dumps(rec), 'GPU memory', used, '->', gpu_memory(), flush=True)
            if i in (0, cycles - 1):
                print('processes on the GPUs after scaling down:', gpu_users(), flush=True)
    print('VLLM_ELASTIC ' + json.dumps({'backend': backend, 'startup': round(startup, 1),
                                        'cycles': records, 'answers_different': different}),
          flush=True)
    print('PASS vllm elastic scaling, %d cycles, %s' % (cycles, backend), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
