"""Startup of a vLLM server with one engine per GPU on every node (data
parallelism on the Ray backend), and what happens when a node is lost.

    srun --mpi=pmi2 -N 8 --ntasks-per-node=4 python -m charm4py.ray.launch \\
        .../vllm_startup.py --rounds 4 +pe 32
    RAY_ADDRESS=<head>:6379 python .../vllm_startup.py --rounds 4     # real Ray

Each round starts `vllm serve` in the running cluster, waits until it is healthy,
sends one request to every engine, stops it and waits until all GPUs are empty.
Prints one line per round, in seconds:
    health     from starting the server process to /health answering
    answered   until every engine has answered its request (from the same start)
    stop       from SIGTERM to the end of the server process
    gpus_free  from there until every GPU of the cluster is empty

--lose-node: after one start, all processes of the runtime on the last node are
killed (or, with --how stop, frozen); then one more server is started on the
nodes that are left. T_LAUNCH (time.time()) in the environment adds the time in
which the cluster itself started."""

import argparse
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import sys
import time

import ray


@ray.remote(num_cpus=0)
class Agent:
    """One per node: looks at its GPUs, and ends the runtime of its node."""

    def host(self):
        return socket.gethostname().split('.')[0]

    def gpus_empty(self, limit_mib=2000, timeout=120):
        """Seconds until all GPUs use less than limit_mib, or None."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used',
                                  '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True).stdout.split()
            if out and max(map(int, out)) < limit_mib:
                return time.time() - t0
            time.sleep(0.2)
        return None

    def lose(self, how):
        """All of this user's runtime and worker processes on the node get the
        signal at once, one second from now, from a process outside of them. (With
        CHARM4PY_RAY_FAKE_NODES and one PE per node: this PE and its children.)"""
        code = '''
import os, psutil, signal, sys, time
time.sleep(1)
sig, me, victims = getattr(signal, sys.argv[1]), os.getpid(), []
if sys.argv[3] != '0':
    pe = psutil.Process(int(sys.argv[3]))
    victims = [pe.pid] + [p.pid for p in pe.children(recursive=True) if p.pid != me]
for p in psutil.process_iter(['pid', 'cmdline', 'uids', 'name']) if not victims else ():
    text = ' '.join(p.info['cmdline'] or []) + ' ' + (p.info['name'] or '')
    if p.info['uids'] and p.info['uids'].real == os.getuid() and p.pid != me and any(
            k in text for k in ('charm4py.ray', 'raylet', 'ray::', 'VLLM::', '/ray/', 'ray start')):
        victims.append(p.pid)
with open(sys.argv[2], 'w') as f:      # first: Slurm may end this process with the others
    f.write('%.3f %d' % (time.time(), len(victims)))
for pid in victims:
    try: os.kill(pid, sig)
    except OSError: pass
'''
        path = os.path.join(os.environ.get('LOSS_DIR', '/tmp'), 'lost.' + self.host())
        pe = str(os.getppid()) if os.environ.get('CHARM4PY_RAY_FAKE_NODES') else '0'
        subprocess.Popen([sys.executable, '-c', code, 'SIG' + how.upper(), path, pe],
                         start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return path


def free_port():
    with socket.socket() as s:
        s.bind(('', 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, args, dp, local, log):
        self.dp, self.port, self.model = dp, free_port(), args.model
        cmd = ['vllm', 'serve', args.model, '--port', str(self.port),
               '--data-parallel-size', str(dp), '--data-parallel-size-local', str(local),
               '--data-parallel-backend', 'ray', '--api-server-count', '1'] + args.serve_args.split()
        env = dict(os.environ, VLLM_HOST_IP=ray.util.get_node_ip_address())
        self.log = open(log, 'ab')
        self.t0 = time.time()
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def healthy(self, timeout=2):
        import requests
        try:
            return requests.get('http://127.0.0.1:%d/health' % self.port,
                                timeout=timeout).status_code == 200
        except requests.RequestException:
            return False

    def wait_healthy(self, limit):
        """Seconds from the start, or None when the server ended or took too long."""
        while time.time() - self.t0 < limit:
            if self.healthy():
                return time.time() - self.t0
            if self.proc.poll() is not None:
                return None
            time.sleep(0.05)
        return None

    def ask(self, rank):
        import requests
        r = requests.post('http://127.0.0.1:%d/v1/completions' % self.port, timeout=120,
                          headers={'X-data-parallel-rank': str(rank)},
                          json={'model': self.model, 'prompt': 'The capital of France is',
                                'max_tokens': 8, 'temperature': 0})
        assert r.status_code == 200, (rank, r.status_code, r.text[:300])
        return r.json()['choices'][0]['text']

    def ask_all(self):
        with concurrent.futures.ThreadPoolExecutor(min(self.dp, 64)) as pool:
            return list(pool.map(self.ask, range(self.dp)))

    def stop(self, limit=120):
        t0 = time.time()
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(limit)
            return time.time() - t0
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
            return None


def lose_node(args, agents, nodes, per_node, rec, emit):
    """Loses the last node under a running server; then uses the others."""
    server = Server(args, len(nodes) * per_node, per_node, args.log)
    rec['health'] = server.wait_healthy(args.limit)
    assert rec['health'], 'the server did not start'
    rec['texts'] = len(set(server.ask_all()))
    path = ray.get(agents[-1].lose.remote(args.how), timeout=30)
    t_kill = time.time() + 1
    emit('losing node', rec)
    rec['server_exit'] = rec['health_failed'] = None
    while time.time() - t_kill < args.watch and rec['server_exit'] is None:
        if rec['health_failed'] is None and time.time() > t_kill and not server.healthy():
            rec['health_failed'] = time.time() - t_kill
        if server.proc.poll() is not None:
            rec['server_exit'] = time.time() - t_kill
        time.sleep(0.05)
    if os.path.exists(path):
        t, rec['killed'] = open(path).read().split()
        rec['kill_offset'] = float(t) - t_kill
    emit('after the loss', rec)
    rec['stop'] = server.stop(30)
    emit('server stopped', rec)
    t0 = time.time()
    while time.time() - t0 < args.watch:
        if sum(n['Alive'] for n in ray.nodes()) == len(nodes) - 1:
            rec['node_marked_dead'] = time.time() - t_kill
            break
        time.sleep(0.1)
    free = ray.get([a.gpus_empty.remote() for a in agents[:-1]], timeout=150)
    rec['gpus_free'] = max(free) if None not in free else None
    emit('GPUs of the nodes left', rec)
    server = Server(args, (len(nodes) - 1) * per_node, per_node, args.log)
    rec['restart_health'] = server.wait_healthy(args.limit)
    if rec['restart_health']:
        rec['restart_texts'] = len(set(server.ask_all()))
        rec['recovered'] = time.time() - t_kill
    rec['restart_stop'] = server.stop()


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='facebook/opt-125m')
    ap.add_argument('--serve-args', default='--enforce-eager --max-model-len 256')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--also', action='append', default=[], metavar='MODEL ARGS',
                    help='another model and its server arguments, started --rounds times too')
    ap.add_argument('--nodes', type=int, default=0, help='wait for this many nodes')
    ap.add_argument('--limit', type=float, default=600, help='seconds a start may take')
    ap.add_argument('--log', default='vllm_startup_server.log')
    ap.add_argument('--lose-node', action='store_true')
    ap.add_argument('--how', choices=('kill', 'stop'), default='kill')
    ap.add_argument('--watch', type=float, default=90)
    args = ap.parse_args(argv)
    ray.init()
    while args.nodes and sum(n['Alive'] for n in ray.nodes()) < args.nodes:
        time.sleep(0.05)
    up = time.time()
    backend = 'charm4py' if getattr(ray, '__charm4py__', False) else 'ray'
    me = ray.util.get_node_ip_address()
    nodes = sorted((n for n in ray.nodes() if n['Alive']),
                   key=lambda n: (n['NodeManagerAddress'] != me, n['NodeManagerAddress']))
    gpus = [int(n['Resources'].get('GPU', 0)) for n in nodes]
    assert len(set(gpus)) == 1 and gpus[0] > 0, gpus
    per_node = gpus[0]
    agents = [Agent.options(resources={'node:' + n['NodeManagerAddress']: 0.001}).remote()
              for n in nodes]
    hosts = ray.get([a.host.remote() for a in agents])
    assert len(set(hosts)) == len(nodes), hosts
    launch = float(os.environ.get('T_LAUNCH', 0))
    print('CLUSTER ' + json.dumps({'backend': backend, 'nodes': len(nodes), 'gpus': sum(gpus),
                                   'cpus_per_node': nodes[0]['Resources'].get('CPU'),
                                   'cluster_up': round(up - launch, 2) if launch else None}),
          flush=True)

    def emit(what, rec):
        print(what, json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                for k, v in rec.items()}), flush=True)

    base = {'backend': backend, 'nodes': len(nodes), 'engines': len(nodes) * per_node,
            'model': args.model}
    if args.lose_node:
        rec = dict(base, how=args.how)
        lose_node(args, agents, nodes, per_node, rec, emit)
        emit('NODE_LOSS', rec)
        print('PASS vllm node loss, %s' % backend if rec.get('restart_health')
              else 'FAIL vllm node loss, %s' % backend, flush=True)
        return 0
    cases = [(args.model, args.serve_args)] + [(c + ' ').split(' ', 1) for c in args.also]
    for i in range(args.rounds * len(cases)):
        args.model, args.serve_args = cases[i // args.rounds]
        rec = dict(base, model=args.model, round=i % args.rounds)
        server = Server(args, len(nodes) * per_node, per_node, args.log)
        rec['t0'] = server.t0
        rec['health'] = server.wait_healthy(args.limit)
        if rec['health'] is None:
            emit('FAILED the server ended with %s;' % server.proc.poll(), rec)
            server.stop(30)
            return 1
        rec['texts'] = len(set(server.ask_all()))
        rec['answered'] = time.time() - server.t0
        rec['stop'] = server.stop()
        t0 = time.time()
        free = ray.get([a.gpus_empty.remote() for a in agents])
        rec['gpus_free'] = time.time() - t0 if None not in free else None
        emit('ROUND', rec)
        if rec['gpus_free'] is None:
            print('FAILED GPUs still in use', flush=True)
            return 1
    print('PASS vllm startup, %d rounds, %s' % (args.rounds, backend), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
