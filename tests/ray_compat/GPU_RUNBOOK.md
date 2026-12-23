# Running vLLM on charm4py.ray on a Linux GPU machine

What was verified on the Mac (CPU, with the `vllm_plugin` test platform) and
what is left for GPUs. Run the steps in order; each one isolates a layer.

## 0. Versions

- vLLM `v0.35.0` (the audited snapshot was `7fe8fc8`), Ray `2.56.1` for the
  oracle.
- charm4py branch `ray-dev`. `charm_version.txt` names the Charm++ commit it is
  built with, the head of `recharm` when the pin was last moved.
- Python 3.11-3.14; one venv for everything is fine on Linux (the Mac used two).

## 1. Build

```bash
python3.12 -m venv ~/venvs/vllm_c4p && . ~/venvs/vllm_c4p/bin/activate
pip install vllm==0.35.0                   # x86_64 and aarch64 wheels, with CUDA 13 torch
pip install ray==2.56.1 pytest pytest-asyncio tblib psutil        # ray: oracle only
cd charm4py && pip install .               # clones and builds Charm++ too, a few minutes
```

`pip install .` needs network access on the machine that builds, and libfabric
or libibverbs with headers. To use a Charm++ tree or build of your own, set
`CHARM4PY_CHARM_DIR` or `CHARM4PY_CHARM_BUILD_DIR` (`docs/install.rst`). Do not
enable tracing for performance runs: a tracing build writes Projections logs
next to the launcher.

On a cluster, build with the system compiler (`CC=/usr/bin/gcc CXX=/usr/bin/g++`).
A newer gcc from a module can make the extension need that module's `libstdc++`
at run time.

Linux issues the Mac never showed:

- Keep the venv off slow parallel filesystems: torch and vLLM import tens of
  thousands of files in every PE and worker process. On Delta, a venv on
  HDD-backed Lustre did not finish `import numpy` in 280 s on a GPU node; pack
  the env into a tarball and unpack it to node-local `/tmp` at job start
  (about 11 s for 8 GB).
- An aborting PE can hang the job and writes a core file (about 1 GB each) in
  the working directory; use `ulimit -c 0` in batch scripts.

## 2. Layer checks (CPU only, minutes)

```bash
python -m charmrun.start +p4 -m charm4py.ray.launch tests/ray_compat/contract.py      # 62/62
python tests/ray_compat/contract.py                                                   # oracle
python -m charmrun.start +p4 -m charm4py.ray.launch tests/ray_compat/engine_process.py spawn
python -m charmrun.start +p8 -m charm4py.ray.launch tests/ray_compat/refcount_stress.py
```

Then check GPU discovery: on a node with N GPUs, `ray.cluster_resources()['GPU']`
under the launcher must be N without `--num-gpus` (detected from
`CUDA_VISIBLE_DEVICES`, NVML or `nvidia-smi`), and the device IDs must be the
physical ones when `CUDA_VISIBLE_DEVICES` restricts them.

## 3. vLLM on GPUs, one node

```bash
# no plugin, no --num-gpus: the real CUDA platform and detected GPUs
G=tests/ray_compat/vllm_generate.py
python $G 1 1 mp                                                         # reference
python -m charmrun.start +p4 -m charm4py.ray.launch $G 1                 # TP=1
python -m charmrun.start +p4 -m charm4py.ray.launch $G 2                 # TP=2 (NCCL)
python -m charmrun.start +p4 -m charm4py.ray.launch $G 1 2               # PP=2
ray start --head; RAY_ADDRESS=auto python $G 2; ray stop                  # oracle
# vLLM's own executor tests (they assume 4 GPUs); run them from a checkout that
# holds tests/ but not vllm/, which would hide the installed package:
#   git clone -b v0.35.0 --depth 1 --filter=blob:none --sparse <vllm> vt; git -C vt sparse-checkout set tests
cd vt && python -m charmrun.start +p4 -m charm4py.ray.launch -m pytest \
    tests/distributed/test_ray_v2_executor.py
```

Expect identical text to the mp executor. What GPUs add over the Mac runs:
`RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES` (vLLM sets it for its workers, so
charm4py.ray must not set `CUDA_VISIBLE_DEVICES` and vLLM maps physical IDs
itself), NCCL between actor processes, CUDA initialized in the driver (vLLM then
spawns its engine process instead of forking it), and GPU memory per actor.
PP=2 failed on CPU in vLLM itself; on GPUs it should work.

Then the plan's exit criteria, with the scripts used on the Mac:

```bash
python -m charmrun.start +p4 -m charm4py.ray.launch tests/ray_compat/vllm_cycles.py 100 2
tests/ray_compat/vllm_serve_dp.sh charm4py      # and: ... ray   (OpenAI server, DP=2)
CHARM4PY_RAY_FAKE_NODES=3 python -m charmrun.start +p6 -m charm4py.ray.launch \
    tests/ray_compat/multinode.py               # control plane across nodes
```

`vllm_cycles.py` checks resources, objects and processes; on GPUs also watch
`nvidia-smi` memory and `/dev/shm` between cycles.

Results on Delta, one node with 4 A40s (2026-10-13; vLLM `7fe8fc8` wheel,
torch 2.13 / CUDA 13.0, Charm++ `charm4py-reconverse-fixes` with Reconverse
main `988a8b4`, `+p4`):

| Check | Result |
|---|---|
| layer checks (contract at `+p1`/`+p4`/`+p8`, multinode, refcount, engine fork/spawn) | all pass |
| GPU discovery (Slurm's `CUDA_VISIBLE_DEVICES`, restricted to `2,3`, unset/NVML) | 4 / 2 / 4 GPUs, physical IDs |
| `vllm_generate.py` TP=1, TP=2 (NCCL), PP=2 | text identical to `mp` |
| startup, warm caches: TP=1 / TP=2 / PP=2 | 15.0 / 16.9 / 57.7 s (`mp` TP=2: 9.6 s) |
| `test_ray_v2_executor.py` | 23/23 (the CPU-only PP=2 failures do not occur) |
| `vllm_cycles.py 100 2` | PASS; startup 15.6-16.8 s after a 26.8 s first cycle, PE memory flat, GPUs and `/dev/shm` empty after |
| `vllm_serve_dp.sh charm4py` | PASS |

Results on TACC Horizon, one node with 4 GB200 GPUs (2026-12-21; charm4py 2,
Charm++ recharm `56a99e1c0`, vLLM `0.35.0` wheel, torch 2.14.0 / CUDA 13.0,
Python 3.12, `+p4`; startup times are single runs with compiled kernels):

| Check | Result |
|---|---|
| layer checks (contract at `+p1`/`+p4`/`+p8`, multinode, refcount, engine fork/spawn) | all pass |
| GPU discovery (4 GPUs, restricted to `2,3`) | 4 / 2 GPUs, physical IDs |
| `vllm_generate.py` TP=1, TP=2, TP=4, PP=2 | text identical to `mp`, and to Ray at TP=2 |
| `LLM()` startup, TP=1 / TP=2 / TP=4 / PP=2 | 16.7 / 18.3 / 22.0 / 17.9 s (Ray TP=2: 19.4 s) |
| `vllm_cycles.py 8 2` | PASS; startup 15.9-17.7 s, PE memory flat, nothing left |
| `vllm_serve_dp.sh charm4py`, DP=2 | PASS |
| `vllm_in_actors.py`, TP=1 and TP=2 | PASS |
| `test_ray_v2_executor.py` | 23/23 |
| `test_ray_v2_executor_e2e.py` | 0/3: needs actors with `async def` methods |

On GB200, vLLM's attention kernels come from FlashInfer, which compiles them
on first use. Put `ninja` (installed in the venv) and `nvcc` on `PATH` and set
`CUDA_HOME`; otherwise vLLM fails while it warms up, with any executor. The
first runs took 3 to 4 minutes longer. `FLASHINFER_WORKSPACE_BASE` names the
directory that holds the compiled kernels (default: the home directory).

After runs on real Ray, `/dev/shm` still holds vLLM's message queues (`psm_*`,
up to 240 MB each); after runs on charm4py.ray it is empty.

### Elastic scaling

vLLM changes the number of data-parallel engines of a running mixture-of-experts
server only with its Ray backend. `vllm_elastic.py` (how to run it is in the
file) and vLLM's own test need 4 GPUs, NIXL and vLLM's `tests/` directory:

```bash
pip install nixl-cu13==1.5.2 && pip install --no-deps nixl==1.5.2
cd vt        # the checkout with tests/ from above
export VLLM_HOST_IP=127.0.0.1      # the node's address in ray.nodes(); real Ray uses the real one
python -m charmrun.start +p4 -m charm4py.ray.launch <charm4py>/tests/ray_compat/vllm_elastic.py 3
python -m charmrun.start +p4 -m charm4py.ray.launch -m pytest -v -s \
    tests/distributed/test_elastic_ep.py -k "enforce_eager_none or enforce_eager_heavy"
```

Results on TACC Horizon, one node with 4 GB200 GPUs, `+p4` (2026-12-21, job
148253; DeepSeek-V2-Lite-Chat, 2 -> 4 -> 2 engines, light traffic). Mean and
range of 6 cycles per backend, two servers of 3 cycles each, in alternating
order; lower is better:

| Time (s) | charm4py.ray | Ray 2.56.1 |
|---|---|---|
| scale up, 2 -> 4 | 40.2 (39.3-41.3) | 40.0 (38.4-42.0) |
| of which requests are turned away | 11.5 (10.9-12.2) | 11.3 (10.3-12.2) |
| scale down, 4 -> 2 | 5.6 (4.9-6.0) | 5.6 (5.1-6.5) |
| of which requests are turned away | 4.4 (3.6-4.7) | 4.4 (3.9-5.2) |
| scale down done until the GPUs' memory is released | 2.3 (1.9-2.6) | 2.5 (2.3-2.6) |

- There is no difference between the backends. In the first cycle of a server,
  about 19 s of scaling up pass before the new workers join their process
  groups (starting processes and importing vLLM), 2 s are loading weights and
  about 15 s are vLLM's own preparation and switch, on both.
- Every engine answered after every step. The text was the same each time in the
  two one-cycle runs made first; the longer runs ended (see below) before
  reporting that comparison.
- vLLM's test passes on both (2 of its 6 variants were run). Its GSM8K accuracy
  was 0.65-0.67 on charm4py.ray and 0.66-0.69 on Ray before and after scaling
  up; the value after scaling down is checked by the test but not printed.
- **vLLM 0.35.0 does not release all memory of removed engines, on either
  backend.** Each cycle leaves another 13.7 GB in use on each GPU that was
  freed, with no process listed for it. After 3 cycles the next scale-up fails
  ("Free memory on device ... is less than desired GPU memory utilization");
  this happened in all four runs that tried a 4th cycle. It goes away when the
  server stops. A later vLLM commit, `5d2b8545e8` (#63134), shares one NIXL
  agent between reconfigurations and disconnects from removed peers; whether it
  fixes this was not tried.

### Where the time of scaling up goes, and a pool of ready workers

Measured on TACC Horizon, one node with 4 GB200 GPUs, `+p4`, vLLM 0.35.0,
DeepSeek-V2-Lite-Chat, 2 -> 4 engines (2026-12-23). A small tracer, loaded the same
way on both backends, recorded process starts, imports and vLLM's startup steps;
traced runs take as long as untraced ones. Mean seconds of 4 scale-ups without a
pool (job 152219) and 6 with one (job 152380); lower is better:

| Part (s) | charm4py.ray | Ray 2.56.1 | charm4py.ray + pool | Ray + pool |
|---|---|---|---|---|
| new engine: start the process, import vLLM | 6.6 | 7.2 | 0.1 | 0.2 |
| then the same for its GPU worker | 5.9 | 6.1 | 0.0 | 0.0 |
| GPU worker imports the rest | 1.5 | 1.8 | 1.5 | 0.8 |
| join the process groups, set up the device | 5.4 | 5.2 | 5.4 | 5.2 |
| load the weights | 3.3 | 3.2 | 3.2 | 3.1 |
| finish the engine | 2.0 | 2.0 | 2.0 | 2.0 |
| **new engines ready** | **24.7** | **25.4** | **12.1** | **11.3** |
| vLLM switches to them | 15.2 | 14.3 | 14.0 | 14.2 |
| **the whole scaling request** | **39.9** | **39.7** | **26.2** | **25.5** |

- **Imports, one after the other, are a third of the time.** The process itself
  starts in 0.02 s. What each backend adds before the imports is small here: 0.12 s
  for charm4py.ray, 0.55 s for Ray (about 2 s on Stampede3's CPUs, which is why
  charm4py.ray was well ahead in the model-free benchmark there).
- **The pool** (README, "Ready worker processes") removes them:

  ```bash
  export CHARM4PY_RAY_READY_WORKERS=2       # engines, and GPU workers, added at once per node
  export CHARM4PY_RAY_READY_LATE_ENV=VLLM_ELASTIC_EP_SCALE_UP_LAUNCH   # read only at run time
  ```

  The second variable lets the first scale-up use processes learned from the
  server's first engines. A ready engine process holds about 1 GB of main memory
  and no GPU memory.
- **It is not an advantage over Ray.** Ray can be given the same with two features
  it does not document, the raylet request `PrestartWorkers` and
  `RAY_preload_python_modules` (`ray_ready_workers.py`, `RAY_POOL=2`). The
  runtime_env must match exactly, including what a new engine's worker inherits
  from the engine.
- Ray's one preload list gives its GPU workers the engine's modules too, which
  saves them 0.8 s of later imports. With equal lists
  (`CHARM4PY_RAY_READY_PRELOAD=vllm.v1.engine.core`) new engines are ready after
  11.5 s on charm4py.ray and 11.3 s on Ray; with `vllm.v1.worker.gpu_worker` as well,
  after 11.1 and 10.6 s.
- **Open:** in 3 of 8 traced charm4py.ray servers, vLLM's switch took 1 to 2.5 s
  longer than the usual 14 s; in none of 6 on Ray. The two cases with extra modules
  include two of these servers, so their whole requests average 26.2 and 26.4 s
  (Ray: 25.5 and 24.8 s). The cause is not known.
- The pool must not hold everything a worker ever imports: that initializes CUDA.
  Nor would forking one warm process work: vLLM's imports start about 190 threads,
  and a fork after CUDA was initialized fails.
- Every run passed, and every engine gave the same text after every step. How long
  requests are turned away (about 11 s) does not change.

## 4. Multi-node

`charmrun.start` launches through `lcrun`, which is single-node. Across nodes,
start the launcher with `srun` directly (LCI bootstraps through Slurm's PMI),
one process per PE as before, and pass the total PE count with `+pe`:

```bash
# in an allocation of 3 nodes, 2 tasks and 1 GPU per node; the env must be on every node
export FI_CXI_RX_MATCH_MODE=hybrid       # Slingshot: CXI list-entry exhaustion otherwise
export PMI_MAX_KVS_ENTRIES=1000          # Cray PMI2 only, see below
srun --unbuffered --kill-on-bad-exit=1 -N 3 --ntasks-per-node=2 \
    python -m charm4py.ray.launch tests/ray_compat/vllm_generate.py 2 +pe 6
```

- Cray PMI2 allows 24 key-value entries per job by default. LCI before
  `06748025` (allgather bootstrap) publishes too many and every process aborts
  with `_pmi2_add_kvs: The KVS data segment of 24 entries is not large enough`.
  The LCI that `charm_version.txt` leads to now is newer (`60e82984`), so the
  limit should no longer matter; this was not tried on a Cray since.
- `--unbuffered` matters: buffered output loses the fatal line and a failure
  looks like a hang.
- Do not unset `SLURM_NTASKS` here (single-node lcrun jobs inside an allocation
  must, since LCI then waits for that many processes).

Known limits: processes outside the job can connect only on PE 0's node (vLLM's
engine process runs there); set `CHARM4PY_RAY_NODE_IP` (or `VLLM_HOST_IP`) when
the default-route address is not the one the nodes reach each other by.

Results on Delta, 3 nodes with 1 A40 each, 2 PEs per node (2026-10-13):

| Check | Result |
|---|---|
| `multinode.py` | 8/8 |
| `contract.py` | 53/58: the 5 GPU-accounting tests assume one node (`ray.init(num_gpus=2)` is per node, so the cluster has 6) |
| GPU discovery | 3 GPUs, each actor gets physical ID 0 on its own node |
| `vllm_generate.py` TP=2 across nodes / PP=2 across nodes | text identical to single-node `mp`; startup 29.3 / 14.6 s |
| `vllm_cycles.py 20 2`, TP=2 across nodes | PASS; startup 14.6-14.9 s after a 28.7 s first cycle, all GPUs free and no objects after (the process check sees only the driver's node) |

NCCL uses its socket transport by default (`NET/Socket`, over `eth1`, `hsn0`
and `hsn0.561`). On Delta, `module load aws-ofi-nccl/1.19.2` puts it on
Slingshot (`NET/OFI Selected provider is cxi`); the module also preloads the
system libfabric 2.3.1, which is the one LCI links, and charm4py runs unchanged
with it loaded. All-reduce between two nodes, one A40 each (`nccl_bench`,
torch.distributed, 20 iterations):

| Message | Sockets | Plugin | Speedup |
|---|---|---|---|
| 1 MB | 1.08 GB/s | 6.71 GB/s | 6.2x |
| 256 MB | 1.39 GB/s | 9.85 GB/s | 7.1x |

vLLM TP=2 across nodes on charm4py.ray: startup 34.3 s with sockets, 15.6 s
with the plugin (one run each); PP=2 14.8 s.

Results on TACC Horizon, 3 nodes with 4 GB200 GPUs each, 2 PEs per node
(2026-12-21; versions as in section 3). LCI uses the InfiniBand verbs backend
and needs no settings; start with `srun --mpi=pmi2 --cpu-bind=none`:

| Check | Result |
|---|---|
| `multinode.py`, `refcount_stress.py` | 10/10, PASS |
| `vllm_generate.py` with one GPU per node: TP=2 / PP=2 across nodes | text identical to single-node `mp`; startup 28.5 / 18.6 s |
| `vllm_generate.py` TP=4 PP=2, 8 GPUs | text identical; startup 40.5 s |
| `vllm_cycles.py 5 2`, TP=2 across nodes | PASS |

### Omni-Path (Stampede3)

On Omni-Path (hfi1, libfabric 2.6), LCI works only over libfabric's verbs
provider with RxM (or `tcp`); select it explicitly, since LCI's default is its
own ibv backend:

```bash
export LCI_ATTR_BACKEND=ofi LCI_ATTR_OFI_PROVIDER_NAME="verbs;ofi_rxm" FI_PROVIDER=verbs,ofi_rxm
srun --mpi=pmi2 --unbuffered --kill-on-bad-exit=1 -N 2 --ntasks-per-node=4 \
    python -m charm4py.ray.launch --num-gpus 8 tests/ray_compat/multinode.py +pe 8
```

- LCI's default ibv backend aborts (`max_inline_data >= max_inject_size`:
  hfi1 verbs reports an inline size of 0). With `LCI_ATTR_MAX_INJECT_SIZE=0`
  it starts, but runs across nodes hung.
- ofi/psm2 (with or without `PSM2_MULTI_EP=1`) aborts with `Invalid remote
  handler (rhandler: 4294967295)` and psm2 connect timeouts; ofi/opx fails in
  `fi_getinfo` (ENODATA).
- Set `FI_PROVIDER` unconditionally: TACC's impi module exports
  `FI_PROVIDER=opx`, which `sbatch --export=ALL` carries into the job.
- Slurm's PMI2 (`--mpi=pmi2`) has no small KVS limit; `PMI_MAX_KVS_ENTRIES`
  is not needed.
- Stage the venv with `sbcast` and untar it on each node: 64 nodes untarring
  one file from `$WORK` at once got EIO on some of them.

Results on Stampede3 skx nodes (2026-10-13): `contract.py` 59/59 at 4 and 8
PEs; `multinode.py` 10/10 on 3 real nodes and on 3 fake nodes; on 2 real nodes
`contract.py` 53/58 (the 5 single-node GPU-accounting tests).

### Real-Ray baseline on the same nodes

Start Ray 2.56.1 inside the allocation, with the plugin loaded before
`ray start` (Ray's workers inherit the daemon's environment), then run the
driver on the head node:

```bash
H=<head node's address>      # the one Ray and vLLM pick: the route to 8.8.8.8
srun --overlap -N1 -n1 -w <head> ray start --head --include-dashboard=false \
    --node-ip-address=$H --port=6379 --num-cpus=2 --num-gpus=1 --block &
srun --overlap -N2 --ntasks-per-node=1 -x <head> ray start --address=$H:6379 \
    --num-cpus=2 --num-gpus=1 --block &     # --include-dashboard only with --head
RAY_ADDRESS=$H:6379 python tests/ray_compat/vllm_generate.py 2
srun --overlap -N3 --ntasks-per-node=1 ray stop --force
```

Results on 3 nodes with one A40 each (2026-10-13): vLLM TP=2 and PP=2 across
nodes give the same text as `mp` and charm4py.ray (startup 37.5 s and 17.6 s,
one run each, so not yet a comparison). `multinode.py` passes 7/8 on Ray:
`test_actor_created_in_actor_prefers_its_node` expects a `num_cpus=0` actor
created inside an actor to land on its parent's node, which charm4py.ray does
but Ray did not here (it passed on the single-machine Ray cluster), so the test
asserts more locality than Ray guarantees.

## What is measured where

- Correctness: text identical to mp and to Ray; vLLM's executor tests.
- Overheads that matter here: `LLM()` startup (actor creation, placement group,
  four rounds of actor calls), worker-death detection latency (`ray.wait` on the
  run refs), shutdown time. Token generation does not go through Ray.
