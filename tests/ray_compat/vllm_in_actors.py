"""Two vLLM replicas, each created inside a Ray actor of the program's own, as
vLLM's tests/distributed/test_ray_v2_executor_e2e.py does. Those tests need
async actor methods, which charm4py.ray does not have; this uses LLM instead.

    python -m charmrun.start +p4 -m charm4py.ray.launch tests/ray_compat/vllm_in_actors.py [TP]

What it adds to vllm_generate.py: the engine runs in an actor inside a given
placement group, vLLM reads the actor's runtime_env, and that runtime_env sets
PYTHONPATH, which the engine process and its workers inherit. Needs 2 * TP GPUs."""

import os
import sys

import ray

PROMPT = 'The capital of France is'


@ray.remote
class Replica:

    def start(self, tp):
        from vllm import LLM
        self.llm = LLM(model='facebook/opt-125m', tensor_parallel_size=tp,
                       distributed_executor_backend='ray', enforce_eager=True,
                       max_model_len=256, seed=0, gpu_memory_utilization=0.5)

    def generate(self):
        from vllm import SamplingParams
        out = self.llm.generate([PROMPT], SamplingParams(temperature=0.0, max_tokens=16))
        return out[0].outputs[0].text

    def shutdown(self):
        self.llm.llm_engine.engine_core.shutdown()


def main(argv):
    from ray.util.placement_group import placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    tp = int(argv[0]) if argv else 1
    here = os.path.dirname(os.path.abspath(__file__))
    ray.init(runtime_env={'env_vars': {'PYTHONPATH': here}})
    groups = [placement_group([{'GPU': 1, 'CPU': 1}] * tp, strategy='PACK') for _ in range(2)]
    ray.get([pg.ready() for pg in groups])
    replicas = [Replica.options(num_cpus=0, scheduling_strategy=PlacementGroupSchedulingStrategy(
        placement_group=pg, placement_group_capture_child_tasks=True)).remote() for pg in groups]
    ray.get([r.start.remote(tp) for r in replicas])
    texts = ray.get([r.generate.remote() for r in replicas])
    ray.get([r.shutdown.remote() for r in replicas])
    ray.shutdown()
    ok = len(texts[0]) > 0 and texts[0] == texts[1]
    print('PASS' if ok else 'FAIL', 'vllm in actors, TP=%d:' % tp, texts, flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
