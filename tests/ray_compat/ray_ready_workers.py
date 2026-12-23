"""Gives a running Ray cluster ready worker processes for vLLM's elastic scaling, the
counterpart of charm4py.ray's pool (charm4py/ray/_ready.py), so that the two can be
compared like for like. Real Ray only; tried with 2.56.1.

It uses two things Ray has but does not document: the raylet request
PrestartWorkers, which starts idle workers for one job and one exact runtime_env,
and RAY_preload_python_modules, modules that every worker imports when it starts
(set it before the cluster starts). Needs grpcio.

    RAY_preload_python_modules=ray_preload   (a module that imports the rest)

prestart_like_actors() looks up the actors a job has, and starts workers with their
runtime_envs."""

import json


def _job_and_actors(class_names):
    import ray
    from ray.core.generated import gcs_pb2
    accessor = ray._private.state.state._connect_and_get_accessor()
    found = {}
    for raw in accessor.get_actor_table(None, None):
        actor = gcs_pb2.ActorTableData.FromString(raw)
        name = actor.class_name.split('.')[-1]
        if name in class_names and actor.state == gcs_pb2.ActorTableData.ALIVE:
            found[name] = (actor.job_id, actor.serialized_runtime_env)
    return found


def prestart(job_id, runtime_env, count, keep_alive=3600):
    """Has every node start ``count`` workers with exactly this runtime_env
    (serialized, as in the actor table) for a job."""
    import grpc
    import ray
    from ray.core.generated import common_pb2, node_manager_pb2, node_manager_pb2_grpc
    cluster = ray._private.worker.global_worker.gcs_client.cluster_id
    for node in ray.nodes():
        if not node['Alive']:
            continue
        address = '%s:%d' % (node['NodeManagerAddress'], node['NodeManagerPort'])
        with grpc.insecure_channel(address) as channel:
            request = node_manager_pb2.PrestartWorkersRequest(
                language=common_pb2.Language.PYTHON, job_id=job_id, num_workers=count,
                keep_alive_duration_secs=keep_alive)
            request.runtime_env_info.serialized_runtime_env = runtime_env
            node_manager_pb2_grpc.NodeManagerServiceStub(channel).PrestartWorkers(
                request, metadata=(('ray_cluster_id', cluster.hex()),), timeout=30)


def prestart_like_actors(count, extra_env):
    """``count`` workers per node for each actor class in ``extra_env``: {class name:
    environment variables that the next actors of the class have in addition}."""
    found = _job_and_actors(set(extra_env))
    assert set(found) == set(extra_env), 'no actors of ' + str(set(extra_env) - set(found))
    for name, (job_id, serialized) in found.items():
        env = json.loads(serialized)
        env.setdefault('env_vars', {}).update(extra_env[name])
        # Ray compares the text, which has no spaces if the job has a runtime_env too
        spaced = json.dumps(json.loads(serialized), sort_keys=True) == serialized
        prestart(job_id, json.dumps(env, sort_keys=True,
                                    separators=None if spaced else (',', ':')), count)
