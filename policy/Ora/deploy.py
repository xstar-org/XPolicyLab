"""Replan after each chunk. Only observations used for control enter the context."""

from XPolicyLab.policy.Ora.replay import render_turn


def predict(env, client, ids=None):
    if not callable(getattr(env, "record_forward", None)):
        if ids is None:
            return [client.call(func_name="get_action")]
        return client.call(func_name="get_action_batch", obs=ids)
    batch = client.call(func_name="get_action_batch", obs={"ids": ids, "trace": True})
    indices = [0] if ids is None else ids
    if len(batch) != len(indices):
        raise ValueError("Misaligned Ora predictions")
    for idx, item in zip(indices, batch):
        out = dict(item["trace"])
        out["actions"] = [
            {k: [float(n) for n in v] for k, v in action.items()}
            for action in item["actions"]
        ]
        env.record_forward(idx, out, html=render_turn(out))
    return [item["actions"] for item in batch]


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = predict(TASK_ENV, model_client)[0]
        if not actions:
            raise ValueError("Empty Ora chunk")
        for action in actions:
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                break


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        ids = list(TASK_ENV.get_running_env_idx_list())
        model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(ids))
        chunks = predict(TASK_ENV, model_client, ids)
        if (
            not ids
            or len(chunks) != len(ids)
            or not chunks[0]
            or any(len(c) != len(chunks[0]) for c in chunks)
        ):
            raise ValueError("Misaligned Ora batch")
        active = dict(zip(ids, chunks))
        for i in range(len(chunks[0])):
            running = list(TASK_ENV.get_running_env_idx_list())
            if not running or not set(running).issubset(active):
                break
            TASK_ENV.take_action_batch([active[j][i] for j in running], running)
            if TASK_ENV.is_episode_end():
                break
