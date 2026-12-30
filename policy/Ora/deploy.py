"""Replan after each chunk. Only observations used for control enter the context."""


def record_prediction(env, idx, actions):
    """Write predicted targets against the observation frame, before stepping."""
    record = getattr(env, "record_forward", None)
    if record is None:
        return
    rows, values = [], []
    for step, action in enumerate(actions, 1):
        cells = []
        values.append(
            {
                k: [float(v) for v in action[k]]
                for k in (
                    "left_ee_pose",
                    "left_ee_joint_state",
                    "right_ee_pose",
                    "right_ee_joint_state",
                )
            }
        )
        for arm in ("left", "right"):
            xyz = values[-1][arm + "_ee_pose"][:3]
            grip = values[-1][arm + "_ee_joint_state"][0]
            cells.append(
                "<td>"
                + " / ".join(f"{v:.3f}" for v in xyz)
                + f"</td><td>{grip:.2f}</td>"
            )
        rows.append(f"<tr><td>{step}</td>{''.join(cells)}</tr>")
    html = (
        "<strong>Ora · Predicted actions</strong><table><thead><tr><th>Step</th>"
        "<th>Left XYZ (m)</th><th>Grip</th><th>Right XYZ (m)</th><th>Grip</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )
    record(idx, {"actions": values}, html=html)


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = model_client.call(func_name="get_action")
        if not actions:
            raise ValueError("Empty Ora chunk")
        record_prediction(TASK_ENV, 0, actions)
        for action in actions:
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                break


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        ids = list(TASK_ENV.get_running_env_idx_list())
        model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(ids))
        chunks = model_client.call(func_name="get_action_batch", obs=ids)
        if (
            not ids
            or len(chunks) != len(ids)
            or not chunks[0]
            or any(len(c) != len(chunks[0]) for c in chunks)
        ):
            raise ValueError("Misaligned Ora batch")
        active = dict(zip(ids, chunks))
        for idx, actions in active.items():
            record_prediction(TASK_ENV, idx, actions)
        for i in range(len(chunks[0])):
            running = list(TASK_ENV.get_running_env_idx_list())
            if not running or not set(running).issubset(active):
                break
            TASK_ENV.take_action_batch([active[j][i] for j in running], running)
            if TASK_ENV.is_episode_end():
                break
