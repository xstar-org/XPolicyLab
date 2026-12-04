from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk


def _stamp(obs, env_idx, frame):
    """One index per control observation, including steps inside an action chunk."""
    if "env_idx" in obs and obs["env_idx"] != env_idx:
        raise ValueError("Observation env_idx does not match the requested environment")
    return dict(obs, env_idx=env_idx, openwam_frame_index=frame)


def _batch_obs(env, indices, frames):
    observations = env.get_obs_batch(indices)
    if len(observations) != len(indices):
        raise ValueError("Environment returned a different observation batch size")
    return [_stamp(obs, i, frames.get(i, 0)) for i, obs in zip(indices, observations)]


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    frame = 0

    while not TASK_ENV.is_episode_end():  # Check whether the episode ends
        obs = TASK_ENV.get_obs()  # Get Observation
        model_client.call(func_name="update_obs", obs=_stamp(obs, obs.get("env_idx", 0), frame))

        actions = model_client.call(func_name="get_action")  # Get Action chunk
        validate_action_chunk(actions, TASK_ENV)
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            frame += 1

            if action_idx != len(actions) - 1:
                if TASK_ENV.is_episode_end():
                    return
                obs = TASK_ENV.get_obs()  # Get Observation
                model_client.call(func_name="update_obs", obs=_stamp(obs, obs.get("env_idx", 0), frame))


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    frames = {}

    while not TASK_ENV.is_episode_end():  # Check whether the episode ends
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if len(env_idx_list) == 0:
            break
        obs_list = _batch_obs(TASK_ENV, env_idx_list, frames)

        model_client.call(func_name="update_obs_batch", obs=obs_list)  # Update Observation
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)  # Get Action chunk
        chunk_size = validate_action_batch(actions, len(env_idx_list), TASK_ENV)

        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]

            TASK_ENV.take_action_batch(current_action_list, env_idx_list)
            for env_idx in env_idx_list:
                frames[env_idx] = frames.get(env_idx, 0) + 1

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]

            actions = [actions[i] for i in active_batch_idx]
            env_idx_list = [env_idx_list[i] for i in active_batch_idx]
            if not env_idx_list:
                break
            model_client.call(func_name="update_obs_batch", obs=_batch_obs(TASK_ENV, env_idx_list, frames))
