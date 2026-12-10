# Environments

Simulation environments are configured through `EnvConfig` and built by `make_env`, or
`make_task_env` for one task. A config holds options only; its `sim_settings()` maps them to its
simulator integration's keyword arguments.

See [Simulation](../simulation) for how environments are used, [EnvHub](../envhub) for using and publishing
environments on the Hub, and [Adding a Benchmark](../adding_benchmarks) for contributing one.

## HubEnvConfig[[lerobot.envs.HubEnvConfig]]

#### lerobot.envs.HubEnvConfig[[lerobot.envs.HubEnvConfig]]

```python
lerobot.envs.HubEnvConfig(task: str | None = None, fps: int = 30, features: dict[str, PolicyFeature] = <factory>, features_map: dict[str, str] = <factory>, max_parallel_tasks: int = 1, disable_env_checker: bool = True, server: EnvClientConfig | None = None, hub_path: str | None = None, trust_remote_code: bool = False, make_env_kwargs: dict[str, Any] = <factory>, use_native_batch: bool = False)
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/configs.py#L116)

An env from an EnvHub repo's `env.py`; running it needs `trust_remote_code`.

## EnvConfig[[lerobot.envs.EnvConfig]]

#### lerobot.envs.EnvConfig[[lerobot.envs.EnvConfig]]

```python
lerobot.envs.EnvConfig(task: str | None = None, fps: int = 30, features: dict[str, PolicyFeature] = <factory>, features_map: dict[str, str] = <factory>, max_parallel_tasks: int = 1, disable_env_checker: bool = True, server: EnvClientConfig | None = None)
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/configs.py#L56)

An environment's options. `make_env` builds the environment from its `sim_settings()`.

#### create_env[[lerobot.envs.EnvConfig.create_env]]

```python
create_env(*args: Any, **kwargs: Any)
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/configs.py#L102)

Removed: build one task's env with `lerobot.envs.make_task_env(config, task_group, task_id, ...)`.

#### create_envs[[lerobot.envs.EnvConfig.create_envs]]

```python
create_envs(*args: Any, **kwargs: Any)
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/configs.py#L95)

Removed: build the envs with `lerobot.envs.make_env(config, n_envs, use_async_envs)`.

#### get_env_processors[[lerobot.envs.EnvConfig.get_env_processors]]

```python
get_env_processors()
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/configs.py#L109)

Return (preprocessor, postprocessor) for this env. Default: identity.

#### sim_settings[[lerobot.envs.EnvConfig.sim_settings]]

```python
sim_settings()
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/configs.py#L88)

Return the sim settings, as in a server YAML's `sim` section; missing ones use sim defaults.

The default is the Gymnasium env `gym_id` with `gym_kwargs` and delta actions; override otherwise.

## make_env[[lerobot.envs.make_env]]

#### lerobot.envs.make_env[[lerobot.envs.make_env]]

```python
lerobot.envs.make_env(cfg: EnvConfig, n_envs: int = 1, use_async_envs: bool = False)
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/factory.py#L79)

**Parameters:**

cfg (`EnvConfig`) : The env config. An EnvHub repository is `HubEnvConfig(hub_path="user/repo", trust_remote_code=True)`.

n_envs (`int`, *optional*, defaults to `1`) : Number of envs in each vector env.

use_async_envs (`bool`, *optional*, defaults to `False`) : Run each env in its own worker process.

**Returns:** `dict[str, dict[int, gym.vector.VectorEnv]]`

The vector envs, as `{suite: {task_id: env}}`. A
single-task env has one suite, with task ID 0.

**Raises:** ``ValueError`` or ``RuntimeError`` or ``ModuleNotFoundError``

- ``ValueError`` -- If `n_envs` is below 1.
- ``RuntimeError`` -- If an EnvHub repo's code would run without its config's `trust_remote_code`.
- ``ModuleNotFoundError`` -- If the simulator, or a package the repo's `env.py` needs, is not installed.

Build the vector envs of a config.

## make_task_env[[lerobot.envs.make_task_env]]

#### lerobot.envs.make_task_env[[lerobot.envs.make_task_env]]

```python
lerobot.envs.make_task_env(cfg: EnvConfig, task_group: str | None = None, task_id: int | None = None, n_envs: int = 1, use_async_envs: bool = False)
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/factory.py#L134)

Build the local or served vector env of one task; no `task_id` means the suite's first task.

## make_env_config[[lerobot.envs.make_env_config]]

#### lerobot.envs.make_env_config[[lerobot.envs.make_env_config]]

```python
lerobot.envs.make_env_config(env_type: str, **kwargs)
```

[Source](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/envs/factory.py#L42)

### Teleoperators
https://huggingface.co/docs/lerobot/v0.7.1/api/teleoperators.md
