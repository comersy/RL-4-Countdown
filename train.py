import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from gymnasium import ActionWrapper
import gymnasium as gym

from env.countdown_env import CountdownEnv


class MaskedCountdownEnv(CountdownEnv):
    """
    Wraps CountdownEnv to invalidate illegal actions by overriding step.
    When an illegal action is sampled by PPO, we redirect to the first valid one.
    Proper action masking requires MaskablePPO (sb3-contrib) — this is a simple fallback.
    """
    def step(self, action):
        valid = self.valid_actions()
        if action not in valid:
            action = valid[0]  # fallback to first valid action
        return super().step(action)


def make_env(n=5):
    def _init():
        return MaskedCountdownEnv(n=n)
    return _init


if __name__ == "__main__":
    N = 5
    N_ENVS = 8
    TOTAL_TIMESTEPS = 500_000

    vec_env = make_vec_env(make_env(n=N), n_envs=N_ENVS)
    eval_env = make_vec_env(make_env(n=N), n_envs=1)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/",
        log_path="./logs/",
        eval_freq=10_000,
        n_eval_episodes=100,
        deterministic=True,
        verbose=1,
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        tensorboard_log="./logs/tensorboard/",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,  # encourage exploration
    )

    print(f"Training PPO on CountdownEnv (n={N}) for {TOTAL_TIMESTEPS} steps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_callback)
    model.save("models/ppo_countdown_final")
    print("Done. Model saved to models/ppo_countdown_final")