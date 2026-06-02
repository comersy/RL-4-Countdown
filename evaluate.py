import numpy as np
from stable_baselines3 import PPO

from env.countdown_env import CountdownEnv, OPS


def decode_action(action, n):
    op_idx = action % 4
    action //= 4
    j = action % n
    i = action // n
    return i, j, OPS[op_idx]


def evaluate(model_path, numbers, target, verbose=True):
    env = CountdownEnv(n=len(numbers), numbers=numbers, target=target)
    obs, info = env.reset()

    model = PPO.load(model_path)

    done = False
    steps = []
    total_reward = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        valid = env.valid_actions()
        if int(action) not in valid:
            action = valid[0]

        i, j, op = decode_action(int(action), env.n)
        a = env.remaining[i] if i < len(env.remaining) else "?"
        b = env.remaining[j] if j < len(env.remaining) else "?"

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps.append((a, op, b, info["remaining"][-1] if info["remaining"] else "?"))

    if verbose:
        print(f"\nNumbers: {numbers} | Target: {target}")
        print("Steps:")
        for a, op, b, result in steps:
            print(f"  {a} {op} {b} = {result}")
        final = info["remaining"][0] if info["remaining"] else "?"
        success = final == target
        print(f"\nResult: {final} | {'✓ SUCCESS' if success else '✗ FAILED'}")

    return info["remaining"][0] if info["remaining"] else None


if __name__ == "__main__":
    evaluate(
        model_path="models/best_model",
        numbers=[2, 5, 3, 7, 4],
        target=None,  # None = use generated target
    )