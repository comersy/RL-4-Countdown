import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces


OPS = ['+', '-', '*', '/']


def apply_op(a, b, op):
    if op == '+': return a + b
    if op == '-': return a - b
    if op == '*': return a * b
    if op == '/' and b != 0 and a % b == 0: return a // b
    return None


def generate_episode(n=5):
    """
    Generate (numbers, target) where a solution is guaranteed to exist.
    """
    numbers = [random.randint(1, 10) for _ in range(n)]
    remaining = numbers.copy()

    while len(remaining) > 1:
        i, j = random.sample(range(len(remaining)), 2)
        a, b = remaining[i], remaining[j]
        valid_ops = [op for op in OPS if apply_op(a, b, op) is not None]
        op = random.choice(valid_ops)
        result = apply_op(a, b, op)
        remaining = [remaining[k] for k in range(len(remaining)) if k != i and k != j]
        remaining.append(result)

    return numbers, remaining[0]


class CountdownEnv(gym.Env):
    """
    Countdown numbers game environment.

    State  : remaining numbers (padded to max_n) + target
    Action : (i, j, op_index) encoded as a single int
    Reward : +100 if result == target at end, -1 per step, -10 invalid
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, n=5, numbers=None, target=None, render_mode=None):
        super().__init__()
        self.n = n
        self.initial_numbers = numbers
        self.initial_target = target
        self.render_mode = render_mode

        # Observation: padded remaining list (n values) + target → n+1 ints
        high = np.full(n + 1, 10 ** 6, dtype=np.int64)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.int64)

        # Action: (i, j, op) encoded as single int
        # i in [0, n), j in [0, n), op in [0, 4) → n*n*4 actions max
        self.action_space = spaces.Discrete(n * n * len(OPS))

    # ------------------------------------------------------------------
    # Encoding / decoding actions
    # ------------------------------------------------------------------

    def encode_action(self, i, j, op_idx):
        return i * self.n * len(OPS) + j * len(OPS) + op_idx

    def decode_action(self, action):
        op_idx = action % len(OPS)
        action //= len(OPS)
        j = action % self.n
        i = action // self.n
        return i, j, op_idx

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def _get_obs(self):
        padded = self.remaining + [0] * (self.n - len(self.remaining))
        return np.array(padded + [self.target], dtype=np.int64)

    def _get_info(self):
        return {"remaining": self.remaining.copy(), "target": self.target}

    def valid_actions(self):
        """Return list of encoded valid actions given current remaining list."""
        actions = []
        m = len(self.remaining)
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                for op_idx, op in enumerate(OPS):
                    a, b = self.remaining[i], self.remaining[j]
                    if apply_op(a, b, op) is not None:
                        actions.append(self.encode_action(i, j, op_idx))
        return actions

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.initial_numbers is None:
            self.numbers, self.target = generate_episode(self.n)
        else:
            self.numbers = self.initial_numbers.copy()
            self.target = self.initial_target
        self.remaining = self.numbers.copy()
        return self._get_obs(), self._get_info()

    def step(self, action):
        i, j, op_idx = self.decode_action(int(action))
        op = OPS[op_idx]

        # Guard: indices out of bounds or same index
        if i >= len(self.remaining) or j >= len(self.remaining) or i == j:
            return self._get_obs(), -10, True, False, self._get_info()

        a, b = self.remaining[i], self.remaining[j]
        result = apply_op(a, b, op)

        if result is None:
            return self._get_obs(), -10, True, False, self._get_info()

        self.remaining = [self.remaining[k] for k in range(len(self.remaining)) if k != i and k != j]
        self.remaining.append(result)

        if len(self.remaining) == 1:
            reward = 100 if self.remaining[0] == self.target else -1
            return self._get_obs(), reward, True, False, self._get_info()

        if not self.valid_actions():
            return self._get_obs(), -10, True, False, self._get_info()

        return self._get_obs(), -1, False, False, self._get_info()

    def render(self):
        if self.render_mode == "human":
            print(f"Remaining: {self.remaining} | Target: {self.target}")