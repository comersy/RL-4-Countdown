import random
from itertools import product


OPS = ['+', '-', '*', '/']


def apply_op(a, b, op):
    if op == '+':
        return a + b
    if op == '-':
        return a - b
    if op == '*':
        return a * b
    if op == '/' and b != 0 and a % b == 0:
        return a // b
    return None


def generate_episode(n=5):
    """
    Generate a (numbers, target) pair where a solution is guaranteed to exist.
    Builds the target by applying random valid ops on a random list.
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

    target = remaining[0]
    return numbers, target


class CountdownEnv:
    """
    State  : current list of available numbers + target
    Action : (i, j, op) — pick two indices and an operation
    Reward : +100 if result == target, -1 per step, -10 if no valid action
    Done   : one number left, or no valid action remaining
    """

    def __init__(self, numbers=None, target=None, n=5):
        self.n = n
        self.initial_numbers = numbers
        self.initial_target = target

    def reset(self):
        if self.initial_numbers is None:
            self.numbers, self.target = generate_episode(self.n)
        else:
            self.numbers = self.initial_numbers.copy()
            self.target = self.initial_target
        self.remaining = self.numbers.copy()
        self.done = False
        return self._get_state()

    def _get_state(self):
        return {
            'remaining': self.remaining.copy(),
            'target': self.target
        }

    def valid_actions(self):
        """Return all valid (i, j, op) triples given current remaining list."""
        actions = []
        n = len(self.remaining)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                for op in OPS:
                    a, b = self.remaining[i], self.remaining[j]
                    if apply_op(a, b, op) is not None:
                        actions.append((i, j, op))
        return actions

    def step(self, action):
        assert not self.done, "Episode is done, call reset()."
        i, j, op = action
        a, b = self.remaining[i], self.remaining[j]
        result = apply_op(a, b, op)

        if result is None:
            # Invalid action
            self.done = True
            return self._get_state(), -10, True

        self.remaining = [self.remaining[k] for k in range(len(self.remaining)) if k != i and k != j]
        self.remaining.append(result)

        if len(self.remaining) == 1:
            self.done = True
            if self.remaining[0] == self.target:
                return self._get_state(), +100, True
            else:
                return self._get_state(), -1, True

        if not self.valid_actions():
            self.done = True
            return self._get_state(), -10, True

        return self._get_state(), -1, False