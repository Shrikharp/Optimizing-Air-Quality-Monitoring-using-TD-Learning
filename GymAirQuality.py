import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path


class SensorTransmissionEnv(gym.Env):
    """
    Custom Gymnasium environment for the air-quality sensor transmission problem.

    State representation uses integer indices:
        state = (theta_idx, battery, estimate_idx, max_idx)

    where:
        theta value    = theta_idx / 50 = 0.02 * theta_idx
        estimate value = estimate_idx / 50
        max value      = max_idx / 50

    Actions:
        0 -> do not transmit
        1 -> transmit true pollution theta_t
        2 -> transmit maximum pollution observed since last successful transmission
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        # System parameters from the assignment
        self.lam = 0.1       # probability of successful transmission
        self.B = 10          # battery capacity
        self.eta = 2         # battery units consumed by each transmission
        self.Delta = 3       # maximum solar recharge value
        self.max_steps = 288 # one day, with each slot equal to 5 minutes

        # Load transition probability matrix and solar distribution from same folder as this file
        base_dir = Path(__file__).resolve().parent
        self.air = np.load(base_dir / "air.npy")
        self.solar = np.load(base_dir / "solar.npy")

        # Basic validation to catch accidental file mismatch early
        if self.air.shape != (51, 51):
            raise ValueError(f"air.npy must have shape (51, 51), got {self.air.shape}")
        if self.solar.shape != (self.Delta + 1,):
            raise ValueError(f"solar.npy must have shape ({self.Delta + 1},), got {self.solar.shape}")

        # Normalize defensively in case of tiny floating-point round-off errors
        self.air = self.air / self.air.sum(axis=1, keepdims=True)
        self.solar = self.solar / self.solar.sum()

        # Observation: theta_idx, battery, estimate_idx, max_idx
        self.observation_space = spaces.MultiDiscrete([51, self.B + 1, 51, 51])

        # Gymnasium action space cannot be made state-dependent here.
        # The RL agent must mask actions 1 and 2 whenever battery < eta.
        self.action_space = spaces.Discrete(3)

        self.state = None
        self.t = 0

    def _theta_value(self, idx):
        """Convert pollution index 0..50 to normalized pollution value 0.00..1.00."""
        return idx / 50.0

    def valid_actions(self, state=None):
        """Return valid actions for the given state under the battery constraint."""
        if state is None:
            state = self.state
        if state is None:
            return np.array([0, 1, 2], dtype=np.int64)

        battery = int(state[1])
        if battery < self.eta:
            return np.array([0], dtype=np.int64)
        return np.array([0, 1, 2], dtype=np.int64)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Three state variables are initialized uniformly at random.
        theta_idx = int(self.np_random.integers(0, 51))
        battery = int(self.np_random.integers(0, self.B + 1))
        estimate_idx = int(self.np_random.integers(0, 51))

        # The fourth state is initialized as current theta because, at the start of
        # an episode, the max since last successful transmission should include
        # the current observed pollution and maintain max_idx >= theta_idx.
        max_idx = theta_idx

        self.state = np.array([theta_idx, battery, estimate_idx, max_idx], dtype=np.int64)
        self.t = 0

        return self.state.copy(), {}

    def step(self, action):
        if self.state is None:
            raise RuntimeError("Call reset() before step().")

        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}. Action must be 0, 1, or 2.")

        theta_idx, battery, estimate_idx, max_idx = map(int, self.state)

        # Ensure the running maximum includes the pollution measured in the current slot.
        current_max_idx = max(max_idx, theta_idx)

        # If an impossible transmit action is supplied, physically it cannot happen.
        # Treat it as no transmission. The RL code should still avoid this via action masking.
        effective_action = action
        if battery < self.eta and action in (1, 2):
            effective_action = 0

        tx_success = False
        estimate_after_idx = estimate_idx
        battery_after_tx = battery

        if effective_action in (1, 2):
            battery_after_tx = battery - self.eta
            tx_success = bool(self.np_random.random() < self.lam)

            if tx_success:
                if effective_action == 1:
                    estimate_after_idx = theta_idx
                else:  # effective_action == 2
                    estimate_after_idx = current_max_idx

        # Reward is negative loss, and loss uses the estimate after the transmission outcome.
        theta_value = self._theta_value(theta_idx)
        estimate_value = self._theta_value(estimate_after_idx)
        error = abs(theta_value - estimate_value)

        if theta_value <= estimate_value:
            loss = error
        else:
            loss = 1.5 * error
        reward = -loss

        # Solar recharge arrives after the transmission decision.
        delta = int(self.np_random.choice(np.arange(self.Delta + 1), p=self.solar))
        next_battery = min(self.B, battery_after_tx + delta)

        # Air pollution evolves according to Markov transition matrix.
        next_theta_idx = int(self.np_random.choice(np.arange(51), p=self.air[theta_idx]))

        # If current transmission succeeded, the max tracker resets for the next interval.
        # Otherwise, it keeps tracking the maximum observed since the last success.
        if tx_success:
            next_max_idx = next_theta_idx
        else:
            next_max_idx = max(current_max_idx, next_theta_idx)

        next_estimate_idx = estimate_after_idx
        self.state = np.array(
            [next_theta_idx, next_battery, next_estimate_idx, next_max_idx],
            dtype=np.int64,
        )

        self.t += 1
        terminated = False
        truncated = self.t >= self.max_steps
        info = {}

        return self.state.copy(), reward, terminated, truncated, info

    def render(self):
        # Graphics are not required for this assignment.
        return self.state
