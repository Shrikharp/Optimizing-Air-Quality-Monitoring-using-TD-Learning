import numpy as np
import gymnasium as gym
from GymAirQuality import SensorTransmissionEnv


# -------------------------------------------------------------------
# Helper functions used by both learning algorithms
# -------------------------------------------------------------------

def _state_tuple(state):
    return tuple(int(x) for x in state)


def _valid_actions_for_state(env, state):
    """Return valid actions while respecting the battery-dependent action space."""
    if hasattr(env, "valid_actions"):
        return env.valid_actions(state)

    # Fallback, in case the helper is not present in the environment.
    battery = int(state[1])
    if battery < env.eta:
        return np.array([0], dtype=np.int64)
    return np.array([0, 1, 2], dtype=np.int64)


def _choose_epsilon_greedy_action(env, Q, state, epsilon, rng):
    """Epsilon-greedy action selection with invalid-action masking."""
    valid_actions = _valid_actions_for_state(env, state)

    if rng.random() < epsilon:
        return int(rng.choice(valid_actions))

    q_values = Q[_state_tuple(state)][valid_actions]
    return int(valid_actions[np.argmax(q_values)])


def _choose_greedy_action(env, Q, state):
    """Greedy action selection with invalid-action masking."""
    valid_actions = _valid_actions_for_state(env, state)
    q_values = Q[_state_tuple(state)][valid_actions]
    return int(valid_actions[np.argmax(q_values)])


def _q_learning_update(env, Q, state, action, reward, next_state, alpha, beta):
    """One tabular Q-learning update with invalid-action masking in the next state."""
    s = _state_tuple(state)
    next_valid_actions = _valid_actions_for_state(env, next_state)
    best_next_q = np.max(Q[_state_tuple(next_state)][next_valid_actions])
    td_target = reward + beta * best_next_q
    Q[s][action] += alpha * (td_target - Q[s][action])


def _pollution_value(idx):
    return int(idx) / 50.0


def _loss(theta_idx, estimate_idx):
    theta = _pollution_value(theta_idx)
    estimate = _pollution_value(estimate_idx)
    error = abs(theta - estimate)
    if theta <= estimate:
        return error
    return 1.5 * error


def _reward(theta_idx, estimate_after_idx):
    return -_loss(theta_idx, estimate_after_idx)


def _epsilon_schedule(episode, Nepisodes):
    """Linear exploration decay."""
    epsilon_start = 1.0
    epsilon_end = 0.05
    decay_until = max(1, int(0.8 * Nepisodes))

    if episode < decay_until:
        frac = episode / decay_until
        return epsilon_start + frac * (epsilon_end - epsilon_start)
    return epsilon_end


def _test_policy_from_Q(Q, n_test_episodes=20):
    """
    Lecture-style testing:
      - create a fresh environment
      - use epsilon = 0, i.e., greedy policy only
      - do not update Q
      - return average total reward per test episode
    """
    test_env = SensorTransmissionEnv()
    total_return = 0.0

    for _ in range(n_test_episodes):
        state, _ = test_env.reset()
        done = False
        ep_return = 0.0

        while not done:
            action = _choose_greedy_action(test_env, Q, state)
            next_state, reward, terminated, truncated, _ = test_env.step(action)
            ep_return += reward
            state = next_state
            done = terminated or truncated

        total_return += ep_return

    test_env.close()
    return float(total_return / n_test_episodes)


def _extract_policy_from_Q(env, Q):
    """Convert Q-values to a greedy policy array."""
    policy = np.argmax(Q, axis=-1).astype(np.int8)

    # If battery < eta, only action 0 is physically valid.
    policy[:, :env.eta, :, :] = 0
    return policy


# -------------------------------------------------------------------
# Helpers specifically for the structural-knowledge algorithm
# -------------------------------------------------------------------

def _infer_observed_delta(env, state, action, next_state):
    """
    Infer the solar-energy sample delta from the observed transition.

    The inference is used only when delta is unique. If the battery is clipped
    at B, multiple delta values may explain the same transition. In that case,
    return None and skip structural updates for safety.
    """
    battery = int(state[1])
    next_battery = int(next_state[1])

    if action in (1, 2) and battery >= env.eta:
        base = battery - env.eta
    else:
        base = battery

    possible = []
    for delta in range(env.Delta + 1):
        if min(env.B, base + delta) == next_battery:
            possible.append(delta)

    if len(possible) == 1:
        return int(possible[0])
    return None


def _infer_transmission_success(env, state, action, next_state):
    """
    Infer whether a transmission succeeded from the observed transition.

    For transmit actions, success means:
        next estimate = transmitted value
        next max tracker = next theta

    Failure means:
        next estimate = old estimate
        next max tracker = max(current max, next theta)

    If both are possible, the sample is ambiguous and we return None.
    """
    if action == 0:
        return False

    theta_idx = int(state[0])
    estimate_idx = int(state[2])
    max_idx = int(state[3])
    current_max_idx = max(max_idx, theta_idx)

    next_theta_idx = int(next_state[0])
    next_estimate_idx = int(next_state[2])
    next_max_idx = int(next_state[3])

    transmitted_idx = theta_idx if action == 1 else current_max_idx

    success_possible = (
        next_estimate_idx == transmitted_idx and
        next_max_idx == next_theta_idx
    )
    failure_possible = (
        next_estimate_idx == estimate_idx and
        next_max_idx == max(current_max_idx, next_theta_idx)
    )

    if success_possible and not failure_possible:
        return True
    if failure_possible and not success_possible:
        return False

    # Ambiguous: e.g., transmitted value already equals the old estimate and
    # the max-tracker does not separate success from failure.
    return None


def _predict_structural_sample(env, state1, action1, next_state1, state2, action2):
    """
    Predict a valid artificial sample (reward2, next_state2) using the current
    real sample and known structure of the environment.

    Conservative documented cases implemented:
      1. Same current pollution theta is required, because the air-transition
         probability depends on theta.
      2. If the real action is no-transmit, only no-transmit target actions are
         predicted.
      3. If the real action is transmit, target actions may be no-transmit,
         transmit-true, or transmit-max, because the same observed air sample,
         solar delta, and transmission-success sample can be reused when they
         are unambiguous.
      4. Battery clipping ambiguity is skipped: delta must be uniquely inferred.
      5. Transmission success/failure ambiguity is skipped for target transmit
         actions.
    """
    theta1 = int(state1[0])
    theta2 = int(state2[0])

    # Same theta is required to reuse the observed air-transition sample.
    if theta1 != theta2:
        return None

    # Target action must respect the target state's battery constraint.
    if action2 not in _valid_actions_for_state(env, state2):
        return None

    # No-transmit real sample cannot tell us what would have happened under
    # transmission, because the transmission-success random variable was not sampled.
    if action1 == 0 and action2 in (1, 2):
        return None

    delta = _infer_observed_delta(env, state1, action1, next_state1)
    if delta is None:
        return None

    next_theta_idx = int(next_state1[0])

    theta_idx = int(state2[0])
    battery = int(state2[1])
    estimate_idx = int(state2[2])
    max_idx = int(state2[3])
    current_max_idx = max(max_idx, theta_idx)

    if action2 == 0:
        estimate_after_idx = estimate_idx
        next_battery = min(env.B, battery + delta)
        next_max_idx = max(current_max_idx, next_theta_idx)

    else:
        success = _infer_transmission_success(env, state1, action1, next_state1)
        if success is None:
            return None

        next_battery = min(env.B, battery - env.eta + delta)

        if success:
            transmitted_idx = theta_idx if action2 == 1 else current_max_idx
            estimate_after_idx = transmitted_idx
            next_max_idx = next_theta_idx
        else:
            estimate_after_idx = estimate_idx
            next_max_idx = max(current_max_idx, next_theta_idx)

    reward2 = _reward(theta_idx, estimate_after_idx)
    next_state2 = np.array(
        [next_theta_idx, next_battery, estimate_after_idx, next_max_idx],
        dtype=np.int64,
    )
    return reward2, next_state2


def _sample_structural_target_state_action(env, state1, action1, rng):
    """
    Randomly choose a candidate target state-action pair for a virtual update.
    The target has the same current pollution index as the real sample.
    """
    theta_idx = int(state1[0])

    if action1 == 0:
        action2 = 0
    else:
        action2 = int(rng.choice(np.array([0, 1, 2], dtype=np.int64)))

    if action2 == 0:
        battery = int(rng.integers(0, env.B + 1))
    else:
        battery = int(rng.integers(env.eta, env.B + 1))

    estimate_idx = int(rng.integers(0, 51))

    # Restrict to reachable-looking max states where max >= current theta.
    max_idx = int(rng.integers(theta_idx, 51))

    state2 = np.array([theta_idx, battery, estimate_idx, max_idx], dtype=np.int64)
    return state2, action2


def _perform_structural_updates(env, Q, state1, action1, next_state1, alpha, beta, rng,
                                num_virtual_updates=8):
    """Apply a small number of valid structural-knowledge virtual Q-updates."""
    successful_updates = 0
    attempts = 0
    max_attempts = max(10, 5 * num_virtual_updates)

    while successful_updates < num_virtual_updates and attempts < max_attempts:
        attempts += 1
        state2, action2 = _sample_structural_target_state_action(env, state1, action1, rng)
        predicted = _predict_structural_sample(env, state1, action1, next_state1, state2, action2)

        if predicted is None:
            continue

        reward2, next_state2 = predicted
        _q_learning_update(env, Q, state2, action2, reward2, next_state2, alpha, beta)
        successful_updates += 1


# -------------------------------------------------------------------
# Functions required by the assignment skeleton
# -------------------------------------------------------------------

def QLearning(env, beta, Nepisodes, alpha):
    rng = np.random.default_rng(12345)

    nvec = tuple(int(x) for x in env.observation_space.nvec)
    n_actions = int(env.action_space.n)
    Q = np.zeros((*nvec, n_actions), dtype=np.float32)

    test_every = max(1, Nepisodes // 100)
    n_test_episodes = 20
    test_episodes = []
    test_avg_returns = []

    for episode in range(Nepisodes):
        epsilon = _epsilon_schedule(episode, Nepisodes)
        state, _ = env.reset()
        done = False

        while not done:
            action = _choose_epsilon_greedy_action(env, Q, state, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)

            _q_learning_update(env, Q, state, action, reward, next_state, alpha, beta)

            state = next_state
            done = terminated or truncated

        if (episode + 1) % test_every == 0 or episode == 0:
            avg_return = _test_policy_from_Q(Q, n_test_episodes=n_test_episodes)
            test_episodes.append(episode + 1)
            test_avg_returns.append(avg_return)
            print(
                f"[QLearning] Episode {episode + 1}/{Nepisodes}, "
                f"epsilon={epsilon:.3f}, avg_test_return={avg_return:.3f}"
            )

    np.save("policy1_test_rewards.npy", np.column_stack((test_episodes, test_avg_returns)))
    return _extract_policy_from_Q(env, Q)


def QLearning_StructuralKnowledge(env, beta, Nepisodes, alpha):
    rng = np.random.default_rng(54321)

    nvec = tuple(int(x) for x in env.observation_space.nvec)
    n_actions = int(env.action_space.n)
    Q = np.zeros((*nvec, n_actions), dtype=np.float32)

    test_every = max(1, Nepisodes // 100)
    n_test_episodes = 20
    test_episodes = []
    test_avg_returns = []

    # Tune this if runtime is too high or learning is noisy.
    num_virtual_updates = 8

    for episode in range(Nepisodes):
        epsilon = _epsilon_schedule(episode, Nepisodes)
        state, _ = env.reset()
        done = False

        while not done:
            action = _choose_epsilon_greedy_action(env, Q, state, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)

            # Standard real-sample Q-learning update.
            _q_learning_update(env, Q, state, action, reward, next_state, alpha, beta)

            # Extra updates generated from documented structural-knowledge cases.
            _perform_structural_updates(
                env, Q, state, action, next_state, alpha, beta, rng,
                num_virtual_updates=num_virtual_updates,
            )

            state = next_state
            done = terminated or truncated

        if (episode + 1) % test_every == 0 or episode == 0:
            avg_return = _test_policy_from_Q(Q, n_test_episodes=n_test_episodes)
            test_episodes.append(episode + 1)
            test_avg_returns.append(avg_return)
            print(
                f"[Structural] Episode {episode + 1}/{Nepisodes}, "
                f"epsilon={epsilon:.3f}, avg_test_return={avg_return:.3f}"
            )

    np.save("policy2_test_rewards.npy", np.column_stack((test_episodes, test_avg_returns)))
    return _extract_policy_from_Q(env, Q)


# -------------------------------------------------------------------
# Original assignment skeleton below
# -------------------------------------------------------------------

env = SensorTransmissionEnv() # Create and instance of the environment.

Nepisodes = 10000   # Number of episodes to train
alpha = 0.1         # Learning rate
beta = 0.98         # Discount factor

# Learn the optimal policies using two different TD learning approaches
policy1 = QLearning(env, beta, Nepisodes, alpha)
policy2 = QLearning_StructuralKnowledge(env, beta, Nepisodes, alpha)

# Save the policies
np.save('policy1.npy', policy1)
np.save('policy2.npy', policy2)

env.close() # Close the environment
