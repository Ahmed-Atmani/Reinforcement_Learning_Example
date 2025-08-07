import gymnasium as gym
import numpy as np
import pickle

env = gym.make("CartPole-v1", render_mode=None)
# env = gym.make("CartPole-v1", render_mode="human")
n_actions = env.action_space.n

# Discretization bins for each of the 4 obs values
bins = [
    np.linspace(-2.4, 2.4, 6),    # cart position
    np.linspace(-3.0, 3.0, 6),    # cart velocity
    np.linspace(-0.5, 0.5, 6),    # pole angle
    np.linspace(-2.0, 2.0, 6),    # pole angular velocity
]

def discretize(obs):
    return tuple(np.digitize(obs[i], bins[i]) - 1 for i in range(len(bins)))

q_table = np.zeros((*[len(b) for b in bins], n_actions))

# Hyperparameters
alpha = 0.1
gamma = 0.99
epsilon = 1.0
# episodes = 20000
episodes = 1000000

for ep in range(episodes):
    obs, _ = env.reset()
    state = discretize(obs)
    done = False

    while not done:
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_state = discretize(next_obs)
        done = terminated or truncated

        best_next = np.max(q_table[next_state])
        q_table[state + (action,)] += alpha * (reward + gamma * best_next - q_table[state + (action,)])
        state = next_state

    epsilon *= 0.995

    if ep % 1000 == 0:
        print(f"ep {ep}/{episodes} ({ep/episodes * 100}%)")

# Save
with open("cartpole_qtable.pkl", "wb") as f:
    pickle.dump(q_table, f)

print("Training done and model saved.")

