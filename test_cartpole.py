import gymnasium as gym
import numpy as np
import pickle
import time

with open("cartpole_qtable.pkl", "rb") as f:
    q_table = pickle.load(f)

env = gym.make("CartPole-v1", render_mode="human")

bins = [
    np.linspace(-2.4, 2.4, 6),
    np.linspace(-3.0, 3.0, 6),
    np.linspace(-0.5, 0.5, 6),
    np.linspace(-2.0, 2.0, 6),
]

def discretize(obs):
    return tuple(np.digitize(obs[i], bins[i]) - 1 for i in range(len(bins)))

for _ in range(5):
    obs, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        state = discretize(obs)
        action = np.argmax(q_table[state])
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        time.sleep(0.02)

    print(f"Reward: {total_reward}")

env.close()

