import torch
import pandas as pd

from battle_environment import BattleEnvironment
from battle_agent import BattleAgent


env = BattleEnvironment()

state_size = 6

action_size = 5

agent1 = BattleAgent(state_size, action_size)
agent2 = BattleAgent(state_size, action_size)

batch_size = 32

episodes = 20

logs = []

for episode in range(episodes):

    state = env.reset()

    done = False

    total_reward1 = 0
    total_reward2 = 0

    while not done:

        action1 = agent1.act(state)
        action2 = agent2.act(state)

        next_state, reward1, reward2, done = env.step(
            action1,
            action2
        )

        agent1.remember(
            state,
            action1,
            reward1,
            next_state,
            done
        )

        agent2.remember(
            state,
            action2,
            reward2,
            next_state,
            done
        )

        state = next_state

        total_reward1 += reward1
        total_reward2 += reward2

        agent1.replay(batch_size)
        agent2.replay(batch_size)

    logs.append([
        episode,
        total_reward1,
        total_reward2
    ])

    print(
        f"Episode {episode} | Agent1: {total_reward1} | Agent2: {total_reward2}"
    )


torch.save(
    agent1.model.state_dict(),
    "models/agent1.pth"
)


torch.save(
    agent2.model.state_dict(),
    "models/agent2.pth"
)


df = pd.DataFrame(
    logs,
    columns=[
        "Episode",
        "Agent1 Reward",
        "Agent2 Reward"
    ]
)


df.to_csv(
    "data/battle_logs.csv",
    index=False
)

print("Battle Training Complete")