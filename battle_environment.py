import numpy as np


class BattleEnvironment:

    def __init__(self, size=8):

        self.size = size

        self.reset()

    def reset(self):

        self.agent1_pos = [0, 0]
        self.agent2_pos = [7, 7]

        self.agent1_health = 100
        self.agent2_health = 100

        return self.get_state()

    def get_state(self):

        return np.array([
            self.agent1_pos[0],
            self.agent1_pos[1],
            self.agent2_pos[0],
            self.agent2_pos[1],
            self.agent1_health,
            self.agent2_health
        ], dtype=np.float32)

    def move_agent(self, position, action):

        x, y = position

        if action == 0:
            x -= 1

        elif action == 1:
            x += 1

        elif action == 2:
            y -= 1

        elif action == 3:
            y += 1

        x = max(0, min(self.size - 1, x))
        y = max(0, min(self.size - 1, y))

        return [x, y]

    def distance(self):

        return abs(
            self.agent1_pos[0] - self.agent2_pos[0]
        ) + abs(
            self.agent1_pos[1] - self.agent2_pos[1]
        )

    def step(self, action1, action2):

        reward1 = -1
        reward2 = -1

        done = False

        # ACTIONS 0-3 => MOVEMENT
        if action1 <= 3:
            self.agent1_pos = self.move_agent(
                self.agent1_pos,
                action1
            )

        if action2 <= 3:
            self.agent2_pos = self.move_agent(
                self.agent2_pos,
                action2
            )

        # ACTION 4 => ATTACK
        if action1 == 4:

            if self.distance() <= 1:

                self.agent2_health -= 20
                reward1 += 25

        if action2 == 4:

            if self.distance() <= 1:

                self.agent1_health -= 20
                reward2 += 25

        # WIN CONDITIONS
        if self.agent1_health <= 0:

            reward2 += 100
            reward1 -= 100

            done = True

        if self.agent2_health <= 0:

            reward1 += 100
            reward2 -= 100

            done = True

        return (
            self.get_state(),
            reward1,
            reward2,
            done
        )