import pygame
import torch
import numpy as np

from battle_environment import BattleEnvironment
from battle_agent import BattleNetwork

pygame.init()

WIDTH = 800
HEIGHT = 800

WIN = pygame.display.set_mode((WIDTH, HEIGHT))

pygame.display.set_caption(
    "Self Learning AI Battle Arena"
)

env = BattleEnvironment()

CELL_SIZE = WIDTH // env.size

agent1_model = BattleNetwork(6, 5)
agent2_model = BattleNetwork(6, 5)

agent1_model.load_state_dict(
    torch.load("models/agent1.pth")
)

agent2_model.load_state_dict(
    torch.load("models/agent2.pth")
)

agent1_model.eval()
agent2_model.eval()

font = pygame.font.SysFont(None, 32)

running = True

state = env.reset()

while running:

    pygame.time.delay(250)

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

    state_tensor = torch.FloatTensor(state)

    with torch.no_grad():

        action1 = torch.argmax(
            agent1_model(state_tensor)
        ).item()

        action2 = torch.argmax(
            agent2_model(state_tensor)
        ).item()

    next_state, reward1, reward2, done = env.step(
        action1,
        action2
    )

    WIN.fill((0, 0, 0))

    # GRID
    for i in range(env.size):

        for j in range(env.size):

            rect = pygame.Rect(
                j * CELL_SIZE,
                i * CELL_SIZE,
                CELL_SIZE,
                CELL_SIZE
            )

            pygame.draw.rect(
                WIN,
                (255, 255, 255),
                rect,
                1
            )

    # AGENT 1
    pygame.draw.rect(
        WIN,
        (0, 255, 0),
        (
            env.agent1_pos[1] * CELL_SIZE,
            env.agent1_pos[0] * CELL_SIZE,
            CELL_SIZE,
            CELL_SIZE
        )
    )

    # AGENT 2
    pygame.draw.rect(
        WIN,
        (255, 0, 0),
        (
            env.agent2_pos[1] * CELL_SIZE,
            env.agent2_pos[0] * CELL_SIZE,
            CELL_SIZE,
            CELL_SIZE
        )
    )

    # HEALTH DISPLAY
    text1 = font.render(
        f"Green AI Health: {env.agent1_health}",
        True,
        (0, 255, 0)
    )

    text2 = font.render(
        f"Red AI Health: {env.agent2_health}",
        True,
        (255, 0, 0)
    )

    WIN.blit(text1, (20, 20))
    WIN.blit(text2, (20, 60))

    pygame.display.update()

    state = next_state

    if done:

        pygame.time.delay(1000)

        state = env.reset()

pygame.quit()