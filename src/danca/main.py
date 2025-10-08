import pygame
import sys
import jax.numpy as jnp
import os
import datetime

import numpy as np

from danca.agents import Agent
from danca.world import World

# Visualization parameters
N_NODES = 5
BOX_SIZE = 10
WORLD_XMIN = -BOX_SIZE
WORLD_XMAX = BOX_SIZE * 2
WORLD_YMIN = -BOX_SIZE
WORLD_YMAX = BOX_SIZE * 2
WINDOW_SIZE = 600
AGENT_RADIUS = 15
GOAL_RADIUS = 10
ARROW_COLOR = (255, 0, 0)
# Add alpha channel for semitransparency
AGENT_COLOR = (0, 102, 204, 120)
GOAL_COLOR = (0, 200, 0, 120)
BG_COLOR = (255, 255, 255)
FPS = 30
DASHED_LINE_COLOR = (0, 180, 0)
DASHED_LINE_WIDTH = 3
DASHED_LINE_DASH = 12  # pixels

def world_to_screen(pos, box_size, window_size,
                    xmin=WORLD_XMIN, xmax=WORLD_XMAX, ymin=WORLD_YMIN, ymax=WORLD_YMAX):
    """Convert world coordinates to pygame screen coordinates with custom bounds."""
    x, y = pos[0], pos[1]
    scale_x = window_size / (xmax - xmin)
    scale_y = window_size / (ymax - ymin)
    sx = int((x - xmin) * scale_x)
    sy = int((ymax - y) * scale_y)  # invert y for pygame
    return (sx, sy)

def draw_arrow(screen, start, end, color=(255,0,0), width=2, head_length=12, head_width=8):
    """Draw an arrow from start to end."""
    import math
    pygame.draw.line(screen, color, start, end, width)
    # Draw arrowhead
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    angle = math.atan2(dy, dx)
    length = math.hypot(dx, dy)
    if length == 0:
        return
    # Arrowhead points
    left = (end[0] - head_length * math.cos(angle) + head_width * math.sin(angle) / 2,
            end[1] - head_length * math.sin(angle) - head_width * math.cos(angle) / 2)
    right = (end[0] - head_length * math.cos(angle) - head_width * math.sin(angle) / 2,
             end[1] - head_length * math.sin(angle) + head_width * math.cos(angle) / 2)
    pygame.draw.polygon(screen, color, [end, left, right])

def draw_triangle(screen, center, size, color):
    """Draw an upright triangle centered at center."""
    x, y = center
    points = [
        (x, y - size),
        (x - size * 0.866, y + size * 0.5),
        (x + size * 0.866, y + size * 0.5)
    ]
    pygame.draw.polygon(screen, color, points)

def draw_semicircle_alpha(screen, color, pos, radius):
    """Draw a semitransparent circle using a temporary surface with per-pixel alpha."""
    # color should be (R,G,B,A)
    circle_surface = pygame.Surface((radius*2, radius*2), pygame.SRCALPHA)
    pygame.draw.circle(circle_surface, color, (radius, radius), radius)
    # pos is the center, so adjust to top-left for blit
    screen.blit(circle_surface, (pos[0] - radius, pos[1] - radius))

def draw_dashed_line(screen, color, start_pos, end_pos, width=1, dash_length=10, exclude_ends=False):
    """
    Draw a dashed line between start_pos and end_pos.
    If exclude_ends is True, the dashes will not overlap the endpoints (for aesthetics).
    """
    import math
    x1, y1 = start_pos
    x2, y2 = end_pos
    dl = dash_length

    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length

    num_dashes = int(length // dl)
    if num_dashes < 1:
        pygame.draw.line(screen, color, start_pos, end_pos, width)
        return

    if exclude_ends:
        offset = dl // 2
        start = offset
        end = length - offset
    else:
        start = 0
        end = length

    for i in range(int(start), int(end), dl*2):
        dash_start = (x1 + dx * i, y1 + dy * i)
        dash_end = (x1 + dx * min(i + dl, end), y1 + dy * min(i + dl, end))
        pygame.draw.line(screen, color, dash_start, dash_end, width)

def visualize_world_pygame(
    world,
    box_size=BOX_SIZE,
    window_size=WINDOW_SIZE,
    xmin=WORLD_XMIN,
    xmax=WORLD_XMAX,
    ymin=WORLD_YMIN,
    ymax=WORLD_YMAX,
    record=False,
    video_path=None,
    max_frames=600
):
    """
    If record=True, saves an mp4 of the simulation to video_path.
    """
    import imageio.v2 as imageio

    pygame.init()
    screen = pygame.display.set_mode((window_size, window_size))
    pygame.display.set_caption("Icebreakers World (PyGame)")
    clock = pygame.time.Clock()

    running = True
    paused = False

    frames = []
    frame_count = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused

        if not paused:
            world.update(time='sync')

        screen.fill(BG_COLOR)

        # Draw connections (arrows) from source (agent) to target node
        for agent in world.agents:
            if hasattr(agent, 'targets') and agent.targets:
                for target in agent.targets:
                    start = world_to_screen(agent.position, box_size, window_size, xmin, xmax, ymin, ymax)
                    end = world_to_screen(target.position, box_size, window_size, xmin, xmax, ymin, ymax)
                    draw_arrow(screen, start, end, color=ARROW_COLOR, width=2)

        # Draw agents (semitransparent circles)
        for agent in world.agents:
            pos = world_to_screen(agent.position, box_size, window_size, xmin, xmax, ymin, ymax)
            draw_semicircle_alpha(screen, AGENT_COLOR, pos, AGENT_RADIUS)

        # Draw goals (triangles) and dashed lines to goals
        for agent in world.agents:
            goal_pos = agent.find_goal()
            agent_screen = world_to_screen(agent.position, box_size, window_size, xmin, xmax, ymin, ymax)
            goal_screen = world_to_screen(goal_pos, box_size, window_size, xmin, xmax, ymin, ymax)
            # Draw dashed green line from agent to goal
            draw_dashed_line(
                screen,
                DASHED_LINE_COLOR,
                agent_screen,
                goal_screen,
                width=DASHED_LINE_WIDTH,
                dash_length=DASHED_LINE_DASH,
                exclude_ends=True
            )
            draw_triangle(screen, goal_screen, GOAL_RADIUS, GOAL_COLOR)
                

        pygame.display.flip()

        if record:
            # Get the current screen as an RGB array
            frame = pygame.surfarray.array3d(screen)
            # Pygame's array shape is (width, height, 3), imageio expects (height, width, 3)
            frame = np.transpose(frame, (1, 0, 2))
            frames.append(frame)
            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                running = False

        clock.tick(FPS)

    if record and frames and video_path is not None:
        # Ensure the videos directory exists
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        # Write the video
        imageio.mimsave(video_path, frames, fps=FPS, macro_block_size=None)

    pygame.quit()
    if not record:
        sys.exit()

def main():
    # Create videos directory if it doesn't exist
    videos_dir = os.path.join(os.path.dirname(__file__), "..", "..", "videos")
    os.makedirs(videos_dir, exist_ok=True)
    # Use timestamp for unique filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    video_filename = f"icebreakers_{timestamp}.mp4"
    video_path = os.path.join(videos_dir, video_filename)

    W = World(N_NODES, BOX_SIZE)
    # Run simulation and record to mp4
    visualize_world_pygame(
        W,
        box_size=BOX_SIZE,
        window_size=WINDOW_SIZE,
        xmin=WORLD_XMIN,
        xmax=WORLD_XMAX,
        ymin=WORLD_YMIN,
        ymax=WORLD_YMAX,
        record=True,
        video_path=video_path,
        max_frames=600  # 20 seconds at 30 FPS
    )
    print(f"Simulation video saved to: {video_path}")

if __name__ == "__main__":
    main()