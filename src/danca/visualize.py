import matplotlib.pyplot as plt
import numpy as np

def plot_world_positions(world):
    xs = [agent.position[0] for agent in world.agents]
    ys = [agent.position[1] for agent in world.agents]
    plt.figure(figsize=(6,6))
    plt.scatter(xs, ys, c='blue', s=50)
    plt.xlim(0, world.box_size)
    plt.ylim(0, world.box_size)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Agent Positions")
    plt.grid(True)
    plt.show()

def plot_world_connections(world):
    """
    Plot the world with agents as blue circles, directed arrows showing connections,
    and goal positions as greenish transparent triangles.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot agents as blue circles
    for agent in world.agents:
        ax.scatter(agent.position[0], agent.position[1], c='blue', s=100, zorder=3)
    
    # Plot connections as directed arrows
    for agent in world.agents:
        if hasattr(agent, 'targets') and agent.targets:
            for target in agent.targets:
                # Draw arrow from agent to target
                ax.annotate('', xy=(target.position[0], target.position[1]), 
                           xytext=(agent.position[0], agent.position[1]),
                           arrowprops=dict(arrowstyle='->', color='red', lw=1.5, alpha=0.7))
    
    # Plot goal positions as greenish transparent triangles
    for agent in world.agents:
        if hasattr(agent, 'targets_pos') and agent.targets_pos and len(agent.targets_pos) == 2:
            try:
                goal_pos = agent.find_goal()
                # Create a triangle marker
                triangle = plt.Polygon([(goal_pos[0], goal_pos[1] - 0.3), 
                                      (goal_pos[0] - 0.3, goal_pos[1] + 0.3), 
                                      (goal_pos[0] + 0.3, goal_pos[1] + 0.3)], 
                                     closed=True, facecolor='green', alpha=0.6, edgecolor='darkgreen')
                ax.add_patch(triangle)
            except Exception as e:
                # Skip this agent if goal calculation fails
                print(f"Could not calculate goal for agent: {e}")
                continue
    
    # Set plot properties
    ax.set_xlim(-world.box_size, world.box_size)
    ax.set_ylim(-world.box_size, world.box_size)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("World with Agent Connections and Goals")
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()