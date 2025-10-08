from multiprocessing import Value
import numpy as np
import jax.random as jrn
import jax.numpy as jnp

import matplotlib.pyplot as plt

from danca.agents import Agent

class World:
    
    def __init__(self, 
        n_agents: int,
        box_size: int,
        key=None
        ):

        if key is None: 
            self.key = jrn.key(np.random.randint(0,100))
        else: 
            self.key = jrn.key(key)
        self.n_agents = n_agents
        self.box_size = box_size
        
        self.agents = []
        self.populate(n_agents)
        self.connect_agents()
        
    def populate(self, n_agents):
        _, subkey = jrn.split(self.key)
        for _ in range(n_agents):
            _, subkey = jrn.split(subkey)
            new_pos = jrn.uniform(subkey, shape=(2,), minval=0, maxval=self.box_size)
            self.agents.append(Agent(new_pos))

    def connect_agents(self):
        for agent in self.agents:
            others = [a for a in self.agents if a is not agent]
            # 'replace=False' ensures that the same agent is not selected more than once.
            selected = list(np.random.choice(others, size=2, replace=False))
            agent.connect(selected)
        
    def update(self, time='sync'):
        if time == 'sync':
            # Compute updates for all agents first
            updates = []
            for agent in self.agents:
                update = agent.find_goal()
                updates.append(update)
            # Now update all agents synchronously
            for agent, update in zip(self.agents, updates):
                agent.proportional_move(update)
        elif time == 'async':
            # asyncrhonous
            for agent in self.agents:
                update = agent.find_goal()
                agent.proportional_move(update)
        else: 
            raise ValueError("accepted values for variable time -> ['sync', 'async']")