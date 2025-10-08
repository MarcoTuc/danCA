import math
import jax.random as jrn
import jax.numpy as jnp
import matplotlib.pyplot as plt

RMC = jnp.array([
    [0.5, -jnp.sqrt(3)/2],
    [jnp.sqrt(3)/2,  0.5]
])

RMA = jnp.array([
    [0.5, jnp.sqrt(3)/2],
    [-jnp.sqrt(3)/2, 0.5]
])


class Agent():
    
    def __init__(self, position: jnp.ndarray):

        self.position = jnp.array(position)
    
    def proportional_move(self, update: jnp.ndarray, delta=0.01):
        self.position += delta * (update - self.position)
    
    def fixed_move(self, update: jnp.ndarray, delta=0.01, max_step=10.0):
        if delta > max_step: 
            raise ValueError("delta should be less than max_step")
        direction = update - self.position
        distance = jnp.linalg.norm(direction)
        step_size = min(delta * distance, max_step)
        self.position += step_size * (direction / distance)
    
    def find_goal(self):
        # get targets
        t1, t2 = self.get_target_position()
        # get vector between targets
        V = t2 - t1
        # rotate vector 60° clockwise and counterclockwise
        g1 = t1 + RMC@V
        g2 = t1 + RMA@V
        # compute distance to targets 
        d1 = jnp.linalg.norm(self.position - g1)
        d2 = jnp.linalg.norm(self.position - g2)
        # get closest target
        if d1 > d2:
            return g2
        else:
            return g1
    
    def connect(self, targets: list):
        self.targets = targets

    def get_target_position(self):
        self.targets_pos = [t.position for t in self.targets]
        return self.targets_pos