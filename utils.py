# /*-----------------------------------------------------------------------*
# Project: Deep Learning Recruitment

# Copyright (C) 2021 Nintendo, All rights reserved.

# These coded instructions, statements, and computer programs contain proprietary
# information of Nintendo and/or its licensed developers and are protected by
# national and international copyright laws. They may not be disclosed to third
# parties or copied or duplicated in any form, in whole or in part, without the
# prior written consent of Nintendo.

# The content herein is highly confidential and should be handled accordingly.
# *-----------------------------------------------------------------------*/

import numpy as np
import math
import torch
import torch.nn as nn

class PlanetsModel(nn.Module):
    """
    This class defines the neural network used to encode the location of the planets. \\
    It also includes the method to load the weights.

    Attributes:
      hidden_size: Size of the intermediate layers.

    Methods:
      __init__:
        Args:
          nb_dimensions: Number of dimensions in the hyperspace.
      forward:
        Args:
          inputs: Inputs to the neural network.
        Returns:
          potential: Gravitational potential output by the model.
      load_weights:
        Args:
          weight_file: Path to the weight file.
          device: Device on which we load the neural network (GPU, or CPU it not available).

    """

    hidden_size = 1024

    def __init__(self, nb_dimensions):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(nb_dimensions, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Linear(self.hidden_size, 1))

    def forward(self, inputs):
        potential = self.fc(inputs)
        return potential

    def load_weights(self, weight_file, device):
        self.load_state_dict(torch.load(weight_file, map_location=device))


def planet_potential(point,
                     planet_position,
                     radius_planets):
    """
    This function computes the gravitational potential induced by a single planet for any space location. \\
    Let's consider a planet. \\
    Outside the planet, the gravitational potential is inversely proportional to the distance (P ~ -1/d). \\
    Inside the planet, the gravitational potential is proportional to the squared distance (P ~ d**2). \\
    Besides, the gravitational potential is continuous at the surface of the planet. \\
    In this function, we provide the potential function used to compute the graviational field within the space. \\
    For a few additional details (just for curiosity) : https://en.wikipedia.org/wiki/Gravitational_potential#Spherical_symmetry

    Args:
      point: A space location in the hyperspace.
      planet_position: Position of a planet in the hyperspace.
      radius_planets: Radius of the planets in the hyperspace.
    Returns:
      normalized_potential: Normalized gravitational potential induces by a single planet.
    """
    
    square_distance = np.sum((planet_position - point) ** 2)
    distance = math.sqrt(square_distance)
    
    if distance > radius_planets:
        potential = -1 / distance
    else:
        potential = square_distance / (2 * (radius_planets ** 3)) - 3 / (2 * radius_planets)

    # the minimum value of the potential is normalized to -1
    normalized_potential = potential * 2 * radius_planets / 3
    return normalized_potential