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

import torch
import torch.nn as nn

class PlanetsModel(nn.Module):
    """
    This class defines the neural network used to encode the location of the planets. \\
    It also includes the method to load the weights.\\
    IMPORTANT: For your submission, you need to make sure that:
    - we can properly load your model. Basically, we'll import this module,
      and call "model_candidate = PlanetsModel(nb_dimensions)" where nb_dimensions
      is in [2, 10, 20].
    - your forward pass returns the gravitational potential. If not, you need to
      justify it.
    - we can properly load your weights. For this, save the name of your weights, for
      each dimension, in answer.json. We'll import this module and call
      "model_candidate.load_weights(PATH_TO_YOUR_WEIGHTS, device)".

    You can modify the __init__, forward and load_weights function as long as it respects the 
    above constraints.

    Attributes:
      model: Neural network used to encode the location of the planets.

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
    hidden_size = 512
    def __init__(self, nb_dimensions):
        super().__init__()
        # DEFINE YOUR NETWORK HERE
        self.model = nn.Sequential(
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
            nn.Linear(self.hidden_size, 1)
        )

    def forward(self, inputs):
        # DEFINE YOUR FORWARD PASS HERE
        potential = self.model(inputs)
        return potential

    def load_weights(self, weight_file, device):
        # DEFINE YOUR LOAD_WEIGHTS FUNCTION HERE
        self.load_state_dict(torch.load(weight_file, map_location=device))


def planet_potential_torch(point, planet_position, radius_planets):
    #pour faciliter la propagation du gradient
    #planet_position depend de la dimension traitée 
    #
    square_distance = torch.sum((planet_position - point) ** 2)
    distance = torch.sqrt(square_distance + 1e-12) 

    outside_potential = -1.0 / distance
    inside_potential = square_distance / (2 * (radius_planets ** 3)) - 3.0 / (2 * radius_planets)

    potential = torch.where(distance > radius_planets, outside_potential, inside_potential)

    normalized_potential = potential * 2 * radius_planets / 3.0

    return normalized_potential