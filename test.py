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
import os
import sys
import json
import importlib.util

DIMENSIONS = [2, 10, 20]

def load_model_candidate(nb_dimensions):
    """
    This function loads the candidate's model for tests.

    Args:
      nb_dimensions: Number of dimensions in the hyperspace.
    Returns:
      model_dim: Neural network used to encode the location of the planets.
    """

    current_dir = os.path.dirname(os.path.realpath(__file__))
    with open(os.path.join(current_dir, 'answer.json'), 'r') as f:
        answer_candidate = json.load(f)
    spec = importlib.util.spec_from_file_location(f"load_model",
                                                  os.path.join(current_dir, 'load_model.py'))
    model_type = importlib.util.module_from_spec(spec)
    sys.modules["load_model"] = model_type
    spec.loader.exec_module(model_type)
    model_dim = model_type.PlanetsModel(nb_dimensions)
    model_dim.to(torch.device("cpu"))
    candidate_path_weights = answer_candidate[f"path_weights_{nb_dimensions}"]
    model_dim.load_weights(os.path.join(current_dir, candidate_path_weights),
                           torch.device("cpu"))

    return model_dim

def main():
    """
    This function checks the model was successfully loaded for all dimensions.
    """
    for dim in DIMENSIONS:
        model_dim = load_model_candidate(dim)
        point = torch.rand(1, dim)
        _ = model_dim(point)
        print(f"Successfully loaded and ran inference in dimension {dim}")

if __name__ == '__main__':
    main()