# Deep Planet - Neural Network for Gravitational Potential Modeling

A deep learning project that uses neural networks to model gravitational potentials in multi-dimensional hyperspace and locate planets through potential field analysis.

## Overview

This project implements a neural network that learns to predict gravitational potentials in hyperspace (2D, 10D, and 20D). The model can then be used to identify the locations of 5 planets by finding local minima in the gravitational potential field through gradient descent optimization.

### Key Features

- **Multi-dimensional Support**: Works with 2D, 10D, and 20D hyperspace
- **Gravitational Potential Modeling**: Accurate simulation of gravitational fields
- **Planet Detection**: Automated discovery of planet locations using K-means clustering
- **Interactive Visualization**: Streamlit interface for exploring the model predictions
- **Efficient Architecture**: Deep neural network with ~1.8M parameters (vs 7.3M baseline)

## Project Structure

```
.
├── answer.json              # Planet positions and model weight paths
├── parameters.json          # Hyperparameters (dimensions, planets, radius)
├── environment.yml          # Conda environment specification
├── load_model.py           # Model architecture definition
├── utils.py                # Utility functions and alternative model
├── training.py             # Training script with data generation
├── find5Planets.py         # Planet detection via gradient descent
├── interface.py            # Streamlit visualization app
└── test.py                 # Model loading and inference testing
```

## Installation

### Using Conda (Recommended)

```bash
# Create environment from yml file
conda env create -f environment.yml

# Activate environment
conda activate torch_env
```

### Manual Installation

```bash
# Create new environment
conda create -n torch_env python=3.13

# Activate environment
conda activate torch_env

# Install PyTorch
pip install torch torchvision --break-system-packages

# Install other dependencies
pip install numpy pandas matplotlib streamlit plotly scikit-learn --break-system-packages
```

## Model Architecture

### PlanetsModel

The neural network consists of:
- **Input Layer**: n dimensions (2, 10, or 20)
- **Hidden Layers**: 8 fully connected layers with 512 neurons each
- **Activation**: Tanh activation functions
- **Output Layer**: Single neuron predicting gravitational potential

```python
Model Structure:
Linear(n → 512) → Tanh → 
Linear(512 → 512) → Tanh → 
... (6 more hidden layers) ...
Linear(512 → 1)
```

**Total Parameters**: ~1,840,641 (optimized from original 7,369,729)

## Usage

### 1. Training the Model

```bash
python training.py
```

The training script:
- Generates random points in hyperspace
- Computes true gravitational potentials based on planet positions
- Trains the neural network using MSE loss
- Implements batch training with DataLoader
- Saves checkpoints every 100 epochs

**Key Parameters:**
- Learning rate: 0.0001
- Batch size: 32
- Training samples: 10,000
- Validation samples: 3,000
- Optimizer: Adam

### 2. Finding Planets

```bash
python find5Planets.py
```

This script:
- Performs 200 gradient descent searches from random starting points
- Each descent runs for 200 iterations with learning rate 0.01
- Uses K-means clustering to group convergence points into 5 planet locations
- Clamps coordinates to [0, 1] range

### 3. Running the Interactive Interface

```bash
streamlit run interface.py
```

Features:
- Visualize solar system with planet orbits
- Test the model with random or manual 10D inputs
- See PCA projection to 2D space
- Display predicted gravitational potential

### 4. Testing Model Loading

```bash
python test.py
```

Verifies that models can be successfully loaded and perform inference for all dimensions (2D, 10D, 20D).

## Gravitational Potential Function

The model learns to approximate this physical potential:

**Outside planet** (d > r):
```
P = -1 / d
```

**Inside planet** (d ≤ r):
```
P = d² / (2r³) - 3 / (2r)
```

Where:
- d = distance from planet center
- r = planet radius (0.1 by default)

The potential is normalized: `normalized_P = P × 2r / 3`

## Configuration

### parameters.json

```json
{
    "nb_dimensions": [2, 10, 20],
    "nb_planets": 5,
    "radius_planets": 0.1
}
```

### answer.json

Contains:
- Planet positions for each dimension
- Paths to trained model weights
- Example planet coordinates in 2D, 10D, and 20D space

## Model Weights

The trained weights are stored in:
- `Mes_weights/weights_DIM2.pth` - 2D model
- `Mes_weights/weights_DIM10.pth` - 10D model  
- `Mes_weights/weights_DIM20.pth` - 20D model

Weights are loaded using:
```python
model = PlanetsModel(dim)
model.load_state_dict(torch.load(weight_path, map_location=device))
```

## Technical Details

### GPU/CPU Support

The code automatically detects and uses CUDA if available:
```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### Gradient-Based Planet Discovery

The planet detection algorithm:
1. Initializes random points in hyperspace
2. Performs gradient descent to minimize potential (find local minima)
3. Clusters convergence points using K-means (k=5)
4. Returns cluster centers as planet positions

### Dimensionality Reduction

For visualization, the interface uses PCA to project 10D points to 2D space while preserving variance structure.

## Results

The trained model successfully:
- Approximates gravitational potentials across hyperspace
- Identifies 5 distinct planet locations through optimization
- Generalizes to unseen points with low MSE
- Maintains continuity at planet boundaries

## Requirements

- Python 3.13
- PyTorch 2.6.0
- NumPy 2.2.4
- Pandas 2.2.3
- Matplotlib 3.10.1
- Streamlit (for interface)
- Plotly (for visualization)
- scikit-learn (for clustering and PCA)

See `environment.yml` for complete dependency list.

## Future Improvements

- [ ] Implement early stopping with patience
- [ ] Add more sophisticated visualization for 20D space
- [ ] Experiment with different architectures (ResNet, attention mechanisms)
- [ ] Add data augmentation techniques
- [ ] Implement physics-informed neural network constraints
- [ ] Support variable number of planets
- [ ] Add uncertainty quantification

## License

Copyright (C) 2021 Nintendo, All rights reserved.

This project contains proprietary information and should be handled accordingly.

## Acknowledgments

This project was developed as part of a Deep Learning recruitment exercise exploring the intersection of physics simulation and neural networks.

---

**Note**: Update file paths in the scripts to match your local directory structure before running.
