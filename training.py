import numpy as np
import math
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import json
from load_model import PlanetsModel
from utils import planet_potential
from load_model import planet_potential_torch
from torch.utils.data import DataLoader, TensorDataset


device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 
with open('answer.json', 'r') as f:
    dict_data = json.load(f)

with open('parameters.json', 'r') as f:
    params = json.load(f)

planetes_positions2 = torch.tensor(dict_data["10"], dtype=torch.float32).to(device)

dimensions = params["nb_dimensions"]
dim = dimensions[1]
radius_planets = params["radius_planets"]

#Calcul du potentiel total en un point
def total_potential(point, planet_positions, radius_planets=radius_planets):
    potent = 0.0
    for i in range(planet_positions.shape[0]):
        pos = planet_positions[i, :]
    
        potent += planet_potential_torch(point.to(device), pos.to(device), radius_planets=radius_planets)
    return potent

#
model = PlanetsModel(dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
loss_fn = nn.MSELoss()

#agrandir dataset 
batch_train = torch.rand((10000, dim), device=device)
batch_val = torch.rand((3000, dim), device=device)

num_iterations = 10000
early_stop_patience = 10
best_val_loss = float('inf')
patience = 0

logs = SummaryWriter(f"logs/modelDIM{dim}_vlast")
#step_epoch = 0
#step_val = 0

train_set = TensorDataset(batch_train)
val_set = TensorDataset(batch_val)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=2, shuffle=True)

for epoch in range(num_iterations):
    model.train()
    total_loss = 0.0
    '''
    for i in range(batch_train.shape[0]):
        data = batch_train[i].unsqueeze(0)
        pred = model(data)
        target = torch.tensor([total_potential(data[0], planetes_positions2)], device=device).unsqueeze(0)

        optimizer.zero_grad()
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_train_loss = total_loss / batch_train.shape[0]
    print(f"Epoch {epoch} - Train Loss: {avg_train_loss}")
    logs.add_scalar('Loss/train', avg_train_loss, epoch)
    #step_epoch += 1

    # Validation
    model.eval()
    total_val_loss = 0.0

    if epoch % 10 == 0:
        with torch.no_grad():
            for i in range(batch_val.shape[0]):
                data_val = batch_val[i].unsqueeze(0)
                pred_val = model(data_val)
                target_val = torch.tensor([total_potential(data_val[0], planetes_positions2)], device=device).unsqueeze(0)
                val_loss = loss_fn(pred_val, target_val)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / batch_val.shape[0]
        print(f"Epoch {epoch} - Validation Loss: {avg_val_loss}")
        logs.add_scalar('Loss/validation', avg_val_loss, epoch)
        #step_val += 1

        if epoch % 100 == 0:
            torch.save(model.state_dict(), f'C:/Users/lekyo/OneDrive/Documents/ESIR3/RD_Nintendo_Deeplanet&AmazeMe_Louis/REC2223/nerd-exercises-REC2223/source/DeepPlanet/Mes_weights/Mes_weights{dim}.pth')


        # Early stopping

        #if avg_val_loss < best_val_loss:
        #    best_val_loss = avg_val_loss
        #    patience = 0
        #    torch.save(model.state_dict(), f'C:/Users/lekyo/OneDrive/Documents/ESIR3/RD_Nintendo/REC2223/nerd-exercises-REC2223/source/DeepPlanet/Mes_weights/Mon_weightDIM{dim}.pth')
        #else:
        #    patience += 1
        #if patience >= early_stop_patience:
        #    print(f"Early stopping declenché {epoch}")
        #    break
        '''
    for batch in train_loader:
        data = batch[0]  # DataLoader retourne un tuple
        pred = model(data)

        # Calcul des cibles (potentiels réels pour chaque point du batch)
        targets = torch.stack([
            torch.tensor(total_potential(p, planetes_positions2), device=device)
            for p in data
        ]).unsqueeze(1)  # shape [batch_size, 1]

        optimizer.zero_grad()
        loss = loss_fn(pred, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch} - Train Loss: {avg_train_loss:.6f}")
    logs.add_scalar('Loss/train', avg_train_loss, epoch)

    # Validation
    if epoch % 10 == 0:
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                data_val = batch[0]
                pred_val = model(data_val)

                targets_val = torch.stack([
                    torch.tensor(total_potential(p, planetes_positions2), device=device)
                    for p in data_val
                ]).unsqueeze(1)

                val_loss = loss_fn(pred_val, targets_val)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch} - Validation Loss: {avg_val_loss:.6f}")
        logs.add_scalar('Loss/validation', avg_val_loss, epoch)

    if epoch % 100 == 0:
        torch.save(model.state_dict(), f'Mes_weights_DIM{dim}_epch_{epoch}.pth')

        # Early stopping
        #if avg_val_loss < best_val_loss:
        #    best_val_loss = avg_val_loss
        #    patience = 0
        #    torch.save(model.state_dict(), f'Mes_weights_DIM{dim}.pth')
        #else:
        #    patience += 1
        #    if patience >= early_stop_patience:
        #        print(f"Early stopping déclenché à l’époque {epoch}")
        #        break
logs.close()
