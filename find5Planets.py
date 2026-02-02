import numpy as np
from sklearn.cluster import KMeans
import torch
import torch.nn as nn
from utils import PlanetsModel

nb_dimension = [2, 10, 20]
dim = nb_dimension[0]

device = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Programme exécuté sur {device}")

model = PlanetsModel(dim)
model.load_state_dict(torch.load(f"C:/Users/lekyo/OneDrive/Documents/ESIR3/RD_Nintendo/REC2223/nerd-exercises-REC2223/source/DeepPlanet/weights/weights_DIM{dim}.pth", map_location=device))
model.to(device)


'''Calculons le nombre de paramteres du réseau initial
params = sum(p.numel() for p in model.parameters())
print(f"nombre de parametres du réseau initial est : {params}")
#RESULTAT: 7369729
#Mes params: 1840641
'''




#Je vais faire une descente de gradient pour retrouver les 5 minimas locaux qui sont les
#5 planetes
model.eval() # 


positions = []
save_potent = torch.zeros((1, dim))
#Technique de recherche
for i in range(200):
    point_hyperspace = torch.rand(size=(1, dim), requires_grad=True) #

    #if point_hyperspace == save_potent:
        #on va redonner une autre posi au point si il 
        #a deja ete utilisé pour initialiser une descente precedente
    #    point_hyperspace = torch.rand(size=(1, nb_dimension[0]), requires_grad=True)

    optimizer = torch.optim.Adam([point_hyperspace], lr=0.01)
    print(f"Le point de départ est : {point_hyperspace}")

    for j in range(200):
        print(f"Descente {j} ....................")
        optimizer.zero_grad()
        potential = model(point_hyperspace)
        potential.backward()
        optimizer.step()

        #rester dans [0, 1]
        with torch.no_grad():
            point_hyperspace.clamp(0, 1)
        
    save_potent = point_hyperspace
    positions.append(point_hyperspace.detach().cpu().numpy().flatten())


#on va regrouper les positions en 5 groupes
k_means = KMeans(n_clusters=5).fit(np.array(positions))
planetes = k_means.cluster_centers_


print(f"Les 5 planetes sont : {planetes}")
