import streamlit as st
import torch
from load_model import PlanetsModel

import plotly.graph_objects as go
import numpy as np


# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Charger le modèle 10D
dim = 10
model = PlanetsModel(dim).to(device)
model.load_state_dict(torch.load(
    "C:/Users/lekyo/OneDrive/Documents/ESIR3/RD_Nintendo_Deeplanet&AmazeMe_Louis/REC2223/nerd-exercises-REC2223/source/DeepPlanet/Mes_weights/Mes_weights_DIM10.pth", map_location=device))
model.eval()

#Affichage du systeme solaire
st.subheader("Visualisation du système solaire (orbites simplifiées)")

planets_orbits = {
    "Mercure": 0.39,
    "Vénus": 0.72,
    "Terre": 1.0,
    "Mars": 1.52,
    "Jupiter": 5.2,
    "Saturne": 9.58,
    "Uranus": 19.2,
    "Neptune": 30.05,
}

fig = go.Figure()

#tracer les orbitres
for planet, radius in planets_orbits.items():
    theta = np.linspace(0, 2 * np.pi, 200)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=planet))

#soleil
fig.add_trace(go.Scatter(
    x=[0], y=[0],
    mode="markers",
    marker=dict(size=15, color="yellow"),
    name="Soleil"
))

#recuperation du point 10D
st.title("Simulation de champ gravitationnel - 10D")

# Choix de l'input : aléatoire ou manuel
mode_input = st.radio("Mode d'entrée", ["Aléatoire", "Manuel"])

point = None

if mode_input == "Aléatoire":
    point = torch.rand((1, dim), dtype=torch.float32).to(device)
    #save_input = point
    st.write("Point généré aléatoirement :", point.cpu().numpy())
else:
    input_str = st.text_input(
        f"Entrez {dim} coordonnées séparées par des virgules",
        ",".join(["0.5"]*dim)
    )
    try:
        coords = [float(c.strip()) for c in input_str.split(",")]
        if len(coords) != dim:
            st.error(f"Veuillez entrer exactement {dim} valeurs !")
        else:
            point = torch.tensor([coords], dtype=torch.float32).to(device)
            #save_input = point
    except:
        st.error("Format incorrect, utilisez des nombres séparés par des virgules.")
        point = None


from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
batch_train = torch.rand((10000, dim), device=device)
train_set = TensorDataset(batch_train)
#train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

X_train = train_set.tensors[0].cpu().numpy()
print(X_train.shape)
#pca = PCA(n_components=2)
#pca.fit(X_train)

# Prédiction
if point is not None:
    with torch.no_grad():
        prediction = model(point).item()
    st.write(f"Potentiel prédit pour ce point : **{prediction:.4f}**")

    #recuperation des coordonnees depuis le tensor
    #coords = point.cpu().numpy().flatten().tolist()
    #x_input, y_input = coords[0], coords[1] #projection

    #PCA pour faire la projection
    point_np = point.cpu().numpy()
    pca = PCA(n_components=2)
    pca.fit(X_train)
    point2D = pca.transform(point_np)
    x_input2D, y_input2D = point2D[0]

    #calcul du potentiel
    #potentiel = model(torch.tensor(point2D[0]).float().unsqueeze(0).to(device)).item()

    st.write(f"Projection sur le plan 2D : ({x_input2D:.3f}, {y_input2D:.3f})")
    #st.write(f"Potentiel recalculé : {potentiel:.4f}")


    #Ajouter les points
    fig.add_trace(go.Scatter(
        x = [x_input2D], y = [y_input2D],
        mode = "markers+text",
        marker = dict(size=12, color="red"),
        text = [f"Potentiel: {prediction:.3f}"],
        textposition="top center",
        name = "Point utilisateur"
    ))

#coords = [float(p) for p in input_str.split(",")]
#x_input, y_input = coords[0], coords[1] #projection sur le plan 2D
#potentiel = PlanetsModel(torch.tensor(coords).float()).item()





fig.update_layout(
    width=700, height=700,
    title="Système solaire simplifié",
    xaxis=dict(scaleanchor="y", scaleratio=1, visible=False),
    yaxis=dict(visible=False),
    plot_bgcolor="black",
    paper_bgcolor="black",
    font=dict(color="white")
)

st.plotly_chart(fig)

