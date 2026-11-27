"""Test de bout en bout avec des données FACTICES. À lancer dans le dossier ml/ :  python test_ml.py
1) vérifie les formes, 2) entraîne quelques époques et montre la perte qui baisse et la précision qui monte.
Ce test ne prouve rien sur de vraies données : il vérifie seulement que le code fonctionne."""
import numpy as np
import torch
import torch.nn as nn

from features import para_espectrograma
from model import moveCNN

rng = np.random.default_rng(0)
torch.manual_seed(0)


def janela_falsa(classe):
    t = np.arange(250) / 500
    x = rng.normal(0, 1, (250, 4))
    if classe == 1:
        x[:, 2] += 5 * np.sin(2 * np.pi * 80 * t)    # "dents" : énergie vers 80 Hz sur la voie 2
    if classe == 2:
        x[:, 3] += 5 * np.sin(2 * np.pi * 30 * t)    # « sourcils » : énergie vers 30 Hz sur la voie 3
    return x


N = 90
y = np.array([i % 3 for i in range(N)])
X = np.stack([para_espectrograma(janela_falsa(c)) for c in y])     # (N, 4, 17, 12)
X = (X - X.mean()) / X.std()
print("forme des données :", X.shape)

X = torch.tensor(X, dtype=torch.float32)
yt = torch.tensor(y)
gaze = torch.tensor(rng.uniform(-1, 1, (N, 2)), dtype=torch.float32)   # étiquettes de regard aléatoires (uniquement pour tester le code)

modelo = moveCNN()
g, o = modelo(X[:8])
print("sorties :", tuple(g.shape), tuple(o.shape), "(attendu : (8, 3) et (8, 2))")

opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()

for ep in range(40):
    modelo.train()
    perm = torch.randperm(N)
    total = 0.0
    for i in range(0, N, 16):
        idx = perm[i:i + 16]
        if len(idx) < 2:          # la BatchNorm exige au moins 2 exemples par lot
            continue
        g, o = modelo(X[idx])
        loss = ce(g, yt[idx]) + 0.5 * mse(o, gaze[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    if ep % 10 == 9:
        modelo.eval()
        with torch.no_grad():
            g, _ = modelo(X)
            acc = (g.argmax(1) == yt).float().mean().item()
        print(f"époque {ep + 1:2d}  perte {total:.3f}  précision sur les données d'entraînement {acc:.2f}")
