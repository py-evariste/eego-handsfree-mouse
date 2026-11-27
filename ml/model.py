"""CNN 2D qui lit les spectrogrammes (une image par voie) et a deux sorties : le geste du visage et le regard."""

import torch
import torch.nn as nn


class moveCNN(nn.Module):  # hérite de nn.Module pour utiliser les fonctions de PyTorch
    # le constructeur s'exécute une seule fois, à la création du modèle
    def __init__(self, in_channels=4, n_gestures=3):
        super().__init__()  # initialise nn.Module (sans cela les couches ne sont pas enregistrées)

        # corps commun aux deux sorties : apprend des motifs dans le spectrogramme
        # empile les couches : la donnée les traverse dans l'ordre où elles sont écrites
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),  # cherche des motifs locaux
            nn.BatchNorm2d(16),  # stabilise l'entraînement
            nn.ReLU(),           # ne laisse passer que ce qui est « actif »
            nn.MaxPool2d(2),     # divise la taille par deux
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        # Tête 1 : geste du visage (scores des classes : repos, dents, sourcils)
        self.gesture_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, n_gestures))
        # Tête 2 : regard (x, y), chacun dans [-1, 1] grâce au Tanh
        self.gaze_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 2), nn.Tanh())

    def forward(self, x):
        z = self.features(x).flatten(1)          # (lot, 64)
        return self.gesture_head(z), self.gaze_head(z)
