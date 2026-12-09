"""Chaîne temps réel pour utiliser un réseau entraîné (sans PyTorch : testable partout).

JanelaTempoReal : reproduit EXACTEMENT, en continu, ce que montar_base.py a fait pour fabriquer la base d'entraînement
    (mêmes dérivations, même dsp.RealtimeProcessor avec le même passe-haut EOG, mêmes fenêtres de 250 échantillons, même
    spectrogramme, même normalisation). Si le prétraitement diffère de l'entraînement, le réseau reçoit des données qu'il n'a
    jamais vues : c'est la première cause d'un modèle « qui marche dans le notebook mais pas en vrai ».
ControleIA : transforme les sorties du réseau (probabilités des gestes + probabilités de DIRECTION du regard) en actions de souris :
    le curseur avance par petits pas dans la direction prédite (gauche / droite / haut / bas), et s'arrête au centre.
"""

import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalisation import stats_repos, normaliser  # noqa: E402
try:                                      # ControleIA n'en a pas besoin : le notebook peut l'importer sans dsp.py / config.py
    from features import para_espectrograma  # noqa: E402
    from dsp import RealtimeProcessor        # noqa: E402
except ImportError:
    para_espectrograma = RealtimeProcessor = None


def appliquer_echelle(a, p):
    """Même normalisation robuste que le notebook (apply_scale) : (a - médiane) / échelle, limitée à ±8."""
    med, ech = np.asarray(p[0], dtype=float), np.asarray(p[1], dtype=float)
    return np.clip((a - med) / ech, -8, 8).astype(np.float32)


class JanelaTempoReal:
    def __init__(self, eog_hp, px, ps, pn, rate=500, n=250, norm_repos=False):
        self.n = n
        self.px, self.ps, self.pn = px, ps, pn
        self.norm_repos = norm_repos      # le modèle a été entraîné avec la normalisation par repos (normalisation.py)
        self.st = None                    # niveaux de repos de CETTE session (calculés par finir_repos)
        self._repos = []                  # fenêtres brutes mises de côté pendant la calibration du repos
        self.proc = RealtimeProcessor(rate, eog_highpass=eog_hp)
        self.raw = deque(maxlen=n)      # signaux dérivés bruts (heog, veog, jaw, brow), pour le spectrogramme
        self.y = deque(maxlen=n)        # sortie de RealtimeProcessor : [EOG h, EOG v (passe-haut), enveloppe dents, enveloppe sourcils]

    def pousser(self, bloc):
        bloc = np.asarray(bloc, dtype=float)
        if bloc.size == 0:
            return
        y = self.proc.process(bloc)
        self.raw.extend(bloc)
        self.y.extend(y)

    def pret(self):
        return len(self.raw) >= self.n

    def brutes(self):
        """Fenêtre actuelle, avant normalisation : X (4,17,12), seq (250,4), niv (2)."""
        y = np.asarray(self.y)
        return (para_espectrograma(np.asarray(self.raw)).astype(np.float32),
                y.astype(np.float32),
                y[:, :2].mean(axis=0).astype(np.float32))

    def garder_repos(self):
        """À appeler (toutes les 0,1 s) pendant les secondes de repos du début, regard au centre, sans geste."""
        self._repos.append(self.brutes())

    def finir_repos(self):
        """Calcule les niveaux de repos de la session à partir des fenêtres gardées (même calcul que normalisation.normaliser_base)."""
        X = np.stack([a for a, _, _ in self._repos])
        ENV = np.stack([b[:, 2:4].mean(axis=0) for _, b, _ in self._repos])
        NIV = np.stack([c for _, _, c in self._repos])
        self.st = stats_repos(X, ENV, NIV)
        return len(self._repos)

    def entrees(self):
        """Entrées du réseau, normalisées avec les paramètres de l'entraînement : (1,4,17,12), (1,250,4), (1,2)."""
        X, seq, niv = self.brutes()
        if self.norm_repos:
            if self.st is None:
                raise RuntimeError("calibration du repos non faite (garder_repos / finir_repos)")
            Xn, Sn, _, Nn = normaliser(X[None], seq[None], seq[:, 2:4].mean(axis=0)[None], niv[None], self.st)
            X, seq, niv = Xn[0], Sn[0], Nn[0]
        x = appliquer_echelle(X[None], self.px)
        s = appliquer_echelle(seq[None], self.ps) if self.ps is not None else np.zeros((1, self.n, 4), np.float32)
        n = appliquer_echelle(niv[None], self.pn)
        return x, s, n


class ControleIA:
    """Actions de souris à partir des prédictions du réseau.

    Direction : les probabilités de direction (centro / esquerda / direita / cima / baixo) sont lissées ; si une direction autre que
                « centro » dépasse le seuil, le curseur avance dans cette direction à vitesse constante (petits pas), et s'arrête
                dès que « centro » redevient la plus probable.
    Gestes : un geste doit être prédit avec une probabilité >= seuil sur n_confirm prédictions de suite pour déclencher une
             action : dents = clic gauche, sourcils = clic droit, boca = pause / reprise. Ensuite, période réfractaire.
             Si le modèle n'a PAS de classe « boca » (elle est mal reconnue avec le montage 5pads), la pause se fait comme dans le
             contrôleur à règles : serrer les dents LONGTEMPS (>= appui_long s) = pause / reprise ; serrage court = clic gauche,
             envoyé au relâchement (on ne sait qu'à ce moment-là si le serrage était court ou long).
    """

    # s : serrage des dents plus long = pause / reprise (mode sans « boca »). 2 s et non 1 s : dans gravar_sync.py un « dentes » dure
    # 1,5 s ; avec 1 s, le rejeu hors ligne (ml/rejouer_session.py) transformait les 12 clics sur 12 en PAUSES.
    APPUI_LONG = 2.0
    VECTEURS = {"esquerda": (-1.0, 0.0), "direita": (1.0, 0.0), "cima": (0.0, -1.0), "baixo": (0.0, 1.0)}   # écran : y vers le bas

    def __init__(self, nomes, dirs, vitesse=150.0, seuil_dir=0.6, suavizacao=0.5, seuil=0.8, n_confirm=2,
                 refratario=0.8, congelar=0.5, so_olhar=False, so_gestos=False, appui_long=None):
        self.nomes = list(nomes)
        self.pause_longue = "boca" not in self.nomes and "dentes" in self.nomes    # pause = serrage long des dents
        self.appui_long = self.APPUI_LONG if appui_long is None else appui_long
        self.dentes_t0 = None           # début d'un serrage de dents confirmé (mode pause_longue), None = pas de serrage
        self.dentes_long = False        # ce serrage a déjà déclenché la pause
        self.dirs = list(dirs)
        self.vitesse, self.seuil_dir, self.suav = vitesse, seuil_dir, suavizacao
        self.seuil, self.n_confirm, self.refrat, self.congelar = seuil, n_confirm, refratario, congelar
        self.so_olhar, self.so_gestos = so_olhar, so_gestos
        self.pd = np.zeros(len(self.dirs))
        self.pd[0] = 1.0                # on part de « centro »
        self.dir_atual = "centro"
        self.probs = np.zeros(len(self.nomes))
        self.serie, self.serie_classe = 0, -1     # nombre de prédictions consécutives du même geste
        self.t = 0.0
        self.bloque_jusqua = 0.0        # pas de déclenchement avant cet instant
        self.fige_jusqua = 0.0          # curseur figé (artefact EOG pendant un geste)
        self.paused = False
        self.reste = np.zeros(2)        # fractions de pixel non encore envoyées

    def passo(self, dt, pred=None):
        """dt : temps écoulé depuis l'appel précédent (s) ; pred : (probs geste, probs direction) si le réseau vient de prédire.
        Renvoie une liste d'actions : ("move", dx, dy), ("click", "left"|"right"), ("pause", bool)."""
        self.t += dt
        acoes = []
        if pred is not None:
            probs, pdir = pred
            self.probs = np.asarray(probs, float)
            self.pd = (1 - self.suav) * self.pd + self.suav * np.asarray(pdir, float)
            c = int(self.pd.argmax())
            self.dir_atual = self.dirs[c] if (c != 0 and self.pd[c] >= self.seuil_dir) else "centro"
            geste = self.probs.copy()
            geste[0] = 0.0                                  # la classe 0 est le repos
            c = int(geste.argmax())
            if geste[c] >= 0.5:
                self.fige_jusqua = max(self.fige_jusqua, self.t + 0.3)      # le geste perturbe l'EOG : on fige le curseur
            if geste[c] >= self.seuil:                      # même geste prédit plusieurs fois de suite = confirmé
                self.serie = self.serie + 1 if c == self.serie_classe else 1
                self.serie_classe = c
            else:
                self.serie, self.serie_classe = 0, -1
            if self.pause_longue and not self.so_olhar:
                acoes += self._dentes_longues(c)
            if not self.so_olhar and self.serie >= self.n_confirm and self.t >= self.bloque_jusqua \
                    and not (self.pause_longue and self.nomes[c] == "dentes"):
                nome = self.nomes[c]
                self.bloque_jusqua = self.t + self.refrat
                self.fige_jusqua = self.t + self.congelar
                self.serie, self.serie_classe = 0, -1
                if nome == "boca":
                    self.paused = not self.paused
                    acoes.append(("pause", self.paused))
                elif not self.paused and nome == "dentes":
                    acoes.append(("click", "left"))
                elif not self.paused and nome == "sobrancelha":
                    acoes.append(("click", "right"))
        if self.dentes_t0 is not None:
            self.fige_jusqua = max(self.fige_jusqua, self.t + 0.3)        # curseur figé pendant tout le serrage
        if not self.paused and not self.so_gestos and self.t >= self.fige_jusqua and self.dir_atual in self.VECTEURS:
            vx, vy = self.VECTEURS[self.dir_atual]
            d = np.array([vx, vy]) * self.vitesse * dt + self.reste
            pix = np.trunc(d)
            self.reste = d - pix
            if pix.any():
                acoes.append(("move", int(pix[0]), int(pix[1])))
        return acoes

    def _dentes_longues(self, c):
        """Mode sans « boca » : serrage court des dents = clic gauche (au relâchement), serrage long = pause / reprise."""
        acoes = []
        tenu = self.serie_classe == c and self.nomes[c] == "dentes" and self.serie >= 1 and self.probs[c] >= self.seuil
        if self.dentes_t0 is None:
            if tenu and self.serie >= self.n_confirm and self.t >= self.bloque_jusqua:
                self.dentes_t0, self.dentes_long = self.t, False
            return acoes
        if tenu:
            if not self.dentes_long and self.t - self.dentes_t0 >= self.appui_long:
                self.dentes_long = True
                self.paused = not self.paused
                acoes.append(("pause", self.paused))
            return acoes
        # relâchement
        if not self.dentes_long and not self.paused:
            acoes.append(("click", "left"))
        self.dentes_t0 = None
        self.bloque_jusqua = self.t + self.refrat
        self.fige_jusqua = self.t + self.congelar
        self.serie, self.serie_classe = 0, -1
        return acoes
