"""
Test rapide de la base (sans CNN) : les signaux sont-ils assez CLAIRS pour apprendre ?

    python ml/baseline.py base.npz

Entraîne des modèles très simples (scikit-learn) et les évalue sur des données JAMAIS vues :
  - si la base contient plusieurs enregistrements (sessions / personnes) : on laisse un enregistrement de côté pour le
    test, à tour de rôle (« leave-one-group-out ») ;
  - sinon : les 70 % premiers du temps pour l'entraînement, les 30 % derniers pour le test.

Deux méthodes sont comparées pour reconnaître le GESTE du visage (repouso / dentes / boca / sobrancelha ; regarder
quelque part n'est pas un geste, donc « olhar » compte comme « repouso ») :
  « règle »        : 4 nombres (niveau EOG horizontal et vertical, enveloppe EMG dents et sourcils) -> équivalent des seuils
  « spectrogramme » : l'image complète des 4 voies (ce que verra le CNN)
puis le REGARD (x, y) à partir des niveaux EOG (régression linéaire), sur les fenêtres « olhar » stables.

Lecture : rappel (recall) par classe = part des fenêtres de cette classe correctement reconnues.
  >= 0,90 clair · 0,70-0,90 moyen · < 0,70 confus. Si « règle » est confus pour une classe, le CNN n'y arrivera pas non plus
  avec ces signaux : il faut améliorer les électrodes / le montage, pas le modèle.
"""

import sys

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


def decoupages(grupo, t):
    """Liste de (indices d'entraînement, indices de test)."""
    grupos = np.unique(grupo)
    if len(grupos) >= 2:
        return list(LeaveOneGroupOut().split(np.zeros(len(grupo)), groups=grupo)), "leave-one-group-out"
    ordre = np.argsort(t)
    cut = int(0.7 * len(ordre))
    gap = int(0.02 * len(ordre))                       # petit trou pour éviter les fenêtres qui se chevauchent
    return [(ordre[:cut], ordre[cut + gap:])], "70 % premiers / 30 % derniers (un seul enregistrement : moins fiable)"


def avaliar(modelo, X, y, splits):
    ver, prev = [], []
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            continue
        modelo.fit(X[tr], y[tr])
        ver.append(y[te]); prev.append(modelo.predict(X[te]))
    return np.concatenate(ver), np.concatenate(prev)


def relatorio(titulo, ver, prev, classes):
    labs = list(range(len(classes)))
    cm = confusion_matrix(ver, prev, labels=labs)
    print(f"\n--- {titulo} ---")
    rec = []
    for i, c in enumerate(classes):
        n = cm[i].sum()
        if n == 0:
            continue
        r = cm[i, i] / n
        rec.append(r)
        nivel = "clair" if r >= 0.9 else "moyen" if r >= 0.7 else "CONFUS"
        print(f"  {c:12s} rappel {r:5.2f}  ({n:5d} fenêtres de test)  {nivel}")
    print(f"  précision équilibrée : {np.mean(rec):.2f}")
    print("  matrice de confusion (lignes = vrai, colonnes = prédit) :")
    print("  " + " " * 12 + "".join(f"{c[:6]:>8s}" for c in classes))
    for i, c in enumerate(classes):
        print(f"  {c:12s}" + "".join(f"{v:8d}" for v in cm[i]))
    return float(np.mean(rec))


def main():
    caminho = sys.argv[1] if len(sys.argv) > 1 else "base.npz"
    z = np.load(caminho, allow_pickle=True)
    classes = [str(c) for c in z["gestos"]]
    y, grupo, t = z["gesto"], z["grupo"], z["t"]
    print(f"{caminho} : {len(y)} fenêtres, {len(np.unique(grupo))} enregistrement(s), classes {classes}")
    splits, desc = decoupages(grupo, t)
    print(f"Évaluation : {desc}")

    # 1) règle : niveaux EOG + log des enveloppes EMG
    Xr = np.column_stack([z["niv"], np.log10(z["env"] + 1e-3)])
    mr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    a = relatorio("geste avec « règle » (4 nombres)", *avaliar(mr, Xr, y, splits), classes)

    # 2) spectrogramme complet
    Xs = z["X"].reshape(len(y), -1)
    ms = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.05, class_weight="balanced"))
    b = relatorio("geste avec « spectrogramme » (image des 4 voies)", *avaliar(ms, Xs, y, splits), classes)

    # 3) regard
    m = z["olhar_mask"] & z["estavel"]
    print("\n--- regard (x, y) à partir des niveaux EOG, fenêtres « olhar » stables ---")
    if m.sum() > 50 and len(np.unique(grupo[m])) >= 1:
        Xg, Yg, gg, tg = z["niv"][m], z["olhar"][m], grupo[m], t[m]
        sp, _ = decoupages(gg, tg)
        ver, prev = [], []
        for tr, te in sp:
            r = Ridge(alpha=1.0).fit(Xg[tr], Yg[tr])
            ver.append(Yg[te]); prev.append(r.predict(Xg[te]))
        ver, prev = np.concatenate(ver), np.concatenate(prev)
        for k, nome in enumerate(["horizontal", "vertical"]):
            r2 = r2_score(ver[:, k], prev[:, k])
            cor = np.corrcoef(ver[:, k], prev[:, k])[0, 1]
            nivel = "clair" if r2 >= 0.6 else "moyen" if r2 >= 0.3 else "CONFUS"
            print(f"  {nome:11s} R² {r2:5.2f}   corrélation {cor:5.2f}   ({len(ver)} fenêtres)  {nivel}")
    else:
        print("  pas assez de fenêtres « olhar » stables")

    print("\nConclusion rapide :")
    print(f"  précision équilibrée règle = {a:.2f} ; spectrogramme = {b:.2f}.")
    print("  Le CNN peut battre la règle seulement si les signaux contiennent plus d'information que les 4 nombres ;")
    print("  si les deux sont mauvais pour une classe, le problème vient des signaux (électrodes), pas du modèle.")


if __name__ == "__main__":
    main()
