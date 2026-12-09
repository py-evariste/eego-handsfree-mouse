"""Choisir la fréquence du passe-haut de l'EOG sur VOS enregistrements (avant d'entraîner les réseaux).

    python ml/choisir_passe_haut.py dados/*.npz
    python ml/choisir_passe_haut.py dados/*.npz --frequences 0.05 0.02 0.01 0.005

Le passe-haut enlève la dérive de l'EOG, mais il fait aussi retomber vers 0 un regard tenu (constante de temps 1 / (2·pi·fc) :
3,2 s à 0,05 Hz, 8 s à 0,02 Hz, 16 s à 0,01 Hz), et au retour au centre le signal « dépasse » du côté opposé. Trop haut : les
étiquettes de direction deviennent fausses ; trop bas : la dérive reste. Le bon compromis dépend de la dérive réelle de l'Enobio,
qu'on ne connaît que par les données. Ce script reconstruit la base pour chaque fréquence et affiche, pour chacune :
  - direction (règle) : précision équilibrée des 5 directions avec une régression logistique sur le niveau de l'EOG, testée sur un
    enregistrement jamais vu (ou par blocs de phases s'il n'y en a qu'un), après normalisation par le repos de calibration ;
  - repos h / v : écart-type du niveau de l'EOG pendant les repos (dérive restante, en µV) ;
  - maintien : niveau à la fin d'un regard tenu / niveau au début (1 = pas de retombée).
Prendre la fréquence qui donne la meilleure « direction », puis la passer à montar_base.py --passa-alta.
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import montar_base  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


def etiquette_direction(b, seuil=0.35):
    """Même règle que le notebook : centro / esquerda / direita / cima / baixo, -1 = fenêtre non utilisée."""
    g = b["olhar"]
    ax, ay = np.abs(g[:, 0]), np.abs(g[:, 1])
    d = np.where(ax >= ay, np.where(g[:, 0] < 0, 1, 2), np.where(g[:, 1] > 0, 3, 4))
    d = np.where(np.maximum(ax, ay) < seuil, 0, d)
    L = np.full(len(d), -1)
    gm = b["olhar_mask"].astype(bool) & b["estavel"].astype(bool)
    L[gm] = d[gm]
    L[(b["gesto"] == 0) & ~b["olhar_mask"].astype(bool)] = 0
    return L


def evaluer(parts):
    niv, L, grp, fase, ret, rep_sd = [], [], [], [], [], []
    for p in parts:
        p["gesto"] = np.array([0, 0, 1, 2, 3])[p["y"]]
        l = etiquette_direction(p)
        ref = p["calib"] if p["calib"].sum() >= 10 else (l == 0)
        n = p["niv"] - np.median(p["niv"][ref], axis=0)            # normalisation par le repos de calibration
        niv.append(n); L.append(l); grp.append(p["grupo"]); fase.append(p["fase"])
        rep_sd.append(n[(p["y"] == 0)].std(axis=0))
        # retombée d'un regard tenu : niveau horizontal de la dernière fenêtre / de la première, par phase et par maintien
        for f in np.unique(p["fase"]):
            m = (p["fase"] == f) & (np.abs(p["olhar"][:, 0]) > 0.5) & p["estavel"].astype(bool)
            idx = np.where(m)[0]
            if len(idx) < 8:
                continue
            blocs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            for bl in blocs:
                if len(bl) >= 8 and abs(n[bl[0], 0]) > 5:
                    ret.append(n[bl[-1], 0] / n[bl[0], 0])
    niv, L, grp, fase = map(np.concatenate, (niv, L, grp, fase))
    u = L >= 0
    if len(np.unique(grp)) >= 2:
        plis = [(grp != g, grp == g) for g in np.unique(grp)]
    else:
        k = fase % 4
        plis = [(k != i, k == i) for i in range(4)]
    acc = []
    for tr, te in plis:
        tr, te = tr & u, te & u
        if len(np.unique(L[tr])) < 2 or not te.any():
            continue
        p = LogisticRegression(max_iter=2000, class_weight="balanced").fit(niv[tr], L[tr]).predict(niv[te])
        acc.append(np.nanmean([np.mean(p[L[te] == c] == c) if (L[te] == c).any() else np.nan for c in range(5)]))
    return np.mean(acc), np.mean(rep_sd, axis=0), (np.median(ret) if ret else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquivos", nargs="+")
    ap.add_argument("--frequences", type=float, nargs="+", default=[0.05, 0.03, 0.02, 0.01, 0.005])
    args = ap.parse_args()
    arquivos = sorted({f for p in args.arquivos for f in (glob.glob(p) or [p])})
    print(f"{len(arquivos)} enregistrement(s)\n")
    print(f"{'passe-haut':>10s} {'tau (s)':>8s} {'direction (règle)':>18s} {'repos h':>8s} {'repos v':>8s} {'maintien':>9s}")
    for fc in args.frequences:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            parts = [montar_base.processar(f, 0.5, 0.1, 0.25, False, 0.1, fc) for f in arquivos]
        parts = [p for p in parts if len(p["y"])]
        acc, sd, ret = evaluer(parts)
        print(f"{fc:10.3f} {1 / (2 * np.pi * fc):8.1f} {acc:18.2f} {sd[0]:8.1f} {sd[1]:8.1f} {ret:9.2f}")
    print("\nPrendre la ligne avec la meilleure « direction » ; à égalité, la fréquence la plus basse (le regard tenu retombe moins).")


if __name__ == "__main__":
    main()
