"""Rejoue HORS LIGNE un enregistrement (gravar_sync.py ou ml/sessao_sintetica.py) à travers la chaîne temps réel de mouse_ia.py.

    python ml/rejouer_session.py --modelo modelo_CNN_LSTM.pt dados_sim/sim_s5.npz
    python ml/rejouer_session.py --modelo modelo_LSTM.pt dados/ana_s3_*.npz --so-olhar

Pourquoi : le notebook évalue des fenêtres déjà découpées par montar_base.py. Ici on refait ce que mouse_ia.py fait en direct,
morceau par morceau (blocs de 50 échantillons = 0,1 s) : dérivations, dsp.RealtimeProcessor démarré à froid, calibration du repos
sur les premières secondes, JanelaTempoReal, réseau PyTorch, softmax, ControleIA. Seuls changent la source (le fichier au lieu
de l'Enobio) et la souris (les actions sont comptées au lieu d'être envoyées). Si les deux évaluations divergent, le
prétraitement temps réel ne correspond pas à celui de l'entraînement.

Mesures (le scénario de l'enregistrement sert de vérité) :
  - gestes détectés : part des répétitions (dentes / sobrancelha / boca) qui ont produit la BONNE action pendant la phase ou
    dans les 1,5 s qui suivent (le clic des dents part au relâchement) ; les pauses déclenchées pendant un geste sont comptées à part ;
  - faux clics / min : actions (clic ou pause) pendant le repos ou le suivi du point, hors de ces 1,5 s ;
  - curseur : pendant que le point est immobile au bord (mode « direcoes »), part des pas de curseur dans la bonne direction ;
    pendant le repos et quand le point est au centre, part du temps où le curseur bouge (il devrait rester immobile).
Pas besoin de Windows : aucune souris n'est déplacée. Nécessite PyTorch.
"""

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from tempo_real import JanelaTempoReal, ControleIA     # noqa: E402
from montar_base import derivar                        # noqa: E402

CLIC = {"dentes": "left", "sobrancelha": "right"}
MARGE = 1.5          # s après la fin d'un geste pendant lesquelles son action est encore acceptée
SEUIL_BORD = 0.5     # |x| ou |y| de la cible au-delà duquel on attend un mouvement du curseur


def charger(chemin):
    import torch
    import modelos
    try:
        p = torch.load(chemin, map_location="cpu", weights_only=True)
    except TypeError:
        p = torch.load(chemin, map_location="cpu")
    m = modelos.construire(p["arch"], p["n_classes"], p["use_niv"])
    m.load_state_dict(p["etat"])
    m.eval()
    return torch, m, p


def direction_attendue(x, y):
    """Cible (x, y dans [-1, 1], y > 0 = haut) -> vecteur écran attendu (y vers le bas), ou None (centre / entre deux)."""
    if max(abs(x), abs(y)) < SEUIL_BORD:
        return np.zeros(2)
    if abs(x) >= abs(y):
        return np.array([np.sign(x), 0.0])
    return np.array([0.0, -np.sign(y)])


def rejouer(chemin, torch, modele, p, args):
    z = np.load(chemin, allow_pickle=True)
    rate = float(z["rate"])
    et = z["eeg_t"]
    deriv = derivar(z["eeg"].astype(float))
    fn, f0, f1 = [str(s) for s in z["fase_nomes"]], z["fase_t0"], z["fase_t1"]
    fm = [str(s) for s in z["fase_modos"]] if "fase_modos" in z.files else [""] * len(fn)
    at, ax, ay = z["alvo_t"], z["alvo_x"], z["alvo_y"]

    arr = lambda v: None if v is None else [np.array(a) for a in v]
    jan = JanelaTempoReal(p["eog_hp"], arr(p["px"]), arr(p["ps"]), arr(p["pn"]), rate=rate, n=p["janela"],
                          norm_repos=p.get("norm_repos", False))
    ctl = ControleIA(p["nomes"], p["dirs"], vitesse=args.vitesse, seuil_dir=args.seuil_dir, seuil=args.seuil,
                     n_confirm=args.confirmer, suavizacao=args.lissage, so_olhar=args.so_olhar, so_gestos=args.so_gestos,
                     appui_long=args.appui_long)

    def predire():
        x, s, n = jan.entrees()
        with torch.no_grad():
            lg, gz = modele(torch.from_numpy(x), torch.from_numpy(s), torch.from_numpy(n))
        return torch.softmax(lg, 1)[0].numpy(), torch.softmax(gz, 1)[0].numpy()

    def phase(t):
        k = np.searchsorted(f0, t, side="right") - 1
        return k if 0 <= k < len(fn) and t < f1[k] else -1

    bloc = int(round(0.1 * rate))
    t_cal = et[0] + args.repos
    actions = []                                    # (t, action)
    bon = mauvais = n_bord = bouge_centre = n_centre = 0
    t_pause = 0.0
    for i0 in range(0, len(et) - bloc + 1, bloc):
        t = et[i0 + bloc - 1]
        jan.pousser(deriv[i0:i0 + bloc])
        if not jan.pret():
            continue
        if jan.norm_repos and jan.st is None:                    # calibration du repos, comme mouse_ia.py
            if t < t_cal:
                if t - et[0] > 1.5:
                    jan.garder_repos()
                continue
            if jan.finir_repos() < 10:
                raise SystemExit("calibration du repos trop courte : augmenter --repos")
        acts = ctl.passo(0.1, predire())
        mv = np.zeros(2)
        for a in acts:
            if a[0] == "move":
                mv += a[1:]
            else:
                actions.append((t, a))
        t_pause += 0.1 * ctl.paused
        k = phase(t)
        if k < 0:
            continue
        if fn[k] == "olhar" and fm[k] == "direcoes":
            j = np.searchsorted(at, t - 0.25)                     # l'œil suit le point avec ~0,25 s de retard
            j = min(j, len(at) - 1)
            v = direction_attendue(ax[j], ay[j])
            stable = abs(at[min(j, len(at) - 1)] - at[max(j - 30, 0)]) < 1 and \
                np.ptp(ax[max(j - 30, 0):j + 1]) < 0.05 and np.ptp(ay[max(j - 30, 0):j + 1]) < 0.05  # immobile depuis 0,5 s
            if not stable:
                continue
            if v.any():
                n_bord += 1
                if mv.any():
                    bon += (mv @ v) > 0
                    mauvais += (mv @ v) <= 0
            else:
                n_centre += 1
                bouge_centre += bool(mv.any())
        elif fn[k] == "repouso" and t > t_cal and t - f0[k] > 0.8:
            n_centre += 1
            bouge_centre += bool(mv.any())

    # ---- gestes : chaque répétition a-t-elle produit la bonne action ?
    reps = {}
    utilisees = set()
    for k, n in enumerate(fn):
        if n not in ("dentes", "sobrancelha", "boca") or f0[k] < t_cal or (n == "boca" and "boca" not in p["nomes"]):
            continue
        r = reps.setdefault(n, {"n": 0, "ok": 0, "pause": 0})
        r["n"] += 1
        dans = [(i, a) for i, (t, a) in enumerate(actions) if f0[k] <= t < f1[k] + MARGE and i not in utilisees]
        ok = [i for i, a in dans if (a[0] == "click" and CLIC.get(n) == a[1]) or (a[0] == "pause" and n == "boca")]
        if ok:
            r["ok"] += 1
        if any(a[0] == "pause" for _, a in dans) and n != "boca":
            r["pause"] += 1
        utilisees.update(i for i, _ in dans)
    libre = 0.0
    for k, n in enumerate(fn):
        if n in ("repouso", "olhar"):
            a, b = max(f0[k], t_cal), f1[k]
            if k > 0 and fn[k - 1] in reps:
                a = max(a, f1[k - 1] + MARGE)
            libre += max(0.0, b - a)
    faux = [a for i, (t, a) in enumerate(actions) if i not in utilisees and t >= t_cal]
    return {"fichier": os.path.basename(chemin), "faux_min": len(faux) / max(libre / 60, 1e-9), "faux": len(faux),
            "reps": reps, "bon": bon / max(n_bord, 1), "mauvais": mauvais / max(n_bord, 1),
            "bouge_centre": bouge_centre / max(n_centre, 1), "pause_s": t_pause, "duree": et[-1] - et[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquivos", nargs="+")
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--repos", type=float, default=7.5,
                    help="secondes de calibration du repos au début (le 1er repos de gravar_sync dure 8 s ; mouse_ia.py : 10 s)")
    ap.add_argument("--so-gestos", action="store_true")
    ap.add_argument("--so-olhar", action="store_true")
    ap.add_argument("--vitesse", type=float, default=150.0)
    ap.add_argument("--seuil-dir", type=float, default=0.6)
    ap.add_argument("--seuil", type=float, default=0.8)
    ap.add_argument("--confirmer", type=int, default=2)
    ap.add_argument("--lissage", type=float, default=0.5)
    ap.add_argument("--appui-long", type=float, default=ControleIA.APPUI_LONG)
    args = ap.parse_args()

    torch, modele, p = charger(args.modelo)
    print(f"Modèle {p['arch']} | gestes {p['nomes']} | passe-haut EOG {p['eog_hp']} Hz | norm. repos {p.get('norm_repos')}")
    arquivos = sorted({f for a in args.arquivos for f in (glob.glob(a) or [a])})
    for f in arquivos:
        r = rejouer(f, torch, modele, p, args)
        print(f"\n== {r['fichier']}  ({r['duree']:.0f} s, dont {r['pause_s']:.0f} s en pause)")
        for g, v in r["reps"].items():
            extra = f", {v['pause']} ont déclenché une PAUSE" if v["pause"] else ""
            print(f"  {g:12s} détectés {v['ok']:2d}/{v['n']:2d}{extra}")
        print(f"  faux clics/pauses : {r['faux']} ({r['faux_min']:.1f} / min)")
        print(f"  curseur, point au bord : bonne direction {r['bon']:.2f} | mauvaise {r['mauvais']:.2f} (reste : immobile)")
        print(f"  curseur, regard au centre / repos : bouge {r['bouge_centre']:.2f} du temps (idéal 0)")


if __name__ == "__main__":
    main()
