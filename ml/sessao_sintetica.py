"""Enregistrement SYNTHÉTIQUE au format de gravar_sync.py, pour tester toute la chaîne sans Enobio ni caméra.

    python ml/sessao_sintetica.py --sessao 1 --saida dados_sim/sim_s1.npz
    python ml/sessao_sintetica.py --sessoes 5 --pasta dados_sim          # 5 sessions différentes d'un coup

Le scénario est EXACTEMENT celui de gravar_sync.py (construire_roteiro / posicao_alvo). Le signal imite ce qu'on a vu sur
l'Enobio en montage 5pads :
  - 8 voies avec une grosse composante continue différente par voie (milliers de µV) et une dérive lente (centaines de µV) ;
  - EOG : l'œil suit le point avec 0,25 s de retard ; heog = voie 0 − voie 1 (≈ ±55 µV au bord de l'écran), veog = voie 2 − voie 3 ;
  - EMG (30–110 Hz) : dents sur les voies 0/1, sourcils sur la voie 2 AVEC de la diaphonie sur 0/1, bouche presque invisible ;
  - secteur 50 Hz, clignements sur la voie verticale ;
  - ce qui change d'une session à l'autre (comme sur les vraies données) : niveau de repos EMG (x1 à x5), gain de l'EOG, secteur.
Ça ne remplace pas de vraies données : ça sert seulement à vérifier que le code tourne et que le prétraitement est cohérent.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gravar_sync import construire_roteiro, posicao_alvo, POS_SACADAS, CAM_FIELDS   # noqa: E402

RATE = 500.0


def gerar(sessao, reps=2, seed=None, nome="sim"):
    rng = np.random.default_rng(1000 + sessao if seed is None else seed)
    roteiro = construire_roteiro(reps)
    # ---- scénario -> phases et position du point (60 images/s, comme l'écran)
    f_nomes, f_modos, f_t0, f_t1 = [], [], [], []
    alvo_t, alvo_x, alvo_y = [], [], []
    t0 = 100.0                                                    # horloge LSL arbitraire
    t = t0
    for nome_f, dur, modo in roteiro:
        perm = rng.permutation(len(POS_SACADAS))
        for tr in np.arange(0, dur, 1 / 60):
            fx, fy = posicao_alvo(nome_f, modo, tr, perm)
            alvo_t.append(t + tr); alvo_x.append(2 * fx - 1); alvo_y.append(1 - 2 * fy)
        f_nomes.append(nome_f); f_modos.append(modo or ""); f_t0.append(t); f_t1.append(t + dur)
        t += dur
    n = int((t - t0) * RATE)
    et = t0 + np.arange(n) / RATE
    alvo_t, alvo_x, alvo_y = map(np.array, (alvo_t, alvo_x, alvo_y))

    # ---- variabilité entre sessions
    g_h = 55.0 * rng.uniform(0.7, 1.3) / 0.84                     # µV pour x = 1 (le point va jusqu'à ±0,84)
    g_v = 40.0 * rng.uniform(0.7, 1.3) / 0.80
    emg_rep = rng.uniform(1.0, 5.0)                               # niveau de repos EMG (µV RMS)
    mains = rng.uniform(5, 40)

    # ---- regard (suit le point avec 0,25 s de retard, saccades ~ 40 ms)
    gx = np.interp(et - 0.25, alvo_t, alvo_x)
    gy = np.interp(et - 0.25, alvo_t, alvo_y)
    b, a = signal.butter(2, 8 / (RATE / 2))
    gx, gy = signal.filtfilt(b, a, gx), signal.filtfilt(b, a, gy)
    heog, veog = g_h * gx, g_v * gy
    # clignements (sur la voie verticale)
    for tb in rng.uniform(et[0], et[-1], int((et[-1] - et[0]) / 4)):
        veog += 150 * np.exp(-0.5 * ((et - tb) / 0.06) ** 2)

    # ---- EMG : bruit 30–110 Hz modulé par le geste en cours
    sos = signal.butter(4, [30 / (RATE / 2), 110 / (RATE / 2)], "band", output="sos")
    def bruit_emg():
        return signal.sosfilt(sos, rng.normal(0, 1, n)) * 3.0
    a_jaw, a_brow, a_boca = np.zeros(n), np.zeros(n), np.zeros(n)
    for nome_f, a0, a1 in zip(f_nomes, f_t0, f_t1):
        m = (et >= a0 + 0.35) & (et < a1 + 0.1)                   # temps de réaction ~0,35 s
        if nome_f == "dentes":
            a_jaw[m] = rng.uniform(15, 30)
        elif nome_f == "sobrancelha":
            a_brow[m] = rng.uniform(8, 16)
        elif nome_f == "boca":
            a_boca[m] = rng.uniform(1, 3)
    lis = lambda v: np.convolve(v, np.ones(40) / 40, "same")
    a_jaw, a_brow, a_boca = lis(a_jaw), lis(a_brow), lis(a_boca)
    e1, e2, e3 = bruit_emg(), bruit_emg(), bruit_emg()
    emg01 = (a_jaw + 0.5 * a_brow + a_boca) * e1 + emg_rep * e3
    emg2 = a_brow * e2 + 0.3 * a_jaw * e1 + emg_rep * bruit_emg()

    # ---- 8 voies référencées au CMS
    dc = rng.uniform(-9000, 9000, 8)
    # dérive lente et lisse (gel, impédance) : marche aléatoire filtrée sous 0,005 Hz, ~150 µV d'écart-type sur la session.
    # (valeurs inventées : mesurer la vraie dérive sur vos enregistrements avec ml/choisir_passe_haut.py)
    sos_d = signal.butter(2, 0.005 / (RATE / 2), output="sos")
    derive = signal.sosfilt(sos_d, np.cumsum(rng.normal(0, 1, (n, 8)), axis=0), axis=0)
    derive = (derive - derive[0]) / (derive.std(axis=0) + 1e-9) * 150
    eeg = dc + derive + rng.normal(0, 2, (n, 8)) + mains * np.sin(2 * np.pi * 50 * et)[:, None]
    eeg[:, 0] += heog / 2 + emg01 / 2
    eeg[:, 1] += -heog / 2 - emg01 / 2
    eeg[:, 2] += veog / 2 + emg2 / 2
    eeg[:, 3] += -veog / 2 - emg2 / 2

    # ---- « caméra » (30 img/s) : seulement pour avoir les mêmes champs que gravar_sync
    ct = np.arange(et[0], et[-1], 1 / 30)
    cam = {k: np.zeros(len(ct), np.float32) for k in CAM_FIELDS}
    cam["hx"] = np.interp(ct, et, gx).astype(np.float32) * 0.3
    cam["vy"] = np.interp(ct, et, gy).astype(np.float32) * 0.3
    boca_on = np.zeros(len(ct))
    for nome_f, a0, a1 in zip(f_nomes, f_t0, f_t1):
        if nome_f == "boca":
            boca_on[(ct >= a0 + 0.35) & (ct < a1)] = 1
    cam["jaw_open"] = (0.05 + 0.4 * boca_on).astype(np.float32)

    d = {"eeg": eeg.astype(np.float32), "eeg_t": et, "alvo_t": alvo_t, "alvo_x": alvo_x.astype(np.float32),
         "alvo_y": alvo_y.astype(np.float32), "cam_t": ct, "fase_nomes": np.array(f_nomes), "fase_modos": np.array(f_modos),
         "fase_t0": np.array(f_t0), "fase_t1": np.array(f_t1), "nome": nome, "sessao": sessao, "rate": RATE}
    for k, v in cam.items():
        d["cam_" + k] = v
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessao", type=int, default=1)
    ap.add_argument("--sessoes", type=int, default=0, help="générer N sessions (1..N) dans --pasta")
    ap.add_argument("--pasta", default="dados_sim")
    ap.add_argument("--saida", default=None)
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()
    lista = range(1, args.sessoes + 1) if args.sessoes else [args.sessao]
    for s in lista:
        out = Path(args.saida) if (args.saida and not args.sessoes) else Path(args.pasta) / f"sim_s{s}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **gerar(s, args.reps))
        print("écrit :", out)


if __name__ == "__main__":
    main()
