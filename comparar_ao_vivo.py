"""
Compare EN TEMPS RÉEL le regard mesuré par la caméra (MediaPipe) et l'EOG horizontal de l'Enobio. Sans réseau de neurones.

    python comparar_ao_vivo.py             # Enobio réel (NIC2/LSL) + webcam
    python comparar_ao_vivo.py --sim       # caméra factice ; sim_nic.py doit tourner dans un autre terminal
    python comparar_ao_vivo.py --texto     # sans fenêtre : affiche seulement la corrélation chaque seconde

La fenêtre montre les deux courbes (normalisées sur les 10 dernières secondes), la corrélation r entre elles et la pente
en µV par unité de caméra. Regarder de gauche à droite, lentement, pendant une vingtaine de secondes :
    |r| > 0,8 : l'EOG suit bien le regard vu par la caméra (la règle mathématique a déjà une bonne base pour l'IA)
    |r| < 0,5 : l'EOG ne suit pas le regard (électrodes, bruit, dérive)
Le signe de r n'a pas d'importance (il dépend du miroir de la caméra) : seul |r| compte. Échap ferme la fenêtre.

Limite : les instants de l'EOG sont les instants d'arrivée des blocs (pas l'horloge LSL) : l'erreur est de quelques
dixièmes de seconde, suffisante pour voir si les courbes évoluent ensemble mais pas pour mesurer un retard.
"""

import argparse
import sys
import time
from collections import deque

import numpy as np

import config
from dsp import RealtimeProcessor
from source import make_source

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

JANELA = 10.0        # s affichées et utilisées pour la corrélation
GRADE = 20.0         # Hz : les deux séries sont rééchantillonnées sur cette grille commune
DEC = 25             # l'EOG (500 Hz) est réduit par moyenne de blocs de 25 échantillons (20 Hz)


def correlacao(te, e, tc, c, agora):
    """Rééchantillonne l'EOG (te, e) et la caméra (tc, c) sur une grille commune des JANELA dernières secondes.
    Renvoie (grille, e, c, r, pente) ou None s'il n'y a pas encore assez de données."""
    if len(te) < 20 or len(tc) < 20:
        return None
    t0 = max(agora - JANELA, te[0], tc[0])
    if agora - t0 < 3.0:
        return None
    g = np.arange(t0, agora, 1 / GRADE)
    e_i, c_i = np.interp(g, te, e), np.interp(g, tc, c)
    if e_i.std() < 1e-6 or c_i.std() < 1e-6:
        return None
    r = float(np.corrcoef(e_i, c_i)[0, 1])
    incl = float(np.polyfit(c_i - c_i.mean(), e_i - e_i.mean(), 1)[0])   # µV par unité de hx
    return g, e_i, c_i, r, incl


def desenhar(g, e, c, r, incl, w=1000, h=520):
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    ze, zc = np.clip(z(e), -3, 3), np.clip(z(c), -3, 3)
    xs = np.linspace(40, w - 40, len(g)).astype(int)
    ys = lambda zz: (h // 2 - 40 - zz * 60).astype(int)
    for zz, cor in ((ze, (80, 200, 255)), (zc, (120, 255, 120))):
        pts = np.column_stack([xs, ys(zz)]).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, cor, 2)
    cv2.putText(img, "EOG Enobio (orange)", (40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 200, 255), 2)
    cv2.putText(img, "Camera hx (vert)", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 255, 120), 2)
    cor_r = (120, 255, 120) if abs(r) > 0.8 else (80, 200, 255) if abs(r) > 0.5 else (80, 80, 255)
    cv2.putText(img, f"|r| = {abs(r):.2f}", (40, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, cor_r, 3)
    cv2.putText(img, f"{incl:+.0f} uV par unite de hx   (Echap ferme)", (40, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="caméra factice")
    ap.add_argument("--texto", action="store_true", help="sans fenêtre")
    ap.add_argument("--cam-index", type=int, default=0)
    args = ap.parse_args()

    if args.sim:
        from gravar_sync import FakeCam
        cam = FakeCam(time.time).start()
    else:
        from camera import CameraGaze
        cam = CameraGaze(args.cam_index, clock=time.time).start()
    proc = RealtimeProcessor()
    te, e, tc, c = deque(), deque(), deque(), deque()
    cv2 = None
    if not args.texto:
        import cv2
    ultimo = 0.0
    with make_source() as src:
        print(f"Source : {src.info}\nRegardez de gauche à droite, lentement. Échap ferme la fenêtre.")
        acc = np.zeros((0,))
        while True:
            time.sleep(0.03)
            agora = time.time()
            y = proc.process(src.read())
            if len(y):
                acc = np.concatenate([acc, y[:, 0]])      # colonne 0 = heog filtré
                n = len(acc) // DEC
                if n:
                    blocos = acc[:n * DEC].reshape(n, DEC).mean(axis=1)
                    acc = acc[n * DEC:]
                    # instants approximatifs : le dernier bloc est « maintenant », les précédents reculent de 1/GRADE
                    for k, v in enumerate(blocos):
                        te.append(agora - (n - 1 - k) / GRADE)
                        e.append(v)
            for f in cam.read():
                tc.append(f["t"]); c.append(f["hx"])
            while te and te[0] < agora - JANELA - 2:
                te.popleft(); e.popleft()
            while tc and tc[0] < agora - JANELA - 2:
                tc.popleft(); c.popleft()
            res = correlacao(np.array(te), np.array(e), np.array(tc), np.array(c), agora)
            if args.texto:
                if res and agora - ultimo >= 1.0:
                    ultimo = agora
                    print(f"|r| = {abs(res[3]):.2f}   {res[4]:+.0f} µV par unité de hx   "
                          f"(EOG {len(te)} pts, caméra {len(tc)} pts)")
            else:
                if res:
                    img = desenhar(*res)
                else:
                    img = np.zeros((520, 1000, 3), np.uint8)
                    cv2.putText(img, "collecte des donnees...", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
                cv2.imshow("EOG vs camera", img)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    cam.stop()
    if cv2 is not None:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
