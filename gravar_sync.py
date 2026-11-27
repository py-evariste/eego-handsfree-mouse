"""
Enregistrement synchronisé Enobio (via NIC2/LSL) + caméra (MediaPipe), pour constituer la base de données de l'IA.

Les étiquettes (labels) viennent de la caméra (direction du regard, bouche ouverte, sourcils levés) et les signaux
viennent de l'Enobio. Les deux flux utilisent la MÊME horloge (pylsl.local_clock) : on peut les aligner ensuite.

    python gravar_sync.py --nome ana --sessao 1            # Enobio réel + webcam réelle
    python gravar_sync.py --nome test --sim --rapido       # caméra FACTICE (sim_nic.py doit tourner dans un autre terminal)
    python gravar_sync.py --verificar dados/ana_s1_....npz # vérifie la synchronisation d'un fichier enregistré

Chaque enregistrement crée un .npz dans dados/ contenant :
    eeg (n, 8) µV, eeg_t (n,)           signal brut des 8 voies et instant de chaque échantillon (s, horloge LSL)
    cam_t (m,) + cam_<nom> (m,)         mesures de la caméra : hx, vy, open, yaw, pitch, roll, tx, ty, tz,
                                        jaw_open, brow_up, brow_down
    fase_nomes, fase_t0, fase_t1        le scénario : nom, début et fin de chaque phase
    nome, sessao, rate                  métadonnées (qui, quelle session)

Le scénario s'affiche dans une grande fenêtre plein écran (consigne, point-cible du regard, compte à rebours,
prochaine consigne) ; un bip annonce chaque phase. Échap interrompt et sauvegarde ce qui a été enregistré.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

HERE = Path(__file__).resolve().parent
CAM_FIELDS = ["hx", "vy", "open", "yaw", "pitch", "roll", "tx", "ty", "tz", "jaw_open", "brow_up", "brow_down"]

# Scénario : (nom de la phase, durée en s, consigne). Les noms servent d'étiquettes ; ils restent donc fixes.
ROTEIRO = (
    [("repouso", 6, "Restez immobile, regard au centre, détendu(e)."),
     ("livre", 25, "Regardez LIBREMENT tout l'écran, lentement, tête immobile.")]
    + [item for _ in range(2) for item in [
        ("direita", 4, "Regardez à DROITE."), ("esquerda", 4, "Regardez à GAUCHE."),
        ("cima", 4, "Regardez en HAUT."), ("baixo", 4, "Regardez en BAS."),
        ("repouso", 3, "Centre, détendez-vous.")]]
    + [item for _ in range(3) for item in [
        ("boca", 3, "OUVREZ la bouche (sans parler)."), ("repouso", 3, "Détendez-vous."),
        ("sobrancelha", 3, "LEVEZ les sourcils."), ("repouso", 3, "Détendez-vous."),
        ("dentes", 3, "SERREZ fort les dents (la caméra ne le voit pas : le scénario sert d'étiquette)."),
        ("repouso", 3, "Détendez-vous.")]]
)

# Texte affiché à l'écran (sans accents : la police d'OpenCV ne les dessine pas) et position de la cible du regard
TELA_TXT = {"repouso": "DETENDEZ-VOUS", "livre": "REGARDEZ LIBREMENT L'ECRAN", "direita": "REGARDEZ A DROITE",
            "esquerda": "REGARDEZ A GAUCHE", "cima": "REGARDEZ EN HAUT", "baixo": "REGARDEZ EN BAS",
            "boca": "OUVREZ LA BOUCHE", "sobrancelha": "LEVEZ LES SOURCILS", "dentes": "SERREZ LES DENTS"}
ALVO = {"direita": (0.93, 0.5), "esquerda": (0.07, 0.5), "cima": (0.5, 0.10), "baixo": (0.5, 0.90)}
COR = {"repouso": (160, 160, 160), "livre": (255, 200, 80), "boca": (80, 200, 255),
       "sobrancelha": (120, 255, 120), "dentes": (80, 80, 255)}


def bipe(alto=True):
    try:
        import winsound
        winsound.Beep(1200 if alto else 700, 120)
    except Exception:
        print("\a", end="", flush=True)


def desenhar_tela(nome, restante, dur, i, n, proxima, w=1280, h=720):
    """Image du scénario : consigne au centre, point-cible du regard, barre de temps, consigne suivante."""
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    cor = COR.get(nome, (255, 255, 255))
    fx, fy = ALVO.get(nome, (0.5, 0.5))
    cx, cy = int(fx * w), int(fy * h)
    if nome in ALVO or nome in ("repouso", "livre"):
        cv2.circle(img, (cx, cy), 22, (255, 255, 255) if nome in ALVO else (90, 90, 90), -1)
    txt = TELA_TXT.get(nome, nome.upper())
    esc = 1.6 if len(txt) < 22 else 1.2
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, esc, 4)
    ty = h // 2 + (-70 if nome in ("direita", "esquerda") else 0)    # texte au-dessus du point pour droite/gauche
    cv2.putText(img, txt, ((w - tw) // 2, ty), cv2.FONT_HERSHEY_SIMPLEX, esc, cor, 4)
    cv2.putText(img, f"{max(0.0, restante):.0f}", (w // 2 - 20, h // 2 + 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, cor, 4)
    cv2.rectangle(img, (60, h - 60), (w - 60, h - 40), (60, 60, 60), 2)
    cv2.rectangle(img, (60, h - 60), (60 + int((w - 120) * min(1.0, (dur - restante) / dur)), h - 40), cor, -1)
    cv2.putText(img, f"{i}/{n}", (60, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    if proxima:
        cv2.putText(img, "SUIVANT : " + TELA_TXT.get(proxima, proxima.upper()), (60, h - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    cv2.putText(img, "Echap = arreter", (w - 290, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 2)
    return img


class FakeCam:
    """Caméra factice pour tester l'enregistreur sans webcam : 30 images/s avec l'horloge LSL."""

    def __init__(self, clock):
        self.clock, self.last = clock, None

    def start(self):
        self.last = self.clock()
        return self

    def read(self):
        now, out = self.clock(), []
        t = self.last
        while t + 1 / 30 <= now:
            t += 1 / 30
            out.append({"t": t, "hx": 0.5 + 0.15 * np.sin(2 * np.pi * t / 6), "vy": 0.0, "open": 0.3,
                        "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "tx": 0.0, "ty": 0.0, "tz": 50.0,
                        "jaw_open": float(np.sin(t) > 0.8), "brow_up": 0.0, "brow_down": 0.0})
        self.last = t
        return out

    def stop(self):
        pass


def abrir_enobio(nome_fluxo, timeout=15.0):
    import pylsl
    if nome_fluxo:
        streams = pylsl.resolve_byprop("name", nome_fluxo, timeout=timeout)
    else:
        streams = pylsl.resolve_byprop("type", "EEG", timeout=timeout)
    if not streams:
        raise SystemExit("Aucun flux LSL EEG. Vérifier NIC2 (appareil connecté, protocole démarré, LSL activé) "
                         "ou lancer python check_enobio.py")
    # proc_ALL : LSL corrige l'horloge et la gigue, les instants sont donc dans l'horloge locale (pylsl.local_clock)
    inlet = pylsl.StreamInlet(streams[0], processing_flags=pylsl.proc_ALL)
    info = inlet.info()
    print(f"Enobio : {info.name()} | {info.channel_count()} voies | {info.nominal_srate():.0f} Hz")
    return inlet


def gravar(args):
    import pylsl
    clock = pylsl.local_clock
    inlet = abrir_enobio(args.stream_name)
    rate = inlet.info().nominal_srate()

    if args.sim:
        cam = FakeCam(clock).start()
    else:
        from camera import CameraGaze
        cam = CameraGaze(args.cam_index, clock=clock, blendshapes=True).start()
    print("Caméra :", "FACTICE (--sim)" if args.sim else f"n° {args.cam_index}")

    esc = args.escala
    roteiro = [(n, max(1.0, d * esc), txt) for n, d, txt in ROTEIRO]
    total = sum(d for _, d, _ in roteiro)
    print(f"\nScénario : {len(roteiro)} phases, environ {total / 60:.1f} min. Suivez les consignes à l'écran ; un bip annonce chaque phase.")
    input("Placez-vous devant la caméra. ENTRÉE pour commencer... ")

    eeg, eeg_t = [], []
    cam_rows = []
    f_nomes, f_t0, f_t1 = [], [], []

    def drenar():
        d, ts = inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if ts:
            eeg.append(np.asarray(d, dtype=np.float32))
            eeg_t.append(np.asarray(ts, dtype=np.float64))
        cam_rows.extend(cam.read())

    cam.read()                      # jette les images accumulées avant ENTRÉE
    cv2 = None
    if not args.sem_janela:
        import cv2
        cv2.namedWindow("Scenario", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Scenario", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    t_ini = clock()
    try:
        for i, (nome, dur, txt) in enumerate(roteiro, 1):
            bipe(True)
            t0 = clock()
            print(f"\n[{i}/{len(roteiro)}] {nome.upper():12s} {dur:.0f}s  {txt}")
            t_log = t0
            proxima = roteiro[i][0] if i < len(roteiro) else None
            while clock() - t0 < dur:
                drenar()
                if cv2 is not None:
                    cv2.imshow("Scenario", desenhar_tela(nome, dur - (clock() - t0), dur, i, len(roteiro), proxima))
                    if cv2.waitKey(1) & 0xFF == 27:
                        raise KeyboardInterrupt
                if not eeg and clock() - t_ini > 3.0:
                    raise SystemExit(
                        "\n\nAucun échantillon de l'Enobio en 3 s : le flux LSL existe mais n'envoie pas de données. "
                        "Vérifier que NIC2 a l'appareil connecté et le protocole DÉMARRÉ (ou, pour le test, que "
                        "sim_nic.py tourne). Lancer python check_enobio.py pour voir les flux.")
                if clock() - t_log >= 1.0:
                    ne = sum(len(x) for x in eeg_t)
                    print(f"\r   EEG {ne} échantillons | caméra {len(cam_rows)} images   ", end="", flush=True)
                    t_log = clock()
                time.sleep(0.01)
            f_nomes.append(nome); f_t0.append(t0); f_t1.append(clock())
        bipe(False)
    except KeyboardInterrupt:
        print("\nInterrompu : sauvegarde de ce qui a été enregistré.")
    finally:
        drenar()
        cam.stop()
        if cv2 is not None:
            cv2.destroyAllWindows()

    if not eeg:
        raise SystemExit("Aucun échantillon de l'Enobio reçu : rien n'est sauvegardé.")
    out = Path(args.out) if args.out else HERE / "dados" / f"{args.nome}_s{args.sessao}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    dados = {
        "eeg": np.concatenate(eeg), "eeg_t": np.concatenate(eeg_t),
        "cam_t": np.array([r["t"] for r in cam_rows], dtype=np.float64),
        "fase_nomes": np.array(f_nomes), "fase_t0": np.array(f_t0), "fase_t1": np.array(f_t1),
        "nome": args.nome, "sessao": args.sessao, "rate": rate, "t_inicio": t_ini,
    }
    for k in CAM_FIELDS:
        dados["cam_" + k] = np.array([r.get(k, np.nan) for r in cam_rows], dtype=np.float32)
    np.savez(out, **dados)
    print(f"\nSauvegardé : {out}")
    verificar(out)


def verificar(caminho):
    z = np.load(caminho, allow_pickle=True)
    et, ct = z["eeg_t"], z["cam_t"]
    print(f"\n=== Vérification de {Path(caminho).name} ({z['nome']}, session {z['sessao']}) ===")
    dur = et[-1] - et[0]
    print(f"EEG : {len(et)} échantillons en {dur:.1f} s -> {len(et) / dur:.1f} Hz (nominal {float(z['rate']):.0f}) ; "
          f"plus grand trou {np.max(np.diff(et)) * 1000:.0f} ms ; NaN : {int(np.isnan(z['eeg']).sum())}")
    if len(ct) < 2:
        print("CAMÉRA : aucune image avec visage détecté !")
        return False
    cd = ct[-1] - ct[0]
    print(f"Caméra : {len(ct)} images en {cd:.1f} s -> {len(ct) / cd:.1f} img/s ; plus grand trou {np.max(np.diff(ct)):.2f} s")
    ini, fim = max(et[0], ct[0]), min(et[-1], ct[-1])
    ok = fim - ini > 0.9 * dur
    print(f"Recouvrement des deux horloges : {fim - ini:.1f} s sur {dur:.1f} s d'EEG "
          f"({'OK' if ok else 'PROBLÈME : horloges désalignées'})")
    print("\nMoyennes de la caméra par phase (vérifier qu'elles ont du sens) :")
    print(f"{'phase':12s} {'n':>5s} {'hx':>7s} {'vy':>7s} {'bouche':>6s} {'sourc.':>6s}")
    for nome in dict.fromkeys(z["fase_nomes"]):
        m = np.zeros(len(ct), bool)
        for a, b, n in zip(z["fase_t0"], z["fase_t1"], z["fase_nomes"]):
            if n == nome:
                m |= (ct >= a) & (ct < b)
        if m.sum():
            print(f"{nome:12s} {m.sum():5d} {np.nanmean(z['cam_hx'][m]):7.3f} {np.nanmean(z['cam_vy'][m]):7.3f} "
                  f"{np.nanmean(z['cam_jaw_open'][m]):6.2f} {np.nanmean(z['cam_brow_up'][m]):6.2f}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nome", default="anonimo", help="qui enregistre (sert à séparer entraînement/test par personne)")
    ap.add_argument("--sessao", type=int, default=1, help="numéro de la session")
    ap.add_argument("--out", help="fichier de sortie (défaut : dados/<nome>_s<sessao>_<date>.npz)")
    ap.add_argument("--stream-name", default=None, help="nom du flux LSL (défaut : premier flux de type EEG)")
    ap.add_argument("--cam-index", type=int, default=0)
    ap.add_argument("--sim", action="store_true", help="caméra factice (pour tester sans webcam)")
    ap.add_argument("--sem-janela", action="store_true", help="pas de grande fenêtre, seulement le texte du terminal")
    ap.add_argument("--rapido", action="store_true", help="scénario 5 fois plus court (uniquement pour tester le programme)")
    ap.add_argument("--verificar", metavar="FICHIER", help="vérifie seulement la synchronisation d'un .npz déjà enregistré")
    args = ap.parse_args()
    args.escala = 0.2 if args.rapido else 1.0
    if args.verificar:
        sys.exit(0 if verificar(args.verificar) else 1)
    gravar(args)


if __name__ == "__main__":
    main()
