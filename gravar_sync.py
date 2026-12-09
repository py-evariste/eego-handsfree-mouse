"""
Enregistrement synchronisé Enobio (via NIC2/LSL) + caméra (MediaPipe), pour constituer la base de données de l'IA.

Principe : AUCUNE consigne à lire.
  - Le REGARD : un point blanc se déplace sur l'écran, on le suit des yeux. La position du point est l'étiquette
    (plus fiable que la caméra) ; elle est enregistrée à chaque image.
  - Les GESTES (dents, bouche, sourcils) : l'écran change de COULEUR et de mot, avec un bip différent par geste.
        rouge = SERREZ LES DENTS    bleu = OUVREZ LA BOUCHE    vert = LEVEZ LES SOURCILS    gris = RELAXEZ
    Chaque geste dure 1,5 s puis 2 s de repos, répété 6 fois : le début de chaque geste est annoncé par le bip.
  - La caméra enregistre en parallèle (bouche, sourcils, regard) pour VÉRIFIER les étiquettes.

    python gravar_sync.py --nome ana --sessao 1            # Enobio réel + webcam réelle (~4,5 min)
    python gravar_sync.py --nome ana --sessao 2 --reps 3   # plus long (3 répétitions du scénario)
    python gravar_sync.py --nome test --sim --rapido       # caméra FACTICE (sim_nic.py dans un autre terminal)
    python gravar_sync.py --verificar dados/ana_s1_....npz # vérifie un fichier enregistré

Chaque enregistrement crée un .npz dans dados/ contenant :
    eeg (n, 8) µV, eeg_t (n,)           signal brut des 8 voies et instant de chaque échantillon (s, horloge LSL)
    alvo_t, alvo_x, alvo_y              position du point-cible à chaque image ([-1, 1], x>0 = droite, y>0 = haut)
    cam_t (m,) + cam_<nom> (m,)         mesures de la caméra : hx, vy, open, yaw, pitch, roll, tx, ty, tz,
                                        jaw_open, brow_up, brow_down
    fase_nomes, fase_modos, fase_t0, fase_t1   le scénario : nom (repouso/olhar/dentes/boca/sobrancelha),
                                        mode du point, début et fin de chaque phase
    nome, sessao, rate                  métadonnées (qui, quelle session)

Étape suivante : python montar_base.py dados/*.npz   (découpe en fenêtres étiquetées -> base.npz)
Échap interrompt et sauvegarde ce qui a été enregistré.
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

HERE = Path(__file__).resolve().parent
CAM_FIELDS = ["hx", "vy", "open", "yaw", "pitch", "roll", "tx", "ty", "tz", "jaw_open", "brow_up", "brow_down"]

# ---------------------------------------------------------------------------------------------- scénario
GESTES = ["dentes", "boca", "sobrancelha"]


def construire_roteiro(reps=2, escala=1.0):
    """Liste de (nom, durée en s, mode). nom : repouso / olhar / dentes / boca / sobrancelha.
    mode (seulement pour « olhar ») : « direcoes » (le point reste longtemps à gauche / à droite / en haut / en bas, avec retours au
    centre : sert à apprendre les 4 directions de façon équilibrée), « perseguicao » (point continu) ou « sacadas » (sauts)."""
    r = [("repouso", 8.0, None)]
    for k in range(reps):
        r += [("olhar", DUR_DIRECOES, "direcoes"), ("olhar", 20.0, "perseguicao")]
        for g in GESTES[k % 3:] + GESTES[:k % 3]:          # l'ordre des gestes change à chaque répétition
            for _ in range(6):
                r += [(g, 1.5, None), ("repouso", 2.0, None)]
        r += [("repouso", 5.0, None)]
    return [(n, max(1.0, d * escala) if n in ("olhar", "repouso") else max(0.6, d * escala), m) for n, d, m in r]


# positions possibles du point (fraction de l'écran : x gauche->droite, y haut->bas)
POS_SACADAS = [(0.5, 0.5), (0.92, 0.5), (0.08, 0.5), (0.5, 0.1), (0.5, 0.9), (0.9, 0.12), (0.1, 0.88),
               (0.9, 0.88), (0.1, 0.12), (0.5, 0.5), (0.7, 0.3), (0.3, 0.7), (0.92, 0.5), (0.08, 0.5), (0.5, 0.9)]
PERIODE_SACADE = 2.0   # s entre deux sauts du point

# mode « direcoes » : le point reste immobile à gauche / droite (plus souvent : ce sont les directions les plus utiles) puis en haut /
# en bas, avec un retour au centre entre chaque. ((fx, fy), durée en s). Total : DUR_DIRECOES secondes.
# Maintiens de 3 s (et non 6 s) : le passe-haut de l'EOG fait retomber un regard tenu vers 0 ; avec 6 s et 0,05 Hz, la seconde
# moitié d'un maintien et le retour au centre (qui « dépasse » du côté opposé) avaient une étiquette fausse (voir
# ml/choisir_passe_haut.py). Des maintiens plus courts donnent aussi plus de saccades, donc plus d'exemples indépendants.
_G, _D, _H, _B, _C = (0.08, 0.5), (0.92, 0.5), (0.5, 0.1), (0.5, 0.9), (0.5, 0.5)
SEQ_DIRECOES = [(p, d) for q in (_G, _D, _H, _G, _B, _D, _G, _H, _D, _B) for p, d in ((q, 3.0), (_C, 2.0))]
DUR_DIRECOES = sum(d for _, d in SEQ_DIRECOES)


def posicao_alvo(nome, modo, t_rel, perm):
    """Position (fx, fy) du point en fraction de l'écran à l'instant t_rel de la phase."""
    if nome == "olhar" and modo == "perseguicao":
        return 0.5 + 0.42 * np.sin(2 * np.pi * t_rel / 9.0), 0.5 + 0.36 * np.sin(2 * np.pi * t_rel / 6.3 + 1.0)
    if nome == "olhar" and modo == "direcoes":
        t = t_rel
        for pos, d in SEQ_DIRECOES:
            if t < d:
                return pos
            t -= d
        return _C
    if nome == "olhar" and modo == "sacadas":
        return POS_SACADAS[perm[int(t_rel // PERIODE_SACADE) % len(perm)]]
    return 0.5, 0.5


# ---------------------------------------------------------------------------------------------- affichage
TEXTO = {
    "fr": {"repouso": "RELAXEZ", "olhar": "SUIVEZ LE POINT DES YEUX", "dentes": "SERREZ LES DENTS",
           "boca": "OUVREZ LA BOUCHE", "sobrancelha": "LEVEZ LES SOURCILS", "pret": "PRET", "suivant": "SUIVANT",
           "stop": "Echap = arreter"},
    "pt": {"repouso": "RELAXE", "olhar": "SIGA O PONTO COM OS OLHOS", "dentes": "APERTE OS DENTES",
           "boca": "ABRA A BOCA", "sobrancelha": "LEVANTE AS SOBRANCELHAS", "pret": "PRONTO", "suivant": "PROXIMO",
           "stop": "Esc = parar"},
}
FUNDO = {"repouso": (35, 35, 35), "olhar": (0, 0, 0), "dentes": (0, 0, 170), "boca": (160, 90, 0),
         "sobrancelha": (0, 130, 0)}          # BGR : gris, noir, rouge, bleu, vert
BIPE_HZ = {"olhar": 600, "dentes": 1400, "boca": 900, "sobrancelha": 1100}


def bipe(freq, ms=90):
    """Bip dans un thread (winsound.Beep bloque, ce qui gèlerait l'affichage)."""
    def _b():
        try:
            import winsound
            winsound.Beep(freq, ms)
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=_b, daemon=True).start()


def desenhar_tela(nome, pos, restante, dur, i, n, proxima, idioma="fr", w=1280, h=720):
    """Image du scénario. Gestes : fond coloré + mot géant. Regard : point blanc sur fond noir. Pas de texte à lire."""
    import cv2
    tx = TEXTO[idioma]
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = FUNDO.get(nome, (0, 0, 0))
    cx, cy = int(pos[0] * w), int(pos[1] * h)
    if nome == "olhar":
        cv2.circle(img, (cx, cy), 34, (255, 255, 255), -1)
        cv2.circle(img, (cx, cy), 8, (0, 0, 0), -1)               # centre noir : on fixe le milieu du point
        cv2.putText(img, tx["olhar"], (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (110, 110, 110), 2)
    else:
        cv2.circle(img, (w // 2, int(h * 0.80)), 10, (90, 90, 90), -1)   # petit repère au centre pour le regard
        txt = tx[nome]
        esc = 3.2 if len(txt) < 12 else 2.0
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, esc, 8)
        cv2.putText(img, txt, ((w - tw) // 2, h // 2 + th // 2), cv2.FONT_HERSHEY_SIMPLEX, esc, (255, 255, 255), 8)
    cv2.rectangle(img, (60, h - 40), (w - 60, h - 26), (80, 80, 80), 2)
    cv2.rectangle(img, (60, h - 40), (60 + int((w - 120) * min(1.0, (dur - restante) / dur)), h - 26), (200, 200, 200), -1)
    cv2.putText(img, f"{i}/{n}", (w - 150, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (130, 130, 130), 2)
    if proxima and proxima != nome:
        cv2.putText(img, f"{tx['suivant']} : {tx[proxima]}", (40, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (170, 170, 170), 2)
    cv2.putText(img, tx["stop"], (w - 330, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 110, 110), 2)
    return img


def tela_pronto(num, idioma="fr", w=1280, h=720):
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    txt = f"{TEXTO[idioma]['pret']}  {num}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 3.2, 8)
    cv2.putText(img, txt, ((w - tw) // 2, h // 2 + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (255, 255, 255), 8)
    return img


# ---------------------------------------------------------------------------------------------- acquisition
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

    roteiro = construire_roteiro(args.reps, args.escala)
    total = sum(d for _, d, _ in roteiro)
    print(f"\nScénario : {len(roteiro)} phases, environ {total / 60:.1f} min. Rien à lire : suivre le point des yeux ; "
          f"rouge = dents, bleu = bouche, vert = sourcils (un bip annonce chaque geste).")
    input("Placez-vous devant la caméra, tête immobile, écran visible. ENTRÉE pour commencer... ")

    eeg, eeg_t = [], []
    cam_rows = []
    alvo_t, alvo_x, alvo_y = [], [], []
    f_nomes, f_modos, f_t0, f_t1 = [], [], [], []
    rng = np.random.default_rng(args.seed)

    def drenar():
        d, ts = inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if ts:
            eeg.append(np.asarray(d, dtype=np.float32))
            eeg_t.append(np.asarray(ts, dtype=np.float64))
        cam_rows.extend(cam.read())

    cv2 = None
    if not args.sem_janela:
        import cv2
        cv2.namedWindow("Scenario", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Scenario", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        for num in (3, 2, 1):                                    # compte à rebours avant de commencer
            tfin = time.time() + 1.0
            while time.time() < tfin:
                cv2.imshow("Scenario", tela_pronto(num, args.idioma))
                cv2.waitKey(30)
    cam.read()                                                   # jette les images accumulées avant le début
    t_ini = clock()
    try:
        for i, (nome, dur, modo) in enumerate(roteiro, 1):
            if nome in BIPE_HZ:
                bipe(BIPE_HZ[nome])
            t0 = clock()
            perm = rng.permutation(len(POS_SACADAS))
            if nome != "repouso":
                print(f"[{i}/{len(roteiro)}] {nome.upper():12s} {dur:.1f}s {modo or ''}")
            proxima = roteiro[i][0] if i < len(roteiro) else None
            while clock() - t0 < dur:
                drenar()
                t_rel = clock() - t0
                pos = posicao_alvo(nome, modo, t_rel, perm)
                alvo_t.append(clock()); alvo_x.append(2 * pos[0] - 1); alvo_y.append(1 - 2 * pos[1])
                if cv2 is not None:
                    cv2.imshow("Scenario", desenhar_tela(nome, pos, dur - t_rel, dur, i, len(roteiro), proxima, args.idioma))
                    if cv2.waitKey(1) & 0xFF == 27:
                        raise KeyboardInterrupt
                if not eeg and clock() - t_ini > 3.0:
                    raise SystemExit(
                        "\n\nAucun échantillon de l'Enobio en 3 s : le flux LSL existe mais n'envoie pas de données. "
                        "Vérifier que NIC2 a l'appareil connecté et le protocole DÉMARRÉ (ou, pour le test, que "
                        "sim_nic.py tourne). Lancer python check_enobio.py pour voir les flux.")
                time.sleep(0.005)
            f_nomes.append(nome); f_modos.append(modo or ""); f_t0.append(t0); f_t1.append(clock())
        bipe(700, 250)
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
        "alvo_t": np.array(alvo_t, dtype=np.float64), "alvo_x": np.array(alvo_x, dtype=np.float32),
        "alvo_y": np.array(alvo_y, dtype=np.float32),
        "cam_t": np.array([r["t"] for r in cam_rows], dtype=np.float64),
        "fase_nomes": np.array(f_nomes), "fase_modos": np.array(f_modos),
        "fase_t0": np.array(f_t0), "fase_t1": np.array(f_t1),
        "nome": args.nome, "sessao": args.sessao, "rate": rate, "t_inicio": t_ini,
    }
    for k in CAM_FIELDS:
        dados["cam_" + k] = np.array([r.get(k, np.nan) for r in cam_rows], dtype=np.float32)
    np.savez(out, **dados)
    print(f"\nSauvegardé : {out}")
    verificar(out)


def _mask_phases(z, t, noms):
    m = np.zeros(len(t), bool)
    for a, b, n in zip(z["fase_t0"], z["fase_t1"], z["fase_nomes"]):
        if n in noms:
            m |= (t >= a) & (t < b)
    return m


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

    if "alvo_t" in z.files:                      # la caméra suit-elle le point ? (diagnostic de l'étiquette caméra)
        m = _mask_phases(z, ct, {"olhar"})
        if m.sum() > 30:
            ax = np.interp(ct[m], z["alvo_t"], z["alvo_x"])
            ay = np.interp(ct[m], z["alvo_t"], z["alvo_y"])
            hx, vy = z["cam_hx"][m], z["cam_vy"][m]
            def rcorr(u, v):
                k = np.isfinite(u)
                return np.corrcoef(u[k], v[k])[0, 1] if k.sum() > 10 and np.std(u[k]) > 1e-9 and np.std(v[k]) > 1e-9 else float("nan")
            rx, ry = rcorr(hx, ax), rcorr(vy, ay)
            print(f"Caméra contre point-cible (phases « olhar ») : |r| horizontal {abs(rx):.2f}, vertical {abs(ry):.2f}  "
                  f"(> 0,8 = la caméra suit bien le regard)")

    print("\nMoyennes de la caméra par phase (vérifier qu'elles ont du sens) :")
    print(f"{'phase':12s} {'n':>5s} {'hx':>7s} {'vy':>7s} {'bouche':>6s} {'sourc.':>6s}")
    for nome in dict.fromkeys(z["fase_nomes"]):
        m = _mask_phases(z, ct, {nome})
        if m.sum():
            print(f"{nome:12s} {m.sum():5d} {np.nanmean(z['cam_hx'][m]):7.3f} {np.nanmean(z['cam_vy'][m]):7.3f} "
                  f"{np.nanmean(z['cam_jaw_open'][m]):6.2f} {np.nanmean(z['cam_brow_up'][m]):6.2f}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nome", default="anonimo", help="qui enregistre (sert à séparer entraînement/test par personne)")
    ap.add_argument("--sessao", type=int, default=1, help="numéro de la session")
    ap.add_argument("--reps", type=int, default=2, help="nombre de répétitions du scénario (2 ≈ 4,5 min)")
    ap.add_argument("--idioma", choices=["fr", "pt"], default="fr", help="langue des mots affichés")
    ap.add_argument("--seed", type=int, default=None, help="graine de l'ordre des positions du point")
    ap.add_argument("--out", help="fichier de sortie (défaut : dados/<nome>_s<sessao>_<date>.npz)")
    ap.add_argument("--stream-name", default=None, help="nom du flux LSL (défaut : premier flux de type EEG)")
    ap.add_argument("--cam-index", type=int, default=0)
    ap.add_argument("--sim", action="store_true", help="caméra factice (pour tester sans webcam)")
    ap.add_argument("--sem-janela", action="store_true", help="pas de grande fenêtre, seulement le texte du terminal")
    ap.add_argument("--rapido", action="store_true", help="scénario 5 fois plus court (uniquement pour tester le programme)")
    ap.add_argument("--verificar", metavar="FICHIER", help="vérifie seulement un .npz déjà enregistré")
    args = ap.parse_args()
    args.escala = 0.2 if args.rapido else 1.0
    if args.verificar:
        sys.exit(0 if verificar(args.verificar) else 1)
    gravar(args)


if __name__ == "__main__":
    main()
