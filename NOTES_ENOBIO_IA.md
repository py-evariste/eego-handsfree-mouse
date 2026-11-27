# Notes : adaptation à l'Enobio 8 (NIC2) et préparation de l'IA

Ce document accompagne la pull request. Il explique ce qui a été modifié par rapport au projet d'origine (souris mains
libres avec l'amplificateur eego), ce qui a été testé (et le résultat réel), et ce qu'il reste à faire.

## 1. Contexte

- **Projet d'origine** : souris mains libres sous Windows. L'EOG (regard) déplace le curseur, l'EMG (dents, sourcils)
  clique. Tout est à base de règles mathématiques, sans IA, avec l'amplificateur eego EE-410 (SDK C).
- **Changement de matériel** : l'équipement est maintenant un **Neuroelectrics Enobio 8** piloté par **NIC2** (v2.1.4.4),
  qui publie les signaux en **LSL** (Lab Streaming Layer).
- **Phase 1** : vérifier que la chaîne existante (sans IA) déplace encore la souris avec l'Enobio.
- **Phase 2 (cours d'IA)** : un CNN sur des spectrogrammes pour reconnaître le geste, puis éventuellement de
  l'apprentissage profond pour le traitement du signal. Idée de l'enseignant pour la base de données : enregistrer
  plusieurs fois avec les 5 membres du groupe et utiliser **MediaPipe Face comme source d'étiquettes** (le regard, la
  bouche, les sourcils vus par la caméra servent de « vérité terrain » pour les signaux de l'Enobio).

## 2. Modifications par rapport à l'original

| Fichier | Modification | Logique changée ? |
|---|---|---|
| `config.py` | `DEVICE` (variable d'environnement `EEG_DEVICE`), dictionnaire `ENOBIO` (flux LSL, dérivations `5pads` / `9pads`), `EMG_BAND` = 30–110 Hz pour l'Enobio (bande passante 0–125 Hz) | oui |
| `source.py` | nouvelle classe `EnobioSource` (lit le flux LSL avec `pylsl`, calcule les signaux bipolaires en soustrayant deux voies, vérifie le nombre de voies et la fréquence) ; `make_source()` choisit simulation / Enobio / eego | oui |
| `camera_mouse.py` | `JawClicks` utilise `make_source()` au lieu de `EegoSource` (eego ou Enobio selon `config.DEVICE`) | oui (2 lignes) |
| `mouse_control.py` | option `--no-jaw` (tester le regard seul) ; la barre « dents » ne plante plus si la valeur est NaN | oui |
| `calibration.py` | les phases vides (< 50 échantillons) sont ignorées : le flux pouvait s'interrompre pendant une phase et la médiane d'une liste vide (NaN) contaminait les seuils `jaw_hi` / `jaw_lo` | oui (1 ligne) |
| `camera.py` | paramètres optionnels `clock` (horloge commune avec l'Enobio) et `blendshapes` (ajoute `jaw_open`, `brow_up`, `brow_down`) ; sans ces paramètres le comportement est identique | oui, rétrocompatible |
| `calibrate.py`, `controller.py`, `dsp.py`, `eego.py` | **uniquement des commentaires / docstrings en français** pour expliquer le code (aucune ligne de logique modifiée) | non |

Valeur par défaut : `DEVICE` vaut `"enobio"` dans cette branche. **À revoir avant fusion** : cela change le défaut pour
les autres membres qui utilisent l'eego (voir §6).

### Fichiers ajoutés

| Fichier | Rôle |
|---|---|
| `check_enobio.py` | autotest de l'Enobio via NIC2 : liste les flux LSL, mesure fréquence / niveau par voie, montre les 4 signaux dérivés |
| `sim_nic.py` | faux NIC2 (flux LSL « SimNIC-EEG », 8 voies, 500 Hz) pour tester sans appareil |
| `preparar_teste.py` | vérification avant test : le flux envoie des données, bruit au repos, `calibration.json` valide ; affiche la commande à lancer |
| `gravar_sync.py` | enregistrement synchronisé Enobio + caméra (même horloge LSL) suivant un scénario affiché en plein écran ; sauvegarde un `.npz` dans `dados/` |
| `comparar_ao_vivo.py` | compare en direct l'EOG horizontal et le regard de la caméra (corrélation `|r|` et pente en µV), sans réseau de neurones |
| `ml/features.py` | fenêtre de signal -> spectrogrammes (une image par voie) |
| `ml/model.py` | `moveCNN` : CNN 2D avec deux têtes (geste : repos / dents / sourcils ; regard x, y dans [-1, 1]) |
| `ml/test_ml.py` | entraînement de bout en bout sur des données **factices** (vérifie seulement que le code tourne) |

Remarque : certains noms de fichiers, d'options et de variables restent en portugais (`gravar_sync.py`, `--nome`,
`--sessao`, `dados/`...). Les commentaires et les messages affichés sont en français. À renommer si le groupe le souhaite.

`calibration.json`, `*.npz`, `models/` sont ignorés par `.gitignore` : les données et la calibration personnelles ne sont
pas versionnées.

## 3. Montage et réglages Enobio utilisés

- **Montage `5pads`** : 4 électrodes adhésives (type gel) + CMS/DRL à l'oreille. Canaux NIC2 1 à 4 = voies 0 à 3 du code :
  voie 0 = coin externe de l'œil droit, voie 1 = coin externe de l'œil gauche, voie 2 = au-dessus du sourcil gauche,
  voie 3 = sous l'œil gauche.
  - `heog` = voie 0 − voie 1 ; `veog` = voie 2 − voie 3.
  - `jaw` et `brow` sont les hautes fréquences (30–110 Hz) de ces mêmes paires.
- **Montage `9pads`** (non testé) : `jaw` = voies 4 − 5 (masséter), `brow` = voies 6 − 7 (front). Activation :
  `EEGO_LAYOUT=9pads`.
- **NIC2** : protocole avec le **serveur LSL activé** (désactivé par défaut depuis la v2.1), flux
  `LSLOutletStreamName-EEG`, 8 voies, 500 Hz, µV, couplage DC. Le réglage « type d'électrode » (gel / sec) ne change que
  les plages d'impédance.
- La liaison Bluetooth demande un firmware de l'Enobio ≥ 1.2.51.

## 4. Ce qui a été testé (résultats réels)

Légende : ✅ fonctionne · ⚠️ partiel ou instable · ❌ ne fonctionne pas · ⏳ écrit mais jamais exécuté sur le vrai matériel

| Élément | État | Détail |
|---|---|---|
| Chaîne Enobio -> NIC2 -> LSL -> `EnobioSource` | ✅ | flux trouvé, 500 Hz, composante continue présente, 8 voies |
| `check_enobio.py` (matériel réel) | ✅ | mesures cohérentes ; sur simulateur aussi |
| Simulation (`sim_nic.py`, `--sim`) | ✅ | permet de tester la chaîne sans appareil |
| EOG horizontal | ✅ | dernière calibration : droite +55 µV, gauche −57 µV, bruit ≈ 1,4 µV ; une calibration précédente : ±91 µV, bruit 15 µV |
| Déplacement horizontal de la souris | ⚠️ | « fonctionne parfois » : réglages `--dead-zone` / `--speed` à affiner ; ne pas passer d'anciennes valeurs `--right-uv` / `--left-uv` (elles dépendent de la calibration) |
| EOG vertical | ❌ | instable : bruit 80–95 µV et dérive de plusieurs centaines de µV sur la dernière calibration (10 µV sur une précédente) ; cause probable : contact des électrodes verticales (hypothèse non confirmée). Contournement : `--up-uv 3000 --down-uv -3000` |
| Détection des dents (EMG) | ⚠️ | visible dans `live_view.py` ; mais seuil mal réglé : effort mesuré 11–18 µV pour un seuil de 18 µV, d'où des clics intempestifs et une **pause automatique** (dents « longues » > 1 s). `--no-jaw` pour tester le regard seul |
| Sourcils (EMG) en `5pads` | ❌ | le signal suit celui des dents (diaphonie : l'électrode de la joue est près du masséter) ; geste désactivé (`--no-brow`) |
| Bug NaN de la calibration | ✅ | cause identifiée (phase vide) et corrigée ; la calibration suivante a des seuils valides |
| `gravar_sync.py` : synchronisation | ✅ | vérifiée avec la **vraie webcam + EEG simulé** : EEG 500,0 Hz, caméra 30 img/s, recouvrement complet des horloges (scénario `--rapido`) |
| `gravar_sync.py` : étiquettes de la caméra | ⚠️ | le test `--rapido` (phases de 1 s) ne sépare pas les phases (bouche 0,27 contre 0,14 au repos, sourcils sans écart, `hx` quasi constant) : à refaire avec le scénario complet |
| `gravar_sync.py` : fenêtre plein écran, avec l'Enobio réel | ⏳ | rendu de l'image vérifié ; jamais lancé sur Windows avec l'Enobio |
| `comparar_ao_vivo.py` | ⏳ | simulation : \|r\| = 1,00 et pente 333 µV/unité conformes à la valeur simulée ; pas encore avec le vrai matériel |
| `preparar_teste.py` | ⏳ | testé en simulation (détecte bien l'ancien `calibration.json` avec NaN) ; pas encore avec l'Enobio |
| `ml/features.py` | ✅ | forme (4, 17, 12) ; pics à 46,9 Hz et 101,6 Hz pour des sinusoïdes de 50 et 100 Hz |
| `ml/model.py`, `ml/test_ml.py` | ⏳ | `moveCNN` écrit ; `test_ml.py` compilé mais **pas encore exécuté** avec PyTorch ; aucune donnée réelle utilisée |
| `camera_mouse.py` avec l'Enobio (clics par les dents) | ⏳ | modifié (`make_source`) mais non testé |

## 5. Ce qu'il reste à faire

**Phase 1 : valider la souris sans IA**
1. Bien refixer les électrodes verticales, recalibrer, et vérifier que le bruit vertical est < 30 µV (`preparar_teste.py`).
2. Tester `python mouse_control.py --no-brow --no-jaw --dry-run`, puis sans `--dry-run` ; ajuster `--dead-zone`, `--speed`.
3. Régler le seuil des dents (`jaw_hi`) pour supprimer les faux clics et la pause automatique ; vérifier clic gauche et pause.
4. Essayer le montage `9pads` pour obtenir un vrai signal sourcils (indépendant des dents).
5. Lancer `comparar_ao_vivo.py` avec le matériel réel : \|r\| et pente donnent la qualité de l'EOG par rapport à la caméra.

**Phase 2 : IA**
6. Lancer `gravar_sync.py` **sans `--rapido`** avec l'Enobio réel et lire le tableau final ; décider ce que la caméra peut
   étiqueter (regard, bouche) et ce qui vient du scénario (dents, sourcils : la caméra ne voit pas la contraction).
7. Enregistrer plusieurs sessions avec les 5 membres (`--nome`, `--sessao`).
8. Écrire (non fait) le script qui découpe les enregistrements en fenêtres (par exemple 0,5 s avec recouvrement), aligne
   chaque fenêtre sur l'étiquette de la caméra, retire la moyenne de chaque fenêtre (l'Enobio a une composante continue
   d'environ −9000 µV) et équilibre les classes (le repos domine).
9. Entraîner `ml/model.py` ; **séparer entraînement / test par personne ou par session, jamais par fenêtre** (des fenêtres
   voisines sont presque identiques et gonflent artificiellement le score). Évaluation : « leave-one-person-out »,
   précision par classe, faux clics par minute, latence.
10. Intégrer le modèle dans `controller.py` (en remplacement de `EmgGesture`), puis la tête « regard » ; éventuellement le
    traitement du signal par apprentissage profond.

**À décider avant la fusion**
- Valeur par défaut de `DEVICE` (`"enobio"` ici ; l'original utilisait l'eego).
- Noms de fichiers et d'options en portugais à renommer ou non.
- Fichier d'étiquettes de la caméra : `hx`/`vy` sont des positions relatives de l'iris dans l'œil, pas des pixels d'écran ;
  les convertir demanderait la calibration d'écran de `camera_mouse.py`.

## 6. Commandes utiles

```
python sim_nic.py                      # faux NIC2 (autre terminal), pour tester sans appareil
python check_enobio.py --seconds 10    # le flux envoie-t-il des données ?
python calibrate.py                    # calibration guidée (serrer fort les dents dans les phases orange)
python preparar_teste.py               # vérification complète avant de tester la souris
python mouse_control.py --no-brow --no-jaw --up-uv 3000 --down-uv -3000 --dry-run   # regard seul, sans bouger la souris
python comparar_ao_vivo.py             # EOG contre caméra, en direct
python gravar_sync.py --nome ana --sessao 1   # enregistrement synchronisé (--sim pour une caméra factice)
```

## 7. Limites connues

- Toutes les mesures viennent d'une seule personne et de quelques sessions : les valeurs ne se généralisent pas encore.
- La composante continue de l'EOG dérive : le contrôleur suit la ligne de base, mais une électrode mal fixée suffit à
  rendre l'axe inutilisable (cas du vertical).
- En `5pads`, les dents et le regard horizontal partagent la même paire d'électrodes : le regard sur le côté peut faire
  monter l'enveloppe des « dents ».
