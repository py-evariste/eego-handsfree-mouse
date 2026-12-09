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

## 8. Mise à jour du 9 décembre : base de données, comparaison des modèles, utilisation en direct

**Nouveaux fichiers**

| Fichier | Rôle | Testé ? |
|---|---|---|
| `gravar_sync.py` | enregistrement guidé (point-cible pour le regard, couleurs et bips pour les gestes) | oui, sur l'Enobio réel (265 s, caméra et EEG synchronisés, corrélation caméra/cible 0,87 / 0,83) |
| `montar_base.py` | découpe les enregistrements en fenêtres de 0,5 s et fabrique `base.npz` (`X` spectrogrammes, `seq` séquences, `niv`, `env`, `gesto`, `olhar`, `fase`) | oui |
| `ml/baseline.py` | vérifie si les signaux sont assez clairs avant d'entraîner | oui |
| `plotar_espectrogramas.py` | figures des spectrogrammes (exemple + moyenne par classe, enregistrement entier) | oui (dans un environnement de test) |
| `ml/treino_comparacao.ipynb` | notebook Colab : règle, CNN, LSTM, CNN+LSTM, validation croisée par phases ou par groupe ; exporte `modelo_*.pt` | non exécuté avec PyTorch par l'auteur de ce fichier : à valider |
| `ml/modelos.py` | les réseaux PyTorch (même fichier pour le notebook et pour `mouse_ia.py`) | formes vérifiées dans le notebook seulement |
| `ml/tempo_real.py` | fenêtre glissante temps réel + contrôle de la souris à partir des prédictions (sans PyTorch) | oui : reproduit les 1748 fenêtres de la base (écart < 1e-3), 1 action par répétition de geste avec des prédictions parfaites |
| `mouse_ia.py` | utilise le modèle entraîné pour bouger la souris et cliquer | **non testé** (ni PyTorch ni Windows dans l'environnement de test) |

**Résultats (une personne, une session, 79 phases ; à refaire avec plus de données)**
- Gestes : règle, CNN, LSTM et CNN+LSTM font tous ≈ 0,95 de précision équilibrée (différences dans le bruit).
- Regard (R² sur des phases jamais vues) : règle (Ridge sur le niveau EOG) 0,61 / 0,51 ; CNN négatif ; LSTM ≈ 0,25 ; CNN+LSTM 0,66 / −0,33. Le spectrogramme efface le signe et le niveau continu de l'EOG.

**Passe-haut EOG (nouveau, désactivé par défaut)** : `config.EOG_HIGHPASS` (variable d'environnement `EEG_EOG_HP`, par ex. 0.05 Hz)
ajoute un passe-haut très lent dans `dsp.RealtimeProcessor`. Il enlève la dérive de l'EOG (centaines de µV), mais un regard tenu décroît
avec une constante de temps d'environ 3 s. La même valeur doit être utilisée à la calibration (`calibration.json` la mémorise, `mouse_control.py`
refuse sinon), à la fabrication de la base (`montar_base.py --passa-alta`, 0.05 par défaut) et dans `mouse_ia.py` (lue dans le modèle).
Effet sur le contrôleur à règles non mesuré : à tester.

**Bug corrigé** : l'état initial du passe-haut de la première version de `montar_base.py` était transposé (transitoire de plusieurs secondes sur la voie verticale au début de chaque enregistrement) ; régénérer les bases faites avant cette mise à jour.

**À faire**
- Plus de sessions (soi-même et les autres membres) puis relancer le notebook : avec 2 groupes ou plus, l'évaluation se fait sur un groupe jamais vu.
- Valider `mouse_ia.py` sur le matériel (d'abord `--dry-run`, puis `--so-gestos` et `--so-olhar` séparément) et ajuster `--seuil`, `--vitesse`, `--zone-morte`.
- Fusion : ne pas oublier que le chemin « règle » reste le seul validé en direct.


## 9. Résultats entre sessions et nouvelle direction (9 déc., fin du labo)

**Résultat important.** Validation « une session jamais vue » (4 sessions s2-s5, même personne), tableau du notebook :

| | précision équilibrée gestes | R² regard x / y |
|---|---|---|
| Règle (4 nombres) | 0,44 | -0,62 / -3,95 |
| CNN | 0,55 | -0,49 / -0,25 |
| LSTM | 0,48 | -0,28 / 0,07 |
| CNN+LSTM | 0,53 | -0,41 / -0,06 |

Avec la normalisation par repos de chaque session : gestes 0,59 (règle) / 0,45 (CNN) / **0,64 (LSTM)** / 0,46 (CNN+LSTM) ; regard toujours négatif. Les 0,95 d'avant mesuraient
« même session, phases différentes » : optimiste. Diagnostic : le niveau de repos change beaucoup d'une session à l'autre (enveloppe EMG de la mâchoire 0,54 à 3,37 ;
niveau de l'EOG de -31 à -5052 µV), même sans toucher aux électrodes. Ce n'est pas un bug de code.

**Idées du professeur, implémentées (non testées sur de vraies données, PyTorch jamais exécuté dans mon environnement) :**
1. *Normalisation par repos* : `ml/normalisation.py` (utilisé par le notebook ET par `mouse_ia.py`, qui calibre 10 s de repos au démarrage).
2. *Gravation équilibrée* : `gravar_sync.py` a un nouveau mode « direcoes » (point immobile 6 s à gauche / droite (x2) / haut / bas, retours au centre). Scénario ≈ 280 s.
3. *Direction au lieu de coordonnées* : 5 classes (centro, esquerda, direita, cima, baixo) ; le curseur avance par petits pas (`--vitesse`, 150 px/s).
4. *Softmax* au lieu de tanh : têtes de classification, entropie croisée pondérée (`ml/modelos.py`).
5. *Précision et rappel* par geste et par direction + matrices de confusion (notebook, `resultats_direcao.png`).
6. *Priorité* : faire bouger le curseur avec le réseau (`python mouse_ia.py --modelo ... --so-olhar`), cliquer ensuite.

**Risques connus.** (a) Le passe-haut EOG de 0,05 Hz fait décroître le niveau d'un regard maintenu (tau ≈ 3 s) : un regard tenu 6 s est plus difficile à lire dans la
seconde moitié. À essayer : `python montar_base.py ... --passa-alta 0.02` (puis comparer). (b) Les anciennes bases `base.npz` ne contiennent pas les directions utiles : il faut
refaire des sessions avec le nouveau scénario. (c) Les anciens modèles `.pt` (têtes « regard x, y ») ne sont plus compatibles avec `mouse_ia.py`.


## 10. Compromis retenus après le bilan du 9 décembre (note pour le binôme)

Tout ce qui suit a été vérifié sur des **données synthétiques** (`ml/sessao_sintetica.py`, 4 sessions d'entraînement + 1 session
jamais vue) : le notebook tourne de bout en bout avec PyTorch (CPU), et la chaîne de `mouse_ia.py` a été rejouée hors ligne sur la
session jamais vue (`ml/rejouer_session.py`). Les chiffres synthétiques valident le CODE, pas les performances réelles.

| Point du bilan | Décision | Raison |
|---|---|---|
| Fenêtres 0,5 s / pas 0,1 s, jamais mélangées entre entraînement et test | gardé | correct ; l'évaluation par session jamais vue est la bonne |
| Comparaison règle / CNN / LSTM / CNN+LSTM | gardé | demandé par le professeur. Nuance : la CNN et la CNN+LSTM reçoivent aussi `niv` (niveau de l'EOG), donc « le spectrogramme perd le signe » ne suffit pas à choisir le LSTM. En synthétique, direction : règle 0,66, CNN 0,65, LSTM 0,64, CNN+LSTM 0,68 : choisir sur les vraies données et sur l'évaluation en continu |
| Normalisation par le repos de chaque session | gardé, **modifié** | le 0,64 du LSTM utilisait TOUS les repos de la session de test, y compris ceux de la fin (information du futur) : optimiste. Maintenant seul le 1er repos (`calib` dans `base.npz`) sert, comme les 10 s de calibration de `mouse_ia.py`. S'attendre à un chiffre plus bas sur les vraies données |
| Mode « direcoes » avec maintiens de 6 s | **remplacé** par 10 maintiens de 3 s | avec le passe-haut de 0,05 Hz (tau 3,2 s), un regard tenu retombe (≈ 25 % du niveau après 3 s, encore moins après 6 s) et le retour au centre dépasse du côté opposé : en simulation, même un classifieur parfait n'atteint que 0,44 avec 6 s, 0,94 avec 3 s. Plus de saccades = aussi plus d'exemples indépendants |
| Passe-haut 0,02 Hz « à tester » | outil ajouté : `ml/choisir_passe_haut.py` | il compare plusieurs fréquences sur les enregistrements réels. En synthétique, 0,03 Hz donne la même précision que 0,05 et un regard tenu qui retombe beaucoup moins (0,66 contre 0,25), mais la dérive simulée est inventée : décider sur les vraies données. Garder la même valeur partout (montar_base, modèle, mouse_ia) |
| 5 classes de direction, curseur par petits pas, softmax | gardé | plus simple et plus robuste que la régression de coordonnées (R² négatif entre sessions) |
| Précision / rappel par classe, matrices de confusion | gardé + complété | ajout de l'évaluation **en continu** (faux clics / min, gestes détectés, curseur) : une bonne précision par fenêtre ne dit pas combien de faux clics il y aura |
| Geste « boca » | **retiré** (`GARDER_BOCA = False`) | en 5pads, rappel 0,01 à 0,28 dans vos résultats Colab : la bouche ouverte ne se voit presque pas dans ces dérivations. La pause se fait comme dans le contrôleur à règles : serrer les dents longtemps |
| Priorité : le curseur d'abord (`--so-olhar`) | gardé | c'est aussi le point le plus faible : voir ci-dessous |

**Bugs trouvés en rejouant (corrigés dans cette PR)**
1. *Pause au lieu de clic.* Sans « boca », un serrage de plus de 1 s mettait en pause. Or dans `gravar_sync.py` un « dentes » dure
   1,5 s : le rejeu de la session jamais vue donnait **0 clic sur 12 et 12 pauses**. Seuil porté à **2 s** (`ControleIA.APPUI_LONG`,
   option `--appui-long` de `mouse_ia.py`) : 12 clics sur 12, 0 faux clic.
2. *Évaluation en continu du notebook.* Les fenêtres de la base ont des trous au début de chaque phase ; le rejeu recommençait à
   chaque trou et perdait le clic des dents (envoyé au relâchement) : « dentes 0,00 » même avec un modèle parfait. Corrigé (1,00).
   Une pause pendant « dentes » compte maintenant comme un raté.

**Rejeu hors ligne de la session synthétique jamais vue (CNN+LSTM, 8 époques)**

| | résultat |
|---|---|
| dents (clic gauche) | 12 / 12 |
| sourcils (clic droit) | 12 / 12 |
| faux clics / pauses | 0 / min |
| curseur, point au bord | bonne direction 69 % du temps, mauvaise 1 %, immobile le reste |
| curseur, regard au centre | **bouge 29 % du temps** (idéal 0) |

Le dernier chiffre est le problème principal : le curseur dérive quand on regarde le centre, surtout juste après un retour au centre
(dépassement du passe-haut). `--seuil-dir` règle le compromis : 0,75 -> 20 % au centre mais 48 % de bonne direction au bord ;
0,85 -> 14 % / 29 %. À régler sur les vraies données avec `ml/rejouer_session.py`, avant de tester en direct.

**Procédure proposée**
1. Réenregistrer (nouveau scénario, ≈ 4,7 min) au moins 3 sessions, sans toucher aux électrodes pendant une session.
2. `python ml/choisir_passe_haut.py dados/*.npz` -> choisir la fréquence, puis `python montar_base.py dados/*.npz --passa-alta F`.
3. Notebook **du dépôt** (`ml/treino_comparacao.ipynb`, envoyer aussi `ml/tempo_real.py` et `ml/normalisation.py` dans Colab). Le
   Colab partagé sur Drive est une ancienne version (régression de coordonnées) : ne plus l'utiliser.
4. Entraîner sans une session, puis `python ml/rejouer_session.py --modelo modelo_X.pt dados/<session_exclue>.npz` : ce sont les
   chiffres à présenter, et ceux qui disent si on peut passer au direct (`mouse_ia.py --dry-run --so-olhar`).
