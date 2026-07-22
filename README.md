# Mini Projet — Détection d'objets avec YOLO (YOLOv8)

Projet prêt à l'emploi pour détecter des objets sur une image, une vidéo, un
dossier d'images ou en direct via webcam, en utilisant **Ultralytics YOLOv8**
avec un modèle pré-entraîné sur COCO (80 classes d'objets courants).

## 1. Installation

Il est recommandé d'utiliser un environnement virtuel.

```bash
# Créer et activer un environnement virtuel (optionnel mais conseillé)
python -m venv venv
source venv/bin/activate        # Sur Windows : venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

## 2. Ajouter une image de test

Place une image (jpg/png) dans le dossier `images/`, par exemple
`images/exemple.jpg`. Tu peux utiliser n'importe quelle photo contenant des
objets courants (personnes, voitures, animaux, objets du quotidien...).

## 3. Lancer la détection

```bash
# Sur une image
python main.py --source images/exemple.jpg

# Sur une vidéo
python main.py --source chemin/vers/video.mp4

# En direct via la webcam (0 = première webcam détectée)
python main.py --source 0 --show

# Sur tout un dossier d'images
python main.py --source images/
```

Options disponibles :

| Option      | Description                                          | Défaut           |
|-------------|-------------------------------------------------------|-------------------|
| `--source`  | Image, vidéo, dossier ou index webcam                | `images/exemple.jpg` |
| `--model`   | Modèle YOLO (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`...) | `yolov8n.pt`      |
| `--conf`    | Seuil de confiance (entre 0 et 1)                    | `0.25`            |
| `--output`  | Dossier de sauvegarde des résultats                  | `outputs`         |
| `--show`    | Afficher une fenêtre live (utile pour webcam/vidéo)  | désactivé         |

Les modèles vont du plus léger/rapide (`yolov8n`) au plus précis/lourd
(`yolov8x`). Pour débuter, `yolov8n.pt` est largement suffisant.

Le modèle est téléchargé automatiquement au premier lancement (quelques Mo).

## 4. Résultats

Les images/vidéos annotées (avec les boîtes englobantes et labels) sont
sauvegardées dans `outputs/detections/`. Le script affiche aussi dans le
terminal la liste des objets détectés avec leur score de confiance.

## 5. Bonus : compter les objets détectés

```bash
python compter_objets.py --source images/exemple.jpg
```

Affiche un résumé du type :
```
Résumé des objets détectés :
  personne : 3
  voiture : 2
  chien : 1
```

## 6. Aller plus loin

- **Entraîner sur tes propres classes** : Ultralytics permet de fine-tuner
  facilement le modèle sur un dataset personnalisé (voir la doc officielle :
  https://docs.ultralytics.com/modes/train/).
- **Changer de modèle** : essaie `yolov8s.pt` ou `yolov8m.pt` pour plus de
  précision (mais plus lent).
- **Exporter le modèle** : vers ONNX, TensorRT, etc. pour le déployer sur
  d'autres plateformes (`model.export(format="onnx")`).

## Structure du projet

```
mini-yolo-project/
├── main.py              # Script principal de détection
├── compter_objets.py    # Script bonus : compte les objets par classe
├── requirements.txt     # Dépendances Python
├── images/              # Place tes images ici
└── outputs/             # Résultats générés (créé automatiquement)
```
