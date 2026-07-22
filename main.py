"""
Mini projet - Détection d'objets avec YOLO (Ultralytics YOLOv8)

"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Détection d'objets avec YOLOv8")
    parser.add_argument(
        "--source",
        type=str,
        default="images/exemple.jpg",
        help="Image, vidéo, dossier, ou index webcam (ex: 0)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Modèle YOLO à utiliser (yolov8n.pt = le plus léger/rapide)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Seuil de confiance minimum pour afficher une détection",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Dossier où sauvegarder les résultats",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Afficher les résultats dans une fenêtre (webcam/vidéo)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Gérer le cas webcam (source = "0", "1", ...)
    source = args.source
    if source.isdigit():
        source = int(source)

    print(f"Chargement du modèle : {args.model}")
    model = YOLO(args.model)

    print(f"Traitement de la source : {source}")
    results = model.predict(
        source=source,
        conf=args.conf,
        save=True,
        project=args.output,
        name="detections",
        show=args.show,
        exist_ok=True,
    )

    # Affiche un résumé texte des objets détectés
    for r in results:
        names = r.names
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            print("Aucun objet détecté.")
            continue

        print(f"\n{len(boxes)} objet(s) détecté(s) :")
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = names[cls_id]
            print(f"  - {label} (confiance : {conf:.2f})")

    save_dir = Path(args.output) / "detections"
    print(f"\nRésultats sauvegardés dans : {save_dir.resolve()}")


if __name__ == "__main__":
    main()
