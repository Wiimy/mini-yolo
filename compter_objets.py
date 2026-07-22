"""

Usage :
    python compter_objets.py --source images/exemple.jpg
"""

import argparse
from collections import Counter

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.predict(source=args.source, conf=args.conf)

    compteur = Counter()
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = r.names[cls_id]
            compteur[label] += 1

    print("\nRésumé des objets détectés :")
    if not compteur:
        print("  Aucun objet détecté.")
    for label, count in compteur.most_common():
        print(f"  {label} : {count}")


if __name__ == "__main__":
    main()
