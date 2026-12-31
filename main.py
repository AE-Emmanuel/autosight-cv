
import cv2
import time
import numpy as np
from classifier import VehicleClassifier
from detector import VehicleDetector
from prediction_cache import PredictionCache


def main():
    detector = VehicleDetector()
    classifier = VehicleClassifier()
    cache = PredictionCache()

    cam = cv2.VideoCapture(1)

    if not cam.isOpened():
        print("Unable to open camera.")
        cam.release()
        return

    try:
        while True:

            start = time.perf_counter()

            ret, frame = cam.read()

            if not ret:
                break

            annotated, cars = detector.detect(frame)

            classified_count = cache.update(cars, classifier)


            for car in cars:

                prediction = car.get("prediction")
                track_id = car["track_id"]

                x1, y1, x2, y2 = map(int, car["bbox"])

                if prediction is None:
                    color = (150, 150, 150)
                    text = f"ID {track_id} | Pending"

                else:
                    label = prediction["label"].replace("_", " ")
                    confidence = prediction["confidence"]

                    if confidence >= 0.5:
                        color = (0, 180, 0)
                    else:
                        color = (0, 165, 255)

                    text = (
                        f"ID {track_id} | "
                        f"{label} | {confidence:.0%}"
                    )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2 - 1, y2 - 1),
                    color,
                    2
                )

                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.5

                (tw, th), baseline = cv2.getTextSize(
                    text, font, scale, 1
                )

                height, width = annotated.shape[:2]

                if tw + 8 > width:
                    text = f"ID {track_id}"
                    (tw, th), baseline = cv2.getTextSize(
                        text, font, scale, 1
                    )

                tx = max(0, min(x1, width - tw - 8))
                ty = max(th + 5, y1 - 5)

                cv2.rectangle(
                    annotated,
                    (tx, ty - th - 5),
                    (tx + tw + 8, ty + baseline + 3),
                    color,
                    -1
                )

                cv2.putText(
                    annotated,
                    text,
                    (tx + 4, ty),
                    font,
                    scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )



            fps = 1 / (time.perf_counter() - start)

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | Cars: {len(cars)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("AutoSight-CV", annotated)

            if cars:
                best = max(
                    cars,
                    key=lambda car: car["confidence"]
                )

                preview = np.hstack([
                    best["crop"],
                    best["masked_crop"]
                ])

            else:
                preview = np.zeros(
                    (150, 300, 3), dtype=np.uint8
                )

            cv2.imshow("Original vs Segmented", preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
