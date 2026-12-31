
import cv2
import time
import numpy as np

from detector import VehicleDetector


def main():

    detector = VehicleDetector()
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
