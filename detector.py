
import cv2
import numpy as np
from ultralytics import YOLO


class VehicleDetector:

    def __init__(self, model_path="yolo26n-seg.pt", confidence=0.35):
        self.model = YOLO(model_path)
        self.confidence = confidence

        self.car_ids = [
            class_id
            for class_id, name in self.model.names.items()
            if name == "car"
        ]

    def detect(self, frame):

        result = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=self.car_ids,
            conf=self.confidence,
            retina_masks=True,
            verbose=False
        )[0]

        annotated_frame = result.plot(
            boxes=False,
            labels=False,
            masks=True
        )
        car_crops = []

        if result.masks is None:
            return annotated_frame, car_crops

        original = result.orig_img
        height, width = original.shape[:2]

        masks = result.masks.data.cpu().numpy()

        for i, box in enumerate(result.boxes):

            coords = box.xyxy[0].tolist()

            x1, y1 = map(int, np.floor(coords[:2]))
            x2, y2 = map(int, np.ceil(coords[2:]))

            # Keep coordinates within image boundaries
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)

            if x2 <= x1 or y2 <= y1:
                continue

            # Extract rectangular crop
            crop = original[y1:y2, x1:x2].copy()

            # Extract corresponding binary mask
            mask = masks[i, y1:y2, x1:x2]
            mask = (mask > 0).astype(np.uint8) * 255

            # Remove background
            masked_crop = cv2.bitwise_and(
                crop, crop, mask=mask
            )

            car_crops.append({
                "track_id": (
                    int(box.id.item())
                    if box.id is not None else None
                ),
                "bbox": (x1, y1, x2, y2),
                "confidence": box.conf.item(),
                "crop": crop,
                "masked_crop": masked_crop
            })

        return annotated_frame, car_crops
