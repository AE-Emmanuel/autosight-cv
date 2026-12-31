
import time


class PredictionCache:

    def __init__(self, refresh_interval=1.0, expiry=3.0):
        self.cache = {}
        self.refresh_interval = refresh_interval
        self.expiry = expiry

    def update(self, cars, classifier):

        now = time.monotonic()

        # Remove inactive tracks
        self.cache = {
            track_id: entry
            for track_id, entry in self.cache.items()
            if now - entry["last_seen"] < self.expiry
        }

        pending = []

        # Identify vehicles requiring classification
        for car in cars:

            track_id = car["track_id"]

            if track_id is None:
                continue

            entry = self.cache.get(track_id)

            if entry is not None:
                entry["last_seen"] = now

            if (
                entry is None
                or now - entry["last_classified"]
                >= self.refresh_interval
            ):
                pending.append(car)

        # Classify only new or expired predictions
        if pending:

            predictions = classifier.classify_batch(
                [car["crop"] for car in pending],
                top_k=1
            )

            for car, prediction in zip(pending, predictions):
                print(
                    f"\n[{time.strftime('%H:%M:%S')}] "
                    f"Vehicle ID: {car['track_id']}"
                    f" | Detection: {car['confidence']:.1%}"
                )

                for rank, item in enumerate(prediction, start=1):
                    label = item["label"].replace("_", " ")
                    score = item["confidence"]

                    print(f"  {rank}. {label} — {score:.2%}", flush=True)

                self.cache[car["track_id"]] = {
                    "prediction": prediction[0],
                    "last_classified": now,
                    "last_seen": now
                }

        # Attach cached predictions to current detections
        for car in cars:

            entry = self.cache.get(car["track_id"])

            if entry is not None:
                car["prediction"] = entry["prediction"]

        return len(pending)
