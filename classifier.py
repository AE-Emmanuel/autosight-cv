
import cv2
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)


class VehicleClassifier:

    def __init__(
        self,
        model_id="todorristov/car_classification_model"
    ):

        self.device = (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.processor = AutoImageProcessor.from_pretrained(
            model_id
        )

        self.model = (
            AutoModelForImageClassification.from_pretrained(
                model_id,
                use_safetensors=True
            )
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def classify(self, crop, top_k=3):

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)

        logits = self.model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)

        scores, indices = probabilities[0].topk(top_k)

        return [
            {
                "label": self.model.config.id2label[idx],
                "confidence": score
            }
            for idx, score in zip(
                indices.tolist(),
                scores.tolist()
            )
        ]


if __name__ == "__main__":

    classifier = VehicleClassifier()

    image = cv2.imread("test.jpg")

    if image is not None:
        print(classifier.classify(image))
    else:
        print("Unable to load test image.")
