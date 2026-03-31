import torch
from torchvision import models, transforms
from PIL import Image


class ImagePredictor:
    def __init__(self, model_name="resnet18", pretrained=True, topk=3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.topk = topk

        if model_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.model = models.resnet18(weights=weights)
            self.labels = weights.meta["categories"] if weights else None
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        self.model.eval()
        self.model.to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            top_probs, top_idxs = torch.topk(probs, self.topk)

        results = []
        for prob, idx in zip(top_probs, top_idxs):
            label = self.labels[idx.item()] if self.labels else str(idx.item())
            results.append({
                "label": label,
                "probability": round(prob.item(), 4)
            })

        return results