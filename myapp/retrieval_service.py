
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip

from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_FILE = (
    BASE_DIR / "ai_training" / "features"
    / "train_biomedclip_features.pt"
)

CHECKPOINT_FILE = (
    BASE_DIR / "ai_training" / "checkpoints"
    / "best_retrieval_multipositive.pth"
)

METADATA_FILE = (
    BASE_DIR / "dataset" / "IU_Chest_XRay"
    / "processed" / "metadata.csv"
)

MODEL_NAME = (
    "hf-hub:microsoft/"
    "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
)

DEVICE = torch.device("cpu")
torch.set_num_threads(4)


class ProjectionHead(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 512)
        )

        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

        nn.init.zeros_(self.network[2].weight)
        nn.init.zeros_(self.network[2].bias)

    def forward(self, x):

        projected = (
            x + self.residual_scale * self.network(x)
        )

        return F.normalize(projected, dim=1)


class RetrievalModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.image_projection = ProjectionHead()
        self.text_projection = ProjectionHead()


class MedicalRetrievalService:

    def __init__(self):

        self.device = DEVICE

        print("Loading BioMedCLIP...")

        self.clip_model, _, self.preprocess = (
            open_clip.create_model_and_transforms(
                MODEL_NAME,
                device=self.device
            )
        )

        self.clip_model.eval()

        print("Loading trained retrieval model...")

        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=self.device,
            weights_only=False
        )

        self.retrieval_model = RetrievalModel().to(
            self.device
        )

        self.retrieval_model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.retrieval_model.eval()

        print("Loading report features...")

        data = torch.load(
            FEATURE_FILE,
            map_location="cpu",
            weights_only=False
        )

        self.report_ids = []
        self.report_impressions = []
        report_features = []

        seen = set()

        for index, report_id in enumerate(
            data["report_ids"]
        ):

            report_id = str(report_id)

            if report_id in seen:
                continue

            seen.add(report_id)

            self.report_ids.append(report_id)

            self.report_impressions.append(
                str(data["impressions"][index])
            )

            report_features.append(
                data["text_features"][index].float()
            )

        report_features = torch.stack(
            report_features
        )

        report_features = F.normalize(
            report_features,
            dim=1
        )

        with torch.inference_mode():

            self.report_embeddings = (
                self.retrieval_model.text_projection(
                    report_features.to(self.device)
                )
            )

        self.metadata = pd.read_csv(
            METADATA_FILE
        )

        self.metadata["report_id"] = (
            self.metadata["report_id"].astype(str)
        )

        self.report_details = {}

        for _, row in self.metadata.iterrows():

            report_id = row["report_id"]

            if report_id not in self.report_details:

                self.report_details[report_id] = {
                    "findings": str(
                        row.get("findings", "")
                    ),
                    "impression": str(
                        row.get("impression", "")
                    )
                }

        print(
            "Retrieval ready. Reports:",
            len(self.report_ids)
        )

    def retrieve(self, image_path, top_k=5):

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image_tensor = self.preprocess(
            image
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():

            image_features = (
                self.clip_model.encode_image(
                    image_tensor
                ).float()
            )

            image_features = F.normalize(
                image_features,
                dim=1
            )

            projected_image = (
                self.retrieval_model.image_projection(
                    image_features
                )
            )

            similarities = (
                projected_image @ self.report_embeddings.T
            ).squeeze(0)

            top_k = min(
                top_k,
                len(self.report_ids)
            )

            scores, indices = torch.topk(
                similarities,
                k=top_k
            )

        results = []

        for score, index in zip(
            scores.tolist(),
            indices.tolist()
        ):

            report_id = self.report_ids[index]

            details = self.report_details.get(
                report_id,
                {}
            )

            results.append({
                "report_id": report_id,
                "similarity": round(score, 4),
                "impression": self.report_impressions[index],
                "findings": details.get(
                    "findings",
                    ""
                )
            })

        return results


retrieval_service = None


def get_retrieval_service():

    global retrieval_service

    if retrieval_service is None:

        retrieval_service = MedicalRetrievalService()

    return retrieval_service
