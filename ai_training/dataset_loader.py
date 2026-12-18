
from pathlib import Path

import pandas as pd
import torch

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "IU_Chest_XRay"
    / "processed"
    / "metadata.csv"
)

VALID_SPLITS = [
    "train",
    "validation",
    "calibration",
    "test"
]

# BioMedCLIP / CLIP image normalization
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class IUChestXRayDataset(Dataset):

    def __init__(
        self,
        split="train",
        image_size=224,
        metadata_path=METADATA_PATH
    ):

        if split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split: {split}. Choose from {VALID_SPLITS}"
            )

        self.metadata_path = Path(metadata_path)
        self.project_root = PROJECT_ROOT
        self.image_size = image_size
        self.split = split

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {self.metadata_path}"
            )

        self.data = pd.read_csv(self.metadata_path)

        required_columns = [
            "image_path",
            "image_filename",
            "report_id",
            "impression",
            "split"
        ]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(
                    f"Required metadata column missing: {column}"
                )

        self.data = self.data[
            self.data["split"] == split
        ].copy()

        self.data["impression"] = (
            self.data["impression"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        self.data = self.data[
            self.data["impression"] != ""
        ].reset_index(drop=True)

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=CLIP_MEAN,
                std=CLIP_STD
            )
        ])

        if len(self.data) == 0:
            raise ValueError(
                f"No usable image-report pairs found for {split}"
            )

        print(f"\n{split.upper()} DATASET")
        print("Usable image-report pairs:", len(self.data))
        print(
            "Unique reports:",
            self.data["report_id"].nunique()
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        record = self.data.iloc[index]

        image_path = Path(str(record["image_path"]))

        if not image_path.is_absolute():
            image_path = self.project_root / image_path

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:

            with Image.open(image_path) as original_image:

                image = original_image.convert("RGB")

                image = ImageOps.pad(
                    image,
                    (self.image_size, self.image_size),
                    method=Image.Resampling.BICUBIC,
                    color=(0, 0, 0),
                    centering=(0.5, 0.5)
                )

                image_tensor = self.transform(image)

        except Exception as error:

            raise RuntimeError(
                f"Unable to load image: {image_path}"
            ) from error

        return {
            "image": image_tensor,
            "text": str(record["impression"]),
            "report_id": str(record["report_id"]),
            "image_filename": str(record["image_filename"])
        }


def get_data_loader(
    split="train",
    batch_size=4,
    image_size=224,
    shuffle=None,
    num_workers=0
):

    dataset = IUChestXRayDataset(
        split=split,
        image_size=image_size
    )

    if shuffle is None:
        shuffle = split == "train"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False
    )


if __name__ == "__main__":

    for split in VALID_SPLITS:

        loader = get_data_loader(
            split=split,
            batch_size=4,
            image_size=224,
            shuffle=False,
            num_workers=0
        )

        batch = next(iter(loader))

        print("\n" + "=" * 45)
        print("SPLIT:", split)
        print("IMAGE BATCH:", batch["image"].shape)
        print("IMAGE DATA TYPE:", batch["image"].dtype)
        print("IMAGE MIN:", batch["image"].min().item())
        print("IMAGE MAX:", batch["image"].max().item())
        print("REPORT IDS:", batch["report_id"])
        print("TEXT EXAMPLE:", batch["text"][0])
        print("IMAGE EXAMPLE:", batch["image_filename"][0])
