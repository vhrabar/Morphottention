import albumentations as A
from albumentations.pytorch import ToTensorV2

# TODO: Fix normalization based on dataset stats
_NORMALIZE = A.Normalize(max_pixel_value=255.0)


def augmenter(img_size: int) -> A.Compose:
    return A.Compose(
        [
            A.PadIfNeeded(min_height=img_size + 8, min_width=img_size + 8, border_mode=0),
            A.RandomCrop(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
            A.Affine(translate_percent=0.05, scale=(0.95, 1.05), rotate=(-10, 10), p=0.3),
            A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(4, 8), hole_width_range=(4, 8), fill=0, p=0.25),
            _NORMALIZE,
            ToTensorV2(),
        ]
    )


def eval_transform(img_size: int) -> A.Compose:
    return A.Compose(
        [
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0),
            A.CenterCrop(img_size, img_size),
            _NORMALIZE,
            ToTensorV2(),
        ]
    )
