from transformers import ViTModel


def google_vit() -> ViTModel:
    return ViTModel.from_pretrained(
        "google/vit-base-patch16-224", add_pooling_layer=False
    )


def google_vit_large() -> ViTModel:
    # same pretraining as google_vit (ImageNet-21k, fine-tuned on ImageNet-1k, 224 px),
    # 3.5x larger: 24 layers, hidden size 1024, ~300M parameters
    return ViTModel.from_pretrained(
        "google/vit-large-patch16-224", add_pooling_layer=False
    )
