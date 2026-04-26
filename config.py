from pathlib import Path
import torch

class Config:
    # Пути
    original_dataset = Path("./data/original")
    augmented_dataset = Path("./data/augmented")
    synthetic_dataset = Path("./data/synthetic")
    synthetic_augmented_dataset = Path("./data/synthetic_augmented")  # Если будет создан
    output_dir = Path("./output_dino")
    
    # DINOv2
    dino_model = "facebook/dinov2-small"  # ViT-S/14
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 64
    num_workers = 4
    
    # Классы
    num_classes = 4
    class_names = ['defect_type1', 'defect_type2', 'defect_type3', 'defect_type4']
    
    # Флаг для использования synthetic_train вместо train
    use_synthetic_train = True  # True - использовать 6000 synthetic_train, False - обычный train (2519)

config = Config()