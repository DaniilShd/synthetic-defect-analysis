#!/usr/bin/env python3
"""
create_synthetic_augmented.py
Создаёт датасет: Synthetic + Augmentation
Аугментирует ВСЕ изображения из synthetic/train.
Val/Test копируются из original без изменений.
"""

import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import shutil
from tqdm import tqdm
import yaml

class SyntheticAugmentedCreator:
    def __init__(self, synthetic_path: Path, original_path: Path, output_path: Path):
        self.synthetic_path = Path(synthetic_path)
        self.original_path = Path(original_path)
        self.output_path = Path(output_path)
        
        # Все синтетические изображения в train
        self.synthetic_train_images = list((self.synthetic_path / "train" / "images").glob("*"))
        self.synthetic_train_labels = list((self.synthetic_path / "train" / "labels").glob("*.txt"))
        self.num_synthetic = len(self.synthetic_train_images)
        
        print(f"📊 Статистика:")
        print(f"   Синтетических изображений в train: {self.num_synthetic}")
        print(f"   Синтетических разметок в train: {len(self.synthetic_train_labels)}")
        print(f"   Все они будут аугментированы (1 аугментация на каждое изображение)")
    
    def get_light_augmentation_pipeline(self):
        """Лёгкие аугментации — не искажаем суть дефекта"""
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.95, 1.05),
                translate_percent=(-0.05, 0.05),
                rotate=(-5, 5),
                shear=(-2, 2),
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=20,
                p=0.3
            ),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.5,
            min_area=16
        ))
    
    def read_yolo_labels(self, label_path: Path):
        """Читает YOLO разметку с клиппированием"""
        bboxes = []
        class_labels = []
        
        if label_path.exists() and label_path.stat().st_size > 0:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(float(parts[0]))
                        x_center = np.clip(float(parts[1]), 0.0, 1.0)
                        y_center = np.clip(float(parts[2]), 0.0, 1.0)
                        width = np.clip(float(parts[3]), 0.0, 1.0)
                        height = np.clip(float(parts[4]), 0.0, 1.0)
                        
                        if width > 0.001 and height > 0.001:
                            bboxes.append([x_center, y_center, width, height])
                            class_labels.append(class_id)
        
        return bboxes, class_labels
    
    def write_yolo_labels(self, label_path: Path, bboxes, class_labels):
        """Записывает YOLO разметку с клиппированием"""
        with open(label_path, 'w') as f:
            for bbox, class_id in zip(bboxes, class_labels):
                x = np.clip(bbox[0], 0.0, 1.0)
                y = np.clip(bbox[1], 0.0, 1.0)
                w = np.clip(bbox[2], 0.0, 1.0)
                h = np.clip(bbox[3], 0.0, 1.0)
                if w > 0 and h > 0:
                    f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
    
    def augment_image_and_labels(self, image, bboxes, class_labels, transform):
        """Безопасная аугментация с проверкой bbox"""
        if bboxes:
            try:
                augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                aug_bboxes = augmented['bboxes']
                aug_labels = augmented['class_labels']
                
                # Фильтруем валидные bbox
                valid_bboxes = []
                valid_labels = []
                for bbox, label in zip(aug_bboxes, aug_labels):
                    x, y, w, h = bbox
                    if 0 <= x <= 1 and 0 <= y <= 1 and w > 0.001 and h > 0.001:
                        valid_bboxes.append(bbox)
                        valid_labels.append(label)
                
                return augmented['image'], valid_bboxes, valid_labels
            except:
                return image, bboxes, class_labels
        else:
            try:
                augmented = transform(image=image, bboxes=[], class_labels=[])
                return augmented['image'], [], []
            except:
                return image, [], []
    
    def create_dataset(self):
        print("\n🚀 Создание Synthetic+Augmented датасета...")
        
        # Создаём структуру папок
        for split in ['train', 'val', 'test']:
            (self.output_path / split / "images").mkdir(parents=True, exist_ok=True)
            (self.output_path / split / "labels").mkdir(parents=True, exist_ok=True)
        
        # Копируем val и test из original (не трогаем их)
        print("\n📁 Копирование val и test из original (без изменений)...")
        for split in ['val', 'test']:
            src_images = self.original_path / split / "images"
            src_labels = self.original_path / split / "labels"
            dst_images = self.output_path / split / "images"
            dst_labels = self.output_path / split / "labels"
            
            if src_images.exists():
                images = list(src_images.glob("*"))
                for img_path in tqdm(images, desc=f"  {split}/images"):
                    shutil.copy2(img_path, dst_images / img_path.name)
            
            if src_labels.exists():
                labels = list(src_labels.glob("*.txt"))
                for lbl_path in tqdm(labels, desc=f"  {split}/labels"):
                    shutil.copy2(lbl_path, dst_labels / lbl_path.name)
        
        # Аугментируем синтетические изображения
        print(f"\n🎨 Аугментация синтетических изображений ({self.num_synthetic} шт)...")
        transform = self.get_light_augmentation_pipeline()
        
        dst_train_images = self.output_path / "train" / "images"
        dst_train_labels = self.output_path / "train" / "labels"
        
        success_count = 0
        error_count = 0
        
        for img_path in tqdm(self.synthetic_train_images, desc="  Аугментация"):
            try:
                # Загружаем синтетическое изображение
                image = cv2.imread(str(img_path))
                if image is None:
                    error_count += 1
                    continue
                
                # Конвертируем BGR -> RGB для albumentations
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Путь к файлу разметки
                lbl_path = self.synthetic_path / "train" / "labels" / f"{img_path.stem}.txt"
                bboxes, class_labels = self.read_yolo_labels(lbl_path)
                
                # Применяем аугментации
                aug_image, aug_bboxes, aug_labels = self.augment_image_and_labels(
                    image, bboxes, class_labels, transform
                )
                
                # Сохраняем результат
                aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                
                output_img_path = dst_train_images / f"{img_path.stem}.jpg"
                output_lbl_path = dst_train_labels / f"{img_path.stem}.txt"
                
                cv2.imwrite(str(output_img_path), aug_image_bgr)
                
                if aug_bboxes:
                    self.write_yolo_labels(output_lbl_path, aug_bboxes, aug_labels)
                else:
                    output_lbl_path.touch()
                
                success_count += 1
                
            except:
                error_count += 1
                # В случае ошибки копируем оригинал
                try:
                    shutil.copy2(img_path, dst_train_images / img_path.name)
                    src_lbl = self.synthetic_path / "train" / "labels" / f"{img_path.stem}.txt"
                    if src_lbl.exists():
                        shutil.copy2(src_lbl, dst_train_labels / f"{img_path.stem}.txt")
                    success_count += 1
                except:
                    pass
        
        # Создаём data.yaml
        self.create_data_yaml()
        
        print(f"\n✅ Synthetic+Augmented датасет создан: {self.output_path}")
        print(f"   Успешно обработано: {success_count}/{self.num_synthetic} изображений")
        if error_count > 0:
            print(f"   Ошибок: {error_count}")
        
        self.print_statistics()
    
    def create_data_yaml(self):
        """Создаёт data.yaml для датасета"""
        original_yaml = self.original_path / "data.yaml"
        if original_yaml.exists():
            with open(original_yaml, 'r') as f:
                config = yaml.safe_load(f)
        else:
            config = {'nc': 4, 'names': ['defect_type1', 'defect_type2', 'defect_type3', 'defect_type4']}
        
        data_config = {
            'path': str(self.output_path.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': config.get('nc', 4),
            'names': config.get('names', ['defect_type1', 'defect_type2', 'defect_type3', 'defect_type4'])
        }
        
        yaml_path = self.output_path / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"  ✅ Создан {yaml_path}")
    
    def print_statistics(self):
        """Выводит статистику созданного датасета"""
        print("\n📊 Статистика созданного датасета:")
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_path / split / "images"
            lbl_dir = self.output_path / split / "labels"
            
            if img_dir.exists():
                num_images = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
                num_labels = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
                
                num_objects = 0
                if lbl_dir.exists():
                    for lbl_path in lbl_dir.glob("*.txt"):
                        if lbl_path.stat().st_size > 0:
                            with open(lbl_path, 'r') as f:
                                num_objects += len(f.readlines())
                
                print(f"  {split.upper()}:")
                print(f"    Изображений: {num_images}")
                print(f"    Файлов разметки: {num_labels}")
                print(f"    Объектов: {num_objects}")


def main():
    synthetic_path = Path("./data/synthetic")
    original_path = Path("./data/original")
    output_path = Path("./data/synthetic_augmented")
    
    if not synthetic_path.exists():
        print(f"❌ Synthetic датасет не найден: {synthetic_path}")
        return
    
    if not original_path.exists():
        print(f"❌ Original датасет не найден: {original_path}")
        return
    
    synthetic_train = synthetic_path / "train" / "images"
    if not synthetic_train.exists():
        print(f"❌ Папка {synthetic_train} не найдена")
        return
    
    creator = SyntheticAugmentedCreator(synthetic_path, original_path, output_path)
    creator.create_dataset()
    
    print("\n" + "="*60)
    print("✅ ГОТОВО!")
    print(f"   Датасет synthetic_augmented создан в: {output_path}")
    print(f"   Train содержит аугментированные версии synthetic изображений")
    print(f"   Val и Test скопированы из original без изменений")
    print(f"   Количество train изображений = {creator.num_synthetic}")
    print("="*60)


if __name__ == "__main__":
    main()