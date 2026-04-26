#!/usr/bin/env python3
"""
evaluate_ssl_dinov2_multilabel.py
Оценка дообученного DINOv2 через Multi-label Linear Probing
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize, StandardScaler, MultiLabelBinarizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                           recall_score, classification_report, confusion_matrix,
                           hamming_loss, label_ranking_average_precision_score)
from sklearn.utils import resample
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class Config:
    original_dataset = Path("./data/original")
    augmented_dataset = Path("./data/augmented")
    synthetic_dataset = Path("./data/synthetic")
    synthetic_augmented_dataset = Path("./data/synthetic_augmented")
    output_dir = Path("./output_ssl_eval_multilabel_v3")
    
    dino_model = "facebook/dinov2-small"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 64
    num_workers = 4
    num_classes = 4  # только классы дефектов (фон определяется как все нули)
    class_names = ['defect_type1', 'defect_type2', 'defect_type3', 'defect_type4']
    
    # Параметры линейного классификатора
    C_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    max_iter = 1000
    n_bootstrap = 100

config = Config()
config.output_dir.mkdir(parents=True, exist_ok=True)

# Сохраняем конфиг
with open(config.output_dir / "eval_config.json", 'w') as f:
    json.dump({k: str(v) if isinstance(v, Path) else v 
               for k, v in config.__dict__.items()}, f, indent=2)


def load_finetuned_model(checkpoint_path=None):
    """Загружает дообученный DINOv2"""
    print(f"🚀 Загрузка модели DINOv2...")
    
    processor = AutoImageProcessor.from_pretrained(config.dino_model)
    model = AutoModel.from_pretrained(config.dino_model)
    
    if checkpoint_path and checkpoint_path.exists():
        print(f"📥 Загрузка SSL весов из {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        
        model_dict = model.state_dict()
        compatible_state_dict = {}
        for k, v in state_dict.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                compatible_state_dict[k] = v
        
        model.load_state_dict(compatible_state_dict, strict=False)
        print("✅ SSL веса загружены")
    else:
        print("   Используются стандартные предобученные веса")
    
    model = model.to(config.device)
    model.eval()
    return processor, model


class MultiLabelEmbeddingDataset(Dataset):
    """Датасет для multi-label классификации"""
    def __init__(self, images_dir: Path, labels_dir: Path, processor):
        self.images = []
        self.labels = []  # список multi-hot векторов
        self.processor = processor
        
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for img_path in sorted(images_dir.glob("*")):
            if img_path.suffix.lower() not in extensions:
                continue
                
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                alt_paths = [
                    labels_dir / f"{img_path.stem.split('_')[0]}.txt",
                    labels_dir / f"{img_path.name}.txt"
                ]
                for alt in alt_paths:
                    if alt.exists():
                        label_path = alt
                        break
                else:
                    continue
                
            try:
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                # Создаем multi-hot вектор
                label_vector = np.zeros(config.num_classes, dtype=np.float32)
                
                if lines:  # если есть объекты
                    for line in lines:
                        class_id = int(float(line.strip().split()[0]))
                        if class_id < config.num_classes:
                            label_vector[class_id] = 1
                # если lines пустой - остается все нули (фон)
                
                self.images.append(img_path)
                self.labels.append(label_vector)
                
            except Exception as e:
                print(f"  ⚠️ Ошибка чтения {label_path}: {e}")
                continue
        
        print(f"     Загружено {len(self.images)} изображений")
        # Статистика по multi-label
        label_matrix = np.array(self.labels)
        print(f"     Патчей с 1+ дефектами: {(label_matrix.sum(axis=1) > 0).sum()}")
        print(f"     Патчей с 2+ дефектами: {(label_matrix.sum(axis=1) > 1).sum()}")
        print(f"     Фоновых патчей: {(label_matrix.sum(axis=1) == 0).sum()}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        return {
            "pixel_values": inputs.pixel_values.squeeze(0),
            "label": torch.from_numpy(self.labels[idx])
        }


@torch.no_grad()
def extract_embeddings(dataset_path: Path, split: str, model, processor, normalize_embeddings=True):
    """Извлекает эмбеддинги для multi-label"""
    images_dir = dataset_path / split / "images"
    labels_dir = dataset_path / split / "labels"
    
    if not images_dir.exists():
        print(f"  ⚠️ Директория не найдена: {images_dir}")
        return None, None
    
    dataset = MultiLabelEmbeddingDataset(images_dir, labels_dir, processor)
    
    if len(dataset) == 0:
        print(f"  ⚠️ Нет доступных изображений в {split}")
        return None, None
    
    loader = DataLoader(
        dataset, 
        batch_size=config.batch_size, 
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True
    )
    
    all_embeddings = []
    all_labels = []
    
    print(f"  Извлечение {split} эмбеддингов ({len(dataset)} изображений)...")
    for batch in tqdm(loader, desc=f"    {split}"):
        pixel_values = batch["pixel_values"].to(config.device)
        outputs = model(pixel_values)
        
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        all_embeddings.append(embeddings)
        all_labels.append(batch["label"].numpy())
    
    embeddings = np.vstack(all_embeddings)
    labels = np.vstack(all_labels)
    
    if normalize_embeddings:
        embeddings = normalize(embeddings, norm='l2')
    
    return embeddings, labels


def train_multilabel_probe(X_train, y_train, X_val, y_val, class_names):
    """Обучает multi-label классификатор"""
    print(f"  📊 Обучение Multi-label Linear Probe...")
    print(f"     Train: {X_train.shape}, Val: {X_val.shape if X_val is not None else 'None'}")
    
    # Статистика
    total_patches = len(y_train)
    patches_with_defects = (y_train.sum(axis=1) > 0).sum()
    print(f"     Патчей с дефектами: {patches_with_defects}/{total_patches}")
    
    best_val_score = -1
    best_clf = None
    best_C = None
    
    for C in config.C_values:
        base_clf = LogisticRegression(
            max_iter=config.max_iter,
            C=C,
            solver='lbfgs',
            class_weight='balanced',
            random_state=42
        )
        
        clf = MultiOutputClassifier(base_clf)
        clf.fit(X_train, y_train)
        
        if X_val is not None:
            val_pred = clf.predict(X_val)
            # Используем label ranking average precision для валидации
            val_score = label_ranking_average_precision_score(y_val, val_pred)
            
            if val_score > best_val_score:
                best_val_score = val_score
                best_clf = clf
                best_C = C
    
    if best_clf is None:
        print("     ⚠️ Валидация не использована, обучаем с C=1.0")
        base_clf = LogisticRegression(
            max_iter=config.max_iter,
            C=1.0,
            solver='lbfgs',
            class_weight='balanced',
            random_state=42
        )
        best_clf = MultiOutputClassifier(base_clf)
        best_clf.fit(X_train, y_train)
        best_C = 1.0
    
    print(f"     Лучшее C: {best_C}, Val LRAP: {best_val_score:.4f}")
    
    return best_clf


def evaluate_multilabel_dataset(dataset_path: Path, name: str, model, processor):
    """Оценивает multi-label классификацию"""
    print(f"\n🔬 [{name}]")
    
    X_train, y_train = extract_embeddings(dataset_path, "train", model, processor)
    X_val, y_val = extract_embeddings(dataset_path, "val", model, processor)
    X_test, y_test = extract_embeddings(dataset_path, "test", model, processor)
    
    if X_test is None and X_val is not None:
        print("  ⚠️ Test сплит не найден, используем val как test")
        X_test, y_test = X_val, y_val
        X_val, y_val = None, None
    
    if X_train is None or X_test is None:
        return {"error": "Нет данных"}
    
    # Обучаем классификатор
    clf = train_multilabel_probe(X_train, y_train, X_val, y_val, config.class_names)
    
    # Предсказания
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    
    # Multi-label метрики
    metrics = {
        "hamming_loss": float(hamming_loss(y_test, y_pred)),
        "lrap": float(label_ranking_average_precision_score(y_test, y_pred)),
        "subset_accuracy": float(accuracy_score(y_test, y_pred)),
    }
    
    # Per-class метрики
    for i, class_name in enumerate(config.class_names):
        metrics[f"{class_name}_precision"] = float(precision_score(y_test[:, i], y_pred[:, i], zero_division=0))
        metrics[f"{class_name}_recall"] = float(recall_score(y_test[:, i], y_pred[:, i], zero_division=0))
        metrics[f"{class_name}_f1"] = float(f1_score(y_test[:, i], y_pred[:, i], zero_division=0))
    
    # Macro/micro averages
    metrics["precision_macro"] = float(precision_score(y_test, y_pred, average='macro', zero_division=0))
    metrics["recall_macro"] = float(recall_score(y_test, y_pred, average='macro', zero_division=0))
    metrics["f1_macro"] = float(f1_score(y_test, y_pred, average='macro', zero_division=0))
    metrics["f1_micro"] = float(f1_score(y_test, y_pred, average='micro', zero_division=0))
    
    # Статистика предсказаний
    metrics["true_positives"] = int((y_test * y_pred).sum())
    metrics["predicted_defects"] = int(y_pred.sum())
    metrics["actual_defects"] = int(y_test.sum())
    
    # Сохраняем классификатор
    model_path = config.output_dir / f"multilabel_probe_{name.replace(' ', '_')}.pkl"
    joblib.dump(clf, model_path)
    metrics["classifier_path"] = str(model_path)
    
    print(f"  📊 Subset Accuracy: {metrics['subset_accuracy']:.4f}")
    print(f"     Hamming Loss: {metrics['hamming_loss']:.4f}")
    print(f"     LRAP: {metrics['lrap']:.4f}")
    print(f"     F1-macro: {metrics['f1_macro']:.4f}")
    print(f"     F1-micro: {metrics['f1_micro']:.4f}")
    
    # Per-class результаты
    print(f"\n  📊 Per-class F1 scores:")
    for i, name in enumerate(config.class_names):
        print(f"     {name}: {metrics[f'{name}_f1']:.4f}")
    
    return metrics


def run_multilabel_evaluation():
    """Основная функция multi-label оценки"""
    print("="*80)
    print("🦖 MULTI-LABEL ОЦЕНКА SSL-ДООБУЧЕННОГО DINOv2")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # 1. Baseline модель
    print("\n" + "="*80)
    print("📊 БАЗОВАЯ МОДЕЛЬ (без SSL)")
    print("="*80)
    
    processor = AutoImageProcessor.from_pretrained(config.dino_model)
    baseline_model = AutoModel.from_pretrained(config.dino_model).to(config.device)
    baseline_model.eval()
    
    datasets = {
        "original": config.original_dataset,
        "augmented": config.augmented_dataset,
        "synthetic": config.synthetic_dataset,
        "synthetic_augmented": config.synthetic_augmented_dataset
    }
    
    # Оцениваем baseline только на original
    if datasets["original"].exists():
        baseline_results = evaluate_multilabel_dataset(
            datasets["original"], "original (baseline)", 
            baseline_model, processor
        )
        
        with open(config.output_dir / "baseline_multilabel_results.json", 'w') as f:
            json.dump(baseline_results, f, indent=2)
    
    # 2. SSL модели
    ssl_models = {
        "ssl_synthetic": Path("./output_ssl_synthetic_augmented/dino_ssl_finetuned_last.pth"),
        "ssl_augmented": Path("./output_ssl_augmented/dino_ssl_finetuned_best.pth"),
    }
    
    all_results = {"baseline": baseline_results}
    
    for model_name, checkpoint_path in ssl_models.items():
        if checkpoint_path.exists():
            print(f"\n{'='*80}")
            print(f"🦖 МОДЕЛЬ: {model_name}")
            print(f"{'='*80}")
            
            processor, model = load_finetuned_model(checkpoint_path)
            
            results = evaluate_multilabel_dataset(
                datasets["original"], f"original ({model_name})", 
                model, processor
            )
            
            all_results[model_name] = results
            
            with open(config.output_dir / f"{model_name}_multilabel_results.json", 'w') as f:
                json.dump(results, f, indent=2)
        else:
            print(f"⚠️ Чекпоинт не найден: {checkpoint_path}")
    
    # 3. Сравнение
    print("\n" + "="*80)
    print("📈 СРАВНЕНИЕ MULTI-LABEL МОДЕЛЕЙ")
    print("="*80)
    
    print(f"\n{'Модель':<20} {'Subset Acc':<12} {'F1-macro':<10} {'F1-micro':<10} {'LRAP':<10} {'Hamming':<10}")
    print("-"*75)
    
    for name, results in all_results.items():
        if isinstance(results, dict) and 'subset_accuracy' in results:
            print(f"{name:<20} "
                  f"{results['subset_accuracy']:<12.4f} "
                  f"{results['f1_macro']:<10.4f} "
                  f"{results['f1_micro']:<10.4f} "
                  f"{results['lrap']:<10.4f} "
                  f"{results['hamming_loss']:<10.4f}")
    
    # 4. Итог
    print("\n" + "="*80)
    print("📌 ИТОГ MULTI-LABEL ОЦЕНКИ")
    print("="*80)
    
    if 'ssl_synthetic' in all_results and 'ssl_augmented' in all_results:
        syn_f1 = all_results['ssl_synthetic']['f1_macro']
        aug_f1 = all_results['ssl_augmented']['f1_macro']
        base_f1 = all_results['baseline']['f1_macro']
        
        print(f"\n📊 F1-macro на original тесте:")
        print(f"   Baseline:              {base_f1:.4f}")
        print(f"   SSL на синтетике:      {syn_f1:.4f} (Δ = {syn_f1 - base_f1:+.4f})")
        print(f"   SSL на augmented:      {aug_f1:.4f} (Δ = {aug_f1 - base_f1:+.4f})")
        
        if syn_f1 > aug_f1:
            print(f"\n✅ СИНТЕТИКА ПОБЕДИЛА! Преимущество: {syn_f1 - aug_f1:+.4f}")
        else:
            print(f"\n📊 Augmented лучше на {aug_f1 - syn_f1:.4f}")
    
    # Сохраняем все результаты
    with open(config.output_dir / "all_multilabel_results.json", 'w') as f:
        def convert(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            return obj
        
        json.dump(convert(all_results), f, indent=2)
    
    print(f"\n📁 Результаты сохранены в: {config.output_dir}")


if __name__ == "__main__":
    run_multilabel_evaluation()