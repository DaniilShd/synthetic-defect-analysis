#!/usr/bin/env python3
"""
run_dino_experiment.py
Честное сравнение Augmented vs Synthetic при одинаковом количестве добавленных данных.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
import joblib
import random
from collections import Counter
import sys
import time

class Config:
    original_dataset = Path("./data/original")
    augmented_dataset = Path("./data/augmented")
    synthetic_dataset = Path("./data/synthetic")
    output_dir = Path("./output_dino")
    
    dino_model = "facebook/dinov2-small"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 64
    num_workers = 0  # Ставим 0 чтобы избежать проблем с многопроцессностью
    num_classes = 4
    class_names = ['defect_type1', 'defect_type2', 'defect_type3', 'defect_type4']
    random_seed = 42
    add_amounts = [900, 1600]

config = Config()
config.output_dir.mkdir(parents=True, exist_ok=True)
random.seed(config.random_seed)
np.random.seed(config.random_seed)

print(f"🔧 PyTorch version: {torch.__version__}")
print(f"🔧 Device: {config.device}")
print(f"🔧 num_workers: {config.num_workers}")

# ============================================
# 1. ЗАГРУЗКА МОДЕЛИ DINOv2
# ============================================
print(f"🚀 Загрузка DINOv2: {config.dino_model}")
print("⏳ Скачивание модели (может занять несколько минут при первом запуске)...")
sys.stdout.flush()

try:
    start_time = time.time()
    processor = AutoImageProcessor.from_pretrained(config.dino_model)
    print(f"  ✓ Processor загружен за {time.time() - start_time:.1f}с")
    sys.stdout.flush()
    
    start_time = time.time()
    model = AutoModel.from_pretrained(config.dino_model).to(config.device)
    print(f"  ✓ Model загружена за {time.time() - start_time:.1f}с")
    sys.stdout.flush()
    
    model.eval()
    print(f"✅ Модель готова к работе")
except Exception as e:
    print(f"❌ Ошибка загрузки модели: {e}")
    print("💡 Возможные решения:")
    print("   1. Проверьте интернет-соединение")
    print("   2. Или скачайте модель заранее:")
    print("      python -c 'from transformers import AutoModel; AutoModel.from_pretrained(\"facebook/dinov2-small\")'")
    sys.exit(1)

# ============================================
# 2. ДАТАСЕТЫ
# ============================================
class EmbeddingDataset(Dataset):
    def __init__(self, images_dir: Path, labels_dir: Path, name: str = ""):
        self.images = []
        self.labels = []
        self.name = name
        
        if not images_dir.exists():
            print(f"  ⚠️ {name}: директория не найдена")
            return
        
        print(f"  📂 Загрузка {name}...")
        sys.stdout.flush()
        
        for img_path in tqdm(sorted(images_dir.glob("*")), desc=f"  {name}", leave=False):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
                
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue
                
            with open(label_path, 'r') as f:
                lines = f.readlines()
                if not lines:
                    continue
                try:
                    class_id = int(float(lines[0].strip().split()[0]))
                except (ValueError, IndexError):
                    continue
                
            self.images.append(img_path)
            self.labels.append(class_id)
        
        if len(self.images) > 0:
            print(f"  ✓ {name}: {len(self.images)} изображений")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        inputs = processor(images=img, return_tensors="pt")
        return {
            "pixel_values": inputs.pixel_values.squeeze(0),
            "label": self.labels[idx]
        }


class MixDataset(Dataset):
    """Смешивает реальные данные с extra в заданной пропорции"""
    def __init__(self, real_dataset: EmbeddingDataset, extra_dataset, 
                 n_extra: int, name: str = ""):
        self.real_dataset = real_dataset
        self.extra_dataset = extra_dataset
        
        n_real = len(real_dataset)
        n_available = len(extra_dataset)
        
        # Получаем лейблы extra_dataset
        print(f"  📊 Подготовка {name}...")
        sys.stdout.flush()
        
        extra_labels = []
        for i in tqdm(range(len(extra_dataset)), desc="  Индексация extra", leave=False):
            sample = extra_dataset[i]
            extra_labels.append(sample['label'])
        
        # Все реальные сэмплы
        self.samples = [(i, 'real') for i in range(n_real)]
        
        if n_extra <= n_available:
            extra_by_class = {c: [] for c in range(config.num_classes)}
            for i, label in enumerate(extra_labels):
                extra_by_class[label].append(i)
            
            n_added = 0
            for class_id in range(config.num_classes):
                real_count = sum(1 for l in real_dataset.labels if l == class_id)
                n_class_extra = int(n_extra * real_count / n_real)
                n_class_extra = min(n_class_extra, len(extra_by_class[class_id]))
                
                if n_class_extra > 0:
                    selected = random.sample(extra_by_class[class_id], n_class_extra)
                    self.samples.extend([(idx, 'extra') for idx in selected])
                    n_added += n_class_extra
            
            while n_added < n_extra:
                remaining_indices = [i for i in range(n_available) 
                                   if (i, 'extra') not in self.samples]
                if not remaining_indices:
                    break
                idx = random.choice(remaining_indices)
                self.samples.append((idx, 'extra'))
                n_added += 1
        else:
            all_extra = [(i, 'extra') for i in range(n_available)]
            repeat_factor = (n_extra // n_available) + 1
            extra_repeated = (all_extra * repeat_factor)[:n_extra]
            self.samples.extend(extra_repeated)
        
        random.shuffle(self.samples)
        
        final_real = sum(1 for _, src in self.samples if src == 'real')
        final_extra = sum(1 for _, src in self.samples if src == 'extra')
        print(f"  ✓ {name}: {final_real} real + {final_extra} extra = {len(self.samples)}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        data_idx, source = self.samples[idx]
        if source == 'real':
            return self.real_dataset[data_idx]
        else:
            return self.extra_dataset[data_idx]


# ============================================
# 3. ИЗВЛЕЧЕНИЕ ЭМБЕДДИНГОВ
# ============================================
@torch.no_grad()
def extract_embeddings(dataset, name: str = "train"):
    if dataset is None or len(dataset) == 0:
        return None, None
    
    loader = DataLoader(dataset, batch_size=config.batch_size, 
                       num_workers=config.num_workers, shuffle=False)
    
    all_embeddings = []
    all_labels = []
    
    print(f"  🧠 Извлечение эмбеддингов ({name})...")
    sys.stdout.flush()
    
    for batch in tqdm(loader, desc=f"  {name}"):
        pixel_values = batch["pixel_values"].to(config.device)
        outputs = model(pixel_values)
        embeddings = outputs.pooler_output.cpu().numpy()
        all_embeddings.append(embeddings)
        all_labels.extend(batch["label"].numpy())
    
    X = np.vstack(all_embeddings)
    y = np.array(all_labels)
    
    print(f"  ✓ Извлечено: {X.shape[0]} samples, dim={X.shape[1]}")
    return X, y


# ============================================
# 4. ОБУЧЕНИЕ И ОЦЕНКА
# ============================================
def train_and_evaluate(train_dataset, val_path: Path, name: str):
    print(f"\n{'='*60}")
    print(f"🔬 [{name}]")
    print(f"{'='*60}")
    sys.stdout.flush()
    
    test_dataset = EmbeddingDataset(
        config.original_dataset / "test" / "images",
        config.original_dataset / "test" / "labels",
        "Test"
    )
    
    val_dataset = EmbeddingDataset(
        val_path / "val" / "images",
        val_path / "val" / "labels",
        "Validation"
    )
    
    X_train, y_train = extract_embeddings(train_dataset, "train")
    X_val, y_val = extract_embeddings(val_dataset, "val")
    X_test, y_test = extract_embeddings(test_dataset, "test")
    
    if X_train is None or X_val is None or X_test is None:
        return {"error": "Нет данных"}
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    clf = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver='lbfgs',
        multi_class='multinomial',
        random_state=config.random_seed
    )
    
    print(f"  🎓 Обучение на {X_train.shape[0]} образцах...")
    clf.fit(X_train, y_train)
    
    y_val_pred = clf.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    y_test_pred = clf.predict(X_test)
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_test_pred)),
        "precision_macro": float(precision_score(y_test, y_test_pred, average='macro', zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_test_pred, average='macro', zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_test_pred, average='macro', zero_division=0)),
        "val_accuracy": float(val_acc),
        "train_samples": int(X_train.shape[0]),
    }
    
    print("\n  📊 Per-class метрики:")
    print(classification_report(y_test, y_test_pred, target_names=config.class_names, zero_division=0))
    print(f"  📈 Val Acc: {val_acc:.4f} | Test Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1_macro']:.4f}")
    
    save_path = config.output_dir / name
    save_path.mkdir(exist_ok=True)
    joblib.dump(clf, save_path / "linear_probe.joblib")
    joblib.dump(scaler, save_path / "scaler.joblib")
    
    return metrics


# ============================================
# 5. ЗАПУСК ЭКСПЕРИМЕНТОВ
# ============================================
def run_dino_experiment():
    print("\n" + "="*80)
    print("🦖 DINOv2 LINEAR PROBING — ЧЕСТНОЕ СРАВНЕНИЕ")
    print(f"📊 Добавки: {config.add_amounts}")
    print("="*80)
    sys.stdout.flush()
    
    print("\n📂 Загрузка данных...")
    sys.stdout.flush()
    
    original_train = EmbeddingDataset(
        config.original_dataset / "train" / "images",
        config.original_dataset / "train" / "labels",
        "Original train"
    )
    
    augmented_full = EmbeddingDataset(
        config.augmented_dataset / "train" / "images",
        config.augmented_dataset / "train" / "labels",
        "Augmented full"
    )
    
    n_augmented_only = max(0, len(augmented_full) - len(original_train))
    augmented_only_indices = list(range(len(original_train), 
                                       len(original_train) + n_augmented_only))
    
    if n_augmented_only == 0:
        print("  ⚠️ Augmented датасет не содержит дополнительных изображений")
        print("  💡 Берем вторую половину augmented датасета")
        n_augmented_only = len(augmented_full) // 2
        augmented_only_indices = list(range(n_augmented_only, 
                                           n_augmented_only * 2))
    
    class SimpleDataset(Dataset):
        def __init__(self, images, labels):
            self.images = images
            self.labels = labels
        def __len__(self):
            return len(self.images)
        def __getitem__(self, idx):
            img = Image.open(self.images[idx]).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            return {
                "pixel_values": inputs.pixel_values.squeeze(0),
                "label": self.labels[idx]
            }
    
    augmented_only = SimpleDataset(
        [augmented_full.images[i] for i in augmented_only_indices],
        [augmented_full.labels[i] for i in augmented_only_indices]
    )
    print(f"  ✓ Augmented only: {len(augmented_only)} изображений")
    
    synthetic_train = EmbeddingDataset(
        config.synthetic_dataset / "synthetic_train" / "images",
        config.synthetic_dataset / "synthetic_train" / "labels",
        "Synthetic train"
    )
    
    results = {}
    
    # Baseline
    print(f"\n📊 BASELINE: только реальные данные")
    results["original"] = train_and_evaluate(
        original_train, config.original_dataset, "original")
    
    # Эксперименты с добавками
    for n_add in config.add_amounts:
        print(f"\n📊 ДОБАВКА {n_add} ИЗОБРАЖЕНИЙ")
        
        aug_dataset = MixDataset(
            original_train, augmented_only, n_add,
            f"Original + {n_add} augmented"
        )
        results[f"augmented_{n_add}"] = train_and_evaluate(
            aug_dataset, config.augmented_dataset, f"augmented_{n_add}")
        
        syn_dataset = MixDataset(
            original_train, synthetic_train, n_add,
            f"Original + {n_add} synthetic"
        )
        results[f"synthetic_{n_add}"] = train_and_evaluate(
            syn_dataset, config.synthetic_dataset, f"synthetic_{n_add}")
    
    # Итоги
    print("\n" + "="*80)
    print("📊 ИТОГОВОЕ СРАВНЕНИЕ")
    print("="*80)
    
    if results:
        with open(config.output_dir / "dino_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n{'Метод':<20} {'Samples':<10} {'Test Acc':<12} {'F1':<12} {'Val Acc':<12} {'Δ от Orig':<12}")
        print("-"*80)
        
        baseline_acc = results.get("original", {}).get("accuracy", 0)
        
        for name, metrics in results.items():
            if "error" in metrics:
                print(f"{name:<20} {'❌ ' + metrics['error']}")
                continue
            
            samples = metrics.get('train_samples', 0)
            acc = metrics.get('accuracy', 0)
            f1 = metrics.get('f1_macro', 0)
            val_acc = metrics.get('val_accuracy', 0)
            
            delta = ""
            if name != "original" and baseline_acc > 0:
                diff = (acc - baseline_acc) / baseline_acc * 100
                delta = f"{diff:+.1f}%"
            
            print(f"{name:<20} {samples:<10} {acc:<12.4f} {f1:<12.4f} {val_acc:<12.4f} {delta:<12}")
        
        print(f"\n📊 AUGMENTED vs SYNTHETIC (при одинаковых добавках):")
        for n_add in config.add_amounts:
            aug_key = f"augmented_{n_add}"
            syn_key = f"synthetic_{n_add}"
            
            if aug_key in results and syn_key in results:
                aug_acc = results[aug_key].get("accuracy", 0)
                syn_acc = results[syn_key].get("accuracy", 0)
                
                if aug_acc > 0 and syn_acc > 0:
                    diff = (syn_acc - aug_acc) / aug_acc * 100
                    winner = "🏆 SYNTHETIC" if diff > 0 else "🏆 AUGMENTED"
                    print(f"  ➕{n_add}: Syn {syn_acc:.4f} vs Aug {aug_acc:.4f} ({diff:+.1f}%) → {winner}")

if __name__ == "__main__":
    run_dino_experiment()