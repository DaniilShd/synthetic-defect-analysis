#!/usr/bin/env python3
"""
run_dino_experiment.py
Эксперимент DINOv2: Сравнение Original, Augmented, Synthetic через Linear Probing.
Честное сравнение с полной диагностикой данных.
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

class Config:
    # Пути к датасетам
    original_dataset = Path("./data/original")
    augmented_dataset = Path("./data/augmented")
    synthetic_dataset = Path("./data/synthetic")
    output_dir = Path("./output_dino")
    
    # Модель
    dino_model = "facebook/dinov2-small"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 64
    num_workers = 4
    
    # Классы
    num_classes = 4
    class_names = ['defect_type1', 'defect_type2', 'defect_type3', 'defect_type4']
    
    # Настройки эксперимента
    random_seed = 42
    use_all_available_data = True  # Использовать все доступные реальные данные

config = Config()
config.output_dir.mkdir(parents=True, exist_ok=True)
random.seed(config.random_seed)
np.random.seed(config.random_seed)

# ============================================
# 1. ЗАГРУЗКА МОДЕЛИ DINOv2
# ============================================
print(f"🚀 Загрузка DINOv2: {config.dino_model}")
processor = AutoImageProcessor.from_pretrained(config.dino_model)
model = AutoModel.from_pretrained(config.dino_model).to(config.device)
model.eval()

# ============================================
# 2. ДАТАСЕТЫ С ДИАГНОСТИКОЙ
# ============================================
class EmbeddingDataset(Dataset):
    def __init__(self, images_dir: Path, labels_dir: Path, name: str = ""):
        self.images = []
        self.labels = []
        self.paths = []
        self.name = name
        
        if not images_dir.exists():
            print(f"  ❌ {name}: директория {images_dir} не найдена")
            return
        
        # Статистика пропусков
        stats = {
            'total_files': 0,
            'no_label': 0,
            'empty_label': 0,
            'invalid_label': 0,
            'not_image': 0,
            'loaded': 0
        }
        
        # Сначала посчитаем все файлы
        all_files = list(images_dir.glob("*"))
        stats['total_files'] = len(all_files)
            
        for img_path in sorted(all_files):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                stats['not_image'] += 1
                continue
                
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                stats['no_label'] += 1
                continue
                
            try:
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                    if not lines:
                        stats['empty_label'] += 1
                        continue
                    class_id = int(float(lines[0].strip().split()[0]))
                    
                if class_id < 0 or class_id >= config.num_classes:
                    stats['invalid_label'] += 1
                    continue
                    
                self.images.append(img_path)
                self.labels.append(class_id)
                self.paths.append(str(img_path))
                stats['loaded'] += 1
                
            except (ValueError, IndexError) as e:
                stats['invalid_label'] += 1
                continue
        
        # Вывод статистики
        if stats['loaded'] > 0:
            class_dist = Counter(self.labels)
            print(f"  ✓ {name}:")
            print(f"     Загружено: {stats['loaded']}/{stats['total_files']} изображений")
            print(f"     По классам: {dict(sorted(class_dist.items()))}")
            
            # Показываем причины пропусков только если они есть
            issues = []
            if stats['no_label'] > 0:
                issues.append(f"без лейблов: {stats['no_label']}")
            if stats['empty_label'] > 0:
                issues.append(f"пустые лейблы: {stats['empty_label']}")
            if stats['invalid_label'] > 0:
                issues.append(f"невалидные лейблы: {stats['invalid_label']}")
            if stats['not_image'] > 0:
                issues.append(f"не изображения: {stats['not_image']}")
            
            if issues:
                print(f"     ⚠️ Пропущено: {', '.join(issues)}")
        else:
            print(f"  ❌ {name}: не удалось загрузить ни одного изображения")
            if stats['no_label'] > 0:
                print(f"     Причина: отсутствуют файлы лейблов ({stats['no_label']} из {stats['total_files']})")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        inputs = processor(images=img, return_tensors="pt")
        return {
            "pixel_values": inputs.pixel_values.squeeze(0),
            "label": self.labels[idx]
        }


class SyntheticMixDataset(Dataset):
    """
    Смешивание реальных и синтетических данных.
    Стратегия: все реальные + синтетика для балансировки классов.
    """
    def __init__(self, real_dataset: EmbeddingDataset, syn_dataset: EmbeddingDataset):
        self.real_dataset = real_dataset
        self.syn_dataset = syn_dataset
        
        # Анализ распределения по классам
        real_dist = Counter(real_dataset.labels)
        syn_dist = Counter(syn_dataset.labels)
        
        print(f"  📊 Анализ данных для смешивания:")
        print(f"     Реальные: {dict(sorted(real_dist.items()))} (всего: {len(real_dataset)})")
        print(f"     Синтетика: {dict(sorted(syn_dist.items()))} (всего: {len(syn_dataset)})")
        
        # Группируем синтетику по классам
        syn_indices_by_class = {c: [] for c in range(config.num_classes)}
        for i, label in enumerate(syn_dataset.labels):
            syn_indices_by_class[label].append(i)
        
        # Все реальные сэмплы
        self.samples = [(i, 'real') for i in range(len(real_dataset))]
        
        # Добавляем синтетику для балансировки
        total_syn_added = 0
        print(f"     Добавление синтетики:")
        
        for class_id in range(config.num_classes):
            available_syn = syn_indices_by_class[class_id]
            real_count = real_dist[class_id]
            
            # Добавляем синтетики столько же, сколько реальных (но не больше доступных)
            n_to_add = min(len(available_syn), real_count)
            
            if n_to_add > 0:
                selected = random.sample(available_syn, n_to_add)
                self.samples.extend([(idx, 'synthetic') for idx in selected])
                total_syn_added += n_to_add
                print(f"     Класс {config.class_names[class_id]}: "
                      f"+{n_to_add} синт. (реальных: {real_count}, доступно синт.: {len(available_syn)})")
            elif real_count > 0:
                print(f"     Класс {config.class_names[class_id]}: "
                      f"+0 синт. (реальных: {real_count}, синтетики нет)")
        
        random.shuffle(self.samples)
        
        # Финальная статистика
        final_real = sum(1 for _, src in self.samples if src == 'real')
        final_syn = sum(1 for _, src in self.samples if src == 'synthetic')
        
        print(f"     Итого: {final_real} реал. + {final_syn} синт. = {len(self.samples)} всего")
        print(f"     Пропорция: {final_real/len(self.samples)*100:.1f}% / {final_syn/len(self.samples)*100:.1f}%")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        data_idx, source = self.samples[idx]
        if source == 'real':
            sample = self.real_dataset[data_idx]
        else:
            sample = self.syn_dataset[data_idx]
        sample['source'] = source
        return sample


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
def train_and_evaluate(dataset_path: Path, name: str):
    print(f"\n{'='*60}")
    print(f"🔬 [{name.upper()}]")
    print(f"{'='*60}")
    
    # Тестовый датасет (всегда original/test)
    print("  📂 Загрузка тестовых данных...")
    test_dataset = EmbeddingDataset(
        config.original_dataset / "test" / "images",
        config.original_dataset / "test" / "labels",
        "Test"
    )
    
    # Валидационный датасет
    val_dataset = EmbeddingDataset(
        dataset_path / "val" / "images",
        dataset_path / "val" / "labels",
        "Validation"
    )
    
    # Тренировочный датасет
    print("  📂 Загрузка тренировочных данных...")
    if name == "synthetic":
        real_dataset = EmbeddingDataset(
            dataset_path / "train" / "images",
            dataset_path / "train" / "labels",
            "Real train"
        )
        syn_dataset = EmbeddingDataset(
            dataset_path / "synthetic_train" / "images",
            dataset_path / "synthetic_train" / "labels",
            "Synthetic train"
        )
        
        if len(real_dataset) == 0 or len(syn_dataset) == 0:
            return {"error": "Пустой датасет"}
        
        train_dataset = SyntheticMixDataset(real_dataset, syn_dataset)
    else:
        train_dataset = EmbeddingDataset(
            dataset_path / "train" / "images",
            dataset_path / "train" / "labels",
            f"{name} train"
        )
    
    # Извлечение эмбеддингов
    X_train, y_train = extract_embeddings(train_dataset, "train")
    X_val, y_val = extract_embeddings(val_dataset, "val")
    X_test, y_test = extract_embeddings(test_dataset, "test")
    
    if X_train is None or X_val is None or X_test is None:
        return {"error": "Нет данных"}
    
    # Нормализация
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Обучение
    clf = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver='lbfgs',
        multi_class='multinomial',
        random_state=config.random_seed
    )
    
    print(f"  🎓 Обучение на {X_train.shape[0]} образцах...")
    clf.fit(X_train, y_train)
    
    # Оценка
    y_val_pred = clf.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    
    y_test_pred = clf.predict(X_test)
    
    # Подробные метрики
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_test_pred)),
        "precision_macro": float(precision_score(y_test, y_test_pred, average='macro', zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_test_pred, average='macro', zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_test_pred, average='macro', zero_division=0)),
        "val_accuracy": float(val_acc),
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "per_class": {}
    }
    
    # Per-class метрики
    for i, class_name in enumerate(config.class_names):
        y_true_class = (y_test == i)
        y_pred_class = (y_test_pred == i)
        metrics["per_class"][class_name] = {
            "precision": float(precision_score(y_true_class, y_pred_class, zero_division=0)),
            "recall": float(recall_score(y_true_class, y_pred_class, zero_division=0)),
            "f1": float(f1_score(y_true_class, y_pred_class, zero_division=0)),
            "support": int(y_true_class.sum())
        }
    
    print("\n  📊 Per-class метрики:")
    print(classification_report(y_test, y_test_pred, target_names=config.class_names, zero_division=0))
    print(f"  📈 Val Acc: {val_acc:.4f} | Test Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1_macro']:.4f}")
    
    # Сохраняем модель и результаты
    save_path = config.output_dir / name
    save_path.mkdir(exist_ok=True)
    joblib.dump(clf, save_path / "linear_probe.joblib")
    joblib.dump(scaler, save_path / "scaler.joblib")
    
    with open(save_path / "classification_report.txt", 'w') as f:
        f.write(classification_report(y_test, y_test_pred, target_names=config.class_names, zero_division=0))
    
    return metrics


# ============================================
# 5. ЗАПУСК ЭКСПЕРИМЕНТОВ
# ============================================
def run_dino_experiment():
    print("="*80)
    print("🦖 DINOv2 LINEAR PROBING ЭКСПЕРИМЕНТ")
    print("📊 Сравнение: Original | Augmented | Synthetic (real + syn)")
    print("="*80)
    
    # Диагностика структуры данных
    print("\n📁 ПРОВЕРКА СТРУКТУРЫ ДАННЫХ:")
    for name, path in [("original", config.original_dataset), 
                       ("augmented", config.augmented_dataset),
                       ("synthetic", config.synthetic_dataset)]:
        if path.exists():
            print(f"  ✓ {name}: {path}")
            for subdir in ["train/images", "train/labels", "val/images", "val/labels"]:
                full_path = path / subdir
                if full_path.exists():
                    count = len(list(full_path.glob("*")))
                    print(f"     {subdir}: {count} файлов")
                else:
                    print(f"     {subdir}: ❌ не найден")
            if name == "synthetic":
                syn_path = path / "synthetic_train"
                if syn_path.exists():
                    for subdir in ["images", "labels"]:
                        full_path = syn_path / subdir
                        if full_path.exists():
                            count = len(list(full_path.glob("*")))
                            print(f"     synthetic_train/{subdir}: {count} файлов")
        else:
            print(f"  ❌ {name}: {path} не найден")
    
    datasets = {
        "original": config.original_dataset,
        "augmented": config.augmented_dataset,
        "synthetic": config.synthetic_dataset,
    }
    
    results = {}
    
    for name, path in datasets.items():
        if not path.exists():
            print(f"\n⚠️ Пропуск {name}: путь не найден")
            continue
            
        results[name] = train_and_evaluate(path, name)
    
    # Итоговое сравнение
    print("\n" + "="*80)
    print("📊 ИТОГОВОЕ СРАВНЕНИЕ")
    print("="*80)
    
    if results:
        # Сохраняем полные результаты
        with open(config.output_dir / "dino_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        # Таблица сравнения
        print(f"\n{'Датасет':<15} {'Samples':<10} {'Test Acc':<12} {'F1':<12} {'Val Acc':<12} {'Δ Acc':<12}")
        print("-"*75)
        
        baseline_acc = results.get("original", {}).get("accuracy", 0)
        
        for name, metrics in results.items():
            if "error" in metrics:
                print(f"{name:<15} {'❌ ' + metrics['error']}")
                continue
            
            samples = metrics.get('train_samples', 0)
            acc = metrics.get('accuracy', 0)
            f1 = metrics.get('f1_macro', 0)
            val_acc = metrics.get('val_accuracy', 0)
            
            delta = ""
            if name != "original" and baseline_acc > 0:
                diff = (acc - baseline_acc) / baseline_acc * 100
                delta = f"{diff:+.1f}%"
            
            print(f"{name:<15} {samples:<10} {acc:<12.4f} {f1:<12.4f} {val_acc:<12.4f} {delta:<12}")
        
        # Детальное сравнение по классам
        if "per_class" in results.get("original", {}) and "per_class" in results.get("synthetic", {}):
            print(f"\n📊 СРАВНЕНИЕ ПО КЛАССАМ (F1-score):")
            print(f"{'Класс':<20} {'Original':<12} {'Augmented':<12} {'Synthetic':<12} {'Δ Syn-Orig':<12}")
            print("-"*70)
            
            for class_name in config.class_names:
                orig_f1 = results["original"]["per_class"].get(class_name, {}).get("f1", 0)
                aug_f1 = results.get("augmented", {}).get("per_class", {}).get(class_name, {}).get("f1", 0)
                syn_f1 = results["synthetic"]["per_class"].get(class_name, {}).get("f1", 0)
                
                delta = ""
                if orig_f1 > 0:
                    diff = (syn_f1 - orig_f1) / orig_f1 * 100
                    delta = f"{diff:+.1f}%"
                
                print(f"{class_name:<20} {orig_f1:<12.4f} {aug_f1:<12.4f} {syn_f1:<12.4f} {delta:<12}")
        
        # Выводы
        print("\n" + "="*80)
        print("📌 АНАЛИЗ РЕЗУЛЬТАТОВ:")
        print("="*80)
        
        valid_results = {k: v for k, v in results.items() if "error" not in v}
        if valid_results:
            best_acc = max([m.get('accuracy', 0) for m in valid_results.values()])
            best_method = [name for name, m in valid_results.items() if m.get('accuracy') == best_acc][0]
            print(f"🏆 Лучший метод: {best_method} (accuracy: {best_acc:.4f})")
            
            syn_acc = results.get("synthetic", {}).get("accuracy", 0)
            orig_acc = results.get("original", {}).get("accuracy", 0)
            aug_acc = results.get("augmented", {}).get("accuracy", 0)
            
            if syn_acc > 0 and orig_acc > 0:
                improvement = (syn_acc - orig_acc) / orig_acc * 100
                if improvement > 0:
                    print(f"✅ Synthetic превосходит Original на {improvement:.1f}%")
                else:
                    print(f"❌ Synthetic уступает Original на {abs(improvement):.1f}%")
                    print(f"💡 Возможные причины:")
                    print(f"   1. Низкое качество синтетических изображений")
                    print(f"   2. Синтетика плохо соответствует распределению реальных данных")
                    print(f"   3. Неоптимальная стратегия смешивания")
            
            if aug_acc > 0 and orig_acc > 0:
                aug_improvement = (aug_acc - orig_acc) / orig_acc * 100
                if aug_improvement > 0:
                    print(f"✅ Augmented превосходит Original на {aug_improvement:.1f}%")
                else:
                    print(f"❌ Augmented уступает Original на {abs(aug_improvement):.1f}%")

if __name__ == "__main__":
    run_dino_experiment()