#!/usr/bin/env python3

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import random
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import json
from datetime import datetime

# ================= CONFIG =================
class Config:
    model_name = "facebook/dinov2-small"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    batch_size = 32
    lr = 1e-4
    epochs = 5
    
    num_classes = 4
    
    real_path = Path("./data/original/train")
    aug_path = Path("./data/augmented/train")
    syn_path = Path("./data/defect_only_v3")
    
    test_path = Path("./data/original/test")
    
    # Разные количества дополнительных данных для тестирования
    extra_sizes = [1000, 2000, 4000, 6000]
    
    # Для воспроизводимости
    seed = 42
    
    # Сохранение результатов
    results_dir = Path("./results")

config = Config()

# Установка seed для воспроизводимости
random.seed(config.seed)
torch.manual_seed(config.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.seed)

# Создаем директорию для результатов
config.results_dir.mkdir(exist_ok=True)

# ================= DATASET =================
class SafeDataset(Dataset):
    def __init__(self, root, name=""):
        self.samples = []
        
        images_dir = root / "images"
        labels_dir = root / "labels"
        
        if not images_dir.exists():
            print(f"⚠️  Directory not found: {images_dir}")
            return
        
        print(f"📂 Loading {name}...")
        
        for img_path in images_dir.glob("*"):
            label_path = labels_dir / f"{img_path.stem}.txt"
            
            if not label_path.exists():
                continue
            
            try:
                with open(label_path) as f:
                    line = f.readline().strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) == 0:
                        continue
                    
                    cls = int(float(parts[0]))
                
                self.samples.append((img_path, cls))
            
            except Exception:
                continue
        
        print(f"✓ {name}: {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        inputs = processor(images=img, return_tensors="pt")
        return inputs.pixel_values.squeeze(0), label


class MixDataset(Dataset):
    """Смешивает реальные данные с дополнительными (синтетика или аугментация)"""
    def __init__(self, real, extra, n_extra):
        self.real = real  # Сохраняем ссылку
        self.extra = extra  # Сохраняем ссылку
        self.samples = []
        
        # все реальные
        for i in range(len(real)):
            self.samples.append(('real', i))
        
        # добавляем extra с семплированием с повторениями если нужно
        if n_extra > 0 and len(extra) > 0:
            if n_extra <= len(extra):
                extra_idx = random.sample(range(len(extra)), n_extra)
            else:
                # Если запрошено больше чем есть, семплируем с повторениями
                extra_idx = random.choices(range(len(extra)), k=n_extra)
            
            for i in extra_idx:
                self.samples.append(('extra', i))
        
        random.shuffle(self.samples)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        source, i = self.samples[idx]
        if source == 'real':
            return self.real[i]
        else:
            return self.extra[i]


class TripleMixDataset(Dataset):
    """Смешивает реальные данные с augmented и synthetic"""
    def __init__(self, real, aug, syn, n_aug, n_syn):
        self.real = real  # Сохраняем ссылку на real датасет
        self.aug = aug    # Сохраняем ссылку на augmented датасет
        self.syn = syn    # Сохраняем ссылку на synthetic датасет
        self.samples = []
        
        # все реальные
        for i in range(len(real)):
            self.samples.append(('real', i))
        
        # добавляем augmented
        if n_aug > 0 and len(aug) > 0:
            aug_idx = random.sample(range(len(aug)), min(n_aug, len(aug)))
            for i in aug_idx:
                self.samples.append(('aug', i))
        
        # добавляем synthetic
        if n_syn > 0 and len(syn) > 0:
            syn_idx = random.sample(range(len(syn)), min(n_syn, len(syn)))
            for i in syn_idx:
                self.samples.append(('syn', i))
        
        random.shuffle(self.samples)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        source, i = self.samples[idx]
        if source == 'real':
            return self.real[i]
        elif source == 'aug':
            return self.aug[i]
        else:
            return self.syn[i]

# ================= MODEL =================
class DinoClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(config.model_name)
        self.head = nn.Linear(384, config.num_classes)
        
        # freeze everything
        for p in self.backbone.parameters():
            p.requires_grad = False
        
        # unfreeze last blocks
        for p in self.backbone.encoder.layer[-2:].parameters():
            p.requires_grad = True
    
    def forward(self, x):
        out = self.backbone(x)
        feat = out.pooler_output
        return self.head(feat)

# ================= TRAIN =================
def train(model, loader, epochs=config.epochs):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loss_fn = nn.CrossEntropyLoss()
    
    history = []
    
    for epoch in range(epochs):
        total = 0
        
        for x, y in tqdm(loader, desc=f"epoch {epoch+1}/{epochs}", leave=False):
            x = x.to(config.device)
            y = y.to(config.device)
            
            logits = model(x)
            loss = loss_fn(logits, y)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            total += loss.item()
        
        avg_loss = total/len(loader)
        history.append(avg_loss)
        print(f"epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")
    
    return history

# ================= EVAL =================
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    
    preds, gts = [], []
    
    for x, y in loader:
        x = x.to(config.device)
        logits = model(x)
        
        p = logits.argmax(1).cpu().numpy()
        preds.extend(p)
        gts.extend(y.numpy())
    
    acc = accuracy_score(gts, preds)
    f1 = f1_score(gts, preds, average="macro")
    
    return acc, f1

# ================= VISUALIZATION =================
def save_results(results, filename):
    """Сохраняет результаты в JSON и создает красивую таблицу"""
    
    # Сохраняем в JSON
    json_path = config.results_dir / f"{filename}.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Создаем DataFrame для таблицы
    df_data = []
    for exp_name, metrics in results.items():
        df_data.append({
            'Experiment': exp_name,
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'F1-Score': f"{metrics['f1']:.4f}",
            'Train Samples': metrics['train_size'],
            'Type': metrics['type']
        })
    
    df = pd.DataFrame(df_data)
    
    # Сохраняем таблицу
    csv_path = config.results_dir / f"{filename}.csv"
    df.to_csv(csv_path, index=False)
    
    # Выводим красивую таблицу
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(df.to_string(index=False))
    print("="*70)
    
    # Сравнение improvement over baseline
    if 'original' in results:
        baseline_acc = results['original']['accuracy']
        baseline_f1 = results['original']['f1']
        
        print("\n📊 Improvement over baseline (original dataset):")
        print("-"*50)
        for exp_name, metrics in results.items():
            if exp_name != 'original':
                acc_improve = (metrics['accuracy'] - baseline_acc) * 100
                f1_improve = (metrics['f1'] - baseline_f1) * 100
                print(f"{exp_name:30s}: Acc {acc_improve:+.2f}%, F1 {f1_improve:+.2f}%")

# ================= MAIN =================
if __name__ == "__main__":
    print("="*70)
    print("🚀 DINOv2 CLASSIFICATION EXPERIMENTS")
    print("COMPARISON: ORIGINAL vs SYNTHETIC vs MIX (SYNTHETIC + AUGMENTATION)")
    print("="*70)
    print(f"Device: {config.device}")
    print(f"Extra data sizes: {config.extra_sizes}")
    print("="*70)
    
    processor = AutoImageProcessor.from_pretrained(config.model_name)
    
    # Загружаем датасеты
    print("\n📦 Loading datasets...")
    original = SafeDataset(config.real_path, "original")
    aug = SafeDataset(config.aug_path, "augmented")
    syn = SafeDataset(config.syn_path, "synthetic")
    test = SafeDataset(config.test_path, "test")
    
    print(f"\n📊 Dataset sizes:")
    print(f"  Original train: {len(original)} samples")
    print(f"  Augmented:      {len(aug)} samples")
    print(f"  Synthetic:      {len(syn)} samples")
    print(f"  Test:           {len(test)} samples")
    
    test_loader = DataLoader(test, batch_size=config.batch_size)
    
    results = {}
    
    def run_experiment(name, dataset, experiment_type):
        """Запускает один эксперимент и возвращает метрики"""
        print(f"\n{'='*70}")
        print(f"🔬 Experiment: {name}")
        print(f"   Type: {experiment_type}")
        print(f"{'='*70}")
        print(f"Training samples: {len(dataset)}")
        
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
        model = DinoClassifier().to(config.device)
        
        print("Training...")
        history = train(model, loader)
        
        print("Evaluating...")
        acc, f1 = evaluate(model, test_loader)
        
        print(f"📈 {name}: Accuracy={acc:.4f}, F1-Score={f1:.4f}")
        
        results[name] = {
            'accuracy': float(acc),
            'f1': float(f1),
            'train_size': len(dataset),
            'type': experiment_type,
            'loss_history': history
        }
        
        return acc, f1
    
    # 1. Original dataset (baseline)
    run_experiment("original", original, "baseline")
    
    # 2. Synthetic only datasets (разные размеры синтетического датасета)
    for size in config.extra_sizes:
        exp_name = f"original+syn_{size}"
        mixed_dataset = MixDataset(original, syn, size)
        run_experiment(exp_name, mixed_dataset, "synthetic")
    
    # 3. Mixed datasets (синтетика + аугментация)
    for size in config.extra_sizes:
        exp_name = f"original+syn+aug_{size}"
        half = size // 2
        mixed_dataset = TripleMixDataset(original, aug, syn, half, half)
        run_experiment(exp_name, mixed_dataset, "mixed_syn_aug")
    
    # 4. Pure augmentation (для сравнения, опционально)
    run_experiment("original+aug_2000", MixDataset(original, aug, 2000), "augmentation_only")
    
    # Сохраняем и выводим результаты
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_results(results, f"comparison_experiment_{timestamp}")
    
    # Детальное сравнение
    print("\n" + "="*70)
    print("DETAILED COMPARISON ANALYSIS")
    print("="*70)
    
    if 'original' in results:
        print(f"\n📌 Original dataset (baseline):")
        print(f"   Accuracy: {results['original']['accuracy']:.4f}")
        print(f"   F1-Score: {results['original']['f1']:.4f}")
    
    if 'original+syn_2000' in results:
        print(f"\n📌 Original + 2000 Synthetic samples:")
        print(f"   Accuracy: {results['original+syn_2000']['accuracy']:.4f}")
        print(f"   F1-Score: {results['original+syn_2000']['f1']:.4f}")
    
    if 'original+syn+aug_2000' in results:
        print(f"\n📌 Original + 1000 Synthetic + 1000 Augmented samples:")
        print(f"   Accuracy: {results['original+syn+aug_2000']['accuracy']:.4f}")
        print(f"   F1-Score: {results['original+syn+aug_2000']['f1']:.4f}")
    
    if 'original+aug_2000' in results:
        print(f"\n📌 Original + 2000 Augmented samples:")
        print(f"   Accuracy: {results['original+aug_2000']['accuracy']:.4f}")
        print(f"   F1-Score: {results['original+aug_2000']['f1']:.4f}")
    
    print(f"\n✅ Results saved to {config.results_dir}")
    print("="*70)