#!/usr/bin/env python3
"""
analyze_feature_hypothesis.py - Проверка гипотезы о двойном спуске (double descent)
для синтетических данных с DINOv2

Гипотеза:
- При 2000 синтетических: шум доминирует → silhouette score падает
- При 4000 синтетических: шум усредняется → silhouette score восстанавливается
- DINOv2 backbone фильтрует артефакты, поэтому синтетика не "топит" модель

Автор: анализ результатов dino_test_separate
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import random
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')


# ================= CONFIG =================
class Config:
    model_name = "facebook/dinov2-small"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 32
    num_classes = 4
    
    # Пути к данным (те же, что в основном эксперименте)
    real_path = Path("./data/original/train")
    aug_path = Path("./data/augmented/train")
    syn_path = Path("./data/sync_2_train")
    test_path = Path("./data/original/test")
    
    # Пути к сохранённым моделям (если есть) или будем обучать заново
    models_dir = Path("./results/models")
    
    # Для воспроизводимости
    seed = 42
    
    # Размеры для проверки гипотезы
    extra_sizes = [0, 1000, 2000, 4000]
    
    # Параметры визуализации
    results_dir = Path("./results/feature_analysis")
    
    # Обучать ли модели заново (если нет сохранённых)
    train_models: bool = True
    lr: float = 1e-4
    epochs: int = 5
    
    # Какие датасеты анализировать
    analyze_real: bool = True
    analyze_aug: bool = True
    analyze_syn: bool = True
    analyze_mixed: bool = True  # aug+syn


config = Config()

# Установка seed
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.seed)

# Создаём директории
config.results_dir.mkdir(parents=True, exist_ok=True)
config.models_dir.mkdir(parents=True, exist_ok=True)

print("="*70)
print("🔬 FEATURE SPACE HYPOTHESIS TESTING")
print("="*70)
print(f"Device: {config.device}")
print(f"Hypothesis: Double descent for synthetic data with DINOv2")
print("="*70)


# ================= DATASETS (аналогично основному скрипту) =================
class SafeDataset(Dataset):
    def __init__(self, root, name=""):
        self.samples = []
        images_dir = root / "images"
        labels_dir = root / "labels"
        
        if not images_dir.exists():
            print(f"⚠️  Directory not found: {images_dir}")
            return
        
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
        
        print(f"  ✓ {name}: {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        inputs = processor(images=img, return_tensors="pt")
        return inputs.pixel_values.squeeze(0), label


class MixDataset(Dataset):
    """Смешивает реальные данные с дополнительными"""
    def __init__(self, real_ds, extra_ds, n_extra):
        self.real_ds = real_ds      # ← СОХРАНЯЕМ КАК АТРИБУТ
        self.extra_ds = extra_ds    # ← СОХРАНЯЕМ КАК АТРИБУТ
        self.samples = []
        
        # Все реальные
        for i in range(len(real_ds)):
            self.samples.append(('real', i))
        
        # Дополнительные данные
        if n_extra > 0 and len(extra_ds) > 0:
            if n_extra <= len(extra_ds):
                idxs = random.sample(range(len(extra_ds)), n_extra)
            else:
                idxs = random.choices(range(len(extra_ds)), k=n_extra)
            
            for i in idxs:
                self.samples.append(('extra', i))
        
        random.shuffle(self.samples)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        source, i = self.samples[idx]
        if source == 'real':
            return self.real_ds[i]   # ← ИСПОЛЬЗУЕМ self.real_ds
        else:
            return self.extra_ds[i]  # ← ИСПОЛЬЗУЕМ self.extra_ds


# Глобальный процессор (загружается один раз)
processor = None


# ================= MODEL =================
class DinoClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(config.model_name)
        self.head = nn.Linear(384, config.num_classes)
        
        # Заморозка backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        
        # Разморозка последних 2 блоков
        for p in self.backbone.encoder.layer[-2:].parameters():
            p.requires_grad = True
    
    def forward(self, x):
        out = self.backbone(x)
        feat = out.pooler_output
        return self.head(feat)


# ================= TRAINING =================
def train_model(model, train_loader, name, epochs=config.epochs):
    """Обучение модели"""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loss_fn = nn.CrossEntropyLoss()
    
    history = []
    
    for epoch in range(epochs):
        total_loss = 0
        for x, y in tqdm(train_loader, desc=f"  Epoch {epoch+1}/{epochs}", leave=False):
            x, y = x.to(config.device), y.to(config.device)
            
            logits = model(x)
            loss = loss_fn(logits, y)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        history.append(avg_loss)
    
    return history


# ================= FEATURE EXTRACTION =================
@torch.no_grad()
def extract_features(model, dataset, name=""):
    """Извлечение признаков из DINOv2 backbone"""
    model.eval()
    features = []
    labels = []
    predictions = []
    confidences = []
    
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    
    for x, y in tqdm(loader, desc=f"  Extracting {name}", leave=False):
        x = x.to(config.device)
        
        # Признаки из backbone
        backbone_out = model.backbone(x)
        feat = backbone_out.pooler_output.cpu().numpy()
        
        # Предсказания из head
        logits = model.head(backbone_out.pooler_output)
        probs = torch.softmax(logits, dim=-1)
        preds = logits.argmax(1).cpu().numpy()
        confs = probs.max(1)[0].cpu().numpy()
        
        features.append(feat)
        labels.extend(y.numpy())
        predictions.extend(preds)
        confidences.extend(confs)
    
    features = np.concatenate(features, axis=0)
    labels = np.array(labels)
    predictions = np.array(predictions)
    confidences = np.array(confidences)
    
    return features, labels, predictions, confidences


# ================= FEATURE SPACE ANALYSIS =================
def analyze_feature_space(features, labels, name):
    """
    Комплексный анализ пространства признаков
    
    Метрики:
    - Silhouette Score: качество кластеризации (выше = лучше разделимы)
    - Davies-Bouldin Index: компактность кластеров (ниже = лучше)
    - Calinski-Harabasz Index: дисперсия между/внутри кластеров (выше = лучше)
    - Feature Variance: разнообразие признаков
    - Nearest Neighbor Consistency: стабильность соседей
    """
    
    # Нормализация признаков
    scaler = StandardScaler()
    features_norm = scaler.fit_transform(features)
    
    # PCA для снижения размерности
    pca = PCA(n_components=min(50, features.shape[0], features.shape[1]))
    features_pca = pca.fit_transform(features_norm)
    
    # Основные метрики кластеризации
    metrics = {}
    
    try:
        metrics['silhouette_score'] = silhouette_score(features_pca, labels)
    except Exception:
        metrics['silhouette_score'] = np.nan
    
    try:
        metrics['davies_bouldin'] = davies_bouldin_score(features_pca, labels)
    except Exception:
        metrics['davies_bouldin'] = np.nan
    
    try:
        metrics['calinski_harabasz'] = calinski_harabasz_score(features_pca, labels)
    except Exception:
        metrics['calinski_harabasz'] = np.nan
    
    # Дисперсия признаков (разнообразие)
    metrics['feature_variance_mean'] = float(features.std(axis=0).mean())
    metrics['feature_variance_std'] = float(features.std(axis=0).std())
    
    # Объяснённая дисперсия PCA
    metrics['pca_explained_var_10'] = float(pca.explained_variance_ratio_[:10].sum())
    metrics['pca_explained_var_50'] = float(pca.explained_variance_ratio_[:50].sum())
    
    # Анализ по классам
    per_class_metrics = {}
    for cls in np.unique(labels):
        mask = labels == cls
        if mask.sum() > 1:
            cls_features = features_pca[mask]
            cls_center = cls_features.mean(axis=0)
            cls_dispersion = np.mean(np.linalg.norm(cls_features - cls_center, axis=1))
            per_class_metrics[f'class_{cls}_dispersion'] = float(cls_dispersion)
            per_class_metrics[f'class_{cls}_size'] = int(mask.sum())
    
    metrics.update(per_class_metrics)
    
    return metrics, features_pca


# ================= VISUALIZATION =================
def visualize_feature_space(all_features, all_labels, all_names, save_path):
    """Визуализация пространства признаков для разных конфигураций"""
    
    n_configs = len(all_features)
    fig, axes = plt.subplots(2, n_configs, figsize=(6*n_configs, 12))
    
    if n_configs == 1:
        axes = axes.reshape(-1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, config.num_classes))
    
    for idx, (features, labels, name) in enumerate(zip(all_features, all_labels, all_names)):
        # t-SNE визуализация
        tsne = TSNE(n_components=2, random_state=config.seed, perplexity=min(30, len(features)-1))
        features_2d = tsne.fit_transform(features)
        
        # Scatter plot
        ax1 = axes[0, idx]
        for cls in range(config.num_classes):
            mask = labels == cls
            ax1.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                       c=[colors[cls]], label=f'Class {cls}', alpha=0.6, s=10)
        ax1.set_title(f'{name}\n(t-SNE)', fontsize=12, fontweight='bold')
        ax1.legend(markerscale=2, fontsize=8)
        ax1.set_xticks([])
        ax1.set_yticks([])
        
        # PCA визуализация (первые 2 компоненты)
        pca = PCA(n_components=2)
        features_pca2 = pca.fit_transform(features)
        
        ax2 = axes[1, idx]
        for cls in range(config.num_classes):
            mask = labels == cls
            ax2.scatter(features_pca2[mask, 0], features_pca2[mask, 1], 
                       c=[colors[cls]], label=f'Class {cls}', alpha=0.6, s=10)
        ax2.set_title(f'{name}\n(PCA 2D)', fontsize=12, fontweight='bold')
        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax2.legend(markerscale=2, fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Визуализация сохранена: {save_path}")


def plot_metrics_comparison(all_metrics, save_path):
    """Сравнительный график метрик"""
    
    df = pd.DataFrame(all_metrics)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Silhouette Score
    ax = axes[0, 0]
    df_plot = df[df['metric'] == 'silhouette_score']
    bars = ax.bar(range(len(df_plot)), df_plot['value'].values)
    ax.set_xticks(range(len(df_plot)))
    ax.set_xticklabels(df_plot['experiment'].values, rotation=45, ha='right')
    ax.set_title('Silhouette Score\n(выше = лучше разделение)', fontweight='bold')
    ax.set_ylabel('Score')
    # Раскрасить бары
    for i, bar in enumerate(bars):
        if 'syn' in df_plot['experiment'].values[i].lower():
            bar.set_color('orange')
        elif 'aug' in df_plot['experiment'].values[i].lower():
            bar.set_color('green')
        else:
            bar.set_color('blue')
    ax.axhline(y=df_plot[df_plot['experiment'] == 'real']['value'].values[0], 
              color='red', linestyle='--', alpha=0.5, label='Real baseline')
    ax.legend()
    
    # Davies-Bouldin Index
    ax = axes[0, 1]
    df_plot = df[df['metric'] == 'davies_bouldin']
    bars = ax.bar(range(len(df_plot)), df_plot['value'].values)
    ax.set_xticks(range(len(df_plot)))
    ax.set_xticklabels(df_plot['experiment'].values, rotation=45, ha='right')
    ax.set_title('Davies-Bouldin Index\n(ниже = компактнее кластеры)', fontweight='bold')
    ax.set_ylabel('Index')
    for i, bar in enumerate(bars):
        if 'syn' in df_plot['experiment'].values[i].lower():
            bar.set_color('orange')
        elif 'aug' in df_plot['experiment'].values[i].lower():
            bar.set_color('green')
        else:
            bar.set_color('blue')
    
    # Feature Variance
    ax = axes[0, 2]
    df_plot = df[df['metric'] == 'feature_variance_mean']
    bars = ax.bar(range(len(df_plot)), df_plot['value'].values)
    ax.set_xticks(range(len(df_plot)))
    ax.set_xticklabels(df_plot['experiment'].values, rotation=45, ha='right')
    ax.set_title('Feature Variance\n(выше = разнообразнее признаки)', fontweight='bold')
    ax.set_ylabel('Variance')
    for i, bar in enumerate(bars):
        if 'syn' in df_plot['experiment'].values[i].lower():
            bar.set_color('orange')
        elif 'aug' in df_plot['experiment'].values[i].lower():
            bar.set_color('green')
        else:
            bar.set_color('blue')
    
    # Class Dispersion (усреднённая)
    ax = axes[1, 0]
    dispersion_data = []
    for exp_name in df['experiment'].unique():
        class_dispersions = []
        for cls in range(config.num_classes):
            metric_name = f'class_{cls}_dispersion'
            if metric_name in df[df['experiment'] == exp_name]['metric'].values:
                val = df[(df['experiment'] == exp_name) & (df['metric'] == metric_name)]['value'].values[0]
                class_dispersions.append(val)
        if class_dispersions:
            dispersion_data.append({
                'experiment': exp_name,
                'value': np.mean(class_dispersions),
                'std': np.std(class_dispersions)
            })
    
    if dispersion_data:
        disp_df = pd.DataFrame(dispersion_data)
        bars = ax.bar(range(len(disp_df)), disp_df['value'].values, 
                     yerr=disp_df['std'].values, capsize=5)
        ax.set_xticks(range(len(disp_df)))
        ax.set_xticklabels(disp_df['experiment'].values, rotation=45, ha='right')
        ax.set_title('Avg Class Dispersion\n(ниже = классы компактнее)', fontweight='bold')
        ax.set_ylabel('Dispersion')
    
    # Calinski-Harabasz Index
    ax = axes[1, 1]
    df_plot = df[df['metric'] == 'calinski_harabasz']
    if len(df_plot) > 0:
        bars = ax.bar(range(len(df_plot)), df_plot['value'].values)
        ax.set_xticks(range(len(df_plot)))
        ax.set_xticklabels(df_plot['experiment'].values, rotation=45, ha='right')
        ax.set_title('Calinski-Harabasz Index\n(выше = лучше разделение)', fontweight='bold')
        ax.set_ylabel('Index')
    
    # PCA Explained Variance
    ax = axes[1, 2]
    df_plot = df[df['metric'] == 'pca_explained_var_10']
    if len(df_plot) > 0:
        bars = ax.bar(range(len(df_plot)), df_plot['value'].values)
        ax.set_xticks(range(len(df_plot)))
        ax.set_xticklabels(df_plot['experiment'].values, rotation=45, ha='right')
        ax.set_title('PCA Explained Variance (10 comp)\n(ниже = сложнее структура)', fontweight='bold')
        ax.set_ylabel('Ratio')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Сравнительный график сохранён: {save_path}")


# ================= MAIN ANALYSIS =================
def main():
    global processor, real_ds, aug_ds, syn_ds, test_ds
    
    print("\n📦 Loading datasets...")
    processor = AutoImageProcessor.from_pretrained(config.model_name)
    
    real_ds = SafeDataset(config.real_path, "Real train")
    aug_ds = SafeDataset(config.aug_path, "Augmented")
    syn_ds = SafeDataset(config.syn_path, "Synthetic")
    test_ds = SafeDataset(config.test_path, "Test")
    
    print(f"\n📊 Dataset sizes:")
    print(f"  Real:  {len(real_ds)}")
    print(f"  Aug:   {len(aug_ds)}")
    print(f"  Syn:   {len(syn_ds)}")
    print(f"  Test:  {len(test_ds)}")
    
    # ===== ЭКСПЕРИМЕНТЫ =====
    experiments = []
    
    # Базовые конфигурации
    base_configs = []
    if config.analyze_real:
        base_configs.append(('real', 'Real only (baseline)', None, 0))
    if config.analyze_aug:
        for size in config.extra_sizes:
            if size > 0:
                base_configs.append((f'real+aug_{size}', f'Real + Aug {size}', aug_ds, size))
    if config.analyze_syn:
        for size in config.extra_sizes:
            if size > 0:
                base_configs.append((f'real+syn_{size}', f'Real + Syn {size}', syn_ds, size))
    
    print(f"\n🔬 Running {len(base_configs)} experiments...")
    print("-"*70)
    
    all_metrics = []
    all_features_for_viz = []
    all_labels_for_viz = []
    all_names_for_viz = []
    
    for exp_name, exp_desc, extra_ds, n_extra in base_configs:
        print(f"\n{'='*70}")
        print(f"Experiment: {exp_desc}")
        print(f"{'='*70}")
        
        # Создаём датасет
        if extra_ds is None:
            train_ds = real_ds
        else:
            train_ds = MixDataset(real_ds, extra_ds, n_extra)
        
        print(f"  Train samples: {len(train_ds)}")
        
        # Обучаем или загружаем модель
        model_path = config.models_dir / f"model_{exp_name}.pt"
        
        if model_path.exists() and not config.train_models:
            print(f"  📥 Loading saved model: {model_path}")
            model = DinoClassifier().to(config.device)
            model.load_state_dict(torch.load(model_path))
        else:
            print(f"  🏋️ Training model...")
            model = DinoClassifier().to(config.device)
            train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
            history = train_model(model, train_loader, exp_name)
            
            # Сохраняем модель
            torch.save(model.state_dict(), model_path)
            print(f"  💾 Model saved: {model_path}")
        
        # ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ НА ТЕСТОВОМ НАБОРЕ
        print(f"  🔍 Extracting features from test set...")
        features, labels, preds, confs = extract_features(model, test_ds, "test")
        
        # АНАЛИЗ ПРОСТРАНСТВА ПРИЗНАКОВ
        print(f"  📊 Analyzing feature space...")
        metrics, features_pca = analyze_feature_space(features, labels, exp_name)
        
        # Сохраняем для визуализации
        all_features_for_viz.append(features_pca)
        all_labels_for_viz.append(labels)
        all_names_for_viz.append(exp_desc)
        
        # Вывод метрик
        print(f"\n  📈 Results for {exp_desc}:")
        print(f"  {'─'*50}")
        for metric_name, value in metrics.items():
            if 'class_' not in metric_name:
                print(f"  {metric_name:30s}: {value:.4f}")
        
        # Собираем метрики для общего графика
        for metric_name, value in metrics.items():
            all_metrics.append({
                'experiment': exp_name,
                'description': exp_desc,
                'metric': metric_name,
                'value': value,
                'train_size': len(train_ds),
                'extra_type': 'none' if extra_ds is None else ('aug' if 'aug' in exp_name else 'syn')
            })
    
    # ===== ВИЗУАЛИЗАЦИЯ =====
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"\n{'='*70}")
    print("📊 GENERATING VISUALIZATIONS")
    print(f"{'='*70}")
    
    # 1. Визуализация пространства признаков
    viz_path = config.results_dir / f"feature_space_{timestamp}.png"
    visualize_feature_space(all_features_for_viz, all_labels_for_viz, all_names_for_viz, viz_path)
    
    # 2. Сравнительный график метрик
    metrics_path = config.results_dir / f"metrics_comparison_{timestamp}.png"
    plot_metrics_comparison(all_metrics, metrics_path)
    
    # ===== ПРОВЕРКА ГИПОТЕЗЫ =====
    print(f"\n{'='*70}")
    print("🔍 HYPOTHESIS VERIFICATION")
    print(f"{'='*70}")
    
    # Извлекаем silhouette scores для синтетики
    syn_silhouettes = {}
    real_silhouette = None
    
    for m in all_metrics:
        if m['metric'] == 'silhouette_score':
            if m['experiment'] == 'real':
                real_silhouette = m['value']
            elif 'syn' in m['experiment']:
                size = int(m['experiment'].split('_')[-1])
                syn_silhouettes[size] = m['value']
    
    print(f"\n📊 Silhouette Score Analysis:")
    print(f"  Real baseline:        {real_silhouette:.4f}")
    for size in sorted(syn_silhouettes.keys()):
        diff = syn_silhouettes[size] - real_silhouette
        print(f"  Real+Syn {size}:        {syn_silhouettes[size]:.4f} ({diff:+.4f} vs baseline)")
    
    # Проверка double descent
    sizes_sorted = sorted(syn_silhouettes.keys())
    if len(sizes_sorted) >= 3:
        s1, s2, s3 = sizes_sorted[:3]
        print(f"\n🔬 Double Descent Check:")
        print(f"  Silhouette {s1}: {syn_silhouettes[s1]:.4f}")
        print(f"  Silhouette {s2}: {syn_silhouettes[s2]:.4f}")
        print(f"  Silhouette {s3}: {syn_silhouettes[s3]:.4f}")
        
        if syn_silhouettes[s2] < syn_silhouettes[s1] and syn_silhouettes[s3] > syn_silhouettes[s2]:
            print(f"\n  ✅ HYPOTHESIS CONFIRMED!")
            print(f"  Silhouette drops at {s2} and recovers at {s3}")
            print(f"  This is consistent with double descent behavior")
        elif syn_silhouettes[s3] > syn_silhouettes[s2]:
            print(f"\n  ⚠️  Partial confirmation: recovery at {s3} but no clear dip")
        else:
            print(f"\n  ❌ Hypothesis not confirmed with this data")
    
    # Сохраняем все метрики
    metrics_df = pd.DataFrame(all_metrics)
    metrics_csv = config.results_dir / f"all_metrics_{timestamp}.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    
    # Полный отчёт в JSON
    report = {
        'timestamp': timestamp,
        'hypothesis': 'Double descent for synthetic data with DINOv2',
        'real_silhouette': real_silhouette,
        'syn_silhouettes': syn_silhouettes,
        'all_metrics': all_metrics,
        'config': {
            'model': config.model_name,
            'device': config.device,
            'epochs': config.epochs,
            'extra_sizes': config.extra_sizes
        }
    }
    
    report_path = config.results_dir / f"hypothesis_report_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n{'='*70}")
    print("✅ ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"📁 Results saved to: {config.results_dir}")
    print(f"  - Feature space visualization: {viz_path.name}")
    print(f"  - Metrics comparison: {metrics_path.name}")
    print(f"  - All metrics CSV: {metrics_csv.name}")
    print(f"  - Full report JSON: {report_path.name}")
    
    # Итоговая таблица
    print(f"\n📊 Summary Table:")
    print("─"*80)
    print(f"{'Experiment':<25s} {'Silhouette':>12s} {'Davies-B':>12s} {'Var':>12s} {'Train Size':>12s}")
    print("─"*80)
    
    exp_summary = {}
    for m in all_metrics:
        exp = m['experiment']
        if exp not in exp_summary:
            exp_summary[exp] = {}
        exp_summary[exp][m['metric']] = m['value']
        exp_summary[exp]['train_size'] = m['train_size']
    
    for exp in sorted(exp_summary.keys()):
        d = exp_summary[exp]
        sil = d.get('silhouette_score', np.nan)
        db = d.get('davies_bouldin', np.nan)
        var = d.get('feature_variance_mean', np.nan)
        ts = d.get('train_size', 0)
        print(f"{exp:<25s} {sil:>12.4f} {db:>12.4f} {var:>12.4f} {ts:>12d}")
    
    print("─"*80)


if __name__ == "__main__":
    main()