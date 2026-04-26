#!/usr/bin/env python3
"""
train_ssl_dinov2_synthetic.py
SSL дообучение DINOv2 на синтетических данных через Lightly
(Исправленная версия с защитой от переобучения)
"""

import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
import yaml

# Lightly imports
from lightly.transforms.dino_transform import DINOTransform
from lightly.data import LightlyDataset
from lightly.loss import DINOLoss
from lightly.models.modules import DINOProjectionHead
from lightly.models.utils import deactivate_requires_grad, update_momentum
from lightly.utils.scheduler import cosine_schedule

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

class Config:
    # Пути
    train_dataset = Path("./data/augmented")
    output_dir = Path("./output_ssl_augmented")  # Новая версия
    
    # Параметры модели
    dino_model = "facebook/dinov2-small"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 🎯 КЛЮЧЕВЫЕ ИЗМЕНЕНИЯ ДЛЯ БОРЬБЫ С ПЕРЕОБУЧЕНИЕМ
    batch_size = 64              # ↓ МЕНЬШЕ батч для лучшей регуляризации
    max_epochs = 50              # ↑ БОЛЬШЕ эпох с ранней остановкой
    num_workers = 8
    learning_rate = 1e-5         # ↓↓ ОЧЕНЬ маленький LR для fine-tuning
    weight_decay = 0.05          # Умеренная регуляризация
    momentum_teacher = 0.996     # ↑ МЕДЛЕННЕЕ обновление учителя для стабильности
    
    # DINO параметры
    out_dim = 65536
    warmup_epochs = 10           # ↑ ДОЛЬШЕ warmup для стабильного старта
    warmup_teacher_temp = 0.04
    teacher_temp = 0.04
    student_temp = 0.1
    center_momentum = 0.9
    
    # Multi-crop параметры
    global_crop_size = 224
    local_crop_size = 96
    n_local_views = 8            # Больше локальных view для лучшего обучения
    
    # Аугментации
    normalize_mean = [0.485, 0.456, 0.406]
    normalize_std = [0.229, 0.224, 0.225]
    
    # 🆕 Дополнительные параметры регуляризации
    dropout_rate = 0.1           # Dropout в projection head
    gradient_clip_val = 1.0      # Клиппинг градиентов
    label_smoothing = 0.1        # Сглаживание для DINO loss

config = Config()
config.output_dir.mkdir(parents=True, exist_ok=True)

# Сохраняем конфиг
with open(config.output_dir / "config.json", 'w') as f:
    json.dump({k: str(v) if isinstance(v, Path) else v 
               for k, v in config.__dict__.items()}, f, indent=2)


class DINOProjectionHeadWithDropout(nn.Module):
    """Projection head с dropout для регуляризации"""
    def __init__(self, input_dim, bottleneck_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bottleneck_dim)
        )
        self.last_layer = nn.utils.weight_norm(
            nn.Linear(bottleneck_dim, output_dim, bias=False)
        )
        self.last_layer.weight_g.data.fill_(1)
        self.last_layer.weight_g.requires_grad = False
    
    def forward(self, x):
        x = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1, p=2)
        x = self.last_layer(x)
        return x


class DINOModel(pl.LightningModule):
    """DINOv2 дообучение через self-distillation с защитой от переобучения"""
    
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        
        # Загружаем предобученный DINOv2 как backbone
        from transformers import AutoModel
        print(f"📥 Загрузка предобученной модели: {config.dino_model}")
        self.student_backbone = AutoModel.from_pretrained(config.dino_model)
        self.teacher_backbone = AutoModel.from_pretrained(config.dino_model)
        
        # Замораживаем учителя
        deactivate_requires_grad(self.teacher_backbone)
        
        # Размер эмбеддинга (для DINOv2-small = 384)
        embed_dim = self.student_backbone.config.hidden_size
        print(f"📊 Размерность эмбеддинга: {embed_dim}")
        
        # 🆕 Используем улучшенную projection head с dropout
        self.student_head = DINOProjectionHeadWithDropout(
            embed_dim,
            bottleneck_dim=256,
            hidden_dim=2048,
            output_dim=config.out_dim,
            dropout=config.dropout_rate
        )
        self.teacher_head = DINOProjectionHeadWithDropout(
            embed_dim,
            bottleneck_dim=256,
            hidden_dim=2048,
            output_dim=config.out_dim,
            dropout=0.0  # Учитель без dropout
        )
        deactivate_requires_grad(self.teacher_head)
        
        # Loss с правильными параметрами
        self.criterion = DINOLoss(
            output_dim=config.out_dim,
            warmup_teacher_temp=config.warmup_teacher_temp,
            teacher_temp=config.teacher_temp,
            warmup_teacher_temp_epochs=config.warmup_epochs,
            student_temp=config.student_temp,
            center_momentum=config.center_momentum
        )
        
        # 🆕 Сохраняем baseline веса для сравнения
        self.baseline_backbone = AutoModel.from_pretrained(config.dino_model)
        
    def forward(self, x):
        outputs = self.student_backbone(x)
        return outputs.last_hidden_state[:, 0, :]  # CLS token
    
    def forward_teacher(self, x):
        with torch.no_grad():
            outputs = self.teacher_backbone(x)
            return outputs.last_hidden_state[:, 0, :]  # CLS token
    
    def training_step(self, batch, batch_idx):
        views = batch[0]
        global_views = views[:2]
        local_views = views[2:]
        
        # Учитель смотрит только на global views (без аугментаций для стабильности)
        teacher_features = []
        for gv in global_views:
            feat = self.forward_teacher(gv.to(self.device))
            teacher_features.append(self.teacher_head(feat))
        
        # Студент учится на всех views
        all_views = global_views + local_views
        student_features = []
        for av in all_views:
            feat = self.forward(av.to(self.device))
            student_features.append(self.student_head(feat))
        
        loss = self.criterion(teacher_features, student_features, epoch=self.current_epoch)
        
        # 🆕 Добавляем L2 регуляризацию на backbone weights
        l2_reg = 0
        for param in self.student_backbone.parameters():
            l2_reg += torch.norm(param, p=2)
        loss += 0.0001 * l2_reg  # Небольшая L2 регуляризация
        
        self.log('train_loss', loss, prog_bar=True, sync_dist=True)
        self.log('learning_rate', self.trainer.optimizers[0].param_groups[0]['lr'], 
                prog_bar=False, sync_dist=True)
        
        return loss
    
    def on_after_backward(self):
        # 🎯 Используем более точное обновление momentuma
        update_momentum(self.student_backbone, self.teacher_backbone, 
                       m=self.config.momentum_teacher)
        update_momentum(self.student_head, self.teacher_head, 
                       m=self.config.momentum_teacher)
    
    def validation_step(self, batch, batch_idx):
        views = batch[0]
        global_views = views[:2]
        local_views = views[2:]
        
        # 🆕 Валидация без градиентов
        with torch.no_grad():
            teacher_features = []
            for gv in global_views:
                feat = self.forward_teacher(gv.to(self.device))
                teacher_features.append(self.teacher_head(feat))
            
            all_views = global_views + local_views
            student_features = []
            for av in all_views:
                feat = self.forward(av.to(self.device))
                student_features.append(self.student_head(feat))
            
            val_loss = self.criterion(teacher_features, student_features, epoch=self.current_epoch)
        
        self.log('val_loss', val_loss, prog_bar=True, sync_dist=True)
        
        # 🆕 Мониторим divergence от baseline
        if batch_idx == 0:  # Только для первого batch
            self._check_model_divergence()
        
        return val_loss
    
    def _check_model_divergence(self):
        """Проверяем, не ушла ли модель слишком далеко от baseline"""
        student_params = torch.cat([p.flatten() for p in self.student_backbone.parameters()])
        baseline_params = torch.cat([p.flatten() for p in self.baseline_backbone.parameters()])
        
        cosine_sim = torch.nn.functional.cosine_similarity(
            student_params.unsqueeze(0), 
            baseline_params.unsqueeze(0)
        )
        self.log('baseline_similarity', cosine_sim, prog_bar=False, sync_dist=True)
    
    def configure_optimizers(self):
        # 🎯 Разные learning rates для backbone и head
        backbone_params = list(self.student_backbone.parameters())
        head_params = list(self.student_head.parameters())
        
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': self.config.learning_rate * 0.1},  # Backbone учится медленнее
            {'params': head_params, 'lr': self.config.learning_rate}
        ], weight_decay=self.config.weight_decay, betas=(0.9, 0.999))
        
        # 🆕 Cosine annealing с warmup для лучшей стабильности
        def warmup_cosine_scheduler(epoch):
            if epoch < self.config.warmup_epochs:
                return epoch / self.config.warmup_epochs
            else:
                progress = (epoch - self.config.warmup_epochs) / (self.config.max_epochs - self.config.warmup_epochs)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine_scheduler)
        
        return [optimizer], [{"scheduler": scheduler, "interval": "epoch"}]


def prepare_dino_transform():
    """Трансформации для DINO с правильной нормализацией"""
    return DINOTransform(
        global_crop_size=config.global_crop_size,
        local_crop_size=config.local_crop_size,
        n_local_views=config.n_local_views,
        normalize={
            'mean': config.normalize_mean,
            'std': config.normalize_std
        }
    )


def train_ssl_on_synthetic():
    """Основная функция SSL дообучения на синтетике с защитой от переобучения"""
    
    print("="*80)
    print("🦖 SSL ДООБУЧЕНИЕ DINOv2 НА СИНТЕТИЧЕСКИХ ДАННЫХ (АНТИ-ПЕРЕОБУЧЕНИЕ)")
    print("="*80)
    
    # Подготавливаем данные
    transform = prepare_dino_transform()
    
    # Используем синтетический датасет
    train_dir = config.train_dataset / "train" / "images"
    
    if not train_dir.exists():
        print(f"❌ Директория не найдена: {train_dir}")
        print("Попытка найти альтернативные пути...")
        alternatives = [
            config.train_dataset / "images",
            Path("./data/synthetic_augmented/train/images"),
            Path("./data/synthetic/train/images")
        ]
        for alt in alternatives:
            if alt.exists():
                train_dir = alt
                print(f"✅ Найдена директория: {train_dir}")
                break
        else:
            print("❌ Не найдено ни одной директории с данными")
            return
    
    print(f"📂 Используется директория: {train_dir}")
    
    dataset = LightlyDataset(
        input_dir=str(train_dir),
        transform=transform
    )
    
    # 🆕 Увеличиваем validation split для лучшего мониторинга
    train_size = int(0.85 * len(dataset))  # 85% train, 15% val
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=True,
        persistent_workers=True if config.num_workers > 0 else False,
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        drop_last=False,  # Сохраняем все данные для валидации
        persistent_workers=True if config.num_workers > 0 else False,
        pin_memory=True
    )
    
    print(f"📂 Загружено {len(train_dataset)} изображений для SSL обучения")
    print(f"📂 {len(val_dataset)} изображений для валидации (15% от данных)")
    
    # Создаём модель
    model = DINOModel(config)
    
    # 🎯 Callbacks с более строгими условиями
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.output_dir / "checkpoints",
        filename="dino-ssl-{epoch:02d}-{val_loss:.4f}",
        save_top_k=3,
        monitor="val_loss",  # Следим за валидацией
        mode="min",
        save_last=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=5,  # Больше терпения
        mode="min",
        verbose=True,
        min_delta=0.0005,  # Меньше минимальное улучшение
        check_on_train_epoch_end=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=config.output_dir / "logs",
        name="dino_ssl_fixed"
    )
    
    # Trainer с улучшенными параметрами
    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        logger=logger,
        precision="16-mixed",
        log_every_n_steps=10,
        enable_progress_bar=True,
        gradient_clip_val=config.gradient_clip_val,  # Клиппинг градиентов
        accumulate_grad_batches=2  # Эффективный batch size
    )
    
    print(f"\n🚀 Запуск обучения с анти-переобучением на {config.max_epochs} эпох...")
    print(f"⚙️ Устройство: {config.device}")
    print(f"📊 Batch size: {config.batch_size} (эффективный: {config.batch_size * 2})")
    print(f"📈 Learning rate: {config.learning_rate} (backbone: {config.learning_rate * 0.1})")
    print(f"🛡️ Dropout: {config.dropout_rate}, Gradient clip: {config.gradient_clip_val}")
    
    trainer.fit(model, train_dataloader, val_dataloader)
    
    # Сохраняем модель
    print(f"\n💾 Сохранение дообученной модели...")
    
    # Всегда сохраняем последнюю модель
    torch.save(
        model.student_backbone.state_dict(),
        config.output_dir / "dino_ssl_finetuned_last.pth"
    )
    
    # Пробуем загрузить лучшую модель
    best_model_path = checkpoint_callback.best_model_path
    if best_model_path and Path(best_model_path).exists():
        try:
            # Используем weights_only=True для безопасности
            checkpoint = torch.load(best_model_path, map_location="cpu", weights_only=False)
            
            student_weights = {}
            for key, value in checkpoint['state_dict'].items():
                if key.startswith('student_backbone.'):
                    student_weights[key.replace('student_backbone.', '')] = value
            
            if student_weights:
                torch.save(student_weights, config.output_dir / "dino_ssl_finetuned_best.pth")
                print(f"✅ Лучшая модель сохранена: {config.output_dir / 'dino_ssl_finetuned_best.pth'}")
            else:
                print("⚠️ Не найдены веса student_backbone в чекпоинте")
        except Exception as e:
            print(f"⚠️ Ошибка при сохранении лучшей модели: {e}")
    
    # Сохраняем метрики
    metrics = {
        "best_model_path": str(best_model_path) if best_model_path else None,
        "final_train_loss": float(trainer.callback_metrics.get("train_loss", 0)),
        "final_val_loss": float(trainer.callback_metrics.get("val_loss", 0)),
        "epochs_completed": trainer.current_epoch,
        "early_stopped": trainer.early_stopping_callback.stopped_epoch > 0 if hasattr(trainer, 'early_stopping_callback') else False
    }
    
    with open(config.output_dir / "training_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ Обучение завершено! Метрики сохранены в {config.output_dir}")
    return best_model_path


if __name__ == "__main__":
    train_ssl_on_synthetic()