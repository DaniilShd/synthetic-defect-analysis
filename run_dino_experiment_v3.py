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
    syn_path = Path("./data/synthetic/synthetic_train")
    
    test_path = Path("./data/original/test")

config = Config()

# ================= DATASET =================
class SafeDataset(Dataset):
    def __init__(self, root, name=""):
        self.samples = []
        
        images_dir = root / "images"
        labels_dir = root / "labels"
        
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
    def __init__(self, real, extra, n_extra):
        self.samples = []
        
        # все реальные
        for i in range(len(real)):
            self.samples.append((real, i))
        
        # добавляем extra
        extra_idx = random.sample(range(len(extra)), min(n_extra, len(extra)))
        for i in extra_idx:
            self.samples.append((extra, i))
        
        random.shuffle(self.samples)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        ds, i = self.samples[idx]
        return ds[i]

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
def train(model, loader):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    loss_fn = nn.CrossEntropyLoss()
    
    for epoch in range(config.epochs):
        total = 0
        
        for x, y in tqdm(loader, desc=f"epoch {epoch}"):
            x = x.to(config.device)
            y = y.to(config.device)
            
            logits = model(x)
            loss = loss_fn(logits, y)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            total += loss.item()
        
        print(f"epoch {epoch}: loss={total/len(loader):.4f}")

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

# ================= MAIN =================
if __name__ == "__main__":
    processor = AutoImageProcessor.from_pretrained(config.model_name)
    
    real = SafeDataset(config.real_path, "real")
    aug = SafeDataset(config.aug_path, "augmented")
    syn = SafeDataset(config.syn_path, "synthetic")
    test = SafeDataset(config.test_path, "test")
    
    test_loader = DataLoader(test, batch_size=config.batch_size)
    
    def run(name, dataset):
        print(f"\n===== {name} =====")
        
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
        model = DinoClassifier().to(config.device)
        
        train(model, loader)
        acc, f1 = evaluate(model, test_loader)
        
        print(f"{name}: acc={acc:.4f}, f1={f1:.4f}")
        return acc, f1
    
    # baseline
    run("real", real)
    
    # augmented
    run("real+aug", MixDataset(real, aug, 2000))
    
    # synthetic
    run("real+syn", MixDataset(real, syn, 2000))