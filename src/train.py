import argparse, os, json, time
from typing import Dict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from src.dataset import FolderBinaryDataset
from src.model import build_model

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=str, default='kaggle_pneumonia', choices=['kaggle_pneumonia'])
    ap.add_argument('--data_dir', type=str, required=True)
    ap.add_argument('--arch', type=str, default='resnet50')
    ap.add_argument('--img_size', type=int, default=224)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--out_dir', type=str, default='models')
    ap.add_argument('--num_workers', type=int, default=2)
    ap.add_argument('--no_pretrained', action='store_true')
    args = ap.parse_args()
    return args

def make_loaders(data_dir, img_size, batch_size, num_workers):
    train_ds = FolderBinaryDataset(data_dir, 'train', img_size=img_size, augment=True)
    val_ds = FolderBinaryDataset(data_dir, 'val', img_size=img_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader

def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)
    return {'acc': acc, 'f1': f1}

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('[INFO] Using device:', device)

    train_loader, val_loader = make_loaders(args.data_dir, args.img_size, args.batch_size, args.num_workers)

    model = build_model(args.arch, num_classes=2, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

    best_f1, best_path = 0.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * x.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        metrics = evaluate(model, val_loader, device)
        print(f'Epoch {epoch}: train_loss={train_loss:.4f} val_acc={metrics["acc"]:.4f} val_f1={metrics["f1"]:.4f}')

        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_path = os.path.join(args.out_dir, f'kaggle_{args.arch}_best.pth')
            torch.save({'arch': args.arch,
                        'state_dict': model.state_dict(),
                        'img_size': args.img_size}, best_path)
            with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
                json.dump({'best_f1': best_f1, 'val_acc': metrics['acc']}, f, indent=2)

    print('[DONE] Best F1:', best_f1, 'Saved:', best_path)

if __name__ == '__main__':
    main()
