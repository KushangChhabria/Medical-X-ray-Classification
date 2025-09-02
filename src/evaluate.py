import argparse, os, json
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from src.dataset import FolderBinaryDataset
from src.model import build_model

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=str, default='kaggle_pneumonia', choices=['kaggle_pneumonia'])
    ap.add_argument('--data_dir', type=str, required=True)
    ap.add_argument('--arch', type=str, default=None, help='Leave None to read from ckpt')
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--img_size', type=int, default=None, help='Leave None to read from ckpt')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--num_workers', type=int, default=2)
    return ap.parse_args()

def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.ckpt, map_location='cpu')
    arch = args.arch or ckpt.get('arch', 'resnet50')
    img_size = args.img_size or ckpt.get('img_size', 224)

    ds = FolderBinaryDataset(args.data_dir, 'test', img_size=img_size, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(arch, num_classes=2, pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    model.to(device).eval()

    all_logits, all_targets = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            all_logits.append(logits.cpu())
            all_targets.append(y.cpu())

    import torch.nn.functional as F
    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    probs = F.softmax(logits, dim=1)[:, 1]  # probability of PNEUMONIA
    preds = (probs >= 0.5).long()

    acc = accuracy_score(targets.numpy(), preds.numpy())
    f1 = f1_score(targets.numpy(), preds.numpy())
    try:
        auc = roc_auc_score(targets.numpy(), probs.numpy())
    except Exception:
        auc = float('nan')

    print(json.dumps({'acc': acc, 'f1': f1, 'auc': auc}, indent=2))

if __name__ == '__main__':
    main()
