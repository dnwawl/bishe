import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import logging
import random
import os
import argparse
import glob

from model import ConditionedDualTaskHeteroGNN

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, criterion_packer, criterion_family):
    model.eval()
    total_loss, total_packer_loss, total_family_loss = 0, 0, 0
    all_packer_preds, all_packer_labels = [], []
    all_family_preds, all_family_labels = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            batch_dict = {ntype: batch[ntype].batch for ntype in batch.node_types if 'batch' in batch[ntype]}
            out_packer, out_family = model(batch.x_dict, batch.edge_index_dict, batch_dict, batch.delta)

            y_packer = batch.y_packer.view(-1)
            y_family = batch.y_family.view(-1)

            loss_packer = criterion_packer(out_packer, y_packer)
            loss_family = criterion_family(out_family, y_family)
            loss = loss_packer + loss_family

            total_loss += loss.item() * batch.num_graphs
            all_packer_preds.extend(out_packer.argmax(dim=1).cpu().numpy())
            all_packer_labels.extend(y_packer.cpu().numpy())
            all_family_preds.extend(out_family.argmax(dim=1).cpu().numpy())
            all_family_labels.extend(y_family.cpu().numpy())

    num_samples = len(loader.dataset)
    return {
        'loss': total_loss / num_samples,
        'packer_acc': accuracy_score(all_packer_labels, all_packer_preds),
        'packer_f1': f1_score(all_packer_labels, all_packer_preds, average='macro', zero_division=0),
        'family_acc': accuracy_score(all_family_labels, all_family_preds),
        'family_f1': f1_score(all_family_labels, all_family_preds, average='macro', zero_division=0)
    }


def main(args):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 【核心修复：动态加载分块文件，取代单一大文件】
    source_dir = r"C:\data\code\analyse\example"  # 替换为你的分块文件实际所在目录
    pt_files = glob.glob(os.path.join(source_dir, "dual_task_dataset_part*.pt"))

    if not pt_files:
        logger.error(f"找不到任何分块数据集文件！请检查路径：{source_dir}")
        return

    pt_files.sort()
    logger.info(f"找到 {len(pt_files)} 个数据分块，正在无缝加载到内存中...")

    dataset = []
    for file_path in pt_files:
        logger.info(f"  └─ 加载: {os.path.basename(file_path)}")
        part_data = torch.load(file_path, weights_only=False)
        dataset.extend(part_data)

    logger.info(f"数据集全部加载完毕，共 {len(dataset)} 个样本。")

    random.shuffle(dataset)

    num_samples = len(dataset)
    train_size = int(0.7 * num_samples)
    val_size = int(0.1 * num_samples)

    train_dataset = dataset[:train_size]
    val_dataset = dataset[train_size:train_size + val_size]
    test_dataset = dataset[train_size + val_size:]

    logger.info(f"训练集 {len(train_dataset)}, 验证集 {len(val_dataset)}, 测试集 {len(test_dataset)}")

    # 异构图变大了，如果显存不足(OOM)，请将这里的 batch_size 改为 32 或 16
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = ConditionedDualTaskHeteroGNN(
        hidden_channels=64,
        out_packer_classes=8,
        out_family_classes=9,
        num_layers=2,
        use_delta=not args.no_delta,
        use_graph=not args.no_graph
    ).to(device)

    # Dummy Forward 激活延迟初始化的权重
    model.train()
    for batch in train_loader:
        batch = batch.to(device)
        batch_dict = {ntype: batch[ntype].batch for ntype in batch.node_types if 'batch' in batch[ntype]}
        _ = model(batch.x_dict, batch.edge_index_dict, batch_dict, batch.delta)
        break

    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    criterion_packer = nn.CrossEntropyLoss()
    criterion_family = nn.CrossEntropyLoss()

    epochs = 100
    best_val_loss = float('inf')

    logger.info("================ 开始训练 ================")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            batch_dict = {ntype: batch[ntype].batch for ntype in batch.node_types if 'batch' in batch[ntype]}
            out_packer, out_family = model(batch.x_dict, batch.edge_index_dict, batch_dict, batch.delta)

            y_packer = batch.y_packer.view(-1)
            y_family = batch.y_family.view(-1)

            loss_packer = criterion_packer(out_packer, y_packer)
            loss_family = criterion_family(out_family, y_family)

            # 【权重优化】：加大家族分类的权重，迫使模型学习深层特征
            loss = 1.0 * loss_packer + 2.0 * loss_family

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs

        avg_train_loss = total_loss / len(train_dataset)
        val_metrics = evaluate(model, val_loader, device, criterion_packer, criterion_family)
        scheduler.step(val_metrics['loss'])

        logger.info(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f}")
        logger.info(
            f"          | Packer -> Acc: {val_metrics['packer_acc']:.4f}, Macro-F1: {val_metrics['packer_f1']:.4f}")
        logger.info(
            f"          | Family -> Acc: {val_metrics['family_acc']:.4f}, Macro-F1: {val_metrics['family_f1']:.4f}")

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save(model.state_dict(), 'best_dual_task_model.pth')
            logger.info("          [*] 模型已更新")

    logger.info("================ 测试集最终评估 ================")
    model.load_state_dict(torch.load('best_dual_task_model.pth', weights_only=False))
    test_metrics = evaluate(model, test_loader, device, criterion_packer, criterion_family)
    logger.info(f"最终测试结果:")
    logger.info(f"Packer -> Acc: {test_metrics['packer_acc']:.4f} | F1: {test_metrics['packer_f1']:.4f}")
    logger.info(f"Family -> Acc: {test_metrics['family_acc']:.4f} | F1: {test_metrics['family_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="双任务异构图模型训练")
    parser.add_argument('--no_delta', action='store_true', help='消融实验：不使用 Delta 特征')
    parser.add_argument('--no_graph', action='store_true', help='消融实验：不使用 图结构特征')
    args = parser.parse_args()
    main(args)