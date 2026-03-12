import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
import numpy as np
from sklearn.metrics import f1_score
import logging
import random
from prettytable import PrettyTable

from model import ConditionedDualTaskHeteroGNN

logging.basicConfig(level=logging.INFO, format='%(message)s')


def set_seed(seed=42):
    """【关键修复】：保证消融测试集的切分与 train.py 完全一致！"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_f1_scores(model, loader, device):
    model.eval()
    all_packer_preds, all_packer_labels = [], []
    all_family_preds, all_family_labels = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            batch_dict = {ntype: batch[ntype].batch for ntype in batch.node_types if 'batch' in batch[ntype]}
            out_packer, out_family = model(batch.x_dict, batch.edge_index_dict, batch_dict, batch.delta)

            all_packer_preds.extend(out_packer.argmax(dim=1).cpu().numpy())
            all_packer_labels.extend(batch.y_packer.view(-1).cpu().numpy())
            all_family_preds.extend(out_family.argmax(dim=1).cpu().numpy())
            all_family_labels.extend(batch.y_family.view(-1).cpu().numpy())

    p_f1 = f1_score(all_packer_labels, all_packer_preds, average='macro', zero_division=0)
    f_f1 = f1_score(all_family_labels, all_family_preds, average='macro', zero_division=0)
    return p_f1, f_f1


def zero_out_feature(batch, node_type=None, drop_delta=False):
    cloned_batch = batch.clone()
    if drop_delta:
        cloned_batch.delta = torch.zeros_like(cloned_batch.delta)
    elif node_type and node_type in cloned_batch.node_types:
        cloned_batch[node_type].x = torch.zeros_like(cloned_batch[node_type].x)
    return cloned_batch


def evaluate_ablation(model, loader, device, mask_type, is_delta=False):
    model.eval()
    all_packer_preds, all_packer_labels = [], []
    all_family_preds, all_family_labels = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            masked_batch = zero_out_feature(batch, node_type=mask_type, drop_delta=is_delta)

            batch_dict = {ntype: masked_batch[ntype].batch for ntype in masked_batch.node_types if
                          'batch' in masked_batch[ntype]}
            out_packer, out_family = model(masked_batch.x_dict, masked_batch.edge_index_dict, batch_dict,
                                           masked_batch.delta)

            all_packer_preds.extend(out_packer.argmax(dim=1).cpu().numpy())
            all_packer_labels.extend(masked_batch.y_packer.view(-1).cpu().numpy())
            all_family_preds.extend(out_family.argmax(dim=1).cpu().numpy())
            all_family_labels.extend(masked_batch.y_family.view(-1).cpu().numpy())

    p_f1 = f1_score(all_packer_labels, all_packer_preds, average='macro', zero_division=0)
    f_f1 = f1_score(all_family_labels, all_family_preds, average='macro', zero_division=0)
    return p_f1, f_f1


def main():
    # 严格对齐种子
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("正在加载测试数据与最佳模型...")

    # 1. 加载数据并执行一模一样的切分
    dataset = torch.load("dual_task_dataset.pt", weights_only=False)
    random.shuffle(dataset)  # 【恢复这行关键代码】

    num_samples = len(dataset)
    train_size = int(0.7 * num_samples)
    val_size = int(0.1 * num_samples)
    test_dataset = dataset[train_size + val_size:]
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # 2. 加载模型
    model = ConditionedDualTaskHeteroGNN(
        hidden_channels=64, out_packer_classes=8, out_family_classes=9, num_layers=2
    ).to(device)
    model.load_state_dict(torch.load('best_dual_task_model.pth', map_location=device, weights_only=False))

    # 3. 计算 Baseline (完整特征)
    base_p_f1, base_f_f1 = get_f1_scores(model, test_loader, device)
    logging.info(f"\n[Baseline] 完整特征: Packer F1={base_p_f1:.4f}, Family F1={base_f_f1:.4f}\n")

    # 4. 定义要消融的特征
    ablation_targets = [
        ('Delta 行为演化特征', None, True),
        ('API 节点序列语义', 'api', False),
        ('Process 进程树语义', 'process', False),
        ('File 系统操作语义', 'file', False),
        ('Registry 注册表语义', 'registry', False),
        ('Network 网络(IP/Domain)', 'domain', False),  # 测试 Domain
        ('Sample 静态先验特征', 'sample', False)
    ]

    results = []
    for name, ntype, is_delta in ablation_targets:
        logging.info(f"正在进行消融测试 -> 抹除 [{name}]...")
        p_f1, f_f1 = evaluate_ablation(model, test_loader, device, ntype, is_delta)

        p_drop = (base_p_f1 - p_f1) / base_p_f1 * 100
        f_drop = (base_f_f1 - f_f1) / base_f_f1 * 100
        overall_importance = (p_drop + f_drop) / 2

        results.append({
            'Feature': name,
            'P_F1': p_f1, 'P_Drop': p_drop,
            'F_F1': f_f1, 'F_Drop': f_drop,
            'Importance': overall_importance
        })

    # 5. 打印排行榜
    results.sort(key=lambda x: x['Importance'], reverse=True)
    table = PrettyTable()
    table.field_names = ["排名", "被抹除的特征", "Packer F1 (下降%)", "Family F1 (下降%)", "综合贡献指数"]

    for i, r in enumerate(results):
        p_str = f"{r['P_F1']:.4f} (↓{r['P_Drop']:.1f}%)"
        f_str = f"{r['F_F1']:.4f} (↓{r['F_Drop']:.1f}%)"
        importance = "★" * int(min(10, max(1, r['Importance'] / 2)))
        table.add_row([i + 1, r['Feature'], p_str, f_str, f"{r['Importance']:.2f}% {importance}"])

    print("\n================ 特征贡献度分析 (Ablation Study) ================")
    print(table)
    print("=================================================================")


if __name__ == "__main__":
    main()