import torch
import torch.nn.functional as F
from torch.nn import Linear, ModuleDict, Sequential, ReLU, Dropout, LayerNorm
from torch_geometric.nn import HeteroConv, SAGEConv, global_mean_pool, global_max_pool


class ConditionedDualTaskHeteroGNN(torch.nn.Module):
    def __init__(self, hidden_channels=64, out_packer_classes=8, out_family_classes=9, num_layers=2,
                 use_delta=True, use_graph=True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.use_delta = use_delta
        self.use_graph = use_graph

        if not self.use_delta and not self.use_graph:
            raise ValueError("不能同时关闭 Delta 特征和图特征！")

        # 1. 节点特征统一编码层 (输入维度设为 45，与你包含哈希语义的 build_dual_task_dataset.py 对齐)
        # 增加 LayerNorm 和多层感知机以增强初始表达能力
        self.node_encoders = ModuleDict({
            ntype: Sequential(
                Linear(45, hidden_channels),
                LayerNorm(hidden_channels),
                ReLU(),
                Linear(hidden_channels, hidden_channels)
            ) for ntype in ['api', 'process', 'file', 'registry', 'domain', 'ip', 'memory', 'sample']
        })

        # 2. 共享的异构图卷积层 (Shared Backbone)
        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                ('process', 'creates_process', 'process'): SAGEConv(-1, hidden_channels),
                ('process', 'calls', 'api'): SAGEConv(-1, hidden_channels),
                ('sample', 'calls', 'api'): SAGEConv(-1, hidden_channels),
                ('api', 'followed_by', 'api'): SAGEConv(-1, hidden_channels),
                ('api', 'accesses_file', 'file'): SAGEConv(-1, hidden_channels),
                ('api', 'reads_file', 'file'): SAGEConv(-1, hidden_channels),
                ('api', 'writes_file', 'file'): SAGEConv(-1, hidden_channels),
                ('api', 'deletes_file', 'file'): SAGEConv(-1, hidden_channels),
                ('api', 'accesses_registry', 'registry'): SAGEConv(-1, hidden_channels),
                ('api', 'connects_to', 'domain'): SAGEConv(-1, hidden_channels),
                ('api', 'connects_to', 'ip'): SAGEConv(-1, hidden_channels),
                ('api', 'accesses_memory', 'memory'): SAGEConv(-1, hidden_channels),
                ('sample', 'creates_file', 'file'): SAGEConv(-1, hidden_channels),
                ('sample', 'connects_to', 'ip'): SAGEConv(-1, hidden_channels)
            }, aggr='mean')
            self.convs.append(conv)

        # 3. Delta 特征编码器
        self.delta_encoder = Sequential(
            Linear(8, 32),
            LayerNorm(32),
            ReLU(),
            Linear(32, 64)
        )

        # 计算融合特征的维度
        # 因为在全局池化时我们拼接了 mean 和 max，所以图特征维度是 hidden_channels * 2
        fusion_dim = 0
        if self.use_graph: fusion_dim += hidden_channels * 2
        if self.use_delta: fusion_dim += 64

        # 4. 任务 1: 打包器识别分类头 (Packer Head)
        self.packer_feature_extractor = Sequential(
            Linear(fusion_dim, hidden_channels),
            LayerNorm(hidden_channels),
            ReLU(),
            Dropout(0.5)
        )
        self.packer_classifier = Linear(hidden_channels, out_packer_classes)

        # 5. 任务 2: 家族分类头 (Family Head) - 【非对称任务依赖机制】
        family_input_dim = fusion_dim + hidden_channels
        self.family_feature_extractor = Sequential(
            Linear(family_input_dim, hidden_channels),
            LayerNorm(hidden_channels),
            ReLU(),
            Dropout(0.5)
        )
        self.family_classifier = Linear(hidden_channels, out_family_classes)

    def forward(self, x_dict, edge_index_dict, batch_dict, delta_feat):
        batch_size = delta_feat.size(0)

        # --- 图特征提取 (如果开启) ---
        if self.use_graph:
            x_dict_encoded = {nt: self.node_encoders[nt](x) for nt, x in x_dict.items()}

            for conv in self.convs:
                # 1. 异构图卷积 (可能会丢弃没有入边的节点)
                out_dict = conv(x_dict_encoded, edge_index_dict)

                # 2. 【核心修复：特征防丢弃机制】
                # 把上一层存在，但被 HeteroConv 丢弃的节点特征原封不动地补回来
                for nt in x_dict_encoded.keys():
                    if nt not in out_dict:
                        out_dict[nt] = x_dict_encoded[nt]

                # 3. 激活函数，进入下一层
                x_dict_encoded = {key: F.relu(x) for key, x in out_dict.items()}

            graph_embeds = []
            # 聚合代表样本行为的核心节点类型
            for ntype in ['api', 'process', 'registry']:
                if ntype in x_dict_encoded and x_dict_encoded[ntype].size(0) > 0:
                    b_idx = batch_dict.get(ntype, torch.zeros(x_dict_encoded[ntype].size(0), dtype=torch.long,
                                                              device=delta_feat.device))
                    # 拼接平均池化(宏观特征)和最大池化(微观异常特征)
                    pooled_mean = global_mean_pool(x_dict_encoded[ntype], b_idx, size=batch_size)
                    pooled_max = global_max_pool(x_dict_encoded[ntype], b_idx, size=batch_size)
                    graph_embeds.append(torch.cat([pooled_mean, pooled_max], dim=-1))

            if len(graph_embeds) == 0:
                graph_embed = torch.zeros((batch_size, self.hidden_channels * 2), device=delta_feat.device)
            else:
                graph_embed = torch.stack(graph_embeds, dim=0).mean(dim=0)

        # --- 后续 Delta 特征提取和融合逻辑保持不变 ---
        if self.use_delta:
            delta_embed = self.delta_encoder(delta_feat)

        # --- 特征融合 ---
        if self.use_graph and self.use_delta:
            shared_feature = torch.cat([graph_embed, delta_embed], dim=-1)
        elif self.use_graph:
            shared_feature = graph_embed
        else:
            shared_feature = delta_embed

        # --- 非对称双分支输出 ---
        packer_hidden_feat = self.packer_feature_extractor(shared_feature)
        out_packer = self.packer_classifier(packer_hidden_feat)

        family_conditioned_input = torch.cat([shared_feature, packer_hidden_feat], dim=-1)
        family_hidden_feat = self.family_feature_extractor(family_conditioned_input)
        out_family = self.family_classifier(family_hidden_feat)

        return out_packer, out_family