import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, ModuleDict, Sequential, ReLU, Dropout, LayerNorm
from torch_geometric.nn import HeteroConv, SAGEConv, global_mean_pool, global_max_pool
from torch_geometric.utils import to_dense_batch

class ConditionedDualTaskHeteroGNN(torch.nn.Module):
    def __init__(self, hidden_channels=64, out_packer_classes=8, out_family_classes=9, num_layers=2, 
                 use_delta=True, use_graph=True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.use_delta = use_delta
        self.use_graph = use_graph

        if not self.use_delta and not self.use_graph:
            raise ValueError("不能同时关闭 Delta 特征和图特征！")

        # 1. 节点特征统一编码层 (输入维度 397 = 384维 NLP语义 + 13维基础特征)
        self.node_encoders = ModuleDict({
            ntype: Sequential(
                Linear(397, hidden_channels),
                LayerNorm(hidden_channels),
                ReLU(),
                Linear(hidden_channels, hidden_channels)
            ) for ntype in ['api', 'process', 'file', 'registry', 'domain', 'ip', 'memory', 'sample']
        })

        # 2. 稳定的 SAGEConv 图卷积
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

        # 3. 序列时序特征提取 (BiLSTM)
        self.api_lstm = nn.LSTM(
            input_size=hidden_channels, 
            hidden_size=hidden_channels // 2, 
            bidirectional=True, 
            batch_first=True
        )

        self.delta_encoder = Sequential(Linear(8, 32), LayerNorm(32), ReLU(), Linear(32, 64))

        # 融合维度计算: Graph_Mean(64) + Graph_Max(64) + LSTM(64) = 192 维
        fusion_dim = 0
        if self.use_graph: fusion_dim += (hidden_channels * 2) + hidden_channels
        if self.use_delta: fusion_dim += 64

        self.packer_feature_extractor = Sequential(Linear(fusion_dim, hidden_channels), LayerNorm(hidden_channels), ReLU(), Dropout(0.5))
        self.packer_classifier = Linear(hidden_channels, out_packer_classes)

        family_input_dim = fusion_dim + hidden_channels
        self.family_feature_extractor = Sequential(Linear(family_input_dim, hidden_channels), LayerNorm(hidden_channels), ReLU(), Dropout(0.5))
        self.family_classifier = Linear(hidden_channels, out_family_classes)

    def forward(self, x_dict, edge_index_dict, batch_dict, delta_feat):
        # 【极其关键的精度修复：将 float16 的数据动态转回 float32 匹配模型权重】
        x_dict = {nt: x.float() for nt, x in x_dict.items()}
        delta_feat = delta_feat.float()
        
        batch_size = delta_feat.size(0)
        
        if self.use_graph:
            x_dict_encoded = {nt: self.node_encoders[nt](x) for nt, x in x_dict.items()}
            
            # --- 1. 空间特征提取 (SAGEConv) ---
            for conv in self.convs:
                out_dict = conv(x_dict_encoded, edge_index_dict)
                for nt in x_dict_encoded.keys():
                    if nt not in out_dict:
                        out_dict[nt] = x_dict_encoded[nt]
                x_dict_encoded = {key: F.relu(x) for key, x in out_dict.items()}

            # 全域池化
            graph_embeds = []
            target_pool_nodes = ['api', 'process', 'registry', 'file', 'domain', 'ip', 'memory', 'sample']
            for ntype in target_pool_nodes:
                if ntype in x_dict_encoded and x_dict_encoded[ntype].size(0) > 0:
                    b_idx = batch_dict.get(ntype, torch.zeros(x_dict_encoded[ntype].size(0), dtype=torch.long, device=delta_feat.device))
                    pooled_mean = global_mean_pool(x_dict_encoded[ntype], b_idx, size=batch_size)
                    pooled_max = global_max_pool(x_dict_encoded[ntype], b_idx, size=batch_size)
                    graph_embeds.append(torch.cat([pooled_mean, pooled_max], dim=-1))
            
            spatial_embed = torch.zeros((batch_size, self.hidden_channels * 2), device=delta_feat.device)
            if len(graph_embeds) > 0:
                spatial_embed = torch.stack(graph_embeds, dim=0).mean(dim=0)
                
            # --- 2. 时序行为链特征提取 (BiLSTM) ---
            lstm_embed = torch.zeros((batch_size, self.hidden_channels), device=delta_feat.device)
            if 'api' in x_dict_encoded and x_dict_encoded['api'].size(0) > 0:
                api_x = x_dict_encoded['api']
                api_batch = batch_dict.get('api', torch.zeros(api_x.size(0), dtype=torch.long, device=delta_feat.device))
                
                api_seq, mask = to_dense_batch(api_x, api_batch, max_num_nodes=500)
                lstm_out, _ = self.api_lstm(api_seq)
                
                # 修复 Inplace 报错
                mask_expanded = mask.unsqueeze(-1)
                lstm_out_masked = torch.where(
                    mask_expanded, 
                    lstm_out, 
                    torch.tensor(-1e9, device=lstm_out.device, dtype=lstm_out.dtype)
                )
                lstm_embed = lstm_out_masked.max(dim=1)[0]
                
            graph_embed = torch.cat([spatial_embed, lstm_embed], dim=-1)
        
        if self.use_delta:
            delta_embed = self.delta_encoder(delta_feat)

        if self.use_graph and self.use_delta:
            shared_feature = torch.cat([graph_embed, delta_embed], dim=-1)
        elif self.use_graph:
            shared_feature = graph_embed
        else:
            shared_feature = delta_embed

        packer_hidden_feat = self.packer_feature_extractor(shared_feature)
        out_packer = self.packer_classifier(packer_hidden_feat)

        family_conditioned_input = torch.cat([shared_feature, packer_hidden_feat], dim=-1)
        family_hidden_feat = self.family_feature_extractor(family_conditioned_input)
        out_family = self.family_classifier(family_hidden_feat)

        return out_packer, out_family