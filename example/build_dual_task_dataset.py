#!/usr/bin/env python3
"""
双任务离线数据集构建脚本 (build_dual_task_dataset.py)
包含: 特征哈希映射 (45维)、无效样本清洗、Delta特征对数归一化
"""

import os
import json
import torch
import networkx as nx
from networkx.readwrite import json_graph
from torch_geometric.data import HeteroData
import logging
from tqdm import tqdm
import hashlib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


class DualTaskDatasetBuilder:
    def __init__(self, graphs_dir: str = "output_graphs", output_file: str = "dual_task_dataset.pt"):
        self.graphs_dir = graphs_dir
        self.output_file = output_file

        self.packer_labels = {
            'cj_origin': 0, 'cj_benign': 0,
            'cj_enigma': 1, 'cj_molebox': 2, 'cj_mpress': 3,
            'cj_themida': 4, 'cj_upx': 5, 'cj_vmprotect': 6, 'cj_yoda': 7
        }

        self.family_labels = {
            'benign': 0,
            'fareit': 1, 'gandcrab': 2, 'hotbar': 3, 'parite': 4,
            'simda': 5, 'upatre': 6, 'yuner': 7, 'zbot': 8
        }

        self.supported_node_types = ['api', 'process', 'file', 'registry', 'domain', 'ip', 'memory', 'sample']
        self.api_categories = [
            'process', 'network', 'file', 'registry', 'crypto',
            'injection', 'anti_analysis', 'system', 'synchronization', 'unknown'
        ]

    def load_nx_graph(self, filepath: str) -> nx.DiGraph:
        with open(filepath, 'r', encoding='utf-8') as f:
            # 【加入 edges="links" 消除未来的版本报错警告】
            return json_graph.node_link_graph(json.load(f), edges="links")

    def calculate_delta(self, origin_graph: nx.DiGraph, packed_graph: nx.DiGraph) -> torch.Tensor:
        """计算打包前后的行为演化特征 Delta，并进行对数归一化防梯度爆炸"""
        if origin_graph is None:
            return torch.zeros(8, dtype=torch.float)

        def count_nodes(g, ntype):
            return sum(1 for n, d in g.nodes(data=True) if d.get('node_type') == ntype)

        delta_vector = [
            float(packed_graph.number_of_nodes() - origin_graph.number_of_nodes()),
            float(packed_graph.number_of_edges() - origin_graph.number_of_edges()),
            float(count_nodes(packed_graph, 'api') - count_nodes(origin_graph, 'api')),
            float(count_nodes(packed_graph, 'process') - count_nodes(origin_graph, 'process')),
            float(count_nodes(packed_graph, 'file') - count_nodes(origin_graph, 'file')),
            float(count_nodes(packed_graph, 'registry') - count_nodes(origin_graph, 'registry')),
            0.0, 0.0
        ]

        delta_tensor = torch.tensor(delta_vector, dtype=torch.float)
        # 对数归一化
        delta_normalized = torch.sign(delta_tensor) * torch.log1p(torch.abs(delta_tensor))
        return delta_normalized

    def hash_string_to_vector(self, s: str, dim: int = 32) -> list:
        """将字符串哈希映射为固定维度的浮点向量"""
        if not s or s == 'unknown':
            return [0.0] * dim
        h = hashlib.md5(str(s).encode('utf-8')).digest()
        vec = [(b / 127.5) - 1.0 for b in h]
        if len(vec) >= dim:
            return vec[:dim]
        else:
            repeats = (dim // len(vec)) + 1
            return (vec * repeats)[:dim]

    def encode_nodes(self, graph: nx.DiGraph, n_type: str, nodes: list) -> torch.Tensor:
        """生成 45 维节点特征"""
        features = []
        for n in nodes:
            attr = graph.nodes[n]

            # 1. 拓扑特征 (3 维)
            deg_feats = [float(graph.degree(n)), float(graph.in_degree(n)), float(graph.out_degree(n))]

            # 2. 类别特征 (10 维)
            cat_feats = [0.0] * 10
            if n_type == 'api':
                cat = attr.get('category', 'unknown')
                cat_feats = [1.0 if c == cat else 0.0 for c in self.api_categories]

            # 3. 语义哈希特征 (32 维)
            # 【关键修复：这一块已经向左取消了缩进，和上面的 if n_type == 'api' 彻底平齐！】
            semantic_str = ""
            if n_type == 'api':
                semantic_str = attr.get('api_name', '')
            elif n_type == 'file':
                semantic_str = attr.get('file_path', attr.get('path', ''))
            elif n_type == 'registry':
                semantic_str = attr.get('key', '')
            elif n_type in ['domain', 'ip']:
                semantic_str = attr.get('address', attr.get('domain', ''))
            elif n_type == 'process':
                semantic_str = attr.get('name', '')
            elif n_type == 'sample':
                semantic_str = attr.get('static_semantic', attr.get('hash', ''))
            elif n_type == 'memory':
                semantic_str = str(attr.get('address', ''))

            semantic_feats = self.hash_string_to_vector(semantic_str, dim=32)

            # 4. 拼接: 32 + 10 + 3 = 45
            node_feat = semantic_feats + cat_feats + deg_feats
            features.append(node_feat)

        if not features:
            return torch.empty((0, 45), dtype=torch.float)
        return torch.tensor(features, dtype=torch.float)

    def build_pyg_data(self, packed_graph: nx.DiGraph, delta_feat: torch.Tensor, packer_id: int,
                       family_id: int) -> HeteroData:
        data = HeteroData()
        node_mappings = {ntype: {} for ntype in self.supported_node_types}

        # 1. 节点特征
        for ntype in self.supported_node_types:
            nodes = [n for n, d in packed_graph.nodes(data=True) if d.get('node_type') == ntype]
            for i, n in enumerate(nodes):
                node_mappings[ntype][n] = i
            data[ntype].x = self.encode_nodes(packed_graph, ntype, nodes)
            data[ntype].num_nodes = len(nodes)

        # 2. 边特征
        edges_dict = {}
        for u, v, edata in packed_graph.edges(data=True):
            u_type = packed_graph.nodes[u].get('node_type', 'unknown')
            v_type = packed_graph.nodes[v].get('node_type', 'unknown')
            if u_type in self.supported_node_types and v_type in self.supported_node_types:
                edge_tuple = (u_type, edata.get('edge_type', 'unknown'), v_type)
                if edge_tuple not in edges_dict:
                    edges_dict[edge_tuple] = {'src': [], 'dst': []}
                edges_dict[edge_tuple]['src'].append(node_mappings[u_type][u])
                edges_dict[edge_tuple]['dst'].append(node_mappings[v_type][v])

        for edge_tuple, indices in edges_dict.items():
            data[edge_tuple].edge_index = torch.stack([
                torch.tensor(indices['src'], dtype=torch.long),
                torch.tensor(indices['dst'], dtype=torch.long)
            ], dim=0)

        # 3. 双标签分配与 Delta 挂载
        data.y_packer = torch.tensor([packer_id], dtype=torch.long)
        data.y_family = torch.tensor([family_id], dtype=torch.long)
        data.delta = delta_feat.unsqueeze(0)

        return data

    def build(self):
        dataset_list = []

        origin_graphs = {}
        origin_base = os.path.join(self.graphs_dir, 'cj_origin')
        if os.path.exists(origin_base):
            for family in os.listdir(origin_base):
                origin_graphs[family] = {}
                family_dir = os.path.join(origin_base, family)
                for file in os.listdir(family_dir):
                    sample_hash = file.split('.')[0]
                    origin_graphs[family][sample_hash] = os.path.join(family_dir, file)

        for packer_name, packer_id in self.packer_labels.items():
            packer_dir = os.path.join(self.graphs_dir, packer_name)
            if not os.path.exists(packer_dir):
                continue

            for family_name, family_id in self.family_labels.items():
                family_dir = os.path.join(packer_dir, family_name)
                if not os.path.exists(family_dir):
                    continue

                files = [f for f in os.listdir(family_dir) if f.endswith('.json')]
                logger.info(f"转换数据: {packer_name}/{family_name} ({len(files)} 样本)")

                for file in tqdm(files, desc=f"{packer_name}-{family_name}"):
                    sample_hash = file.split('.')[0]
                    packed_graph = self.load_nx_graph(os.path.join(family_dir, file))

                    # 【核心数据清洗】：过滤掉 API 过少（小于 10 个）的失效样本
                    api_count = sum(1 for n, d in packed_graph.nodes(data=True) if d.get('node_type') == 'api')
                    if api_count < 10:
                        continue

                    origin_graph = None
                    if packer_name not in ['cj_origin', 'cj_benign']:
                        origin_path = origin_graphs.get(family_name, {}).get(sample_hash)
                        if origin_path:
                            origin_graph = self.load_nx_graph(origin_path)

                    delta_feat = self.calculate_delta(origin_graph, packed_graph)
                    pyg_data = self.build_pyg_data(packed_graph, delta_feat, packer_id, family_id)
                    dataset_list.append(pyg_data)

        torch.save(dataset_list, self.output_file)
        logger.info(f"双任务数据集构建成功，共保存 {len(dataset_list)} 个 45维特征 样本至 {self.output_file}！")


if __name__ == "__main__":
    builder = DualTaskDatasetBuilder(graphs_dir="output_graphs", output_file="dual_task_dataset.pt")
    builder.build()