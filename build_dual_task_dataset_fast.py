#!/usr/bin/env python3
"""
双任务离线数据集构建脚本 (build_dual_task_dataset.py)
包含: 性能优化版 (NLP缓存 + GPU推理 + 图遍历加速 + 原始图IO复用)
特征: 397维节点特征、无效样本清洗、Delta特征对数归一化
"""

import os
import json
import torch
import networkx as nx
from networkx.readwrite import json_graph
from torch_geometric.data import HeteroData
import logging
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from collections import Counter  # 【优化引入】用于加速节点统计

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

        # 【提速点 3：自动检测 GPU 并加载】
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"正在加载 NLP 语义模型至 {self.device}，首次运行会自动下载(约80MB)...")
        self.text_encoder = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)

        # 【提速点 1：NLP 语义文本缓存池】
        self.text_cache = {}

    def load_nx_graph(self, filepath: str) -> nx.DiGraph:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json_graph.node_link_graph(json.load(f), edges="links")

    def calculate_delta(self, origin_graph: nx.DiGraph, packed_graph: nx.DiGraph) -> torch.Tensor:
        """计算打包前后的行为演化特征 Delta，并进行对数归一化防梯度爆炸"""
        if origin_graph is None:
            return torch.zeros(8, dtype=torch.float)

        # 【提速点 2：单次遍历统计所有节点类型，减少 CPU 密集型循环】
        orig_counts = Counter(d.get('node_type') for _, d in origin_graph.nodes(data=True))
        pack_counts = Counter(d.get('node_type') for _, d in packed_graph.nodes(data=True))

        delta_vector = [
            float(packed_graph.number_of_nodes() - origin_graph.number_of_nodes()),
            float(packed_graph.number_of_edges() - origin_graph.number_of_edges()),
            float(pack_counts.get('api', 0) - orig_counts.get('api', 0)),
            float(pack_counts.get('process', 0) - orig_counts.get('process', 0)),
            float(pack_counts.get('file', 0) - orig_counts.get('file', 0)),
            float(pack_counts.get('registry', 0) - orig_counts.get('registry', 0)),
            0.0, 0.0
        ]

        delta_tensor = torch.tensor(delta_vector, dtype=torch.float)
        delta_normalized = torch.sign(delta_tensor) * torch.log1p(torch.abs(delta_tensor))
        return delta_normalized

    def encode_nodes(self, graph: nx.DiGraph, n_type: str, nodes: list) -> torch.Tensor:
        """生成 397 维节点特征 (384维语义 + 10维类别 + 3维拓扑)"""
        if not nodes:
            return torch.empty((0, 397), dtype=torch.float)

        features = []
        semantic_texts = []

        for n in nodes:
            attr = graph.nodes[n]
            # 1. 拓扑特征 (3 维)
            deg_feats = [float(graph.degree(n)), float(graph.in_degree(n)), float(graph.out_degree(n))]
            # 2. 类别特征 (10 维)
            cat_feats = [0.0] * 10
            if n_type == 'api':
                cat = attr.get('category', 'unknown')
                cat_feats = [1.0 if c == cat else 0.0 for c in self.api_categories]

            # 3. 收集真实文本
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

            semantic_texts.append(semantic_str)
            features.append(cat_feats + deg_feats)

        # 【提速点 1 核心】：筛选出还没处理过的文本，批量推理
        uncached_texts = list(set([t for t in semantic_texts if t and t not in self.text_cache]))
        if uncached_texts:
            # 批量传入加速显卡计算
            embeddings = self.text_encoder.encode(uncached_texts, show_progress_bar=False, batch_size=256)
            for text, emb in zip(uncached_texts, embeddings):
                self.text_cache[text] = emb.tolist()

        # 确保空字符串也有个默认的全零特征兜底
        if "" not in self.text_cache:
            self.text_cache[""] = [0.0] * 384

        # 直接从缓存中取语义特征并拼接基础特征
        final_features = []
        for i in range(len(nodes)):
            full_feat = self.text_cache[semantic_texts[i]] + features[i]
            final_features.append(full_feat)

        return torch.tensor(final_features, dtype=torch.float)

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

        # 【提速点 4：内存级原始图缓存池】
        origin_graphs_cache = {}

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

                    api_count = sum(1 for n, d in packed_graph.nodes(data=True) if d.get('node_type') == 'api')
                    if api_count < 10:
                        continue

                    origin_graph = None
                    if packer_name not in ['cj_origin', 'cj_benign']:
                        origin_path = origin_graphs.get(family_name, {}).get(sample_hash)
                        if origin_path:
                            # 缓存命中则直接返回，无需重复读盘和解析 JSON
                            if origin_path not in origin_graphs_cache:
                                origin_graphs_cache[origin_path] = self.load_nx_graph(origin_path)
                            origin_graph = origin_graphs_cache[origin_path]

                    delta_feat = self.calculate_delta(origin_graph, packed_graph)
                    pyg_data = self.build_pyg_data(packed_graph, delta_feat, packer_id, family_id)
                    dataset_list.append(pyg_data)

        torch.save(dataset_list, self.output_file)
        logger.info(f"双任务数据集构建成功，共保存 {len(dataset_list)} 个 397维特征 样本至 {self.output_file}！")


if __name__ == "__main__":
    builder = DualTaskDatasetBuilder(graphs_dir="output_graphs", output_file="dual_task_dataset.pt")
    builder.build()