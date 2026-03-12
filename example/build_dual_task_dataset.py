#!/usr/bin/env python3
"""
双任务离线数据集构建脚本 (单进程平稳版 + 半精度省空间 + 干净日志)
"""

import os
import json
import torch
import networkx as nx
from networkx.readwrite import json_graph
from torch_geometric.data import HeteroData
import logging
from tqdm import tqdm
import gc
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


class DualTaskDatasetBuilder:
    def __init__(self, graphs_dir: str = "output_graphs", output_file: str = "dual_task_dataset"):
        self.graphs_dir = graphs_dir
        self.output_file_prefix = output_file.replace('.pt', '')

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

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"正在加载 NLP 语义模型，当前计算设备: {self.device}")
        self.text_encoder = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        self.text_cache = {}

        self.origin_stats_cache = {}

    def load_nx_graph(self, filepath: str) -> nx.DiGraph:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json_graph.node_link_graph(json.load(f), edges="links")

    def precompute_origin_stats(self):
        logger.info("正在预计算 cj_origin 图的统计特征，避免重复解析 I/O...")
        origin_base = os.path.join(self.graphs_dir, 'cj_origin')
        if not os.path.exists(origin_base):
            return

        for family in os.listdir(origin_base):
            family_dir = os.path.join(origin_base, family)
            for file in os.listdir(family_dir):
                sample_hash = file.split('.')[0]
                graph = self.load_nx_graph(os.path.join(family_dir, file))

                def count_nodes(g, ntype):
                    return sum(1 for n, d in g.nodes(data=True) if d.get('node_type') == ntype)

                self.origin_stats_cache[sample_hash] = {
                    'num_nodes': graph.number_of_nodes(),
                    'num_edges': graph.number_of_edges(),
                    'api': count_nodes(graph, 'api'),
                    'process': count_nodes(graph, 'process'),
                    'file': count_nodes(graph, 'file'),
                    'registry': count_nodes(graph, 'registry'),
                }
                del graph
        logger.info(f"预计算完毕，共缓存了 {len(self.origin_stats_cache)} 个原始样本的拓扑状态。")

    def calculate_delta(self, sample_hash: str, packed_graph: nx.DiGraph) -> torch.Tensor:
        origin_stat = self.origin_stats_cache.get(sample_hash)

        if not origin_stat:
            return torch.zeros(8, dtype=torch.float16)

        def count_nodes(g, ntype):
            return sum(1 for n, d in g.nodes(data=True) if d.get('node_type') == ntype)

        delta_vector = [
            float(packed_graph.number_of_nodes() - origin_stat['num_nodes']),
            float(packed_graph.number_of_edges() - origin_stat['num_edges']),
            float(count_nodes(packed_graph, 'api') - origin_stat['api']),
            float(count_nodes(packed_graph, 'process') - origin_stat['process']),
            float(count_nodes(packed_graph, 'file') - origin_stat['file']),
            float(count_nodes(packed_graph, 'registry') - origin_stat['registry']),
            0.0, 0.0
        ]

        delta_tensor = torch.tensor(delta_vector, dtype=torch.float)
        # 转换为 float16 节省空间
        return (torch.sign(delta_tensor) * torch.log1p(torch.abs(delta_tensor))).to(torch.float16)

    def encode_nodes(self, graph: nx.DiGraph, n_type: str, nodes: list) -> torch.Tensor:
        if not nodes:
            return torch.empty((0, 397), dtype=torch.float16)

        features = []
        semantic_texts = []

        for n in nodes:
            attr = graph.nodes[n]
            deg_feats = [float(graph.degree(n)), float(graph.in_degree(n)), float(graph.out_degree(n))]
            cat_feats = [0.0] * 10
            if n_type == 'api':
                cat = attr.get('category', 'unknown')
                cat_feats = [1.0 if c == cat else 0.0 for c in self.api_categories]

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

        unseen_texts = list(set([text for text in semantic_texts if text not in self.text_cache]))
        if unseen_texts:
            new_embeddings = self.text_encoder.encode(unseen_texts, show_progress_bar=False, batch_size=128)
            for text, emb in zip(unseen_texts, new_embeddings):
                self.text_cache[text] = emb.tolist()

        final_features = []
        for i, text in enumerate(semantic_texts):
            full_feat = self.text_cache[text] + features[i]
            final_features.append(full_feat)

        # 转换为 float16 半精度，体积直接缩小 50%
        return torch.tensor(final_features, dtype=torch.float16)

    def build_pyg_data(self, packed_graph: nx.DiGraph, delta_feat: torch.Tensor, packer_id: int,
                       family_id: int) -> HeteroData:
        data = HeteroData()
        node_mappings = {ntype: {} for ntype in self.supported_node_types}

        for ntype in self.supported_node_types:
            nodes = [n for n, d in packed_graph.nodes(data=True) if d.get('node_type') == ntype]
            for i, n in enumerate(nodes):
                node_mappings[ntype][n] = i
            data[ntype].x = self.encode_nodes(packed_graph, ntype, nodes)
            data[ntype].num_nodes = len(nodes)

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

        data.y_packer = torch.tensor([packer_id], dtype=torch.long)
        data.y_family = torch.tensor([family_id], dtype=torch.long)
        data.delta = delta_feat.unsqueeze(0)

        return data

    def build(self):
        self.precompute_origin_stats()

        dataset_list = []
        total_samples = 0
        chunk_idx = 0
        CHUNK_SIZE = 3000

        # 组装有效的任务队列，过滤掉不存在的文件夹
        valid_tasks = []
        for packer_name, packer_id in self.packer_labels.items():
            for family_name, family_id in self.family_labels.items():
                if packer_name == 'cj_benign' and family_name != 'benign': continue
                if packer_name != 'cj_benign' and family_name == 'benign': continue

                family_dir = os.path.join(self.graphs_dir, packer_name, family_name)
                if os.path.exists(family_dir):
                    valid_tasks.append((packer_name, family_name, packer_id, family_id, family_dir))

        for task in valid_tasks:
            packer_name, family_name, packer_id, family_id, family_dir = task

            files = [f for f in os.listdir(family_dir) if f.endswith('.json')]
            logger.info(f"转换数据: {packer_name}/{family_name} ({len(files)} 样本)")

            for file in tqdm(files, desc=f"{packer_name}-{family_name}"):
                sample_hash = file.split('.')[0]
                packed_graph = self.load_nx_graph(os.path.join(family_dir, file))

                api_count = sum(1 for n, d in packed_graph.nodes(data=True) if d.get('node_type') == 'api')
                if api_count < 10:
                    del packed_graph
                    continue

                delta_feat = self.calculate_delta(sample_hash, packed_graph)
                pyg_data = self.build_pyg_data(packed_graph, delta_feat, packer_id, family_id)
                dataset_list.append(pyg_data)
                total_samples += 1

                del packed_graph

                if len(dataset_list) >= CHUNK_SIZE:
                    save_path = f"{self.output_file_prefix}_part{chunk_idx}.pt"
                    torch.save(dataset_list, save_path)
                    logger.info(f"==> 达到分块阈值，已保存分支数据集至: {save_path} (释放内存)")
                    dataset_list.clear()
                    gc.collect()
                    chunk_idx += 1

        if dataset_list:
            save_path = f"{self.output_file_prefix}_part{chunk_idx}.pt"
            torch.save(dataset_list, save_path)

        logger.info(f"全部构建成功，共处理 {total_samples} 个有效样本！分布在 {chunk_idx + 1} 个半精度块文件中。")


if __name__ == "__main__":
    builder = DualTaskDatasetBuilder(graphs_dir="output_graphs", output_file="dual_task_dataset.pt")
    builder.build()