#!/usr/bin/env python3
"""
统一图特征提取脚本 (extract_all_graphs.py)
功能：遍历所有加壳恶意样本和良性样本，构建异构图，并按目录结构导出为 JSON 文件。
包含：API提取、网络连接、文件释放、完整进程树及样本静态特征。
"""

import os
import json
import logging
from pathlib import Path
from tqdm import tqdm

from data_structure_analyzer import MalwareDataAnalyzer
from api_extractor import APIExtractor
from graph_builder import HeterogeneousGraphBuilder

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GraphExtractionPipeline:
    def __init__(self, base_path: str = "C:/data", output_dir: str = "output_graphs"):
        self.base_path = Path(base_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.packer_folders = [
            'cj_enigma', 'cj_molebox', 'cj_mpress', 'cj_themida',
            'cj_upx', 'cj_vmprotect', 'cj_yoda', 'cj_origin'
        ]
        self.malware_families = [
            'fareit', 'gandcrab', 'hotbar', 'parite',
            'simda', 'upatre', 'yuner', 'zbot'
        ]

        self.api_extractor = APIExtractor()
        self.graph_builder = HeterogeneousGraphBuilder()

    def process_sample(self, sample_path: Path, output_file: Path, family_name: str):
        if output_file.exists():
            return

        api_calls = []
        network_events = []
        file_infos = []
        sample_info = {}
        process_tree = []

        try:
            logs_dir = sample_path / 'logs'
            if logs_dir.exists():
                for bson_file in logs_dir.glob('*.bson'):
                    api_calls.extend(self.api_extractor.extract_from_bson_file(bson_file))

                # 提取网络事件 (eve.json)
                eve_json = logs_dir / 'eve.json'
                if eve_json.exists():
                    from data_structure_analyzer import MalwareDataAnalyzer
                    analyzer = MalwareDataAnalyzer("")
                    network_events = analyzer.extract_network_events(eve_json)

            reports_dir = sample_path / 'reports'
            if reports_dir.exists():
                # 提取落地文件信息
                lite_json = reports_dir / 'lite.json'
                if lite_json.exists():
                    from data_structure_analyzer import MalwareDataAnalyzer
                    analyzer = MalwareDataAnalyzer("")
                    file_infos = analyzer.extract_file_info(lite_json)

                # 【新增：提取完整的进程树和样本静态特征】
                report_json = reports_dir / 'report.json'
                if report_json.exists():
                    with open(report_json, 'r', encoding='utf-8') as f:
                        report_data = json.load(f)
                        sample_info = report_data.get('target', {}).get('file', {})
                        process_tree = report_data.get('behavior', {}).get('processes', [])

            # 如果没有任何行为记录，则跳过
            if not api_calls and not network_events and not file_infos and not process_tree:
                return

            # 将提取到的所有异构信息喂给建图器
            graph = self.graph_builder.build_sample_graph(
                sample_hash=sample_path.name,
                # api_calls=api_calls[:500],  # 截断前500个API防止图过大爆炸
                api_calls=api_calls,  # 截断前500个API防止图过大爆炸
                network_connections=network_events,
                file_infos=file_infos,
                sample_info=sample_info,
                process_tree=process_tree,
                family=family_name
            )
            self.graph_builder.export_graph(str(output_file), "json")

        except Exception as e:
            logger.error(f"处理样本失败 {sample_path.name}: {e}")

    def run(self):
        # 1. 处理所有恶意样本 (包含 origin)
        for packer in self.packer_folders:
            for family in self.malware_families:
                source_dir = self.base_path / packer / family
                if not source_dir.exists():
                    continue

                target_dir = self.output_dir / packer / family
                target_dir.mkdir(parents=True, exist_ok=True)

                samples = [d for d in source_dir.iterdir() if d.is_dir()]
                logger.info(f"提取图: {packer}/{family} ({len(samples)} 样本)")

                for sample_dir in tqdm(samples, desc=f"{packer}-{family}"):
                    output_file = target_dir / f"{sample_dir.name}.json"
                    self.process_sample(sample_dir, output_file, family)

        # 2. 处理良性样本
        benign_source = self.base_path / 'cj_benign' / 'benign'
        if benign_source.exists():
            target_dir = self.output_dir / 'cj_benign' / 'benign'
            target_dir.mkdir(parents=True, exist_ok=True)

            samples = [d for d in benign_source.iterdir() if d.is_dir()]
            logger.info(f"提取图: 良性样本 cj_benign ({len(samples)} 样本)")

            for sample_dir in tqdm(samples, desc="cj_benign"):
                output_file = target_dir / f"{sample_dir.name}.json"
                self.process_sample(sample_dir, output_file, 'benign')

        logger.info("所有图特征提取并保存完毕！")


if __name__ == "__main__":
    pipeline = GraphExtractionPipeline(base_path="C:/data", output_dir="output_graphs")
    pipeline.run()