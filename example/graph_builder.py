#!/usr/bin/env python3
"""
异构图构建器
用于构建表示恶意软件行为的异构图结构

图结构包含以下节点类型:
- 样本节点 (sample)
- API调用节点 (api)
- 进程节点 (process)
- 文件节点 (file)
- 注册表键节点 (registry)
- 网络地址节点 (network)
- 内存区域节点 (memory)

边类型包括:
- API调用关系 (calls)
- 进程创建关系 (creates_process)
- 文件操作关系 (accesses_file)
- 注册表操作关系 (accesses_registry)
- 网络连接关系 (connects_to)
- 内存操作关系 (accesses_memory)
- 时序关系 (followed_by)
- 数据流关系 (data_flow)
"""

import networkx as nx
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass
from collections import defaultdict, Counter
import hashlib
import json
import logging
from pathlib import Path

from api_extractor import DetailedAPICall, ProcessInfo, NetworkConnection

logger = logging.getLogger(__name__)

@dataclass
class GraphNode:
    """图节点"""
    node_id: str
    node_type: str
    attributes: Dict[str, Any]

@dataclass
class GraphEdge:
    """图边"""
    source: str
    target: str
    edge_type: str
    attributes: Dict[str, Any]


class HeterogeneousGraphBuilder:
    """异构图构建器"""

    def __init__(self):
        self.graph = nx.DiGraph()
        self.node_counters = defaultdict(int)
        self.api_sequence_cache = {}

        # 定义不同类型节点的颜色和样式
        self.node_styles = {
            'sample': {'color': '#FF6B6B', 'size': 30, 'shape': 'circle'},
            'process': {'color': '#4ECDC4', 'size': 25, 'shape': 'square'},
            'api': {'color': '#45B7D1', 'size': 15, 'shape': 'circle'},
            'file': {'color': '#96CEB4', 'size': 20, 'shape': 'triangle'},
            'registry': {'color': '#FFEAA7', 'size': 20, 'shape': 'diamond'},
            'network': {'color': '#DDA0DD', 'size': 20, 'shape': 'hexagon'},
            'memory': {'color': '#98D8C8', 'size': 15, 'shape': 'pentagon'},
            'domain': {'color': '#F7DC6F', 'size': 18, 'shape': 'star'},
            'ip': {'color': '#BB8FCE', 'size': 18, 'shape': 'square'}
        }

        # 边类型样式
        self.edge_styles = {
            'calls': {'color': '#2C3E50', 'width': 2, 'style': 'solid'},
            'creates_process': {'color': '#E74C3C', 'width': 3, 'style': 'solid'},
            'accesses_file': {'color': '#27AE60', 'width': 2, 'style': 'dashed'},
            'accesses_registry': {'color': '#F39C12', 'width': 2, 'style': 'dashed'},
            'connects_to': {'color': '#9B59B6', 'width': 2, 'style': 'solid'},
            'accesses_memory': {'color': '#1ABC9C', 'width': 1, 'style': 'dotted'},
            'followed_by': {'color': '#34495E', 'width': 1, 'style': 'solid'},
            'data_flow': {'color': '#E67E22', 'width': 2, 'style': 'solid'},
            'injection_sequence': {'color': '#C0392B', 'width': 3, 'style': 'solid'}
        }

    # ✅ 修复：注意这里的缩进！必须和 def __init__(self): 对齐
    def build_sample_graph(self, sample_hash: str,
                           api_calls: List[DetailedAPICall],
                           processes: List[ProcessInfo] = None,
                           network_connections: List[NetworkConnection] = None,
                           file_infos: List[Any] = None,
                           sample_info: Dict[str, Any] = None,
                           process_tree: List[Dict] = None,
                           family: str = None) -> nx.DiGraph:
        logger.info(f"构建样本 {sample_hash[:8]} 的异构图")
        self.graph.clear()
        self.node_counters.clear()

        # 【核心新增：将静态特征注入 Sample 节点】
        sample_node = f"sample_{sample_hash[:8]}"
        sample_attrs = {
            'hash': sample_hash,
            'family': family or 'unknown',
            'api_count': len(api_calls)
        }
        if sample_info:
            imports = list(sample_info.get("pe", {}).get("imports", {}).keys())
            sample_attrs[
                'static_semantic'] = f"Size:{sample_info.get('size', 0)}|Type:{sample_info.get('type', '')}|Imports:{','.join(imports)}"

        self._add_node(sample_node, 'sample', sample_attrs)

        # 建立进程和API拓扑
        process_nodes = self._build_process_nodes(processes or [], api_calls)
        api_nodes = self._build_api_nodes(sample_node, api_calls, process_nodes)
        resource_nodes = self._build_resource_nodes(api_calls)
        self._build_api_resource_relationships(api_calls, api_nodes, resource_nodes)
        self._build_api_sequence_relationships(api_calls, api_nodes)
        self._build_process_relationships(api_calls, process_nodes, api_nodes)

        # 建立精确的网络连接 (Domain & IP)
        if network_connections:
            self._build_network_connections(sample_node, network_connections)

        # 将静态释放的文件实体强行加入异构图
        if file_infos:
            for f_info in file_infos:
                file_node = f"file_{f_info.hash[:8]}"
                if file_node not in self.graph:
                    self._add_node(file_node, 'file', {
                        'path': getattr(f_info, 'path', ''),
                        'file_type': getattr(f_info, 'type', ''),
                        'file_size': getattr(f_info, 'size', 0)
                    })
                self._add_edge(sample_node, file_node, 'creates_file', {'source': 'static_report'})

        # 【核心新增：根据真实的进程树建立 Proc -> Proc 行为链】
        if process_tree:
            for proc in process_tree:
                pid = proc.get('process_id')
                ppid = proc.get('parent_id')
                proc_name = proc.get('process_name', '')

                proc_node = f"proc_{pid}"
                if proc_node not in self.graph:
                    self._add_node(proc_node, 'process', {'pid': pid, 'name': proc_name})
                    self._add_edge(sample_node, proc_node, 'creates_process')

                if ppid and ppid != 0:
                    parent_node = f"proc_{ppid}"
                    if parent_node not in self.graph:
                        self._add_node(parent_node, 'process', {'pid': ppid, 'name': 'unknown'})
                    self._add_edge(parent_node, proc_node, 'creates_process', {'source': 'processtree'})

        self._detect_injection_patterns(api_calls, api_nodes)
        self._add_graph_statistics()
        return self.graph.copy()


    def _add_node(self, node_id: str, node_type: str, attributes: Dict[str, Any]):
        """添加节点"""
        # 合并样式属性
        final_attributes = attributes.copy()
        final_attributes.update(self.node_styles.get(node_type, {}))
        final_attributes['node_type'] = node_type

        self.graph.add_node(node_id, **final_attributes)
        self.node_counters[node_type] += 1

    def _add_edge(self, source: str, target: str, edge_type: str, attributes: Dict[str, Any] = None):
        """添加边"""
        edge_attrs = attributes or {}
        edge_attrs.update(self.edge_styles.get(edge_type, {}))
        edge_attrs['edge_type'] = edge_type

        self.graph.add_edge(source, target, **edge_attrs)

    def _build_process_nodes(self, processes: List[ProcessInfo],
                           api_calls: List[DetailedAPICall]) -> Dict[int, str]:
        """构建进程节点"""
        process_nodes = {}

        # 从API调用中发现的进程
        discovered_processes = {}
        for api_call in api_calls:
            if api_call.process_id not in discovered_processes:
                discovered_processes[api_call.process_id] = {
                    'api_count': 0,
                    'categories': set(),
                    'first_api': api_call.name
                }
            discovered_processes[api_call.process_id]['api_count'] += 1
            discovered_processes[api_call.process_id]['categories'].add(api_call.category)

        # 添加已知进程
        for process in processes:
            process_node = f"proc_{process.pid}"
            self._add_node(process_node, 'process', {
                'pid': process.pid,
                'ppid': process.ppid,
                'name': process.name,
                'path': process.path,
                'command_line': process.command_line,
                'label': f"{process.name}_{process.pid}",
                'api_count': discovered_processes.get(process.pid, {}).get('api_count', 0)
            })
            process_nodes[process.pid] = process_node

        # 添加仅在API调用中发现的进程
        for pid, info in discovered_processes.items():
            if pid not in process_nodes and pid != 0:
                process_node = f"proc_{pid}"
                self._add_node(process_node, 'process', {
                    'pid': pid,
                    'name': f'Process_{pid}',
                    'label': f'Process_{pid}',
                    'api_count': info['api_count'],
                    'categories': list(info['categories']),
                    'first_api': info['first_api']
                })
                process_nodes[pid] = process_node

        return process_nodes

    def _build_api_nodes(self, sample_node: str, api_calls: List[DetailedAPICall],
                        process_nodes: Dict[int, str]) -> Dict[int, str]:
        """构建API调用节点"""
        api_nodes = {}
        api_groups = defaultdict(int)  # 相同API调用分组

        for i, api_call in enumerate(api_calls):
            # 创建API节点ID
            api_key = f"{api_call.name}_{api_call.category}_{api_call.process_id}"
            api_groups[api_key] += 1

            api_node = f"api_{i}_{api_call.name}_{api_call.process_id}"

            # 准备节点属性
            attributes = {
                'api_name': api_call.name,
                'category': api_call.category,
                'module': api_call.module,
                'process_id': api_call.process_id,
                'thread_id': api_call.thread_id,
                'return_value': str(api_call.return_value)[:50] if api_call.return_value else '',
                'is_success': api_call.is_success,
                'label': api_call.name,
                'args_summary': self._summarize_args(api_call.arguments),
                'timestamp': api_call.timestamp,
                'index': i
            }

            # 添加特定信息
            if api_call.registry_key:
                attributes['registry_key'] = api_call.registry_key
            if api_call.file_path:
                attributes['file_path'] = api_call.file_path
            if api_call.network_address:
                attributes['network_address'] = api_call.network_address
            if api_call.memory_address:
                attributes['memory_address'] = api_call.memory_address
                attributes['memory_size'] = api_call.memory_size

            self._add_node(api_node, 'api', attributes)
            api_nodes[i] = api_node

            # 连接到样本
            self._add_edge(sample_node, api_node, 'calls', {
                'call_index': i,
                'timestamp': api_call.timestamp
            })

            # 连接到进程
            if api_call.process_id in process_nodes:
                self._add_edge(process_nodes[api_call.process_id], api_node, 'calls', {
                    'thread_id': api_call.thread_id
                })

        return api_nodes

    def _summarize_args(self, args: Dict[str, Any]) -> str:
        """总结API参数"""
        if not args:
            return ""

        # 只显示重要参数
        important_keys = ['FileName', 'KeyName', 'ValueName', 'ProcessId', 'ThreadId',
                         'BaseAddress', 'Size', 'Protection', 'Address', 'Data']

        summary_parts = []
        for key in important_keys:
            if key in args:
                value = str(args[key])[:30]  # 限制长度
                summary_parts.append(f"{key}={value}")

        return "; ".join(summary_parts[:3])  # 最多显示3个参数

    def _build_resource_nodes(self, api_calls: List[DetailedAPICall]) -> Dict[str, Dict[str, str]]:
        """构建资源节点（文件、注册表、网络等）"""
        resource_nodes = {
            'files': {},
            'registry_keys': {},
            'network_addresses': {},
            'memory_regions': {}
        }

        for api_call in api_calls:
            # 文件资源
            if api_call.file_path:
                file_path = api_call.file_path.lower()
                if file_path not in resource_nodes['files']:
                    file_node = f"file_{hashlib.md5(file_path.encode()).hexdigest()[:8]}"
                    self._add_node(file_node, 'file', {
                        'path': api_call.file_path,
                        'label': Path(api_call.file_path).name,
                        'access_count': 0
                    })
                    resource_nodes['files'][file_path] = file_node

                # 增加访问计数
                self.graph.nodes[resource_nodes['files'][file_path]]['access_count'] += 1

            # 注册表资源
            if api_call.registry_key:
                reg_key = api_call.registry_key.lower()
                if reg_key not in resource_nodes['registry_keys']:
                    reg_node = f"reg_{hashlib.md5(reg_key.encode()).hexdigest()[:8]}"
                    self._add_node(reg_node, 'registry', {
                        'key': api_call.registry_key,
                        'label': api_call.registry_key.split('\\')[-1] if '\\' in api_call.registry_key else api_call.registry_key,
                        'access_count': 0
                    })
                    resource_nodes['registry_keys'][reg_key] = reg_node

                self.graph.nodes[resource_nodes['registry_keys'][reg_key]]['access_count'] += 1

            # 网络资源
            if api_call.network_address:
                net_addr = api_call.network_address.lower()
                if net_addr not in resource_nodes['network_addresses']:
                    # 判断是域名还是IP
                    node_type = 'domain' if not net_addr.replace('.', '').isdigit() else 'ip'
                    net_node = f"net_{hashlib.md5(net_addr.encode()).hexdigest()[:8]}"
                    self._add_node(net_node, node_type, {
                        'address': api_call.network_address,
                        'label': api_call.network_address,
                        'access_count': 0
                    })
                    resource_nodes['network_addresses'][net_addr] = net_node

                self.graph.nodes[resource_nodes['network_addresses'][net_addr]]['access_count'] += 1

            # 内存资源
            if api_call.memory_address:
                mem_addr = api_call.memory_address
                if mem_addr not in resource_nodes['memory_regions']:
                    mem_node = f"mem_{hashlib.md5(mem_addr.encode()).hexdigest()[:8]}"
                    self._add_node(mem_node, 'memory', {
                        'address': mem_addr,
                        'size': api_call.memory_size,
                        'label': f"Memory_{mem_addr[:8]}",
                        'access_count': 0
                    })
                    resource_nodes['memory_regions'][mem_addr] = mem_node

                self.graph.nodes[resource_nodes['memory_regions'][mem_addr]]['access_count'] += 1

        return resource_nodes

    def _build_api_resource_relationships(self, api_calls: List[DetailedAPICall],
                                        api_nodes: Dict[int, str],
                                        resource_nodes: Dict[str, Dict[str, str]]):
        """建立API与资源的关系"""

        for i, api_call in enumerate(api_calls):
            api_node = api_nodes[i]

            # API -> 文件
            if api_call.file_path:
                file_path = api_call.file_path.lower()
                if file_path in resource_nodes['files']:
                    file_node = resource_nodes['files'][file_path]
                    edge_type = self._determine_file_operation_type(api_call.name)
                    self._add_edge(api_node, file_node, edge_type, {
                        'operation': api_call.name,
                        'success': api_call.is_success
                    })

            # API -> 注册表
            if api_call.registry_key:
                reg_key = api_call.registry_key.lower()
                if reg_key in resource_nodes['registry_keys']:
                    reg_node = resource_nodes['registry_keys'][reg_key]
                    edge_type = 'accesses_registry'
                    self._add_edge(api_node, reg_node, edge_type, {
                        'operation': api_call.name,
                        'success': api_call.is_success
                    })

            # API -> 网络
            if api_call.network_address:
                net_addr = api_call.network_address.lower()
                if net_addr in resource_nodes['network_addresses']:
                    net_node = resource_nodes['network_addresses'][net_addr]
                    self._add_edge(api_node, net_node, 'connects_to', {
                        'operation': api_call.name,
                        'success': api_call.is_success
                    })

            # API -> 内存
            if api_call.memory_address:
                mem_addr = api_call.memory_address
                if mem_addr in resource_nodes['memory_regions']:
                    mem_node = resource_nodes['memory_regions'][mem_addr]
                    self._add_edge(api_node, mem_node, 'accesses_memory', {
                        'operation': api_call.name,
                        'size': api_call.memory_size,
                        'success': api_call.is_success
                    })

    def _determine_file_operation_type(self, api_name: str) -> str:
        """确定文件操作类型"""
        api_name_lower = api_name.lower()
        if 'create' in api_name_lower or 'open' in api_name_lower:
            return 'accesses_file'
        elif 'read' in api_name_lower:
            return 'reads_file'
        elif 'write' in api_name_lower:
            return 'writes_file'
        elif 'delete' in api_name_lower:
            return 'deletes_file'
        else:
            return 'accesses_file'

    def _build_api_sequence_relationships(self, api_calls: List[DetailedAPICall],
                                        api_nodes: Dict[int, str]):
        """建立API调用序列关系"""

        # 按进程和线程分组
        sequences = defaultdict(list)
        for i, api_call in enumerate(api_calls):
            key = (api_call.process_id, api_call.thread_id)
            sequences[key].append((i, api_call))

        # 为每个序列建立连接
        for sequence in sequences.values():
            if len(sequence) > 1:
                for j in range(len(sequence) - 1):
                    curr_idx, curr_call = sequence[j]
                    next_idx, next_call = sequence[j + 1]

                    curr_node = api_nodes[curr_idx]
                    next_node = api_nodes[next_idx]

                    # 添加时序关系
                    self._add_edge(curr_node, next_node, 'followed_by', {
                        'sequence_order': j,
                        'time_delta': self._calculate_time_delta(curr_call.timestamp, next_call.timestamp)
                    })

    def _calculate_time_delta(self, time1: str, time2: str) -> float:
        """计算时间差（简化版本）"""
        # 这里可以实现更复杂的时间解析逻辑
        return 0.0

    def _build_process_relationships(self, api_calls: List[DetailedAPICall],
                                   process_nodes: Dict[int, str],
                                   api_nodes: Dict[int, str]):
        """建立进程关系"""

        # 寻找进程创建API
        process_creation_apis = []
        for i, api_call in enumerate(api_calls):
            if 'createprocess' in api_call.name.lower() or 'createthread' in api_call.name.lower():
                process_creation_apis.append((i, api_call))

        # 建立进程创建关系
        for api_idx, api_call in process_creation_apis:
            parent_pid = api_call.process_id
            # 尝试从参数中提取子进程ID（简化处理）
            if parent_pid in process_nodes:
                parent_node = process_nodes[parent_pid]
                api_node = api_nodes[api_idx]
                self._add_edge(parent_node, api_node, 'creates_process', {
                    'api': api_call.name
                })

    def _build_network_connections(self, sample_node: str,
                                   network_connections: List[Any]):
        """构建网络连接：精准提取 Domain，过滤系统级无用 IP"""

        # 定义需要过滤的沙箱环境基础设施 IP
        infra_ips = {'114.114.114.114', '8.8.8.8', '192.168.55.150', '127.0.0.1', '0.0.0.0'}

        for conn in network_connections:
            # 动态获取属性
            dns_query = getattr(conn, 'dns_query', '')
            event_type = getattr(conn, 'event_type', getattr(conn, 'state', 'unknown'))

            # 【修复 1：拦截 DNS 查询，优先提取 Domain 节点】
            if dns_query and (event_type == 'dns_query' or event_type == 'dns'):
                # 过滤掉系统自带的无害域名 (参考你的分析文档)
                if any(sys_domain in dns_query for sys_domain in ['windows.com', 'msftncsi.com', 'microsoft.com']):
                    continue

                domain_node = f"domain_{hashlib.md5(dns_query.encode()).hexdigest()[:8]}"
                if domain_node not in self.graph:
                    self._add_node(domain_node, 'domain', {
                        'address': dns_query,
                        'label': dns_query
                    })
                self._add_edge(sample_node, domain_node, 'connects_to', {
                    'protocol': 'dns',
                    'event_type': 'dns_query'
                })
                # DNS 记录处理完毕，直接跳过后续 IP 逻辑
                continue

            # 【修复 2：处理真实的 TCP/UDP 流量 IP】
            remote_address = getattr(conn, 'remote_address', getattr(conn, 'dest_ip', ''))
            remote_port = getattr(conn, 'remote_port', getattr(conn, 'dest_port', 0))
            protocol = getattr(conn, 'protocol', '')

            # 只有当 IP 不是基础设施，且真实存在时，才建立 IP 节点
            if remote_address and remote_address not in infra_ips:
                conn_node = f"ip_{remote_address}_{remote_port}"
                if conn_node not in self.graph:
                    self._add_node(conn_node, 'ip', {
                        'address': remote_address,
                        'port': remote_port,
                        'protocol': protocol,
                        'label': f"{remote_address}:{remote_port}"
                    })
                self._add_edge(sample_node, conn_node, 'connects_to', {
                    'protocol': protocol,
                    'port': remote_port
                })

    def _detect_injection_patterns(self, api_calls: List[DetailedAPICall],
                                 api_nodes: Dict[int, str]):
        """检测注入行为模式"""

        # 寻找典型的注入序列: VirtualAlloc -> WriteProcessMemory -> CreateRemoteThread
        injection_sequence = []

        for i, api_call in enumerate(api_calls):
            if 'virtualloc' in api_call.name.lower():
                # 寻找后续的WriteProcessMemory和CreateRemoteThread
                for j in range(i + 1, min(i + 20, len(api_calls))):  # 在接下来的20个API中寻找
                    next_call = api_calls[j]
                    if (next_call.process_id == api_call.process_id and
                        'writeprocessmemory' in next_call.name.lower()):

                        # 继续寻找CreateRemoteThread
                        for k in range(j + 1, min(j + 10, len(api_calls))):
                            third_call = api_calls[k]
                            if (third_call.process_id == api_call.process_id and
                                'createremotethread' in third_call.name.lower()):

                                # 找到完整的注入序列
                                injection_sequence.append((i, j, k))
                                break
                        break

        # 为注入序列添加特殊边
        for alloc_idx, write_idx, thread_idx in injection_sequence:
            alloc_node = api_nodes[alloc_idx]
            write_node = api_nodes[write_idx]
            thread_node = api_nodes[thread_idx]

            self._add_edge(alloc_node, write_node, 'injection_sequence', {
                'pattern': 'memory_allocation_to_write'
            })
            self._add_edge(write_node, thread_node, 'injection_sequence', {
                'pattern': 'write_to_execution'
            })

    def _add_graph_statistics(self):
        """添加图级别的统计信息"""
        graph_stats = {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'node_types': dict(self.node_counters),
            'edge_types': Counter([self.graph.edges[e]['edge_type'] for e in self.graph.edges()]),
            'density': nx.density(self.graph),
            'is_connected': nx.is_weakly_connected(self.graph)
        }

        # 将统计信息作为图属性
        self.graph.graph.update(graph_stats)

    def get_graph_metrics(self) -> Dict[str, Any]:
        """获取图的分析指标"""
        metrics = {
            'basic_stats': {
                'nodes': self.graph.number_of_nodes(),
                'edges': self.graph.number_of_edges(),
                'density': nx.density(self.graph)
            },
            'centrality': {
                'in_degree': dict(self.graph.in_degree()),
                'out_degree': dict(self.graph.out_degree()),
                'betweenness': nx.betweenness_centrality(self.graph),
                'closeness': nx.closeness_centrality(self.graph)
            },
            'node_distribution': dict(self.node_counters),
            'connectivity': {
                'is_connected': nx.is_weakly_connected(self.graph),
                'number_of_components': nx.number_weakly_connected_components(self.graph)
            }
        }

        # 识别重要节点
        in_degree_centrality = nx.in_degree_centrality(self.graph)
        out_degree_centrality = nx.out_degree_centrality(self.graph)

        metrics['important_nodes'] = {
            'highest_in_degree': sorted(in_degree_centrality.items(),
                                      key=lambda x: x[1], reverse=True)[:10],
            'highest_out_degree': sorted(out_degree_centrality.items(),
                                       key=lambda x: x[1], reverse=True)[:10]
        }

        return metrics

    def export_graph(self, output_path: str, format: str = 'gexf'):
        """导出图到文件"""
        if format == 'gexf':
            nx.write_gexf(self.graph, output_path)
        elif format == 'graphml':
            nx.write_graphml(self.graph, output_path)
        elif format == 'json':
            from networkx.readwrite import json_graph
            graph_data = json_graph.node_link_data(self.graph)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(graph_data, f, indent=2, ensure_ascii=False)
        elif format == 'dot':
            nx.drawing.nx_pydot.write_dot(self.graph, output_path)
        else:
            raise ValueError(f"不支持的格式: {format}")

    def visualize_graph(self, output_path: str = None, layout: str = 'spring'):
        """可视化图（需要matplotlib）"""
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(15, 10))

            # 选择布局
            if layout == 'spring':
                pos = nx.spring_layout(self.graph, k=1, iterations=50)
            elif layout == 'circular':
                pos = nx.circular_layout(self.graph)
            elif layout == 'kamada_kawai':
                pos = nx.kamada_kawai_layout(self.graph)
            else:
                pos = nx.spring_layout(self.graph)

            # 按节点类型分组绘制
            node_types = set(nx.get_node_attributes(self.graph, 'node_type').values())

            for node_type in node_types:
                nodes = [n for n in self.graph.nodes()
                        if self.graph.nodes[n].get('node_type') == node_type]
                if nodes:
                    style = self.node_styles.get(node_type, {})
                    nx.draw_networkx_nodes(self.graph, pos, nodelist=nodes,
                                         node_color=style.get('color', 'blue'),
                                         node_size=style.get('size', 10),
                                         alpha=0.7, label=node_type)

            # 绘制边
            nx.draw_networkx_edges(self.graph, pos, alpha=0.5,
                                 edge_color='gray', arrows=True)

            # 添加标签（仅为重要节点）
            important_nodes = [n for n in self.graph.nodes()
                             if self.graph.nodes[n].get('node_type') in ['sample', 'process']]
            labels = {n: self.graph.nodes[n].get('label', n) for n in important_nodes}
            nx.draw_networkx_labels(self.graph, pos, labels, font_size=8)

            plt.legend()
            plt.title("恶意软件行为异构图")
            plt.axis('off')

            if output_path:
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
            else:
                plt.show()

        except ImportError:
            logger.warning("matplotlib未安装，无法生成可视化")

def main():
    """测试函数"""
    from api_extractor import APIExtractor

    # 测试图构建
    extractor = APIExtractor()
    builder = HeterogeneousGraphBuilder()

    # 使用测试数据
    bson_file = Path("C:/data/cj_themida/fareit/0a87e969a7c5fe4d699b40747269f1a4/logs/2196.bson")
    if bson_file.exists():
        api_calls = extractor.extract_from_bson_file(bson_file)

        if api_calls:
            graph = builder.build_sample_graph("test_sample", api_calls[:100])  # 限制数量

            print("图构建完成!")
            print(f"节点数: {graph.number_of_nodes()}")
            print(f"边数: {graph.number_of_edges()}")

            # 导出图
            builder.export_graph("analyse_struct/test_graph.gexf", "gexf")
            builder.export_graph("analyse_struct/test_graph.json", "json")

            # 获取指标
            metrics = builder.get_graph_metrics()
            print(f"图密度: {metrics['basic_stats']['density']:.4f}")
            print(f"节点类型分布: {metrics['node_distribution']}")

if __name__ == "__main__":
    main()