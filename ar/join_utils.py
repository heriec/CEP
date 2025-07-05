#!/usr/bin/env python3
"""Utils for join graph metadata and handling."""

import collections
import json
import os
import re

import hashlib
import networkx as nx

from ar.datasets import unlearningTableName

# If join_graph is null, it will be deduced from join_keys.
# JoinSpec = collections.namedtuple("JoinSpec", [
#     "join_tables", "join_keys", "join_clauses", "join_graph", "join_tree",
#     "join_root", "join_how", "join_name"
# ])


class JoinSpec:
    def __init__(self, data_dir, join_tables, join_keys, join_clauses, join_graph, join_tree, join_root, join_how, join_name, cache_dir, filters={}):
        self.data_dir = data_dir
        self.join_tables = join_tables
        self.join_keys = join_keys
        self.join_clauses = join_clauses
        self.join_graph = join_graph
        self.join_tree = join_tree
        self.join_root = join_root
        self.join_how = join_how
        self.join_name = join_name
        self.cache_dir = cache_dir
        self.filters = filters
        self.load_table_prefix = []
        self.load_remain_table_prefix = []
        self.load_deleted_table_prefix = []
        cache_folder = os.path.join(cache_dir, self.join_name)
        # 生成一个json存在这个文件夹下
        if not os.path.exists(cache_folder):
            os.makedirs(cache_folder)
        cache_file = os.path.join(cache_folder, '0-filter.json')
        json.dump(filters, open(cache_file, 'w'), indent=4)

        for i in range(len(self.join_tables)):
            filter = filters.get(self.join_tables[i], None)
            if filter:
                remain, deleted = unlearningTableName(
                    self.join_tables[i], filter)
                load_remain_table_path = os.path.join(self.data_dir, 'filter', remain)
                self.load_remain_table_prefix.append(load_remain_table_path)
                load_deleted_table_path = os.path.join(self.data_dir, 'filter', deleted)
                self.load_deleted_table_prefix.append(load_deleted_table_path)
            else:
                load_remain_table_path = os.path.join(
                    self.data_dir, self.join_tables[i])
                self.load_table_prefix.append(load_remain_table_path)
                self.load_remain_table_prefix.append(load_remain_table_path)
                # 没有删除就一样
                self.load_deleted_table_prefix.append(load_remain_table_path)


def match_join_clause_or_fail(clause):
    m = re.match(r'(.*)\.(.*)=(.*)\.(.*)', clause)
    assert m, clause
    groups = m.groups()
    assert len(groups) == 4, (clause, groups)
    return m


def _make_join_graph(join_clauses, root):
    """Constructs nx.Graph and nx.DiGraph representations of the specified join.

    Constructs an undirected graph in which vertices are tables, and edges are
    joins.

    Also returns an arborescence (directed tree) in which edges originate from
    the join root to every joined table.
    """
    clauses = []
    for line in join_clauses:
        groups = match_join_clause_or_fail(line).groups()
        clauses.append(groups)
    g = nx.Graph()
    for t1, c1, t2, c2 in clauses:
        assert not g.has_edge(t1, t2)
        g.add_edge(t1, t2, join_keys={t1: c1, t2: c2})
    assert nx.is_tree(g), g.edges

    paths = nx.single_source_shortest_path(g, root)
    dg = nx.DiGraph()
    for path in paths.values():
        prev = None
        for t in path:
            if prev is not None:
                dg.add_edge(prev, t)
            prev = t
    assert set(g.nodes) == set(dg.nodes)
    return g, dg


def get_bottom_up_table_ordering(join_spec):
    """
    Returns a reversed BFS traversal for bottom-up join counts calculation.
    """
    root = join_spec.join_root
    edges = list(nx.bfs_edges(join_spec.join_tree, root))
    nodes = [root] + [v for _, v in edges]
    return reversed(nodes)


def _infer_join_clauses(tables, join_keys, t0):
    """For backward compatibility with single equivalence class joins."""
    for keys in join_keys.values():
        assert len(keys) == 1, join_keys
    assert t0 in tables, tables
    t0_idx = tables.index(t0)
    k0 = join_keys[t0][0]
    return [
        "{}.{}={}.{}".format(t0, k0, t, join_keys[t][0])
        for i, t in enumerate(tables)
        if i != t0_idx
    ]


def get_join_spec(config):
    join_clauses = config.get("join_clauses")
    if join_clauses is None:
        join_clauses = _infer_join_clauses(config["join_tables"],
                                           config["join_keys"],
                                           config["join_root"])
    g, dg = _make_join_graph(join_clauses, config["join_root"])
    join_hash = hashlib.sha1(
        str([join_clauses, config["join_root"],
             config["join_how"]]).encode()).hexdigest()[:8]
    return JoinSpec(
        data_dir=config["data_dir"],
        join_tables=config["join_tables"],
        join_keys=config["join_keys"],
        join_clauses=join_clauses,
        join_graph=g,
        join_tree=dg,
        join_root=config["join_root"],
        join_how=config["join_how"],
        join_name="{}-{}".format(config.get("join_name"), join_hash),
        cache_dir=config["cache_dir"],
    )


def get_unlearning_join_spec(config):
    """
    需要对unlearning的参数进行重新构造
    """
    filters = config.get("filters")
    if filters is None:
        Exception("filters is required")
    join_clauses = config.get("join_clauses")
    if join_clauses is None:
        join_clauses = _infer_join_clauses(config["join_tables"],
                                           config["join_keys"],
                                           config["join_root"])
    g, dg = _make_join_graph(join_clauses, config["join_root"])
    join_hash = hashlib.sha1(
        str([join_clauses, config["join_root"],
             config["join_how"]]).encode()).hexdigest()[:8]
    filter_hash = hashlib.sha1(
        str(filters).encode()).hexdigest()[:8]
    return JoinSpec(
        data_dir=config["data_dir"],
        join_tables=config["join_tables"],
        join_keys=config["join_keys"],
        join_clauses=join_clauses,
        join_graph=g,
        join_tree=dg,
        join_root=config["join_root"],
        join_how=config["join_how"],
        join_name="{}-unlearning-{}-{}".format(
            config.get("join_name"), join_hash, filter_hash),
        cache_dir=config["cache_dir"],
        filters=filters
    )
