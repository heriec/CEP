from collections import defaultdict
import copy
import os

import pandas as pd
from ar import common, datasets, sql


def build_key_id_mapping(join_graph):
    # 每个 join key 会被分配一个唯一的全局 ID：如 k0, k1, k2...
    key_to_id = dict()             # (table, col) -> kid
    id_to_keys = defaultdict(set)  # kid -> set of (table, col)
    visited = set()
    kid_counter = 0

    for u, v, data in join_graph.edges(data=True):
        join_keys = data["join_keys"]  # e.g. {'customer': 'c_custkey', 'orders': 'o_custkey'}
        u_key = (u, join_keys[u])
        v_key = (v, join_keys[v])

        # 如果两者都没出现过，给它们分配一个新的 ID
        if u_key not in key_to_id and v_key not in key_to_id:
            kid = f"k{kid_counter}"
            kid_counter += 1
        elif u_key in key_to_id:
            kid = key_to_id[u_key]
        else:
            kid = key_to_id[v_key]

        key_to_id[u_key] = kid
        key_to_id[v_key] = kid
        id_to_keys[kid].add(u_key)
        id_to_keys[kid].add(v_key)

    return key_to_id, id_to_keys


def compute_cardinality(tables, join_dict, predicate_dict, tables_dict, key_to_id):
    cur_table = {table: tables_dict[table] for table in tables}
    # 先过滤谓词
    for table, v in predicate_dict.items():
        for col, ops, vals in zip(v['cols'], v['ops'], v['vals']):
            vals = float(vals)
            if ops == '=':
                cur_table[table] = cur_table[table][cur_table[table]
                                                    [col] == vals]
            elif ops == '<':
                cur_table[table] = cur_table[table][cur_table[table]
                                                    [col] < vals]
            elif ops == '>':
                cur_table[table] = cur_table[table][cur_table[table]
                                                    [col] > vals]
            elif ops == '<=':
                cur_table[table] = cur_table[table][cur_table[table]
                                                    [col] <= vals]
            elif ops == '>=':
                cur_table[table] = cur_table[table][cur_table[table]
                                                    [col] >= vals]
            elif ops == '!=':
                cur_table[table] = cur_table[table][cur_table[table]
                                                    [col] != vals]
            else:
                raise ValueError("Unknown operator")
    # 再过滤join
    first_table = True
    for table, cols in join_dict.items():
        right_table = copy.deepcopy(cur_table[table])
        right_table = right_table[list(cols)]
        right_table = right_table.groupby(list(right_table.columns)).size().reset_index(name='right_count')
        if first_table:
            left_table = right_table.rename(columns={**{c: key_to_id[(table, c)] for c in cols}, 'right_count': 'count'})
            first_table = False
            continue
        else:
            for c in cols:
                if key_to_id[(table, c)] not in left_table.columns:
                    continue
                left_table = pd.merge(left_table, right_table, how='inner', left_on=key_to_id[(table, c)], right_on=c)
                left_table['count'] = left_table['count'].fillna(0) * left_table['right_count'].fillna(0)
                for tmp_c in cols:
                    if tmp_c != c and key_to_id[(table, tmp_c)] not in left_table.columns:
                        left_table.rename(columns={tmp_c: key_to_id[(table, tmp_c)]}, inplace=True)
                    else:
                        left_table.drop(columns=[tmp_c], inplace=True)

                left_table.drop(columns=['right_count'], inplace=True)
                break
    card = left_table['count'].sum()
    return card


def filteredWorkload(queries_csv, join_spec):
    workload_name = queries_csv.split('/')[-1]
    new_file = os.path.join(join_spec.cache_dir, join_spec.join_name, workload_name)
    if os.path.exists(new_file):
        return new_file
    queries = sql.JobToQuery(queries_csv, use_alias_keys=False)
    tables = set()
    for query in queries:
        for table in query[0]:
            tables.add(table)
    true_tables_path = {}
    for i in range(len(join_spec.join_tables)):
        true_tables_path[join_spec.join_tables[i]
                         ] = join_spec.load_remain_table_prefix[i] + '.csv'
    tables_dict = {}
    for table in tables:
        tables_dict[table] = datasets.TryLoad(
            table, true_tables_path[table], use_cols=None, type_casts={}, escapechar='\\').data
    # 生成正确的cardinality
    key_to_id, id_to_keys = build_key_id_mapping(join_spec.join_graph)
    filtered_cardinalities = []
    for query in queries:
        tables = query[0]
        join_dict = query[1]
        predicate_dict = query[2]
        cardinality = query[3]
        card = compute_cardinality(tables, join_dict, predicate_dict, tables_dict, key_to_id)
        filtered_cardinalities.append(card)
        print(f'Query_{len(filtered_cardinalities) - 1}: {filtered_cardinalities[-1]}')
    # 修改queries的cardinality
    result_data = []
    with open(queries_csv) as f:
        for i, line in enumerate(f):
            line = line.strip()
            # 后面直接拼接#
            line = f'{line}#{filtered_cardinalities[i]}'
            result_data.append(line)
            i += 1

    # 写入cache文件
    with open(new_file, 'w') as f:
        f.write('\n'.join(result_data))
    return new_file
