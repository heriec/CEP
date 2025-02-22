

import copy
import os

import pandas as pd
from ar import common, datasets, sql


def filteredWorkload(queries_csv, join_spec):
    workload_name = queries_csv.split('/')[-1]
    new_file = os.path.join(common.CACHE_DIR, join_spec.join_name, workload_name)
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
            table, true_tables_path[table], use_cols=None, type_casts={},  escapechar='\\').data
    # 生成正确的cardinality
    filtered_cardinalities = []
    for query in queries:
        tables = query[0]
        join_dict = query[1]
        predicate_dict = query[2]
        cardinality = query[3]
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
        # 先生成一列没有行的id列和count列
        # left_table = pd.DataFrame(columns=['id', 'count'])
        first_table = True
        for table, cols in join_dict.items():
            for col in cols:
                right_table = copy.deepcopy(cur_table[table])
                right_table = right_table.groupby(col).size().reset_index(
                    name='right_count').rename(columns={col: f'{table}-{col}'})
                if first_table:
                    left_table = right_table.rename(columns={f'{table}-{col}': 'id', 'right_count': 'count'})
                    first_table = False
                    continue
                left_table = pd.merge(
                    left_table, right_table, how='inner', left_on='id', right_on=f'{table}-{col}')
                left_table['count'] = left_table['count'].fillna(
                    0) * left_table['right_count'].fillna(0)
                left_table['id'] = left_table['id'].combine_first(
                    left_table[f'{table}-{col}'])
                left_table = left_table[['id', 'count']]
        filtered_cardinalities.append(left_table['count'].sum())
        print(f'Query_{len(filtered_cardinalities) - 1}: {filtered_cardinalities[-1]}')
    # 修改queries的cardinality
    result_data = []
    with open(queries_csv) as f:
        for i, line in enumerate(f): 
            line = line.strip()
            cell = line.split('#')
            cell[-1] = f'{filtered_cardinalities[i]}'
            result_data.append('#'.join(cell))
            i += 1

    # 写入cache文件
    with open(new_file, 'w') as f:
        f.write('\n'.join(result_data))
    return new_file
