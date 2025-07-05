
from collections import defaultdict
import copy
from itertools import product
import textwrap
import time

from ar.sampler.factorized_sampler import FactorizedSamplerIterDataset
from mako import template
import numpy as np
import pandas as pd
from ar import datasets, sql
from ar import common
from ar import join_utils
from utils.config import load_dataset_config


def GenerateQueries(queries_csv, num_queries, tables_in_templates, join_spec, rng, min_filters=1, max_filters=7):
    """Sample a tuple from actual join result then place filters."""
    table_names = join_spec.join_tables
    join_keys = join_spec.join_keys
    join_clauses = join_spec.join_clauses
    alias_table_names = [f'{t} {datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[t]}' for t in table_names]

    def replace_from_dict(s):
        if '=' in s:
            ss = s.split('=')
            left, right = ss[0], ss[1]
            ls = left.split('.')
            rs = right.split('.')
            left = f'{datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[ls[0]]}.{ls[1]}'
            right = f'{datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[rs[0]]}.{rs[1]}'
            return f'{left}={right}'

        ss = s.split('.')
        s = f'{datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[ss[0]]}.{ss[1]}'
        return s
    alias_join_clauses = [replace_from_dict(jc) for jc in join_clauses]

    # Take only the content columns.
    content_cols = []
    categoricals = set()
    numericals = set()
    for table_name in table_names:
        categorical_cols = datasets.JoinOrderBenchmark.CATEGORICAL_COLUMNS[
            table_name]
        for c in categorical_cols:
            disambiguated_name = common.JoinTableAndColumnNames(table_name,
                                                                c,
                                                                sep='.')
            content_cols.append(disambiguated_name)
            categoricals.add(disambiguated_name)

        range_cols = datasets.JoinOrderBenchmark.RANGE_COLUMNS[table_name]
        for c in range_cols:
            disambiguated_name = common.JoinTableAndColumnNames(table_name,
                                                                c,
                                                                sep='.')
            content_cols.append(disambiguated_name)
            numericals.add(disambiguated_name)

    # Build a concat table representing the join result schema.
    join_keys_list = [join_keys[n] for n in table_names]

    ds = FactorizedSamplerIterDataset(tables_in_templates,
                                      join_spec,
                                      sample_batch_size=num_queries,
                                      disambiguate_column_names=False,
                                      add_full_join_indicators=False,
                                      add_full_join_fanouts=False)
    concat_table = common.ConcatTables(tables_in_templates,
                                       join_keys_list,
                                       sample_from_join_dataset=ds)

    template_for_execution = template.Template(
        textwrap.dedent("""
        SELECT COUNT(*)
        FROM ${', '.join(table_names)}
        WHERE ${join_clauses}
        AND ${filter_clauses};
    """).strip())

    # true_inner_join_card = ds.sampler.join_card
    # true_full_join_card = JOB_LIGHT_OUTER_CARDINALITY
    # print('True inner join card', true_inner_join_card, 'true full',
    #       true_full_join_card)

    now_cols = [f'{t.name}.{f.name}' for t in tables_in_templates for f in t.columns]
    content_cols = [col for col in now_cols if col in content_cols]
    ncols = len(content_cols)
    queries = []
    filter_strings = []
    sql_queries = []  # To get true cardinalities.

    while len(queries) < num_queries:
        sampled_df = ds.sampler.run()[content_cols]
        num_filters = rng.randint(min_filters, max(ncols // 2, max_filters))

        # randomly sample a tuple from the join result.
        tup = pd.Series({col: sampled_df[col].dropna().sample(1).values[0] for col in sampled_df.columns})
        # Positions where the values are non-null.
        non_null_indices = np.argwhere(~pd.isnull(tup).values).reshape(-1,)
        if len(non_null_indices) < num_filters:
            continue
        print('{} filters out of {} content cols'.format(
            num_filters, ncols))

        # Place {'<=', '>=', '='} on numericals and '=' on categoricals.
        idxs = rng.choice(non_null_indices, replace=False, size=num_filters)
        vals = tup[idxs].values
        cols = np.take(content_cols, idxs)
        ops = rng.choice(['<=', '>=', '='], size=num_filters)
        sensible_to_do_range = [c in numericals for c in cols]
        ops = np.where(sensible_to_do_range, ops, '=')
        if all(op == '=' for op in ops):
            continue

        print('cols', cols, 'ops', ops, 'vals', vals)

        queries.append((cols, ops, vals))
        filter_strings.append(','.join(
            [','.join((c, o, str(v))) for c, o, v in zip(cols, ops, vals)]))

        # Quote string literals & leave other literals alone.
        filter_clauses = '\n AND '.join([
            '{} {} {}'.format(col, op, val)
            if concat_table[col.split(".")[1]].data.dtype in [np.int64, np.float64] else
            '{} {} \'{}\''.format(col, op, val)
            for col, op, val in zip(cols, ops, vals)
        ])

        sql = template_for_execution.render(table_names=table_names,
                                            join_clauses=join_clauses,
                                            filter_clauses=filter_clauses)
        sql_queries.append(sql)

        if len(queries) >= num_queries:
            break

    result_data = []
    for i, (query_cols, query_ops, query_vals) in enumerate(queries):
        filter = []
        for col, op, val in zip(query_cols, query_ops, query_vals):
            col = replace_from_dict(col)
            filter.append(col)
            filter.append(op)
            filter.append(str(val))
        current_line = []
        current_line.append(','.join(alias_table_names))
        current_line.append(','.join(alias_join_clauses))
        current_line.append(','.join(filter))
        result_data.append(current_line)
    # 写入csv
    df = pd.DataFrame(result_data)
    df.to_csv(queries_csv, sep='#', index=False, header=False)

    for i, sql_query in enumerate(sql_queries):
        pass

    print('Template done.')
    return queries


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

def get_true_card(queries_csv, join_spec):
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
    cardinalities = []
    for query in queries:
        tables = query[0]
        join_dict = query[1]
        predicate_dict = query[2]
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
        key_to_id, id_to_keys = build_key_id_mapping(join_spec.join_graph)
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
        cardinalities.append(left_table['count'].sum())
        print(f'Query_{len(cardinalities) - 1}: {cardinalities[-1]}')
    # 修改queries的cardinality
    result_data = []
    with open(queries_csv) as f:
        for i, line in enumerate(f):
            line = line.strip()
            # 后面直接拼接#
            line = f'{line}#{cardinalities[i]}'
            result_data.append(line)
            i += 1
        # 写入cache文件
    with open(queries_csv, 'w') as f:
        f.write('\n'.join(result_data))


def addQueryTables(queries_csv, new_file, join_spec):
    """Add tables to the queries CSV."""
    table_names = join_spec.join_tables
    join_clauses = join_spec.join_clauses
    alias_table_names = [f'{t} {datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[t]}' for t in table_names]

    def replace_from_dict(s):
        if '=' in s:
            ss = s.split('=')
            left, right = ss[0], ss[1]
            ls = left.split('.')
            rs = right.split('.')
            left = f'{datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[ls[0]]}.{ls[1]}'
            right = f'{datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[rs[0]]}.{rs[1]}'
            return f'{left}={right}'

        ss = s.split('.')
        s = f'{datasets.JoinOrderBenchmark.TABLE_NAME_TO_ALIAS[ss[0]]}.{ss[1]}'
        return s
    alias_join_clauses = [replace_from_dict(jc) for jc in join_clauses]
    result_data = []
    with open(queries_csv) as f:
        for i, line in enumerate(f):
            line = line.strip()
            s = line.split('#')
            tmp = [','.join(alias_table_names), ','.join(alias_join_clauses), s[2]]
            result_data.append('#'.join(tmp))
    with open(new_file, 'w') as f:
        f.write('\n'.join(result_data))


def queries_reverse(queries_csv, new_file):
    reverse_map = {
        '>': '<',
        '<': '>',
        '=': '=',
        '<=': '>=',
        '>=': '<=',
    }
    result_data = []
    with open(queries_csv) as f:
        for i, line in enumerate(f):
            line = line.strip()
            s = line.split('#')
            prdicate = s[2]
            prdicate = prdicate.split(',')
            p_group = [prdicate[x:x + 3] for x in range(0, len(prdicate), 3)]
            # 如果全是等值就continue
            if all(p[1] == '=' for p in p_group):
                continue
            # 反转谓词
            for j in range(len(p_group)):
                p_group[j][1] = reverse_map[p_group[j][1]]
            

            grouped = defaultdict(list)
            for pred, op, val in p_group:
                grouped[pred].append((pred, op, val))
            grouped_lists = list(grouped.values())
            result = []
            for combination in product(*grouped_lists):
                merged = []
                for item in combination:
                    merged.extend(item)
                result.append(merged)

            for r in result:
                p = [sublist for sublist in r]
                s[2] = ','.join(p)
                x = '#'.join(s[:-1])
                result_data.append(x)


    with open(new_file, 'w') as f:
        f.write('\n'.join(result_data))


def GenTPCHQueries():
    """Generate TPC-H queries."""
    rng = np.random.RandomState(1234)
    queries_csv = 'tpch.csv'
    reverse_queries_csv = 'tpch-reverse.csv'
    num_queries = 200
    use_cols = 'simple'
    config = load_dataset_config('tpch')
    join_spec = join_utils.get_join_spec(config)
    join_tables = config['join_tables']
    loaded_tables = []
    for t in join_tables:
        print('Loading', t)
        table = datasets.LoadDataset(t, data_dir='./datasets/tpch/', use_cols=use_cols)
        loaded_tables.append(table)
    queries = GenerateQueries(queries_csv, num_queries, loaded_tables, join_spec, rng, min_filters=1, max_filters=4)
    get_true_card(queries_csv, join_spec)
    queries_reverse(queries_csv, reverse_queries_csv)
    get_true_card(reverse_queries_csv, join_spec)


if __name__ == '__main__':
    # rng = np.random.RandomState(1234)
    # queries_csv = 'queries.csv'
    # num_queries = 1
    # use_cols = 'simple'
    # config = load_dataset_config('job-light')
    # join_spec = join_utils.get_join_spec(config)
    # join_tables = config['join_tables']
    # loaded_tables = []
    # for t in join_tables:
    #     print('Loading', t)
    #     table = datasets.LoadDataset(t, use_cols=use_cols)
    #     loaded_tables.append(table)

    # queries = GenerateQueries(queries_csv, num_queries, loaded_tables, join_spec, rng)
    # get_true_card(queries_csv, join_spec)

    # # addQueryTables('./queries/job-light.backup', queries_csv, join_spec)
    # # get_true_card(queries_csv, join_spec)

    # queries_reverse('./queries/job-light.csv.face', queries_csv)
    # get_true_card(queries_csv, join_spec)
    GenTPCHQueries()