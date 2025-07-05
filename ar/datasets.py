"""Registry of datasets and schemas."""
import collections
import copy
import os
import pickle
from typing import List

import numpy as np
import pandas as pd

import collections

from ar.common import CsvTable


class JoinOrderBenchmark(object):
    ALIAS_TO_TABLE_NAME = {
        'ci': 'cast_info',
        'ct': 'company_type',
        'mc': 'movie_companies',
        't': 'title',
        'cn': 'company_name',
        'k': 'keyword',
        'mi_idx': 'movie_info_idx',
        'it': 'info_type',
        'mi': 'movie_info',
        'mk': 'movie_keyword',
    }

    TABLE_NAME_TO_ALIAS = {
        'cast_info': 'ci',
        'company_type': 'ct',
        'movie_companies': 'mc',
        'title': 't',
        'company_name': 'cn',
        'keyword': 'k',
        'movie_info_idx': 'mi_idx',
        'info_type': 'it',
        'movie_info': 'mi',
        'movie_keyword': 'mk',

        # @+++ tpc-h
        'region': 'r',
        'nation': 'n',
        'supplier': 's',
        'customer': 'c',
        'orders': 'o',
        'lineitem': 'l',
        'part': 'p',
    }
    # Columns where only equality filters make sense.
    CATEGORICAL_COLUMNS = collections.defaultdict(
        list,
        {
            # 216
            'company_name': ['country_code'],
            'keyword': [],
            # 113
            'info_type': ['info'],
            # 4
            'company_type': ['kind'],
            # 2
            'movie_companies': ['company_type_id'],
            # Dom size 134K.
            'movie_keyword': ['keyword_id'],
            # 7
            'title': ['kind_id'],
            # 5
            'movie_info_idx': ['info_type_id'],
            # 11
            'cast_info': ['role_id'],
            # 71
            'movie_info': ['info_type_id'],

            # @+++ tpc-h
            'customer': ['c_mktsegment'],
            'orders': ['o_orderpriority'],
            'lineitem': ['l_returnflag', 'l_linestatus', 'l_shipmode'],
            'part': ['p_container'],
        })

    # Columns with a reasonable range/IN interpretation.
    RANGE_COLUMNS = collections.defaultdict(
        list,
        {
            # 18487, 17447
            'company_name': ['name_pcode_cf', 'name_pcode_sf'],
            # 15482
            'keyword': ['phonetic_code'],
            'info_type': [],
            'company_type': [],
            'movie_companies': [],
            'movie_keyword': [],
            # 26, 133, 23260, 97, 14907, 1409
            'title': [
                'imdb_index', 'production_year', 'phonetic_code', 'season_nr',
                'episode_nr', 'series_years'
            ],
            'movie_info_idx': [],
            # 1095
            'cast_info': ['nr_order'],
            'movie_info': [],
            # @+++ tpc-h
            'customer': ['c_nationkey'],
            'lineitem': ['l_quantity'],
            'part': ['p_brand', 'p_container '],

        })

    CSV_FILES = [
        'name.csv', 'movie_companies.csv', 'aka_name.csv', 'movie_info.csv',
        'movie_keyword.csv', 'person_info.csv', 'comp_cast_type.csv',
        'complete_cast.csv', 'char_name.csv', 'movie_link.csv',
        'company_type.csv', 'cast_info.csv', 'info_type.csv',
        'company_name.csv', 'aka_title.csv', 'kind_type.csv', 'role_type.csv',
        'movie_info_idx.csv', 'keyword.csv', 'link_type.csv', 'title.csv'
    ]

    BASE_TABLE_PRED_COLS = collections.defaultdict(
        list,
        {
            'movie_info_idx.csv': ['info_type_id', 'movie_id'],
            'movie_companies.csv': [
                'company_id', 'company_type_id', 'movie_id'
            ],
            # Column(kind_id, distribution_size=7), Column(production_year,
            # distribution_size=133),
            'title.csv': ['id', 'kind_id', 'production_year'],
            'cast_info.csv': ['movie_id', 'role_id'],
            # Column(keyword_id, distribution_size=134170)
            'movie_keyword.csv': ['movie_id', 'keyword_id'],
            # Column(info_type_id, distribution_size=71), Column(info,
            # distribution_size=2720930), Column(note, distribution_size=133604
            'movie_info.csv': [
                'movie_id',
                'info_type_id',
            ],
            'comp_cast_type.csv': ['id', 'kind'],
            'aka_name.csv': ['id', 'person_id'],
            'name.csv': ['id'],

            # @+++ tpc-h
            'customer.csv': ['c_custkey', 'c_nationkey', 'c_mktsegment'],
            'orders.csv': ['o_orderkey', 'o_custkey', 'o_orderpriority'],
            'lineitem.csv': [
                'l_orderkey', 'l_partkey', 'l_returnflag', 'l_linestatus',
                'l_shipmode'
            ],
            'part.csv': ['p_partkey', 'p_brand', 'p_container'],
        })

    JOB_M_PRED_COLS = collections.defaultdict(
        list, {
            'title.csv': [
                'id', 'kind_id', 'title', 'production_year', 'episode_nr'
            ],
            'aka_title.csv': ['movie_id'],
            'cast_info.csv': ['movie_id', 'note'],
            'complete_cast.csv': ['subject_id', 'movie_id'],
            'movie_companies.csv': [
                'company_id', 'company_type_id', 'movie_id', 'note'
            ],
            'movie_info.csv': ['movie_id', 'info', 'note'],
            'movie_info_idx.csv': ['info_type_id', 'movie_id', 'info'],
            'movie_keyword.csv': ['keyword_id', 'movie_id'],
            'movie_link.csv': ['link_type_id', 'movie_id'],
            'kind_type.csv': ['id', 'kind'],
            'comp_cast_type.csv': ['id', 'kind'],
            'company_name.csv': ['id', 'country_code', 'name'],
            'company_type.csv': ['id', 'kind'],
            'info_type.csv': ['id', 'info'],
            'keyword.csv': ['id', 'keyword'],
            'link_type.csv': ['id', 'link'],
        })

    JOB_FULL_PRED_COLS = collections.defaultdict(
        list, {
            'title.csv': [
                'id', 'kind_id', 'title', 'production_year', 'episode_nr'
            ],
            'aka_name.csv': ['person_id'],
            'aka_title.csv': ['movie_id'],
            'cast_info.csv': [
                'person_id', 'person_role_id', 'role_id', 'movie_id', 'note'
            ],
            'char_name.csv': ['id'],
            'comp_cast_type.csv': ['id', 'kind'],
            'comp_cast_type__complete_cast__status_id.csv': ['id', 'kind'],
            'comp_cast_type__complete_cast__subject_id.csv': ['id', 'kind'],
            'company_name.csv': ['id', 'country_code', 'name'],
            'company_type.csv': ['id', 'kind'],
            'complete_cast': ['status_id', 'subject_id', 'movie_id'],
            'info_type.csv': ['id', 'info'],
            'info_type__movie_info__info_type_id.csv': ['id', 'info'],
            'info_type__movie_info_idx__info_type_id.csv': ['id', 'info'],
            'info_type__person_info__info_type_id.csv': ['id', 'info'],
            'keyword.csv': ['id', 'keyword'],
            'kind_type.csv': ['id', 'kind'],
            'link_type.csv': ['id', 'link'],
            'movie_companies.csv': [
                'company_id', 'company_type_id', 'movie_id', 'note'
            ],
            'movie_info_idx.csv': ['info_type_id', 'movie_id', 'info'],
            'movie_info.csv': ['info_type_id', 'movie_id', 'info', 'note'],
            'movie_keyword.csv': ['keyword_id', 'movie_id'],
            'movie_link.csv': ['link_type_id', 'movie_id', 'linked_movie_id'],
            'name.csv': ['id'],
            'person_info.csv': ['person_id', 'info_type_id'],
            'role_type.csv': ['id'],
        })

    # For JOB-light schema.
    TRUE_FULL_OUTER_CARDINALITY = {
        ('cast_info', 'movie_keyword', 'title'): 241319266,
        ('cast_info', 'movie_companies', 'movie_info',
         'movie_info_idx', 'movie_keyword', 'title'): 2128877229383,
        ('aka_title', 'cast_info', 'comp_cast_type', 'company_name',
         'company_type', 'complete_cast', 'info_type', 'keyword',
         'kind_type', 'link_type', 'movie_companies', 'movie_info',
         'movie_info_idx', 'movie_keyword', 'movie_link', 'title'): 11244784701309,
        ('aka_name', 'aka_title', 'cast_info', 'char_name',
         'comp_cast_type__complete_cast__status_id', 'comp_cast_type__complete_cast__subject_id',
         'company_name', 'company_type', 'complete_cast', 'info_type__movie_info__info_type_id',
         'info_type__movie_info_idx__info_type_id', 'info_type__person_info__info_type_id', 'keyword',
         'kind_type', 'link_type', 'movie_companies', 'movie_info', 'movie_info_idx', 'movie_keyword',
         'movie_link', 'name', 'person_info', 'role_type', 'title'): 282014040554480
    }

    # CSV -> RANGE union CATEGORICAL columns.
    _CONTENT_COLS = None

    @staticmethod
    def ContentColumns():
        if JoinOrderBenchmark._CONTENT_COLS is None:
            JoinOrderBenchmark._CONTENT_COLS = {
                '{}.csv'.format(table_name):
                range_cols + JoinOrderBenchmark.CATEGORICAL_COLUMNS[table_name]
                for table_name, range_cols in
                JoinOrderBenchmark.RANGE_COLUMNS.items()
            }
            # Add join keys.
            for table_name in JoinOrderBenchmark._CONTENT_COLS:
                cols = JoinOrderBenchmark._CONTENT_COLS[table_name]
                if table_name == 'title.csv':
                    cols.append('id')
                elif 'movie_id' in JoinOrderBenchmark.BASE_TABLE_PRED_COLS[
                        table_name]:
                    cols.append('movie_id')

        return JoinOrderBenchmark._CONTENT_COLS

    @staticmethod
    def GetFullOuterCardinalityOrFail(join_tables):
        key = tuple(sorted(join_tables))
        return JoinOrderBenchmark.TRUE_FULL_OUTER_CARDINALITY[key]

    @staticmethod
    def GetJobLightJoinKeys():
        return {
            'title': 'id',
            'cast_info': 'movie_id',
            'movie_companies': 'movie_id',
            'movie_info': 'movie_id',
            'movie_info_idx': 'movie_id',
            'movie_keyword': 'movie_id',
        }


def TryLoad(table_name, filepath, use_cols=None, try_load_parsed=True, **kwargs):
    """Try load from previously parsed (table, columns)."""
    if use_cols:
        cols_str = '-'.join(use_cols)
        parsed_path = filepath[:-4] + '.{}.table'.format(cols_str)
    else:
        parsed_path = filepath[:-4] + '.table'
    if try_load_parsed:
        if os.path.exists(parsed_path):
            # arr = np.load(parsed_path, allow_pickle=True)
            with open(parsed_path, 'rb') as f:
                arr = pickle.load(f)
            print('Loaded parsed Table from', parsed_path)
            table = arr
            print(table)
            return table
    table = CsvTable(table_name, filepath, cols=use_cols, error_bad_lines=False, **kwargs)
    if try_load_parsed:
        # np.save(open(parsed_path, 'wb'), table)
        with open(parsed_path, 'wb') as f:
            pickle.dump(table, f, protocol=4)
        print('Saved parsed Table to', parsed_path)
    return table


def get_use_cols(filepath, use_cols):
    if use_cols == 'simple':
        return JoinOrderBenchmark.BASE_TABLE_PRED_COLS.get(filepath, None)
    elif use_cols == 'content':
        return JoinOrderBenchmark.ContentColumns().get(filepath, None)
    elif use_cols == 'multi':
        return JoinOrderBenchmark.JOB_M_PRED_COLS.get(filepath, None)
    elif use_cols == 'full':
        return JoinOrderBenchmark.JOB_FULL_PRED_COLS.get(filepath, None)
    return None  # Load all.


def LoadDataset(table=None, data_dir='./datasets/job/', try_load_parsed=True, use_cols='simple'):
    assert use_cols in ['simple', 'content', 'multi', 'full', None], use_cols
    if table:
        filepath = table + '.csv'
        table = TryLoad(table, data_dir + filepath, use_cols=get_use_cols(filepath,
                        use_cols), try_load_parsed=try_load_parsed, type_casts={}, escapechar='\\')
        return table

    tables = {}
    for filepath in JoinOrderBenchmark.BASE_TABLE_PRED_COLS:
        tables[filepath[0:-4]] = TryLoad(filepath[0:-4], data_dir + filepath, use_cols=get_use_cols(
            filepath, use_cols), try_load_parsed=try_load_parsed, type_casts={}, escapechar='\\')

    return tables


def LoadTableByFilters(tables, data_dir='./datasets/job/', filters={}, use_cols='simple'):
    filters = {} if filters is None else filters
    remain_tables = []
    deleted_tables = []
    full_tables = []
    for i, table in enumerate(tables):
        filepath = table + '.csv'
        table_use_cols = get_use_cols(filepath, use_cols)
        full_table = TryLoad(table, data_dir + filepath, use_cols=table_use_cols, type_casts={}, escapechar='\\')
        full_tables.append(full_table)

        filter = filters.get(table, None)
        if filter is None:
            remain_tables.append(copy.deepcopy(full_table))
            deleted_tables.append(None)
        else:
            remain, deleted = filterTable(filter, table, data_dir, table_use_cols)
            remain_tables.append(remain)
            deleted_tables.append(deleted)

    # 需要重新组装deleted来供后续使用
    DELETED = {}
    for i in range(len(deleted_tables)):
        if deleted_tables[i] is None:
            continue
        d = []
        for j in range(i):
            d.append(copy.deepcopy(full_tables[j]))
        d.append(deleted_tables[i])
        for j in range(i + 1, len(full_tables)):
            d.append(copy.deepcopy(full_tables[j]))
        DELETED[tables[i]] = d
    return remain_tables, deleted_tables, full_tables, DELETED


def LoadTableDynamic(table, data_dir='./datasets/job/', filters={}, use_cols='simple'):
    assert use_cols in ['simple', 'content', 'multi', 'full', None], use_cols

    filepath = table + '.csv'
    use_cols = get_use_cols(filepath, use_cols)
    filters = {} if filters is None else filters
    filter = filters.get(table, None)
    # 目前的如果这张表没有删除，那么我们直接返回这张表
    if filter is None:
        # 需要两个对象，一个是原始的，一个是删除的，否则后期会被修改
        csv_table_1 = TryLoad(table, data_dir + filepath,
                              use_cols, type_casts={}, escapechar='\\')
        csv_table_2 = TryLoad(table, data_dir + filepath,
                              use_cols, type_casts={}, escapechar='\\')
        return csv_table_1, csv_table_2
    return filterTable(filter, table, data_dir, use_cols)


def filter2str(filter):
    if filter['type'] == 'equality':
        return '{}_{}_{}_{}'.format(filter['att'], filter['type'], filter['val'], filter['frac'])
    elif filter['type'] == 'range_full':
        return '{}_{}_{}_{}_{}'.format(filter['att'], filter['type'], filter['min_val'], filter['max_val'], filter['frac'])
    elif filter['type'] == 'range_selective':
        return '{}_{}_{}_{}_{}_{}'.format(filter['att'], filter['type'], filter['min_val'], filter['max_val'], filter['frac'], 'selective')
    elif filter['type'] == 'random':
        return '{}_{}_{}_{}'.format(filter['att'], filter['type'], filter['frac'], "random")
    else:
        raise ValueError('Filter unkown!')


def unlearningTableName(table_name, filter):
    return '{}_remain_{}'.format(table_name, filter2str(filter)), '{}_deleted_{}'.format(table_name, filter2str(filter))


def filterTable(filter, table, data_dir, use_cols):
    '''
        filters的参数设计为第一层表示表名，第二层表示过滤的方式
        这里的过滤方式有三种，分别是equality, range_full, range_selective
        equality表示直接过滤掉等于某个值的数据
        range_full表示过滤掉某个范围内的数据
        range_selective表示过滤掉某个范围内的数据，并且只保留其中的一部分
        需要注意的是，在多表join操作过程中，如果我只删了一张表，其他表是没有删除的，那delted_data同样维度的数据应该怎么处理？
        疑问：他们原本是如何连接的作为输入的？
        解答：通过iter来迭代时不断采样
        所以根据上述的情况，我们想到的是，每张删除的表的数据，其他部分都是删过正确的，所以如果我们删除了5张表，那这样的批次有5个直接concat（先这样想吧）
    '''
    raw_table_path = data_dir + table + '.csv'
    # 特殊处理，如果att是FIRST_COLUMN，那么我们默认取第一个
    if filter['att'] == 'FIRST_COLUMN':
        columns = pd.read_csv(raw_table_path, nrows=0).columns
        filter['att'] = columns[0]
    # 如果已经存在了，那么直接读取
    reamin_table, deleted_table = unlearningTableName(table, filter)
    reamin_csv_path = os.path.join(data_dir, 'filter', reamin_table + '.csv')
    deleted_csv_path = os.path.join(data_dir, 'filter', deleted_table + '.csv')
    if os.path.exists(reamin_csv_path) and os.path.exists(deleted_csv_path):
        remain = TryLoad(table, reamin_csv_path, use_cols,
                         type_casts={}, escapechar='\\')
        deleted = TryLoad(table, deleted_csv_path, use_cols,
                          type_casts={}, escapechar='\\')
        return remain, deleted
    csv_table = TryLoad(table, raw_table_path, try_load_parsed=False,
                        type_casts={}, escapechar='\\')
    data = csv_table.data
    if filter['type'] == 'equality':
        deleted_data = data[data[filter['att']] == filter['val']]
    elif filter['type'] == 'range_full':
        deleted_data = data[
            ((data[filter['att']] >= filter['min_val'])
                & (data[filter['att']] <= filter['max_val']))
        ]
    elif filter['type'] == 'range_selective':
        deleted_data = data[
            ((data[filter['att']] >= filter['min_val'])
                & (data[filter['att']] <= filter['max_val']))
        ]

        deleted_data = deleted_data[np.arange(len(deleted_data)) % 2 == 0]
    elif filter['type'] == 'random':
        deleted_data = data
    else:
        raise ValueError('Filter unkown!')
    deleted_data = deleted_data.sample(frac=filter['frac'])
    remain_data = data[~data.index.isin(deleted_data.index)]
    # 存入filter文件夹
    if not os.path.exists(os.path.join(data_dir, 'filter')):
        os.makedirs(os.path.join(data_dir, 'filter'))
    remain_data.to_csv(reamin_csv_path, index=False)
    deleted_data.to_csv(deleted_csv_path, index=False)
    remain = TryLoad(table, reamin_csv_path, use_cols,
                     type_casts={}, escapechar='\\')
    deleted = TryLoad(table, deleted_csv_path, use_cols,
                      type_casts={}, escapechar='\\')

    return remain, deleted
