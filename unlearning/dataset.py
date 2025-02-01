
import numpy as np
import pandas as pd


from typing import List

from common import CsvTable
from unlearning.filter import FilterType

golbal_filter_path = './datasets/job/filter/'

def filter2str(filter):
    if filter['type'] == FilterType.EQUALITY:
        return '{}_{}_{}'.format(filter['att'], filter['type'].value, filter['val'])
    elif filter['type'] == FilterType.RANGE_FULL:
        return '{}_{}_{}_{}'.format(filter['att'], filter['type'].value, filter['min_val'], filter['max_val'])
    elif filter['type'] == FilterType.RANGE_SELECTIVE:
        return '{}_{}_{}_{}_{}'.format(filter['att'], filter['type'].value, filter['min_val'], filter['max_val'], 'selective')
    else:
        raise ValueError('Filter unkown!')
    
def unlearningTableName(table_name, filter):
    return '{}{}_remain_{}.csv'.format(golbal_filter_path, table_name, filter2str(filter)), '{}{}_deleted_{}.csv'.format(golbal_filter_path, table_name, filter2str(filter))

def filterDataset(filters, tables: List['CsvTable'], frac=0.1):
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
    remain = []
    deleted = []
    for table in tables:
        filter = filters.get(table.name, None)
        if filter is None:
            remain.append(table)
            deleted.append(None)
            continue
        # 特殊处理，如果att是FIRST_COLUMN，那么我们默认取第一个
        if filter['att'] == 'FIRST_COLUMN':
            filter['att'] = table.data.columns[0]
                # 如果已经存在了，那么直接读取
        try:
            remain_data = pd.read_csv(reamin_csv_path)
            deleted_data = pd.read_csv(deleted_csv_path)
            remain.append(CsvTable(table.name, remain_data))
            deleted.append(CsvTable(table.name, deleted_data))
            continue
        except:
            pass
        data = table.data
        reamin_csv_path, deleted_csv_path = unlearningTableName(table.name, filter)
        
        if filter['type'] == FilterType.EQUALITY:
            deleted_data = data[data[filter['att']] == filter['val']]
        elif filter['type'] == FilterType.RANGE_FULL:
            deleted_data = data[
                        ((data[filter['att']] >= filter['min_val'])
                        & (data[filter['att']] <= filter['max_val']))
                    ]
        elif filter['type'] == FilterType.RANGE_SELECTIVE:
            deleted_data = data[
                        ((data[filter['att']] >= filter['min_val'])
                        & (data[filter['att']] <= filter['max_val']))
                    ]
            
            deleted_data = deleted_data[np.arange(len(deleted_data)) % 2 == 0]

        else:
            raise ValueError('Filter unkown!')
        deleted_data = deleted_data.sample(frac=frac)
        remain_data = data[~data.index.isin(deleted_data.index)]
        remain.append(CsvTable(table.name, remain_data, cols=data.columns, type_casts={}))
        deleted.append(CsvTable(table.name, deleted_data, cols=data.columns, type_casts={}))
        # 存入filter文件夹
        remain_data.to_csv(reamin_csv_path, index=False)
        deleted_data.to_csv(deleted_csv_path, index=False)
        
    return remain, deleted