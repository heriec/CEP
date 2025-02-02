import copy
from enum import Enum

filter_struct = {
    'equality': {
        'type': 'equality',
        'att': 'FIRST_COLUMN',
        'val': 18
    },
    'range_full': {
        'type': 'range_full',
        'att': 'FIRST_COLUMN',
        'min_val': 1,
        'max_val': 100000
    },
    'range_selective': {
        'type': 'range_selective',
        'att': 'FIRST_COLUMN',
        'min_val': 18,
        'max_val': 25
    }
}

# filters的参数设计为第一层表示表名，第二层表示过滤的方式
filters = {
    'table1': filter_struct['equality'],
    'table2': filter_struct['range_full'],
    'table3': filter_struct['range_selective']
}
"""
single 表示每张表我都单独删一部分，三种情况都来一遍
full 表示每张表我都删，三种情况都来一遍
删除哪个属性呢？如果不给定的话，我默认找第一个
join key和普通属性删除有没有区别呢

先按照FIRST_COLUMN来处理
"""


def get_filter_Spec(filter_type, experiment):
    experiments = {}
    if filter_type == 'single':
        for table in experiment['config']['join_tables']:
            e = copy.deepcopy(experiment)
            e['config']['filters'] = {
                table: filter_struct['range_full']
            }
            experiments['{}_{}_{}_{}'.format(table,  filter_struct['range_full']['att'], filter_type, 'range_full')] = e
            # TODO 方便测试，先只写一个
            return experiments
    elif filter_type == 'full':
        # TODO
        pass
    
    return experiments
        

