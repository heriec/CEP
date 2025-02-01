import copy
from enum import Enum

class FilterType(Enum):
    EQUALITY = 'equality'
    RANGE_FULL = 'range_full'
    RANGE_SELECTIVE = 'range_selective'

filter_struct = {
    FilterType.EQUALITY: {
        'type': FilterType.EQUALITY,
        'att': 'FIRST_COLUMN',
        'val': 18
    },
    FilterType.RANGE_FULL: {
        'type': FilterType.RANGE_FULL,
        'att': 'FIRST_COLUMN',
        'min_val': 100,
        'max_val': 500
    },
    FilterType.RANGE_SELECTIVE: {
        'type': FilterType.RANGE_SELECTIVE,
        'att': 'FIRST_COLUMN',
        'min_val': 18,
        'max_val': 25
    }
}

# filters的参数设计为第一层表示表名，第二层表示过滤的方式
filters = {
    'table1': filter_struct[FilterType.EQUALITY],
    'table2': filter_struct[FilterType.RANGE_FULL],
    'table3': filter_struct[FilterType.RANGE_SELECTIVE]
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
                table: filter_struct[FilterType.EQUALITY]
            }
            experiments['{}_{}_{}_{}'.format(table,  filter_struct[FilterType.EQUALITY]['att'], filter_type, FilterType.EQUALITY)] = e
            # TODO 方便测试，先只写一个
            return experiments
    elif filter_type == 'full':
        # TODO
        pass
    
    return experiments
        

