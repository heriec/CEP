
import numpy as np
import pandas as pd


def completeColumns(table, columns, operators, vals):
    """ complete columns not used in query"""
    ncols = table.dim
    cs = table.columns
    os, vs = [None] * ncols, [None] * ncols

    for c, o, v in zip(columns, operators, vals):
        idx = table.getColID(c)
        if os[idx] is not None:
            if os[idx] in ['>', '<', '>=', '<=']:
                os[idx] = 'in'
                vv = [min(v, vs[idx]), max(v, vs[idx])]
                vs[idx] = vv
            else:
                raise ValueError(f"Unsupported operator {os[idx]} {o} for column {c}")
        else:
            os[idx] = o
            vs[idx] = v

    return cs, os, vs

class DataWrapper():
    def __init__(self, data, table_col_min_max, mean, std, do_discretize=False):
        
        self.data = data
        self.mean = mean
        self.std = std
        self.dim = len(data.columns)
        self.columns = data.columns
        self.do_discretize = do_discretize
        # self.dataset_name = dataset_name
        self.Mins = []
        self.Maxs = []
        for c in self.columns:
            # self.Mins.append(c.min())
            # self.Maxs.append(c.max())
            self.Mins.append(table_col_min_max[c.name.replace(':', '.')]['min'])
            self.Maxs.append(table_col_min_max[c.name.replace(':', '.')]['max'])

        # self.Mins = data.min(axis=0)
        # self.Maxs = data.max(axis=0)
        
        self.colMap = {col.name:i for i,col in enumerate(self.columns)}
        # self.delta = deltas[self.dataset_name]
        self.delta = np.ones(self.dim)

    
    def getColID(self, col):
        return self.colMap[col if isinstance(col, str) else col.name]
        
    
    def GetUnNormalizedValue(self, col_id, val, add_one=0):
        if not self.do_discretize:
            val += add_one
            U = self.mean
            S = self.std
            if self.columns[col_id].name.startswith('__in_'):
                return val
            ret = (val - U[col_id]) / S[col_id]
            return ret
        # 离散化
        dvs = self.columns[col_id].all_distinct_values.copy()[1:]
        bin_ids = pd.Categorical([val], categories=dvs).codes.copy()
        bin_ids = bin_ids[0]
        # 需要判断这个值被删了但是仍然在最大值和最小值之间
        if bin_ids == -1 and self.Mins[col_id] < val < self.Maxs[col_id]:
            # 如果值在最大最小值之间，可能是被删掉的 所以需要找到最近的左侧点的索引
            bin_ids = np.searchsorted(dvs, val, side='right')
            # 没有这个值就不需要加add_one
            val = bin_ids + (add_one / 10e8)  # 这里加上一个小的偏移量，避免和其他值冲突
        else:
            bin_ids += 1
            val = bin_ids + add_one

        U = self.mean
        S = self.std
        if self.columns[col_id].name.startswith('__in_'):
            return val
        ret = (val - U[col_id])/S[col_id]
        return ret



    def GetLegalRange(self, col, op, val):
        """ legal range for a column """
        col_id = self.getColID(col)        
        add_one = self.delta[col_id]
        # important: 对 val 的范围进行处理
        def _scale_less(val):
            """ 小于号的处理"""
            if val < self.Mins[col_id]:
                # val = self.Mins[col_id] + (add_one / 10e5)
                raise ValueError(f"remove this query, {col} {op} {val} is not legal")
            if val > self.Maxs[col_id]:
                val = self.Maxs[col_id]
            return val
        
        def _scale_greater(val):
            """ 大于号的处理"""
            if val < self.Mins[col_id]:
                val = self.Mins[col_id]
            if val > self.Maxs[col_id]:
                # val = self.Maxs[col_id] + 1 - (add_one / 10e5)
                raise ValueError(f"remove this query, {col} {op} {val} is not legal")
            return val

        if op == '=':
            l = self.GetUnNormalizedValue(col_id, val)
            r = self.GetUnNormalizedValue(col_id, val, add_one)
        elif op == '>':
            val = _scale_greater(val)
            l = self.GetUnNormalizedValue(col_id, val, add_one)
            r = self.GetUnNormalizedValue(col_id, self.Maxs[col_id], add_one)
        elif op == ">=":
            val = _scale_greater(val)
            l = self.GetUnNormalizedValue(col_id, val)
            r = self.GetUnNormalizedValue(col_id, self.Maxs[col_id], add_one)      
        elif op == '<':
            val = _scale_less(val)
            l = self.GetUnNormalizedValue(col_id, self.Mins[col_id])
            r = self.GetUnNormalizedValue(col_id, val)
        elif op =='<=':
            val = _scale_less(val)
            l = self.GetUnNormalizedValue(col_id, self.Mins[col_id])
            r = self.GetUnNormalizedValue(col_id, val, add_one)
        elif op == 'in':
            l_val, r_val = val
            l_val = _scale_greater(l_val)
            r_val = _scale_less(r_val)

            l = self.GetUnNormalizedValue(col_id, l_val)
            r = self.GetUnNormalizedValue(col_id, r_val, add_one)

        return [l,r]
    
    
    
    def getLegalRangeQuery(self, query):
        """legal range for a query"""
        cols, ops, vals = query
        cols, ops, vals = completeColumns(self, cols, ops, vals)
        

        legal_list = [[0., 1.]] * len(vals)
        i = 0
        for co, op, val_i in zip(cols, ops, vals):
            col_id = self.getColID(co)
            if val_i is None:
                legal_list[i] = self.GetLegalRange(co, 'in', [self.Mins[col_id], self.Maxs[col_id]])
            else:
                legal_list[i] = self.GetLegalRange(co, op, val_i)
            i = i + 1
        return legal_list

    
    def getLegalRangeNQuery(self, queries):
        """ legal ranges for N queries"""
        return [self.getLegalRangeQuery(query) for query in queries]
    
    def normalizeRangeMask(self, range_mask):
        range_norm_mask = []

        for col, col_id in self.colMap.items():
            rg = range_mask[col.replace(':', '.')]
            col_rg = []
            for l, r in rg:
                l = self.GetUnNormalizedValue(col_id, l)
                r = self.GetUnNormalizedValue(col_id, r, add_one=self.delta[col_id])
                col_rg.append([l, r])
            range_norm_mask.append(col_rg)
        return range_norm_mask