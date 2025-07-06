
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
    def __init__(self, data, table_col_min_max, mean, std, do_discretize=False, range_mask=None):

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

        self.is_range_mask = False
        if range_mask is not None:
            self.makeColRangeOffset(range_mask)

    def makeColRangeOffset(self, range_mask):
        self.is_range_mask = True
        domain_sizes = [0] * self.dim
        offsets = [0] * self.dim
        rms = []
        domain_raw_sizes = []
        domain_starts = []
        for i, col in enumerate(self.columns):
            rm = range_mask[col.name.replace(':', '.')]
            domain_sizes[i] = sum(end - start + 1 for start, end in rm)
            offset = np.cumsum([0] + [b - a + 1 for a, b in rm[:-1]])
            offsets[i] = offset
            rms.append(rm)
            domain_raw_sizes.append(self.Maxs[i] - self.Mins[i] + 1)
            domain_starts.append(self.Mins[i])
        self.offsets = offsets
        self.domain_sizes = domain_sizes
        self.rms = rms
        self.domain_raw_sizes = domain_raw_sizes
        self.domain_starts = domain_starts

    def pruneInput(self, series, i):
        if not self.is_range_mask:
            return series
        range_mask = self.rms[i]
        offset = self.offsets[i]
        domain_size = self.domain_sizes[i]
        domain_raw_size = self.domain_raw_sizes[i]
        domain_start = self.Mins[i]
        mapped_series = series.copy()
        for j, (a, b) in enumerate(range_mask):
            mask = (series >= a) & (series <= b + 1)
            mapped_series[mask] = ((series[mask] - a + offset[j]) / domain_size * domain_raw_size) + domain_start
        return mapped_series

    def getColID(self, col):
        return self.colMap[col if isinstance(col, str) else col.name]
        
    
    def GetUnNormalizedValue(self, col_id, val, add_one=0):
        if not self.do_discretize:
            val += add_one

            # @+++
            if self.is_range_mask:
                flag = False
                for j, (a, b) in enumerate(self.rms[col_id]):
                    if val < a:
                        val = a
                    if (val >= a) & (val <= b + 1):
                        val = ((val - a + self.offsets[col_id][j]) / self.domain_sizes[col_id] * self.domain_raw_sizes[col_id]) + self.Mins[col_id]
                        flag = True
                        break
                if not flag:
                    val = self.Maxs[col_id] + add_one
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
        ret = (val - U[col_id]) / S[col_id]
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
        elif op == '<=':
            val = _scale_less(val)
            l = self.GetUnNormalizedValue(col_id, self.Mins[col_id])
            r = self.GetUnNormalizedValue(col_id, val, add_one)
        elif op == 'in':
            l_val, r_val = val
            l_val = _scale_greater(l_val)
            r_val = _scale_less(r_val)

            l = self.GetUnNormalizedValue(col_id, l_val)
            r = self.GetUnNormalizedValue(col_id, r_val, add_one)

        return [l, r]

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
        qs = []
        query_mask = np.zeros(len(queries), dtype=bool)
        for i, query in enumerate(queries):
            q = self.getLegalRangeQuery(query)
            flag = True
            for j, (l, r) in enumerate(q):
                if l > r:
                    raise ValueError(f"Invalid range {l} >= {r} for query {query}")
                elif l == r:
                    print(f"Warning: Range {l} == {r} for query {query}, this may lead to no results. remove this query {i}")
                    flag = False
                    break
                elif l < (self.Mins[j] - self.mean[j]) / self.std[j] or r > (self.Maxs[j] + self.delta[j] - self.mean[j]) / self.std[j]:
                    print(f"Warning: Range {l} or {r} out of bounds for query {query}, remove this query {i}")
                    flag = False
                    break
            if flag:
                qs.append(q)
                query_mask[i] = True
        return qs, query_mask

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
