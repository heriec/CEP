#!/usr/bin/env python3
"""Unbiased join sampler using the Exact Weight algorithm."""

import collections
import os

import glog as log
import networkx
import numpy as np
import pandas as pd

from ar.common import Column
from torch.utils.data import IterableDataset
from ar.factorized_sampler_lib import data_utils, rustlib, prepare_utils
from ar.sampler.base import SamplerBasedIterDataset

# Assuming the join columns contain only non-negative values.
# TODO: Remove this assumption.
NULL = -1

# ----------------------------------------------------------------
#      Column names utils
# ----------------------------------------------------------------


def get_jct_count_columns(join_spec):
    return get_fanout_columns_impl(join_spec, "{table}.{key}.cnt",
                                   "{table}.{key}.cnt")


def get_fanout_columns(join_spec):
    return get_fanout_columns_impl(join_spec, "__fanout_{table}",
                                   "__fanout_{table}__{key}")


def get_fanout_columns_impl(join_spec, single_key_fmt, multi_key_fmt):
    ret = []
    for t in join_spec.join_tables:
        # TODO: support when join root needs to be downscaled.  E.g., Say the
        # tree looks like root -> A -> B. Now a query joins A join B. We still
        # want to downscale fanout introduced by root.
        # @+++
        # 这里换成硬编码的root是为了避免在title上面加上__fanout_title，因为deleted构造时候join_root就变成了被删除的表了
        hard_root = 'title' if join_spec.join_name.startswith(
            'job') else 'customer'
        if t == hard_root:
            continue
        keys = join_spec.join_keys[t]
        if len(keys) == 1:
            ret.append(single_key_fmt.format(table=t, key=keys[0]))
        else:
            for k in keys:
                ret.append(multi_key_fmt.format(table=t, key=k))
    return ret


# ----------------------------------------------------------------
#      Sampling from join count tables
# ----------------------------------------------------------------


def get_distribution(series):
    """Make a probability distribution out of a series of counts."""
    arr = series.values
    total = np.sum(arr)
    assert total > 0
    return arr / total


class JoinCountTableActor(object):

    def __init__(self, table, jct, join_spec):

        self.jct = jct
        self.table = table
        parents = list(join_spec.join_tree.predecessors(table))
        self.parents = parents
        assert len(parents) <= 1, parents
        if len(parents) == 1:
            parent = parents[0]
            join_keys = join_spec.join_graph[parent][table]["join_keys"]
            self.table_join_key = f"{table}.{join_keys[table]}"
            self.parent_join_key = f"{parent}.{join_keys[parent]}"
            null_row_offset = self._insert_null_to_jct()
            self.index_provider = rustlib.IndexProvider(join_spec.cache_dir,
                                                        f"{join_spec.join_name}/{table}.jk.indices", null_row_offset)
        else:
            # @+++
            # This is the root table, which has no parent.
            self.table_join_key = f"{table}.{join_spec.join_keys[table][0]}"
            self.jct_distribution = get_distribution(
                self.jct[f"{self.table}.weight"])
        log.info(f"JoinCountTableActor `{table}` is ready.")

    def _insert_null_to_jct(self):
        # This is to simplify sampling.  NULL for every key column; 0 for the
        # count column to avoid being sampled.
        null_row = pd.Series(NULL, self.jct.columns)
        null_row[f"{self.table}.weight"] = 0
        null_row_offset = self.jct.shape[0]
        self.jct.loc[null_row_offset] = null_row
        return null_row_offset

    def take_sample(self, parent_sample, sample_size, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        if parent_sample is None:
            indices = rng.choice(np.arange(self.jct.shape[0]),
                                 size=sample_size,
                                 replace=True,
                                 p=self.jct_distribution)
            sample = self.jct.iloc[indices].reset_index(drop=True)
            return sample

        keys = parent_sample[self.parent_join_key].values
        sample_indices = self.index_provider.sample_indices(keys)
        sample = self.jct.iloc[sample_indices].reset_index(drop=True)
        return parent_sample.join(sample)  # Join means concat in Pandas.


# ----------------------------------------------------------------
#      Sampling from data tables
# ----------------------------------------------------------------


# def load_data_table(table, join_keys, usecols):
#     return data_utils.load_table(table,
#                                  usecols=usecols,
#                                  dtype={k: np.int64 for k in join_keys})


class DataTableActor(object):

    def __init__(self, cache_dir, table_name, join_keys, df, join_name):
        self.table = table_name
        self.df = df
        self.join_keys = [f"{table_name}.{k}" for k in join_keys]
        self.df.columns = [f"{table_name}.{k}" for k in self.df.columns]
        self.indicator_column = f"__in_{table_name}"
        self.sample_columns = [
            c for c in self.df.columns if c not in self.join_keys
        ]  # exclude join keys
        self.index_provider = rustlib.IndexProvider(cache_dir,
                                                    f"{join_name}/{table_name}.pk.indices", NULL)
        log.info(f"DataTableActor of `{table_name}` is ready.")

    def ready(self):
        """A remote caller calls this method to check if initialization is done."""
        return True

    def construct_sample(self, join_count_sample):
        join_count_sample = join_count_sample[self.join_keys]
        sample_index = join_count_sample.index
        indices = self.index_provider.sample_indices(join_count_sample.values)
        nonnulls = indices != NULL
        df = self.df.iloc[indices[nonnulls]][self.sample_columns]
        df.set_index(sample_index[nonnulls], inplace=True)
        df[self.indicator_column] = 1
        # Reindexing automatically adds NaN rows
        df = df.reindex(sample_index)
        return df


# ----------------------------------------------------------------
#      Main Sampler
# ----------------------------------------------------------------


def load_jct(cache_dir, table, join_name):
    return data_utils.load(cache_dir, f"{join_name}/{table}.jct",
                           f"join count table of `{table}`")


def _make_sampling_table_ordering(join_tree, root_name):
    """
    Returns a list of table names with the join_root at the front.
    """
    # @+++
    edges = list(networkx.bfs_edges(join_tree, root_name))
    nodes = [root_name] + [v for _, v in edges]
    return nodes
    # return [root_name] + [table.name for table in tables if table.name != root_name]


class FactorizedSampler(object):
    """Unbiased join sampler using the Exact Weight algorithm."""

    def __init__(self,
                 loaded_tables,
                 join_spec,
                 sample_batch_size,
                 rng=None,
                 disambiguate_column_names=True,
                 add_full_join_indicators=True,
                 add_full_join_fanouts=True):
        prepare_utils.prepare(join_spec)
        self.join_spec = join_spec
        self.sample_batch_size = sample_batch_size
        self.rng = rng
        self.disambiguate_column_names = disambiguate_column_names
        self.add_full_join_indicators = add_full_join_indicators
        self.add_full_join_fanouts = add_full_join_fanouts
        self.dt_actors = [
            DataTableActor(join_spec.cache_dir, table.name, join_spec.join_keys[table.name],
                           table.data, join_spec.join_name)
            for table in loaded_tables
        ]
        jcts = {
            table: load_jct(join_spec.cache_dir, table, join_spec.join_name)
            for table in join_spec.join_tables
        }
        self.jct_actors = {
            table: JoinCountTableActor(table, jct, join_spec)
            for table, jct in jcts.items()
        }
        self.sampling_tables_ordering = _make_sampling_table_ordering(
            join_spec.join_tree, join_spec.join_root)
        self.all_columns = None
        self.rename_dict = None
        self.jct_count_columns = get_jct_count_columns(self.join_spec)
        self.fanout_columns = get_fanout_columns(
            self.join_spec) if add_full_join_fanouts else []

        root = join_spec.join_root
        self.join_card = self.jct_actors[root].jct["{}.weight".format(
            root)].sum()
        # save join_card
        with open(f'{join_spec.cache_dir}/{join_spec.join_name}/join_card', 'w') as f:
            f.write(str(self.join_card))

    def take_jct_sample(self):
        sample = None
        # @+++
        sample_size = self.sample_batch_size
        if hasattr(self, 'distribution_sample') and self.distribution_sample is not None:
            sample_size = self.distribution_sample
        for table in self.sampling_tables_ordering:
            sample = self.jct_actors[table].take_sample(sample, sample_size, self.rng)
        return sample

    def _construct_complete_sample(self, join_count_sample):
        table_samples = [
            table.construct_sample(join_count_sample)
            for table in self.dt_actors
        ]
        if self.add_full_join_fanouts:
            df_cnt = join_count_sample[self.jct_count_columns]
            df_cnt.columns = self.fanout_columns
            table_samples.append(df_cnt)
        ret = pd.concat(table_samples, axis=1)
        return ret

    def _rearrange_columns(self, df):
        """Rearranges the output columns into the conventional order."""
        if self.all_columns is None:
            content_columns = [c for c in df.columns if not c.startswith("_")]
            indicator_columns = [
                "__in_{}".format(t) for t in self.join_spec.join_tables
            ] if self.add_full_join_indicators else []
            fanout_columns = self.fanout_columns
            self.all_columns = content_columns + indicator_columns + fanout_columns
            if self.disambiguate_column_names:
                self.rename_dict = {
                    c: c.replace(".", ":")
                    for c in df.columns
                    if not c.startswith("_")
                }
            else:  # used in make_job_queries.py
                self.rename_dict = {
                    c: ".".join(c.split(".")[-2:])
                    for c in df.columns
                    if not c.startswith("_")
                }
        df = df[self.all_columns]
        df.rename(self.rename_dict, axis=1, inplace=True)
        return df

    def run(self):
        join_count_sample = self.take_jct_sample()
        full_sample = self._construct_complete_sample(join_count_sample)
        full_sample = self._rearrange_columns(full_sample)
        full_sample.replace(NULL, np.nan, inplace=True)
        return full_sample

    def get_table_dt(self, t):
        for dt in self.dt_actors:
            if dt.table == t:
                return dt
        return None
    
    def get_pre_model_min_max(self):
        split = self.join_spec.join_name.split('-')
        folder_name = '-'.join([split[0], split[1], split[3]]) if len(split) > 4 else '-'.join([split[0], split[2]])
        file = f'{self.join_spec.cache_dir}/{folder_name}/table_col_min_max.npy'
        if os.path.exists(file):
            print(f'Loading pre-model table_col_min_max from {file}')
            table_col_min_max = np.load(file, allow_pickle=True).item()
            return table_col_min_max
        raise FileNotFoundError(
            f'Pre-model table_col_min_max file not found: {file}. Please run the pre-model script first.')

    def get_min_max(self):
        file_prefix = self.join_spec.join_name.split('/')[0]
        file = f'{self.join_spec.cache_dir}/{file_prefix}/table_col_min_max.npy'
        if os.path.exists(file):
            print(f'Loading table_col_min_max from {file}')
            table_col_min_max = np.load(file, allow_pickle=True).item()
            return table_col_min_max
        table_col_min_max = {}

        for table in self.sampling_tables_ordering:
            jct_actor = self.jct_actors[table]
            df = self.get_table_dt(table).df
            table_join_key = jct_actor.table_join_key
            # print(jct_actor.parent_join_key)
            filtered_jct = jct_actor.jct[table_join_key][jct_actor.jct[table_join_key] != -1]
            joint_df = df[df[table_join_key].isin(filtered_jct)]
            for min_, max_ in zip(joint_df.min().iteritems(), joint_df.max().iteritems()):
                table_col_min_max[min_[0]] = {
                    'min': min_[1],
                    'max': max_[1]
                }
        # save table_col_min_max to file
        np.save(file, table_col_min_max)
        print(f'Saving table_col_min_max to {file}')
        return table_col_min_max

    def get_range_mask(self):
        """Get the range mask for each column in the join."""
        range_mask = {}
        for table in self.sampling_tables_ordering:
            jct_actor = self.jct_actors[table]
            dt = self.get_table_dt(table)
            df = dt.df
            table_join_key = jct_actor.table_join_key
            filtered_jct = jct_actor.jct[table_join_key][jct_actor.jct[table_join_key] != -1]
            joint_df = df[df[table_join_key].isin(filtered_jct)]

            # 遍历 columns
            for col in dt.sample_columns:
                sorted_vals = np.sort(joint_df[col].dropna().unique())
                ranges = []
                start = sorted_vals[0]
                prev = sorted_vals[0]

                for val in sorted_vals[1:]:
                    if val == prev + 1:
                        prev = val
                    else:
                        ranges.append((start, prev))
                        start = val
                        prev = val
                ranges.append((start, prev))
                range_mask[col] = ranges

        return range_mask


class FactorizedSamplerIterDataset(SamplerBasedIterDataset):
    """An IterableDataset that scales to multiple equivalence classes."""

    def _init_sampler(self):
        self.sampler = FactorizedSampler(self.tables, self.join_spec,
                                         self.sample_batch_size, self.rng,
                                         self.disambiguate_column_names,
                                         self.add_full_join_indicators,
                                         self.add_full_join_fanouts)

    def _run_sampler(self):
        return self.sampler.run()


class FactorizedSampleFromJoinIterDataset(IterableDataset):
    """Wraps a SampleFromJoinIterDataset to factorize large-card columns."""

    def __init__(self,
                 join_iter,
                 base_table,
                 factorize_blacklist=[],
                 word_size_bits=5,
                 factorize_fanouts=False):
        """Column factorization with join sampling.

        Args:
          join_iter: An instance of SampleFromJoinIterDataset class.
          base_table: The concatenated table representing the join.
          factorize_blacklist: Don't factorize these columns.
          word_size_bits: Maximum word bit size for factorized columns. Columns
            are factorized if len(col_dom) > 2**word_size_bits and not in
            blacklist. How much they are factorized by is specified in
            word_size_bits.
          factorize_fanouts: whether to factorize fanout columns.  If set to
            True, estimators must be modified to learn to draw a concrete
            fanout value from several subcolumns (or make sure that fanout is
            never used during inference).
        """
        assert isinstance(join_iter, SamplerBasedIterDataset), join_iter
        self.join_iter_dataset = join_iter
        self.word_size_bits = word_size_bits
        self.word_size = 2**self.word_size_bits
        self.factorize_fanouts = factorize_fanouts
        self.fact_col_mapping = collections.defaultdict(
            list)  # Mapping from table col to fact cols.
        self.base_table = base_table
        self.base_table_cols = self.join_iter_dataset.columns_in_join()
        self.cardinality = self.base_table.cardinality
        self.factorize_blacklist = factorize_blacklist
        self.columns = self._factorize_columns()
        self.name_to_index = {c.Name(): i for i, c in enumerate(self.columns)}

    def __getitem__(self, column_name):
        return self.columns[self.name_to_index[column_name]]

    def _factorize_columns(self):
        """Factorizes columns into subcolumns based on word size."""

        def _should_not_factorize(column):
            dom = column.distribution_size
            if dom <= self.word_size or column.name in self.factorize_blacklist:
                return True

            # By default, estimators.ProgressiveSampling._scale_probs()
            # assumes virtual columns are not factorized.  Flag
            # 'factorize_fanouts' is unsafe in general (unless inference is
            # modified to sample from factorized fanouts).
            if column.name.startswith('__in'):
                return True
            if column.name.startswith('__fanout'):
                return not self.factorize_fanouts

            return False

        cols = []
        # Column types for factorized columns.
        self.combined_columns_types = []
        self.table_indexes = []  # Fact col index -> Table index.
        self.table_num_columns = [0] * len(
            self.join_iter_dataset.table_num_columns)
        # @+++
        self.distribution = []
        self.save_distribution = True
        for i, col in enumerate(self.base_table_cols):
            dom = col.DistributionSize()
            if _should_not_factorize(col):
                # Don't factorize this column.
                new_col = Column(col.name,
                                 distribution_size=col.distribution_size)
                new_col.SetDistribution(col.all_distinct_values)
                cols.append(new_col)
                self.combined_columns_types.append(
                    self.join_iter_dataset.combined_columns_types[i])
                self.table_indexes.append(
                    self.join_iter_dataset.table_indexes[i])
                if not col.name.startswith('__'):
                    # table_num_columns should count content columns only.
                    self.table_num_columns[
                        self.join_iter_dataset.table_indexes[i]] += 1
                print('col', i, col.name, 'not factorized')
                # @+++
                self.distribution.append(
                    np.zeros(dom, dtype=np.int64))
            else:
                domain_bits = num_bits = len(bin(dom)) - 2
                word_mask = self.word_size - 1
                j = 0
                col_dv = np.arange(dom)
                while num_bits > 0:
                    bit_width = min(num_bits, self.word_size_bits)
                    num_bits -= self.word_size_bits
                    if num_bits < 0:
                        fact_col_dv = col_dv & (word_mask >> -num_bits)
                        dist_size = len(np.unique(fact_col_dv))
                        assert dist_size <= 2**(self.word_size_bits + num_bits)
                        f_col = Column(col.name + '_fact_' + str(j),
                                       distribution_size=dist_size,
                                       factor_id=j,
                                       bit_width=bit_width,
                                       bit_offset=0,
                                       domain_bits=domain_bits,
                                       num_bits=num_bits)
                    else:
                        fact_col_dv = (col_dv >> num_bits) & word_mask
                        dist_size = len(np.unique(fact_col_dv))
                        assert dist_size <= self.word_size
                        f_col = Column(col.name + '_fact_' + str(j),
                                       distribution_size=dist_size,
                                       factor_id=j,
                                       bit_width=bit_width,
                                       bit_offset=num_bits,
                                       domain_bits=domain_bits,
                                       num_bits=num_bits)
                    f_col.SetDistribution(fact_col_dv)
                    cols.append(f_col)
                    self.fact_col_mapping[col].append(f_col)
                    self.combined_columns_types.append(
                        self.join_iter_dataset.combined_columns_types[i])
                    self.table_indexes.append(
                        self.join_iter_dataset.table_indexes[i])

                    if not col.name.startswith('__'):
                        # table_num_columns should count content columns only.
                        self.table_num_columns[
                            self.join_iter_dataset.table_indexes[i]] += 1
                    print('fact col', i, col.name, num_bits, fact_col_dv)
                    # @+++
                    self.distribution.append(np.zeros(dist_size, dtype=np.int64))
                    j += 1
                print('orig', i, col.all_distinct_values)
        print('Factored table', cols)
        return cols

    def _factorize_data(self, data):
        word_mask = self.word_size - 1
        factorized_data = []
        for i, col in enumerate(self.base_table_cols):
            if col not in self.fact_col_mapping:
                # This column not factorized.
                factorized_data.append(data[:, i])
            else:
                # This column is factorized.
                for fact_col in self.fact_col_mapping[col]:
                    num_bits = fact_col.num_bits
                    if num_bits < 0:
                        fact_data = data[:, i] & (word_mask >> -num_bits)
                    else:
                        fact_data = (data[:, i] >> num_bits) & word_mask
                    factorized_data.append(fact_data)
        return np.stack(factorized_data, axis=1)

    def columns_in_join(self):
        return self.columns

    def ColumnIndex(self, name):
        assert name in self.name_to_index, (name,
                                            list(self.name_to_index.keys()))
        return self.name_to_index[name]

    def __iter__(self):
        return self

    def __next__(self):
        batch, i = self.join_iter_dataset.get_next()
        if i == 0:
            # This is a new batch. Need to factorize it.
            self.buffer = self._factorize_data(batch)
        return self.buffer[i]

    def sampler_distribution(self):
        file_prefix = self.join_iter_dataset.join_spec.join_name.split('/')[0]
        if os.path.exists(f'{self.join_iter_dataset.join_spec.cache_dir}/{file_prefix}/distribution_raw.npy'):
            return
        # for i in range(300):
        self.join_iter_dataset.sampler.distribution_sample = 100000
        self.join_iter_dataset._sample_batch()

        data = self._factorize_data(self.join_iter_dataset.buffer)
        for col in range(data.shape[1]):
            column_values = data[:, col]
            counts = np.bincount(column_values, minlength=len(self.distribution[col]))
            self.distribution[col] += counts
        self.join_iter_dataset.sampler.distribution_sample = None
        self.save_distribution_to_file()

    def get_distribution(self):
        if not self.save_distribution:
            return
        # self.buffer按照列的值存在self.distribution中
        for col in range(self.buffer.shape[1]):
            column_values = self.buffer[:, col]
            counts = np.bincount(column_values, minlength=len(self.distribution[col]))

            self.distribution[col] += counts

    def cal_distribution(self):
        distribution = []
        for i, col in enumerate(self.base_table_cols):
            table_idx = self.join_iter_dataset.table_indexes[i]
            da = self.join_iter_dataset.sampler.dt_actors[table_idx]
            c_name = col.name.replace(':', '.') if self.join_iter_dataset.disambiguate_column_names else col.name
            if col not in self.fact_col_mapping:
                if col.name.startswith('__in'):
                    distribution.append(np.array([0, 1]))
                elif col.name.startswith('__fanout'):
                    join_keys = da.join_keys
                    # 判断__有没有两个
                    if len(join_keys) == 1:
                        key = join_keys[0]
                    else:
                        key = f'{da.table}.{col.name.split("__")[-1]}'
                    groupby_ss = da.df.groupby(key).size()
                    cnt = np.bincount(groupby_ss.reset_index(name='size')['size'], minlength=col.all_distinct_values[-1].astype(int))
                    # nan值的处理
                    cnt = np.insert(cnt, 0, da.df[key].isna().sum())
                    distribution.append(cnt)
                else:
                    groupby_ss = da.df.groupby(c_name, sort=True).size().reset_index(name='size')
                    target = np.zeros_like(col.all_distinct_values, dtype=int)
                    target[np.isin(col.all_distinct_values, groupby_ss[c_name])] = groupby_ss['size'].values
                    # nan值的处理
                    target[0] = da.df[c_name].isna().sum()
                    distribution.append(target)
            else:
                word_mask = self.word_size - 1
                data = da.df
                for fact_col in self.fact_col_mapping[col]:
                    num_bits = fact_col.num_bits
                    if num_bits < 0:
                        fact_data = pd.DataFrame(data[c_name].values & (word_mask >> -num_bits), columns=[fact_col.name]).groupby(
                            fact_col.name, sort=True).size().reset_index(name='size')
                    else:
                        fact_data = pd.DataFrame((data[c_name].values >> num_bits) & word_mask, columns=[fact_col.name]).groupby(
                            fact_col.name, sort=True).size().reset_index(name='size')
                    distribution.append(fact_data['size'].values)
        return distribution

    def save_distribution_to_file(self):
        # 将self.distribution保存到文件中
        file_prefix = self.join_iter_dataset.join_spec.join_name.split('/')[0]
        np.save(f'{self.join_iter_dataset.join_spec.cache_dir}/{file_prefix}/distribution_raw.npy', self.distribution)
        self.save_distribution = False
