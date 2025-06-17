from abc import abstractmethod
import os

import numpy as np
import pandas as pd
import torch
from ar.common import CACHE_DIR, TYPE_FANOUT, TYPE_INDICATOR, TYPE_NORMAL_ATTR, Column, Discretize, JoinTableAndColumnNames
from torch.utils.data import IterableDataset


class SamplerBasedIterDataset(IterableDataset):
    """A base class for sampler-based datasets."""

    def __init__(
            self,
            loaded_tables,
            join_spec,
            sample_batch_size=512,
            build_indexes=True,
            disambiguate_column_names=False,
            add_full_join_indicators=True,
            add_full_join_fanouts=True,
            initialize_sampler=True,
            do_discretize=True,
            do_normalizing=False,
            # Experimental: save/load CSV.
            save_samples=None,
            load_samples=None):
        self.join_spec = join_spec
        self.join_keys = join_spec.join_keys
        self.how = join_spec.join_how
        assert self.how in ['inner', 'outer'], join_spec
        self.tables = loaded_tables
        self.table_dict = {t.name: t for t in self.tables}
        self.dfs = [t.data for t in loaded_tables]
        self.disambiguate_column_names = disambiguate_column_names
        assert not (save_samples and load_samples), 'Set at most one of them.'
        self.do_discretize = do_discretize
        self.do_normalizing = do_normalizing
        self.save_samples = save_samples
        self.load_samples = load_samples

        self.buffer = None  # np.ndarray holding sampled tuples.
        self.sample_batch_size = sample_batch_size
        self.pointer = sample_batch_size

        self.add_full_join_indicators = add_full_join_indicators
        self.add_full_join_fanouts = add_full_join_fanouts

        # HACK: hard-code 'title' to be the primary relation.  As optimization
        # don't add virtual columns for this table.
        table_names = join_spec.join_tables
        self.primary_table_index = table_names.index('title')

        self.combined_columns = []
        self.combined_columns_types = []
        self.table_indexes = []  # column index -> table index
        self.table_num_columns = [0] * len(
            self.tables)  # table index -> num normal attrs of that table
        for i, t in enumerate(self.tables):
            for c in t.columns:
                # Assume that there are no filters on join keys.
                if c.name not in self.join_keys[t.name]:
                    self.combined_columns.append(c)
                    self.combined_columns_types.append(TYPE_NORMAL_ATTR)
                    self.table_indexes.append(i)
                    self.table_num_columns[i] += 1
                    # In-place.
                    if disambiguate_column_names:
                        c.name = JoinTableAndColumnNames(t.name, c.name)

        self._maybe_add_full_join_virtual_columns(self.combined_columns,
                                                  self.combined_columns_types,
                                                  self.table_indexes)

        if self.how == 'outer':
            # Necessary for discretization.
            print(
                'Full outer join specified, inserting np.nan to all column domains'
            )
            for col in self.combined_columns:
                # TODO: technically don't need to add NULL to the fanout cols.
                col.InsertNullInDomain()

        if disambiguate_column_names:
            self.join_keys_set = set(
                JoinTableAndColumnNames(t, c)
                for t, cs in self.join_keys.items()
                for c in cs)
        else:
            self.join_keys_set = set(
                c for cs in self.join_keys.values() for c in cs)

        self.rng = None

        if initialize_sampler:
            self._init_sampler()

        if self.load_samples:
            self.materialized_samples = pd.read_csv(self.load_samples)
            self.materialized_samples_ptr = 0

    @abstractmethod
    def _init_sampler(self):
        raise NotImplementedError

    @abstractmethod
    def _run_sampler(self):
        raise NotImplementedError

    def _add_virtual_column(self, i, table_name, key, columns, types,
                            table_indexes, table_df, single_key):
        # TODO: better yet, get this information from the join count tables
        column = Column('__fanout_{}'.format(table_name) if single_key else
                        '__fanout_{}__{}'.format(table_name, key))
        max_count = table_df.groupby(by=[key]).size().max()
        column.SetDistribution(np.arange(max_count + 1))
        columns.append(column)
        types.append(TYPE_FANOUT)
        table_indexes.append(i)

    def _maybe_add_full_join_virtual_columns(self, columns, types,
                                             table_indexes):
        if self.add_full_join_indicators:
            for i, t in enumerate(self.tables):
                columns.append(
                    Column('__in_{}'.format(t.name)).Fill(np.array(
                        [np.nan, 1.0]),
                        infer_dist=True))
                types.append(TYPE_INDICATOR)
                table_indexes.append(i)
        if self.add_full_join_fanouts:
            for i, table in enumerate(self.tables):
                if i == self.primary_table_index:
                    # Optimization: if there is a primary table of a schema
                    # (i.e., a primary join key), we don't have to add virtual
                    # columns for this table.  Its fanouts are all 1s, anyway.
                    continue
                join_keys = self.join_keys[table.name]
                table_df = self.table_dict[table.name].data
                table_df.index.name = None
                for key in join_keys:
                    self._add_virtual_column(i, table.name, key, columns, types,
                                             table_indexes, table_df,
                                             len(join_keys) == 1)

    def columns_in_join(self):
        return self.combined_columns

    def __iter__(self):
        return self

    def _maybe_save_samples(self, sampled_df):
        import filelock
        if self.save_samples is not None:
            with filelock.FileLock(self.save_samples + '.lock'):
                if not os.path.exists(self.save_samples):
                    sampled_df.to_csv(self.save_samples,
                                      mode='w',
                                      header=True,
                                      index=False)
                else:
                    sampled_df.to_csv(self.save_samples,
                                      mode='a',
                                      header=False,
                                      index=False)

    def _load_samples_chunk(self):
        print('loading')
        ptr = self.materialized_samples_ptr
        self.materialized_samples_ptr += self.sample_batch_size
        total = len(self.materialized_samples)
        return self.materialized_samples[ptr:min(total, self.
                                                 materialized_samples_ptr)]

    def _sample_batch(self, do_discretize=True, do_normalizing=False):
        """Samples a raw pd.DataFrame; optionally discretize into np.ndarray."""
        if self.rng is None:
            wi = torch.utils.data.get_worker_info()
            if wi is not None:
                # Worker processes.
                self.rng = np.random.RandomState(wi.id)
            else:
                # Main process.  Used for test set eval only.
                self.rng = np.random.RandomState()

        if self.load_samples:
            sampled_df = self._load_samples_chunk()
        else:
            sampled_df = self._run_sampler()

        assert len(sampled_df.columns) == len(self.combined_columns), (len(
            sampled_df.columns), sampled_df.columns, len(
                self.combined_columns), self.combined_columns)

        self._maybe_save_samples(sampled_df)

        self.pointer = 0
        if do_discretize:
            discretized = []
            for i, (col_name, col) in enumerate(
                    zip(sampled_df.columns, self.combined_columns)):
                # Dropped join keys?
                assert col_name not in self.join_keys_set

                # Just some extra checks.
                if not self.disambiguate_column_names:
                    assert col_name == col.name, (sampled_df.columns, col_name,
                                                  col.name)
                else:
                    assert col.name.endswith(col_name), (sampled_df.columns,
                                                         col_name, col.name)

                discretized_col_data = Discretize(col, sampled_df.iloc[:, i])
                discretized.append(discretized_col_data.reshape(-1, 1))

            self.buffer = np.hstack(discretized)
        else:
            # fix: 将nan替换为0
            # 为了支持 face模型没有对nan进行处理 后续处理为 mean填充
            # sampled_df.fillna(0, inplace=True)
            for i in range(len(self.columns_in_join())):
                sampled_df.iloc[:, i] = sampled_df.iloc[:, i].fillna(self.mean[i])
            self.buffer = sampled_df.values

        # @+++ do_normalizing
        if do_normalizing:
            bin_size = 1.0
            noise = np.random.uniform(0, bin_size, size=self.buffer.shape)
            self.buffer = self.buffer + noise
            self.pruneDomains()

            for i in range(len(self.columns_in_join())):
                if self.combined_columns_types[i] == TYPE_INDICATOR:
                    continue
                self.buffer[:, i] = (self.buffer[:, i] - self.mean[i]) / self.std[i]

    def get_mean_and_std(self):
        """Returns the mean and std of the sampled data."""
        file_prefix = self.join_spec.join_name.split('/')[0]
        mean_file = os.path.join(CACHE_DIR, file_prefix, f'{self.do_discretize}_mean.npy')
        std_file = os.path.join(CACHE_DIR, file_prefix, f'{self.do_discretize}_std.npy')
        if os.path.exists(mean_file) and os.path.exists(std_file):
            _mean = np.load(mean_file)
            _std = np.load(std_file)
            print(f'load mean and std from {mean_file} and {std_file}')
            print("mean", _mean)
            print("std", _std)
            self.mean = _mean
            self.std = _std
            return _mean, _std

        self.sampler.distribution_sample = 100000
        self._sample_batch(self.do_discretize, False)

        data = self.buffer
        self.sampler.distribution_sample = None
        _mean = np.mean(data, axis=0)
        _std = np.std(data, axis=0)
        np.save(mean_file, _mean)
        np.save(std_file, _std)
        print("mean", _mean)
        print("std", _std)
        self.mean = _mean
        self.std = _std
        return _mean, _std
    def set_mean_and_std(self, mean, std):
        """Sets the mean and std of the sampled data."""
        self.mean = mean
        self.std = std

    def setRangeOffsetFn(self, fn):
        self.rangeOffsetFn = fn

    def pruneDomains(self):
        if hasattr(self, 'rangeOffsetFn'):
            for i in range(len(self.columns_in_join())):
                self.buffer[:, i] = self.rangeOffsetFn(self.buffer[:, i], i)

    def get_order_mins(self):
        col_min_max = self.sampler.get_min_max()
        order_min = []
        for col in self.sampler.all_columns:
            cur_min_max = col_min_max[col]
            order_min.append(cur_min_max['min'])
        return order_min
        
    def sampler_distribution(self, do_discretize=False):
        file_prefix = self.join_spec.join_name.split('/')[0]
        if os.path.exists(f'{CACHE_DIR}/{file_prefix}/distribution_raw_no_discretize.npy'):
            return
        self.sampler.distribution_sample = 100000
        self._sample_batch(do_discretize, False)

        data = self.buffer
        col_min_max = self.sampler.get_min_max()

        self.distribution = []
        for i, col in enumerate(self.sampler.all_columns):
            cur_min_max = col_min_max[col]
            domain_size = int(cur_min_max['max'] - cur_min_max['min'] + 1)
            column_values = data[:, i] - cur_min_max['min']
            counts = np.bincount(column_values.astype(int), minlength=domain_size)
            self.distribution.append(counts)
        self.sampler.distribution_sample = None
        self.save_distribution_to_file()
        self.pointer = self.sample_batch_size

    def save_distribution_to_file(self):
        file_prefix = self.join_spec.join_name.split('/')[0]
        np.save(f'{CACHE_DIR}/{file_prefix}/distribution_raw_no_discretize.npy', self.distribution)
        self.save_distribution = False

    def get_next(self, do_discretize=True):
        if self.pointer >= self.sample_batch_size:
            self._sample_batch(do_discretize, self.do_normalizing)
        curr_pointer = self.pointer
        self.pointer += 1
        return self.buffer, curr_pointer

    def __next__(self):
        batch, i = self.get_next(self.do_discretize)
        return batch[i]
