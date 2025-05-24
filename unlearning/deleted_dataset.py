import copy
import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from ar import utils
from ar.common import CACHE_DIR
from ar.factorized_sampler_lib import data_utils, prepare_utils
from ar.sampler.base import SamplerBasedIterDataset
from ar.sampler.factorized_sampler import DataTableActor, FactorizedSampler, JoinCountTableActor, get_fanout_columns, get_jct_count_columns, load_jct


class FactorizedDeletedSamplerIterDataset(SamplerBasedIterDataset):
    
    def __init__(
        self,
        loaded_tables,
        join_spec,
        delete_table,
        sample_batch_size=512,
        build_indexes=True,
        disambiguate_column_names=False,
        add_full_join_indicators=True,
        add_full_join_fanouts=True,
        initialize_sampler=True,
        do_normalizing=False,
        save_samples=None,
        load_samples=None):
        join_spec.join_name = f"{join_spec.join_name}/deleted/{delete_table}"
        join_spec.load_table_prefix = join_spec.load_deleted_table_prefix
        # important: join_spec is modified in place
        join_spec.join_root = delete_table
        # 添加特殊flag left join
        join_spec.root_join_how = "left"
        # 更改join_tree
        join_spec.join_tree = utils.get_join_tree(join_spec.join_graph, delete_table)
        super().__init__(loaded_tables, join_spec, sample_batch_size, build_indexes, disambiguate_column_names,
                        add_full_join_indicators, add_full_join_fanouts, initialize_sampler, do_normalizing=do_normalizing, save_samples=save_samples, load_samples=load_samples)

    def _init_sampler(self):
        self.sampler = FactorizedSampler(self.tables, self.join_spec,
                                         self.sample_batch_size, self.rng,
                                         self.disambiguate_column_names,
                                         self.add_full_join_indicators,
                                         self.add_full_join_fanouts)

    def _run_sampler(self):
        return self.sampler.run()