import copy
import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from ar import utils
from ar.factorized_sampler_lib import data_utils, prepare_utils
from ar.sampler.base import SamplerBasedIterDataset
from ar.sampler.factorized_sampler import DataTableActor, FactorizedSampler, JoinCountTableActor, get_fanout_columns, get_jct_count_columns, load_jct


class FactorizedDeletedSamplerIterDataset(SamplerBasedIterDataset):
    
    def __init__(
        self,
        loaded_tables,
        join_spec,
        delete_table,
        **kwargs):
        join_spec.join_name = f"{join_spec.join_name}/deleted/{delete_table}"
        join_spec.load_table_prefix = join_spec.load_deleted_table_prefix
        super().__init__(loaded_tables, join_spec, **kwargs)

    def _init_sampler(self):
        self.sampler = FactorizedSampler(self.tables, self.join_spec,
                                         self.sample_batch_size, self.rng,
                                         self.disambiguate_column_names,
                                         self.add_full_join_indicators,
                                         self.add_full_join_fanouts)

    def _run_sampler(self):
        return self.sampler.run()