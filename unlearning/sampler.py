from ar.sampler.factorized_sampler import FactorizedSamplerIterDataset

"""
对unlearning适配remain和deleted的数据集
"""


class RemainFactorizedSamplerIterDataset(FactorizedSamplerIterDataset):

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
            save_samples=None,
            load_samples=None):
        join_spec.join_name = join_spec.join_name + '/remain'
        join_spec.load_table_prefix = join_spec.load_remain_table_prefix
        super().__init__(loaded_tables, join_spec, sample_batch_size, build_indexes, disambiguate_column_names,
                         add_full_join_indicators, add_full_join_fanouts, initialize_sampler, save_samples, load_samples)


class DeletedFactorizedSamplerIterDataset(FactorizedSamplerIterDataset):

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
            save_samples=None,
            load_samples=None):
        join_spec.join_name = join_spec.join_name + '/deleted'
        join_spec.load_table_prefix = join_spec.load_deleted_table_prefix
        super().__init__(loaded_tables, join_spec, sample_batch_size, build_indexes, disambiguate_column_names,
                         add_full_join_indicators, add_full_join_fanouts, initialize_sampler, save_samples, load_samples)
