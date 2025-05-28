from ar.sampler.factorized_sampler import FactorizedSamplerIterDataset

"""
对unlearning适配remain和deleted的数据集
"""


class RemainFactorizedSamplerIterDataset(FactorizedSamplerIterDataset):

    def __init__(
            self,
            loaded_tables,
            join_spec,
            **kwargs):
        join_spec.join_name = join_spec.join_name + '/remain'
        join_spec.load_table_prefix = join_spec.load_remain_table_prefix
        super().__init__(loaded_tables, join_spec, **kwargs)
