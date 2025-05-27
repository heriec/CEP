from ar import datasets, join_utils, sql
from ar.sampler.factorized_sampler import FactorizedSamplerIterDataset
from utils.config import load_dataset_config, load_model_config


def get_join_table_min_max(join_spec=None, ds=None):
    if ds is None:
        print("FactorizedSamplerIterDataset is None")
        join_clauses = join_spec.join_clauses
        join_dict = sql._get_join_dict(join_clauses, None, True)
        print(join_clauses)
        print(join_dict)
        tables = join_spec.join_tables

        true_tables_path = {}
        for i in range(len(join_spec.join_tables)):
            true_tables_path[join_spec.join_tables[i]] = join_spec.load_remain_table_prefix[i] + '.csv'
        tables_dict = {}
        loaded_tables = []
        for t in tables:
            table = datasets.TryLoad(t, true_tables_path[t], use_cols=None, type_casts={}, escapechar='\\')
            loaded_tables.append(table)
            tables_dict[t] = table.data
        ds = FactorizedSamplerIterDataset(loaded_tables,
                                          join_spec,
                                          sample_batch_size=2048,
                                          disambiguate_column_names=False,
                                          add_full_join_indicators=False,
                                          add_full_join_fanouts=False)

    sampler = ds.sampler
    table_min_max = {}
    for table in sampler.sampling_tables_ordering:
        jct_actor = sampler.jct_actors[table]
        df = tables_dict[table]
        print(jct_actor.jct.columns)
        table_join_key = jct_actor.table_join_key
        # print(jct_actor.parent_join_key)
        filtered_jct = jct_actor.jct[table_join_key][jct_actor.jct[table_join_key] != -1]
        print(df[df[table_join_key].isin(filtered_jct)].max())
        table_min_max[table] = {
            'min': df[df[table_join_key].isin(filtered_jct)].min(),
            'max': df[df[table_join_key].isin(filtered_jct)].max()
        }
    return table_min_max


if __name__ == "__main__":
    config = load_dataset_config('job-light')
    join_spec = join_utils.get_join_spec({
        **config,
        **load_model_config('face')
    })
    get_join_table_min_max(join_spec)
