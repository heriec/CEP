import pandas as pd
from ar import datasets
from utils.config import load_config

if __name__ == '__main__':
    config = load_config('job-light')
    join_keys = config['join_keys']
    print(join_keys)
    join_key_left = 'movie_id'
    for i, table in enumerate(join_keys):
        if i == 0:
            # join_key_left = config['join_keys'][table][0]
            join_key_left
            table_left = datasets.LoadImdb(table).data
            table_left = table_left.groupby(join_keys[table][0]).size().reset_index(
                name='left_count').rename(columns={join_keys[table][0]: 'id'})
        else:
            join_key_right = f'{join_keys[table][0]}_{i}'
            table_right = datasets.LoadImdb(table).data
            table_right = table_right.groupby(join_keys[table][0]).size().reset_index(
                name='right_count').rename(columns={join_keys[table][0]: join_key_right})
            table_left = pd.merge(table_left, table_right, how='outer',
                                  left_on='id', right_on=join_key_right)
            table_left['left_count'] = table_left['left_count'].fillna(1) * table_left['right_count'].fillna(1)
            table_left['id'] = table_left['id'].combine_first(table_left[join_key_right])

            table_left = table_left[['id', 'left_count']]
            print(table_left.info())
    table_left.to_csv('true_card.csv', index=False)