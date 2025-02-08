from ar import sql


if __name__ == '__main__':
    queries = sql.JobToQuery('queries/job-light.csv', use_alias_keys=False)