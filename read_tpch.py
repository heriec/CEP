import pandas as pd

def load_tbl(filename, columns):
    df = pd.read_csv(filename, sep='|', header=None, names=columns)
    df = df.iloc[:, :-1]
    return df

customer_cols = ['c_custkey', 'c_name', 'c_address', 'c_nationkey', 'c_phone', 'c_acctbal', 'c_mktsegment', 'c_comment', '']
orders_cols = ['o_orderkey', 'o_custkey', 'o_orderstatus', 'o_totalprice', 'o_orderdate', 'o_orderpriority', 'o_clerk', 'o_shippriority', 'o_comment', '']
lineitem_cols = ['l_orderkey', 'l_partkey', 'l_suppkey', 'l_linenumber', 'l_quantity', 'l_extendedprice', 'l_discount', 'l_tax', 'l_returnflag', 'l_linestatus', 'l_shipdate', 'l_commitdate', 'l_receiptdate', 'l_shipinstruct', 'l_shipmode', 'l_comment', '']
part_cols = ['p_partkey', 'p_name', 'p_mfgr', 'p_brand', 'p_type', 'p_size', 'p_container', 'p_retailprice', 'p_comment', '']

pre_path = 'datasets/tpch/'
customer = load_tbl(f'{pre_path}customer.tbl', customer_cols)
orders = load_tbl(f'{pre_path}orders.tbl', orders_cols)
lineitem = load_tbl(f'{pre_path}lineitem.tbl', lineitem_cols)
part = load_tbl(f'{pre_path}part.tbl', part_cols)

customer_sub = customer[['c_custkey', 'c_nationkey', 'c_mktsegment']]
orders_sub = orders[['o_orderkey', 'o_custkey', 'o_orderpriority']]
lineitem_sub = lineitem[['l_orderkey', 'l_partkey', 'l_returnflag', 'l_linestatus', 'l_shipmode', 'l_quantity']]
part_sub = part[['p_partkey', 'p_brand', 'p_container']]



def inplace_label_encode(df, columns):
    for col in columns:
        labels, uniques = pd.factorize(df[col])
        df[col] = labels
    return df

customer_sub = inplace_label_encode(customer_sub, ['c_mktsegment'])
orders_sub = inplace_label_encode(orders_sub, ['o_orderpriority'])
lineitem_sub = inplace_label_encode(lineitem_sub, ['l_returnflag', 'l_linestatus', 'l_shipmode'])
part_sub = inplace_label_encode(part_sub, ['p_brand', 'p_container'])

customer_sub.to_csv(f'{pre_path}customer.csv', index=False)
orders_sub.to_csv(f'{pre_path}orders.csv', index=False)
lineitem_sub.to_csv(f'{pre_path}lineitem.csv', index=False)
part_sub.to_csv(f'{pre_path}part.csv', index=False)
