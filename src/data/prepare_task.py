"""Create the weekly commodity-sales task and its chronological RelBench splits.

Run after prepare_data.py: uv run python src/data/prepare_task.py
"""
from pathlib import Path
import argparse
import math
import re

import numpy as np
import pandas as pd
import yaml

from prepare_data import OUT_DIR, SCHEMA

TASK_NAME = 'commodity-sales'
TIME_COL = 'prediction_timestamp'
TARGET = 'total_unit_sales'
ENTITY = 'commodity_id'
HORIZON = pd.Timedelta(days=7)
MIN_TOTAL = 10_000
MIN_EVAL = 1_000
# Explicit exclusion policy: inspect the printed labels against the original CSV.
EXCLUDE_EXACT = {'NO COMMODITY DESCRIPTION'}
EXCLUDE_PREFIX = r'^(FUEL|GASOLINE|COUPON|MISC)([ /.-]|$)'


def excluded(name):
    name = str(name).strip().upper()
    return name in EXCLUDE_EXACT or bool(re.search(EXCLUDE_PREFIX, name))


def full_weeks(metadata):
    """Use only anchors with four complete prior weeks and a complete target week."""
    first = metadata['first_observed_day']
    last = metadata['last_observed_day']
    start = metadata['week_1_start_day']
    origin = pd.Timestamp(metadata['origin'])
    week1 = origin + pd.Timedelta(days=start - 1)
    first_complete = math.ceil((first - start) / 7)
    end_exclusive = (last + 1 - start) // 7
    # Include the four warm-up weeks for the rolling eligibility condition.
    weeks = pd.DatetimeIndex([week1 + i * HORIZON for i in range(first_complete, end_exclusive)])
    if len(weeks) <= 4:
        raise ValueError('Not enough complete observed weeks')
    return week1, weeks


def create_targets(transactions, products, commodities, metadata):
    """Return one row per eligible (commodity, prediction week), plus all anchors."""
    week1, weeks = full_weeks(metadata)
    excluded_ids = commodities.loc[commodities.commodity_name.map(excluded), ENTITY]
    print('Excluded commodities:', commodities.loc[commodities[ENTITY].isin(excluded_ids), 'commodity_name'].tolist())
    valid_ids = commodities.loc[~commodities[ENTITY].isin(excluded_ids), ENTITY].to_numpy(dtype=np.int64)
    # Products with unresolved FKs cannot contribute to a commodity label.
    mapped = transactions.merge(products[['product_id', ENTITY]], on='product_id', how='left', validate='many_to_one')
    missing = int(mapped[ENTITY].isna().sum())
    if missing:
        print(f'WARNING: {missing:,} transaction lines have no identifiable commodity; excluded from labels.')
    mapped = mapped.loc[mapped[ENTITY].isin(valid_ids), [ENTITY, 'timestamp', 'quantity']].copy()
    mapped[ENTITY] = mapped[ENTITY].astype('int64')
    mapped[TIME_COL] = week1 + ((mapped.timestamp - week1) // HORIZON) * HORIZON
    # Eligibility means at least one actual positive-quantity sale, not net sales > 0.
    mapped['has_sale'] = mapped.quantity.gt(0)
    grouped = mapped.groupby([TIME_COL, ENTITY], observed=True).agg(
        total_unit_sales=('quantity', 'sum'), has_sale=('has_sale', 'any'))
    grid = pd.MultiIndex.from_product([weeks, valid_ids], names=[TIME_COL, ENTITY])
    grouped = grouped.reindex(grid)
    quantities = grouped[TARGET].fillna(0).unstack(ENTITY)
    sales = grouped['has_sale'].eq(True).unstack(ENTITY).astype('int8')
    # Shift FIRST: week w may use sales of w-4,...,w-1, never w itself.
    eligible = sales.shift(1).rolling(4, min_periods=4).sum().gt(0)
    mask = eligible.to_numpy()
    rows, cols = np.nonzero(mask)
    targets = pd.DataFrame({TIME_COL: weeks[rows], ENTITY: quantities.columns.to_numpy(dtype=np.int64)[cols],
                            TARGET: quantities.to_numpy()[rows, cols]})
    targets[TARGET] = targets[TARGET].astype('float64')
    targets = targets.sort_values([TIME_COL, ENTITY]).reset_index(drop=True)
    if targets.duplicated([TIME_COL, ENTITY]).any() or targets[TARGET].isna().any():
        raise ValueError('Invalid target table')
    return targets, weeks[4:]


def split_targets(targets, weeks, eval_fraction=0.15, eval_weeks=None):
    """Use equal contiguous validation/test windows; no overlapping label horizons."""
    if not 0 < eval_fraction < .5:
        raise ValueError('eval_fraction must be between 0 and 0.5')
    if eval_weeks is not None and eval_weeks < 1:
        raise ValueError('eval_weeks must be positive')
    if len(targets) < MIN_TOTAL:
        raise ValueError(f'Task has {len(targets):,} rows, fewer than {MIN_TOTAL:,}')
    initial = eval_weeks if eval_weeks is not None else max(4, math.ceil(len(weeks)*eval_fraction))
    candidates = [initial] if eval_weeks is not None else range(initial, (len(weeks)-3)//2 + 1)
    for n in candidates:
        if len(weeks)-2*n < 3:
            break
        val_start, test_start = weeks[-2*n], weeks[-n]
        splits = {'train': targets.loc[targets[TIME_COL] < val_start].copy(),
                  'val': targets.loc[targets[TIME_COL].ge(val_start) & targets[TIME_COL].lt(test_start)].copy(),
                  'test': targets.loc[targets[TIME_COL].ge(test_start)].copy()}
        if len(splits['train']) == 0 or min(len(splits['val']),len(splits['test'])) < MIN_EVAL:
            continue
        for a,b in [('train','val'),('val','test')]:
            if splits[a][TIME_COL].max() + HORIZON > splits[b][TIME_COL].min():
                raise ValueError('Label windows overlap across splits')
        return splits, val_start, test_start, n
    raise ValueError('Cannot meet minimum validation/test sizes with the requested split')


# RelBench forecast provenance: same eligibility, exclusion and label as above.
# Only the timestamp relation is supplied by the RelBench query runner.
SQL = r"""
WITH sales AS (
    SELECT p.commodity_id, x.timestamp AS event_time, x.quantity
    FROM "transaction" x
    JOIN product p ON x.product_id = p.product_id
    JOIN commodity c ON p.commodity_id = c.commodity_id
    WHERE UPPER(TRIM(c.commodity_name)) <> 'NO COMMODITY DESCRIPTION'
      AND NOT regexp_matches(UPPER(TRIM(c.commodity_name)), '^(FUEL|GASOLINE|COUPON|MISC)([ /.-]|$)')
), eligible AS (
    SELECT DISTINCT t.timestamp, s.commodity_id
    FROM timestamps t JOIN sales s
      ON s.event_time >= t.timestamp - INTERVAL '28 days'
     AND s.event_time < t.timestamp
     AND s.quantity > 0
)
SELECT e.timestamp AS prediction_timestamp, e.commodity_id,
       CAST(COALESCE(SUM(s.quantity), 0) AS DOUBLE) AS total_unit_sales
FROM eligible e LEFT JOIN sales s
  ON e.commodity_id = s.commodity_id
 AND s.event_time >= e.timestamp
 AND s.event_time < e.timestamp + INTERVAL '{timedelta}'
GROUP BY e.timestamp, e.commodity_id
ORDER BY prediction_timestamp, commodity_id
""".strip()


def build(out, eval_fraction, eval_weeks):
    db = out / 'db'
    metadata = yaml.safe_load((out/'preparation_metadata.yaml').read_text(encoding='utf-8'))
    for name in SCHEMA:
        if not (db/f'{name}.parquet').is_file():
            raise FileNotFoundError(db/f'{name}.parquet')
    commodities = pd.read_parquet(db/'commodity.parquet', columns=[ENTITY,'commodity_name'])
    products = pd.read_parquet(db/'product.parquet', columns=['product_id',ENTITY])
    transactions = pd.read_parquet(db/'transaction.parquet', columns=['product_id','timestamp','quantity'])
    targets,weeks = create_targets(transactions,products,commodities,metadata)
    splits,val_start,test_start,n = split_targets(targets,weeks,eval_fraction,eval_weeks)
    task_dir = out/'tasks'/TASK_NAME
    task_dir.mkdir(parents=True,exist_ok=True)
    for split,df in splits.items():
        df.to_parquet(task_dir/f'{split}.parquet',index=False,compression='zstd')
        print(f'{split:5s}: {len(df):>7,} rows | {df[TIME_COL].nunique()} weeks | '
              f'{df[TIME_COL].min().date()} to {df[TIME_COL].max().date()}')
    print('Total target rows:',len(targets))
    print('Train target std (population):',splits['train'][TARGET].std(ddof=0))
    # Save both manifests after the task is ready; task labels never enter db/.
    manifest = {'name':'rel-dunnhumby','manifest_version':1,
                'description':'Dunnhumby Complete Journey; normalized retail events and entities.',
                'val_timestamp':val_start.isoformat(sep=' '),'test_timestamp':test_start.isoformat(sep=' '),
                'tables':{name:{'pkey':pk,'time_col':time,'fkeys':fks} for name,(pk,time,fks) in SCHEMA.items()}}
    task_manifest = {'name':TASK_NAME,'manifest_version':1,'kind':'forecast','task_type':'regression',
                     'description':'Predict next-week unit sales across products and stores, for commodities with a positive-quantity sale in the previous four weeks. Fuel and coupon/misc categories excluded.',
                     'entity_table':'commodity','entity_col':ENTITY,'target_col':TARGET,'time_col':TIME_COL,
                     'timedelta':'7 days','num_eval_timestamps':n,'sql':SQL}
    for path,content in [(task_dir/'manifest.yaml',task_manifest),(out/'manifest.yaml',manifest)]:
        path.write_text(yaml.safe_dump(content,sort_keys=False,allow_unicode=True),encoding='utf-8')
    print('Dataset ready for load_example.py. Real text enrichment is required before final submission.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT_DIR)
    parser.add_argument('--eval-fraction',type=float,default=.15,help='Fraction of complete weeks for EACH evaluation split')
    parser.add_argument('--eval-weeks',type=int,default=None,help='Override with an exact number of weeks per validation/test split')
    args=parser.parse_args()
    build(args.output_dir,args.eval_fraction,args.eval_weeks)
