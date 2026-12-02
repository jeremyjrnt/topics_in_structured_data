"""Prepare the Dunnhumby relational dataset and commodity-sales task.

Required homework CLI (run from project root):
    python src/data/prepare_data.py --raw_dir data/raw_data --out_dir data/processed_data

By default, build all 13 relational tables, the task splits and both manifests.
Use --db-only for intermediate inspection without preparing the task.
Keep prepare_task.py next to this file.
Optional genuine descriptions are read from raw_dir/../external/.
"""
from pathlib import Path
import argparse
import tempfile
import warnings

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / 'data' / 'raw_data'
OUT_DIR = ROOT / 'data' / 'processed_data'
# Day 1 is mapped to this artificial date, not an actual shopping date.
ORIGIN = pd.Timestamp('2000-01-03')
SCHEMA = {
    'commodity': ('commodity_id', None, {}),
    'subcommodity': ('subcommodity_id', None, {'commodity_id': 'commodity'}),
    'product': ('product_id', None, {'commodity_id': 'commodity', 'subcommodity_id': 'subcommodity'}),
    'household': ('household_id', None, {}),
    'store': ('store_id', None, {}),
    'basket': ('basket_id', 'timestamp', {'household_id': 'household', 'store_id': 'store'}),
    'transaction': ('transaction_id', 'timestamp', {'basket_id': 'basket', 'product_id': 'product'}),
    'promotion': ('promotion_id', 'available_at', {'product_id': 'product', 'store_id': 'store'}),
    'campaign': ('campaign_id', 'start_date', {}),
    'campaign_assignment': ('assignment_id', 'start_date', {'household_id': 'household', 'campaign_id': 'campaign'}),
    'coupon': ('coupon_id', 'start_date', {'campaign_id': 'campaign'}),
    'coupon_product': ('coupon_product_id', 'start_date', {'coupon_id': 'coupon', 'product_id': 'product'}),
    'coupon_redemption': ('redemption_id', 'redemption_date', {'household_id': 'household', 'coupon_id': 'coupon'}),
}


def read_csv(raw, name, **kwargs):
    return pd.read_csv(raw / f'{name}.csv', **kwargs)


def day_date(day):
    day = pd.to_numeric(day, errors='raise')
    if day.isna().any() or (day % 1 != 0).any():
        raise ValueError('Invalid day index')
    return ORIGIN + pd.to_timedelta(day - 1, unit='D')


def infer_week_start(tx):
    """Infer day index of the first day of week 1 from DAY/WEEK_NO."""
    offset = tx['DAY'] - 7 * (tx['WEEK_NO'] - 1)
    lower, upper = int(offset.max() - 6), int(offset.min())
    if lower != upper:
        raise ValueError(f'Cannot infer a unique week calendar: [{lower}, {upper}]')
    return lower


def assert_unique(df, cols, name):
    if df[cols].isna().any().any() or df.duplicated(cols).any():
        raise ValueError(f'{name}: null or duplicate natural key {cols}')


def assign_pk(df, name, natural_key=None):
    """Sort by availability time first, then assign row-index primary keys."""
    pk, time, _ = SCHEMA[name]
    if natural_key:
        assert_unique(df, natural_key, name)
    order = ([time] if time else []) + [c for c in (natural_key or []) if c != time]
    if order:
        df = df.sort_values(order, kind='stable')
    df = df.reset_index(drop=True)
    df.insert(0, pk, np.arange(len(df), dtype=np.int64))
    return df


def lookup(series, mapping, label, strict=True):
    result = series.map(mapping).astype('Int64')
    missing = int(result.isna().sum())
    if missing:
        msg = f'{label}: {missing:,} unresolved foreign keys'
        if strict:
            raise ValueError(msg)
        warnings.warn(msg + '; retained as null (not silently dropped)')
    return result


def index_map(df, source, pk):
    return df.set_index(source)[pk]


def save_table(df, name, db, counts):
    pk, time, fkeys = SCHEMA[name]
    if not np.array_equal(df[pk].to_numpy(), np.arange(len(df))):
        raise ValueError(f'{name}: invalid primary key ordering')
    if time and (df[time].isna().any() or not df[time].is_monotonic_increasing):
        raise ValueError(f'{name}: invalid time ordering')
    for fk, parent in fkeys.items():
        valid = df[fk].dropna()
        if ((valid < 0) | (valid >= counts[parent])).any():
            raise ValueError(f'{name}.{fk}: out-of-range foreign key')
    df.to_parquet(db / f'{name}.parquet', index=False, compression='zstd')
    counts[name] = len(df)
    print(f'{name:22s} {len(df):>12,}', flush=True)


def clean_text(series):
    return series.astype('string').str.strip().replace('', pd.NA)


def add_descriptions(table, name, external_dir, keys):
    """Optional genuine descriptions keyed by original labels, not row IDs."""
    table = table.copy()
    path = external_dir / f'{name}_descriptions.csv'
    table['description'] = pd.Series(pd.NA, index=table.index, dtype='string')
    table['description_source'] = pd.Series(pd.NA, index=table.index, dtype='string')
    if path.is_file():
        extra = pd.read_csv(path, dtype='string')
        required = keys + ['description', 'source_url']
        if not set(required).issubset(extra.columns):
            raise ValueError(f'{path}: expected columns {required}')
        extra = extra[required].copy()
        for col in required:
            extra[col] = clean_text(extra[col])
        assert_unique(extra, keys, str(path))
        if extra[['description', 'source_url']].isna().any().any():
            raise ValueError(f'{path}: missing description or source URL')
        if not extra.source_url.str.match(r'^https?://[^\s]+$').all():
            raise ValueError(f'{path}: invalid source URL')
        # Merge on the original labels: same subcommodity name may have different parents.
        table = table.drop(columns=['description', 'description_source']).merge(
            extra.rename(columns={'source_url': 'description_source'}),
            on=keys, how='left', validate='one_to_one', sort=False)
    covered = int(table.description.notna().sum())
    print(f'{name} text coverage: {covered:,}/{len(table):,}', flush=True)
    if covered < len(table):
        print(f'NOTE: {name} genuine text enrichment is incomplete.', flush=True)
    return table


def build_catalog(raw_product, external_dir):
    """Build the three catalog tables, using parent-scoped subcommodity labels."""
    raw_product = raw_product.copy()
    for col in ['DEPARTMENT', 'BRAND', 'COMMODITY_DESC', 'SUB_COMMODITY_DESC', 'CURR_SIZE_OF_PRODUCT']:
        raw_product[col] = clean_text(raw_product[col])
    raw_product['COMMODITY_DESC'] = raw_product['COMMODITY_DESC'].fillna('NO COMMODITY DESCRIPTION')
    raw_product['SUB_COMMODITY_DESC'] = raw_product['SUB_COMMODITY_DESC'].fillna('NO SUBCOMMODITY DESCRIPTION')
    commodity = assign_pk(pd.DataFrame({'commodity_name': raw_product.COMMODITY_DESC.unique()}),
                          'commodity', ['commodity_name'])
    commodity = add_descriptions(commodity, 'commodity', external_dir, ['commodity_name'])
    product = raw_product.rename(columns={'PRODUCT_ID': 'source_product_id', 'MANUFACTURER': 'manufacturer',
        'DEPARTMENT': 'department', 'BRAND': 'brand_type', 'COMMODITY_DESC': 'commodity_name',
        'SUB_COMMODITY_DESC': 'subcommodity_name', 'CURR_SIZE_OF_PRODUCT': 'package_size'})
    product['commodity_id'] = lookup(product.commodity_name,
        index_map(commodity, 'commodity_name', 'commodity_id'), 'product.commodity')
    subcommodity = product[['commodity_id', 'commodity_name', 'subcommodity_name']].drop_duplicates()
    subcommodity = assign_pk(subcommodity, 'subcommodity', ['commodity_id', 'subcommodity_name'])
    subcommodity = add_descriptions(subcommodity, 'subcommodity', external_dir,
                                    ['commodity_name', 'subcommodity_name'])
    subcommodity = subcommodity.drop(columns='commodity_name')
    product = product.merge(subcommodity[['commodity_id', 'subcommodity_name', 'subcommodity_id']],
        on=['commodity_id', 'subcommodity_name'], how='left', validate='many_to_one', sort=False)
    if product.subcommodity_id.isna().any():
        raise ValueError('Missing product.subcommodity FK')
    product['subcommodity_id'] = product.subcommodity_id.astype('int64')
    # The direct FK must always match the parent of the subcommodity.
    parent = product.subcommodity_id.map(subcommodity.set_index('subcommodity_id').commodity_id)
    if not parent.eq(product.commodity_id).all():
        raise ValueError('Inconsistent product commodity/subcommodity foreign keys')
    product = assign_pk(product, 'product', ['source_product_id'])
    product_map = index_map(product, 'source_product_id', 'product_id')
    product = product.drop(columns=['source_product_id', 'commodity_name', 'subcommodity_name'])
    # Explicit column order for readability.
    product = product[['product_id', 'commodity_id', 'subcommodity_id', 'manufacturer',
                       'department', 'brand_type', 'package_size']]
    return commodity, subcommodity, product, product_map


def build(raw, out, memory_limit):
    import duckdb  # external-memory processing for the largest CSV

    files = ['product', 'transaction_data', 'hh_demographic', 'campaign_desc',
             'campaign_table', 'coupon', 'coupon_redempt', 'causal_data']
    for name in files:
        if not (raw / f'{name}.csv').is_file():
            raise FileNotFoundError(raw / f'{name}.csv')
    out.mkdir(parents=True, exist_ok=True)
    db = out / 'db'
    db.mkdir(exist_ok=True)
    # A previous task may reference different row IDs; do not leave a stale manifest.
    (out / 'manifest.yaml').unlink(missing_ok=True)
    (out / 'preparation_metadata.yaml').unlink(missing_ok=True)
    counts = {}

    # 1. Product hierarchy. Keep a direct commodity FK as a consistent shortcut.
    raw_product = read_csv(raw, 'product', dtype={'PRODUCT_ID': 'int64', 'MANUFACTURER': 'string'})
    commodity, subcommodity, product, product_map = build_catalog(raw_product, raw.parent / 'external')
    save_table(commodity, 'commodity', db, counts)
    save_table(subcommodity, 'subcommodity', db, counts)
    save_table(product, 'product', db, counts)
    del raw_product, commodity, subcommodity, product

    # 2. Source event tables; read the large promotion file only through DuckDB.
    tx = read_csv(raw, 'transaction_data')
    assignments = read_csv(raw, 'campaign_table')
    redemption = read_csv(raw, 'coupon_redempt', dtype={'COUPON_UPC':'string'})
    demo = read_csv(raw, 'hh_demographic', dtype={c:'string' for c in ['AGE_DESC','MARITAL_STATUS_CODE','INCOME_DESC','HOMEOWNER_DESC','HH_COMP_DESC','HOUSEHOLD_SIZE_DESC','KID_CATEGORY_DESC']})
    day1 = infer_week_start(tx)
    first_day, last_day = int(tx.DAY.min()), int(tx.DAY.max())
    # All household IDs, including those without demographics.
    household = pd.DataFrame({'source_household_id': pd.concat([tx.household_key, assignments.household_key, redemption.household_key, demo.household_key]).drop_duplicates()})
    demo = demo.rename(columns={'household_key':'source_household_id','AGE_DESC':'age_group',
        'MARITAL_STATUS_CODE':'marital_status','INCOME_DESC':'income_group','HOMEOWNER_DESC':'homeownership',
        'HH_COMP_DESC':'household_composition','HOUSEHOLD_SIZE_DESC':'household_size','KID_CATEGORY_DESC':'kid_category'})
    assert_unique(demo,['source_household_id'],'demographics')
    household = assign_pk(household.merge(demo, how='left', on='source_household_id', validate='one_to_one'), 'household',['source_household_id'])
    household_map = index_map(household,'source_household_id','household_id')
    save_table(household.drop(columns='source_household_id'),'household',db,counts)

    with tempfile.TemporaryDirectory(prefix='dunnhumby-', dir=out.parent) as tmp:
        con = duckdb.connect()
        try:
            con.execute('SET memory_limit = ' + sql_string(memory_limit))
            con.execute('SET temp_directory = ' + sql_string(tmp))
            con.execute('SET preserve_insertion_order = false')
            con.execute("CREATE VIEW causal AS SELECT * FROM read_csv(" + sql_string(raw/'causal_data.csv') + ", header=true, all_varchar=true)")
            causal_stores = con.execute('SELECT DISTINCT CAST(STORE_ID AS BIGINT) AS source_store_id FROM causal').df()
            store = pd.DataFrame({'source_store_id': pd.concat([tx.STORE_ID,causal_stores.source_store_id]).drop_duplicates()})
            store = assign_pk(store,'store',['source_store_id'])
            store_map = index_map(store,'source_store_id','store_id')
            save_table(store.drop(columns='source_store_id'),'store',db,counts)

            # 3. Campaigns and coupon relationships.
            campaign = read_csv(raw,'campaign_desc').rename(columns={'CAMPAIGN':'source_campaign_id','DESCRIPTION':'campaign_type'})
            campaign['start_date'] = day_date(campaign.pop('START_DAY'))
            campaign['end_date'] = day_date(campaign.pop('END_DAY'))
            if (campaign.end_date < campaign.start_date).any():
                raise ValueError('Campaign ends before it starts')
            campaign = assign_pk(campaign,'campaign',['source_campaign_id'])
            campaign_map = index_map(campaign,'source_campaign_id','campaign_id')
            starts = campaign.set_index('campaign_id').start_date
            save_table(campaign.drop(columns='source_campaign_id'),'campaign',db,counts)
            assignment = pd.DataFrame({'household_id': lookup(assignments.household_key,household_map,'assignment.household'),
                'campaign_id': lookup(assignments.CAMPAIGN,campaign_map,'assignment.campaign')})
            types = assignment.campaign_id.map(campaign.set_index('campaign_id').campaign_type)
            if not types.eq(assignments.DESCRIPTION).all():
                raise ValueError('Campaign descriptions disagree between tables')
            assignment['start_date'] = assignment.campaign_id.map(starts)
            assignment = assign_pk(assignment.drop_duplicates(),'campaign_assignment',['household_id','campaign_id'])
            save_table(assignment,'campaign_assignment',db,counts)

            raw_coupon = read_csv(raw,'coupon',dtype={'COUPON_UPC':'string'})
            raw_coupon['campaign_id'] = lookup(raw_coupon.CAMPAIGN,campaign_map,'coupon.campaign')
            coupon = raw_coupon[['COUPON_UPC','campaign_id']].drop_duplicates().rename(columns={'COUPON_UPC':'coupon_upc'})
            coupon['start_date'] = coupon.campaign_id.map(starts)
            coupon = assign_pk(coupon,'coupon',['campaign_id','coupon_upc'])
            save_table(coupon,'coupon',db,counts)
            coupon_lookup = coupon[['coupon_upc','campaign_id','coupon_id']]
            cp = raw_coupon.rename(columns={'COUPON_UPC':'coupon_upc'}).merge(coupon_lookup, on=['coupon_upc','campaign_id'],validate='many_to_one')
            cp['product_id'] = lookup(cp.PRODUCT_ID,product_map,'coupon_product.product',strict=False)
            cp['start_date'] = cp.campaign_id.map(starts)
            cp = cp.drop_duplicates(['coupon_id','PRODUCT_ID'])
            cp = assign_pk(cp[['coupon_id','product_id','start_date']],'coupon_product')
            save_table(cp,'coupon_product',db,counts)
            redemption['campaign_id'] = lookup(redemption.CAMPAIGN,campaign_map,'redemption.campaign')
            redemption = redemption.rename(columns={'COUPON_UPC':'coupon_upc'}).merge(coupon_lookup,how='left',on=['coupon_upc','campaign_id'],validate='many_to_one')
            if redemption.coupon_id.isna().any():
                warnings.warn(f'{redemption.coupon_id.isna().sum()} redemptions have no matching coupon; kept as null FK')
            cr = pd.DataFrame({'household_id':lookup(redemption.household_key,household_map,'redemption.household'),
                 'coupon_id':redemption.coupon_id.astype('Int64'),
                 # Time of day is unknown. Mark observed at end of the day.
                 'redemption_date':day_date(redemption.DAY)+pd.Timedelta(days=1)-pd.Timedelta(seconds=1)})
            cr = assign_pk(cr,'coupon_redemption')
            save_table(cr,'coupon_redemption',db,counts)

            # 4. Basket and transaction lines. Keep every observed line.
            hours, minutes = tx.TRANS_TIME // 100, tx.TRANS_TIME % 100
            if not (hours.between(0,23) & minutes.between(0,59)).all():
                raise ValueError('Invalid HHMM value in TRANS_TIME')
            # End of recorded minute: midnight sales cannot leak at the week boundary
            # even in a model that permits events with time <= prediction timestamp.
            tx['timestamp'] = day_date(tx.DAY) + pd.to_timedelta(hours*60+minutes,unit='min') + pd.Timedelta(seconds=59)
            basket = tx[['BASKET_ID','household_key','STORE_ID','timestamp']].drop_duplicates().rename(columns={'BASKET_ID':'source_basket_id'})
            assert_unique(basket,['source_basket_id'],'basket functional dependency')
            basket['household_id'] = lookup(basket.pop('household_key'),household_map,'basket.household')
            basket['store_id'] = lookup(basket.pop('STORE_ID'),store_map,'basket.store')
            basket = assign_pk(basket,'basket',['source_basket_id'])
            basket_map = index_map(basket,'source_basket_id','basket_id')
            save_table(basket.drop(columns='source_basket_id'),'basket',db,counts)
            lines = tx[['timestamp','QUANTITY','SALES_VALUE','RETAIL_DISC','COUPON_DISC','COUPON_MATCH_DISC']].copy()
            lines.columns = [c.lower() for c in lines.columns]
            lines['basket_id'] = lookup(tx.BASKET_ID,basket_map,'transaction.basket')
            lines['product_id'] = lookup(tx.PRODUCT_ID,product_map,'transaction.product',strict=False)
            if lines.quantity.isna().any():
                raise ValueError('Missing transaction quantities')
            lines = assign_pk(lines,'transaction')
            save_table(lines,'transaction',db,counts)
            del tx, lines, basket, basket_map

            # 5. Full product-store-week promotional data, sorted on disk by DuckDB.
            con.register('product_map',product_map.rename('product_id').rename_axis('source_product_id').reset_index())
            con.register('store_map',store_map.rename('store_id').rename_axis('source_store_id').reset_index())
            first_week_date = (ORIGIN + pd.Timedelta(days=day1-1)).strftime('%Y-%m-%d')
            # Retain missing product references as NULL, as permitted by RelBench.
            query = f"""
                WITH promo AS (
                    SELECT p.product_id, s.store_id,
                           CAST(DATE '{first_week_date}' + (CAST(c.WEEK_NO AS INTEGER)-1)*INTERVAL '7 days' AS TIMESTAMP) AS week_start,
                           c.display AS display, c.mailer AS mailer
                    FROM causal c
                    LEFT JOIN product_map p ON CAST(c.PRODUCT_ID AS BIGINT)=p.source_product_id
                    LEFT JOIN store_map s ON CAST(c.STORE_ID AS BIGINT)=s.source_store_id
                ), dated AS (
                    SELECT *, week_start + INTERVAL '7 days' AS available_at FROM promo
                )
                SELECT CAST(row_number() OVER (ORDER BY available_at, product_id, store_id, display, mailer)-1 AS BIGINT) AS promotion_id,
                       product_id, store_id, week_start, available_at, display, mailer
                FROM dated
                ORDER BY promotion_id
            """
            dest = db/'promotion.parquet'
            dest.unlink(missing_ok=True)
            con.execute(f"COPY ({query}) TO {sql_string(dest)} (FORMAT PARQUET, COMPRESSION ZSTD)")
            n, missing_p, missing_s, missing_t = con.execute(f"SELECT count(*), count(*)-count(product_id), count(*)-count(store_id), count(*)-count(available_at) FROM read_parquet({sql_string(dest)})").fetchone()
            if missing_s or missing_t:
                raise ValueError('Promotion contains missing store IDs or weeks')
            if missing_p:
                warnings.warn(f'{missing_p:,} promotion rows have no catalog product; kept as null FK')
            counts['promotion']=n
            print(f'{"promotion":22s} {n:>12,}',flush=True)
        finally:
            con.close()

    metadata = {'origin':str(ORIGIN.date()), 'week_1_start_day':day1,
                'first_observed_day':first_day, 'last_observed_day':last_day,
                'table_rows':counts}
    (out/'preparation_metadata.yaml').write_text(yaml.safe_dump(metadata,sort_keys=False),encoding='utf-8')
    print('Database tables prepared.', flush=True)


def sql_string(path):
    return "'" + str(path).replace("'", "''") + "'"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw_dir', '--raw-dir', dest='raw_dir', type=Path,
                        default=RAW_DIR, help='Directory containing the eight raw CSV files')
    parser.add_argument('--out_dir', '--output-dir', dest='output_dir', type=Path,
                        default=OUT_DIR, help='Output directory for the RelBench dataset')
    parser.add_argument('--memory-limit', default='2GB',
                        help='DuckDB memory target for promotions')
    parser.add_argument('--db-only', action='store_true',
                        help='Build database tables only (intermediate output, not a complete submission)')
    parser.add_argument('--eval-fraction', type=float, default=.15,
                        help='Fraction of complete weeks for EACH validation/test split')
    parser.add_argument('--eval-weeks', type=int, default=None,
                        help='Override the number of weeks in each validation/test split')
    args = parser.parse_args(argv)
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == raw_dir or raw_dir in output_dir.parents:
        parser.error('Output directory must not be the raw directory or inside it')

    # Import before expensive database construction so a missing sibling fails early.
    if not args.db_only:
        from prepare_task import build as build_task

    build(raw_dir, output_dir, args.memory_limit)
    if args.db_only:
        print('Intermediate output only. Run prepare_task.py to generate the task and manifests.')
    else:
        build_task(output_dir, args.eval_fraction, args.eval_weeks)
        print(f'Complete database and task exported to {output_dir}', flush=True)


if __name__ == '__main__':
    main()
