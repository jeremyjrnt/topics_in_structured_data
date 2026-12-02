# Homework 1 · Weekly Commodity Sales Forecasting

**Technion · Deep Learning over Structured Data**

This project turns dunnhumby’s *The Complete Journey* retail data into a RelBench forecasting task. It compares a historical mean, an XGBoost model using only commodity and time, and XGBoost models using manual, automatic, and text-derived relational features. The best test result comes from the manual relational features, with an MAE of **23.92 units**. [dunnhumby dataset](https://www.dunnhumby.com/source-files/)

## Forecasting task

At the start of each week $t$, predict the total units sold for each eligible commodity during the next seven days, summed across all its products and stores in the dataset. A commodity is eligible if it has at least one transaction line with positive quantity in `[t - 28 days, t)`. The label sums the recorded quantities in `[t, t + 7 days)`, including any signed adjustments. An eligible commodity with no transactions that week has a label of zero.

The exclusion rules remove `COUPON`, `COUPON/MISC ITEMS`, `FUEL`, `MISC WINE`, `MISC. DAIRY`, and `NO COMMODITY DESCRIPTION` from this task. Each prediction row contains `commodity_id`, `prediction_timestamp`, and `total_unit_sales`. The task includes **27,135 rows across 301 commodities**. [Task generation](src/data/prepare_task.py)

## Relational dataset

The preparation script normalizes eight source CSV files into 13 Parquet tables. Commodity and subcommodity are separate catalog levels. A subcommodity label is keyed within its parent commodity. The product table also carries a direct commodity foreign key, which the script checks against the subcommodity’s parent. The generated `data/processed_data/manifest.yaml` declares the primary keys, foreign keys, availability columns, and split cutoffs. [Data preparation](src/data/prepare_data.py)

| Table                   |       Rows | Manifest time column | Referenced tables               |
| ----------------------- | ---------: | -------------------- | ------------------------------- |
| `commodity`           |        307 | Static               | —                              |
| `subcommodity`        |      3,872 | Static               | `commodity`                   |
| `product`             |     92,353 | Static               | `commodity`, `subcommodity` |
| `household`           |      2,500 | Static               | —                              |
| `store`               |        582 | Static               | —                              |
| `basket`              |    276,484 | `timestamp`        | `household`, `store`        |
| `transaction`         |  2,595,732 | `timestamp`        | `basket`, `product`         |
| `promotion`           | 36,786,524 | `available_at`     | `product`, `store`          |
| `campaign`            |         30 | `start_date`       | —                              |
| `campaign_assignment` |      7,208 | `start_date`       | `household`, `campaign`     |
| `coupon`              |      1,397 | `start_date`       | `campaign`                    |
| `coupon_product`      |    119,384 | `start_date`       | `coupon`, `product`         |
| `coupon_redemption`   |      2,318 | `redemption_date`  | `household`, `coupon`       |

The preparation code validates primary keys, non-null foreign keys, and time ordering. It preserves unresolved references as null where the source lacks a match. It builds the household dimension from all observed household IDs, then left-joins demographic records. This preserves activity for the 1,699 households without a demographic match. The exploration notebook shows the affected households, audits missing values, summarizes table sizes, date ranges and column types, and compares the empirical target distributions across splits. [Exploration notebook](src/hw1/exploration.ipynb)

## Temporal splits and leakage checks

The calendar is reconstructed from the source day and week indices. Day 1 is mapped to `2000-01-03`, so the dates below are dataset-relative. Forecasts begin after four complete history weeks and end with the last complete target week. The default allocation of 15% of forecast weeks per evaluation split rounds up to 15 weeks each. Test takes the last 15 weeks and validation takes the preceding 15.

| Split      |   Rows | Prediction weeks | First prediction | Last prediction | Last label window ends (exclusive) | Median units |
| ---------- | -----: | ---------------: | ---------------- | --------------- | ---------------------------------- | -----------: |
| Train      | 18,621 |               66 | 2000-02-05       | 2001-05-05      | 2001-05-12                         |           41 |
| Validation |  4,237 |               15 | 2001-05-12       | 2001-08-18      | 2001-08-25                         |           47 |
| Test       |  4,277 |               15 | 2001-08-25       | 2001-12-01      | 2001-12-08                         |           49 |

The last train label window ends at the first validation prediction. The last validation label window ends at the first test prediction. These half-open windows are disjoint. Both evaluation splits exceed 1,000 rows, and the task exceeds 10,000 rows.

Historical features use the previous 7, 14, 21, or 28 days. Manual promotion features use completed weeks with `available_at <= t`. The automatic pipelines use the manifest availability columns and exclude events at the cutoff. Manual campaign and coupon features use intervals clipped at the prediction time. PCA and statistical feature selection are fitted on training information, and model settings are selected on validation.

## Models and features

### Historical mean and target-table XGBoost

- **Historical mean.** Predict each commodity’s mean over target weeks whose labels have become available. A week starting at $s$ is available at $t$ if $s + 7\text{ days} \le t$. The global historical mean covers commodities with no completed target weeks of their own. This is a walk-forward baseline, so completed validation and test weeks can inform later predictions. [Baseline 1](src/hw1/baseline_1.ipynb)
- **Target-table XGBoost.** Use categorical `commodity_id` and the prediction time expressed as elapsed weeks. Fit a shallow absolute-error model on train and use validation MAE for early stopping. [Baseline 2](src/hw1/baseline_2.ipynb)

### Manual join–aggregate features

Section 1.1 uses DuckDB to build one feature row per commodity and prediction week. It aggregates sales volumes, assortment, baskets and stores, unique buyers, demographics, prices and discounts, promotions, campaign targeting, and coupon coverage. For example, demographic averages count distinct buyers once, assortment ratios use products observed before the cutoff as their denominator, and weekly sales variability includes observed weeks with zero sales. Known absence is encoded as zero, while undefined rates and unknown values stay missing. The aggregates, commodity ID, and week index yield **292 model inputs**. [Baseline 3, Section 1.1](src/hw1/baseline_3.ipynb)

### Description embeddings

Section 1.2 reuses the saved manual feature table. It joins features derived from two catalog levels on `(commodity_id, prediction_timestamp)` and preserves the original rows and splits.

1. Encode commodity and subcommodity descriptions with Qwen3 Embedding 8B and L2-normalize their 4,096-dimensional vectors. Fit one shared PCA on the 298 commodities present in train and the 3,427 subcommodities with positive sales for those commodities strictly before the last training cutoff. Apply that projection to both catalogs. [Ollama model](https://ollama.com/library/qwen3-embedding:8b-q8_0)
2. Keep the static commodity embedding and add a rolling hybrid embedding for each of the four lookback windows. In the PCA space, the hybrid is $\alpha$ times the commodity vector plus $1-\alpha$ times the subcommodity mean weighted by positive units sold. If the window has no positive sale, use the commodity vector. A representation with $d$ components adds $5d$ columns.
3. Use validation MAE to compare 8, 16, and 32 components and mixing weights of 0, 0.25, 0.5, 0.75, and 1. The reference XGBoost profile tests the full grid. Three additional profiles test the strongest rolling mix per dimension from that grid. They balance column sampling across feature families and vary the loss or remove commodity ID. Each profile has a matched control without embeddings. The notebook reports the unrestricted validation winner and, by default, selects the best model that uses an embedding in at least one split. [Embedding export](src/hw1/description_embeddings.py) · [Baseline 3, Section 1.2](src/hw1/baseline_3.ipynb)

**Text provenance.** The current experiment uses prototype descriptions labeled `OpenAI GPT-6.2` in `description_source` for all 307 commodities and 3,872 subcommodities. The homework requirement for genuine external descriptions with source URLs is still open. The preparation script supports importing those texts and storing their URLs in `description_source`.

### Automatic relational features

- **Custom join–aggregate.** Follow reverse foreign keys up to two joins from `commodity`, yielding paths through `product` to `transaction`, `promotion`, and `coupon_product`. On each path, aggregate event counts and numeric sums, means, minima, and maxima over the four lookback windows. The pipeline generates 92 relational features and retains 69. The training-only filters remove constant or all-missing features and then prune pairs with absolute Pearson correlation of at least 0.95. A 24-configuration XGBoost grid is ranked by validation MAE.
- **Featuretools.** Preaggregate the same raw paths into commodity-week tables in DuckDB, then apply Deep Feature Synthesis with explicit cutoffs and lookback windows. The resulting features describe weekly buckets. For example, summing weekly event counts gives the number of source events, while counting buckets gives the number of observed weeks. The same training-only filters retain 39 DFS features. A fixed XGBoost configuration uses validation early stopping. [Baseline 3, Section 2](src/hw1/baseline_3.ipynb) · [Featuretools time handling](https://docs.featuretools.com/en/stable/getting_started/handling_time.html)

## Evaluation and results

**MAE** is the average absolute forecast error in units sold. **nMAE** divides MAE by the population standard deviation of the training labels, **207.8355 units**. This scale is shared by all splits and models. XGBoost predictions are clipped at zero for reporting. Baseline 2 uses ordinary validation MAE for early stopping. Baseline 3 uses validation MAE after clipping.

| Model                                                   | Inputs |    Validation MAE |  Validation nMAE |          Test MAE |        Test nMAE |
| ------------------------------------------------------- | -----: | ----------------: | ---------------: | ----------------: | ---------------: |
| Historical mean                                         |     — |           22.4867 |           0.1082 |           27.8643 |           0.1341 |
| XGBoost on commodity and time                           |      2 |           21.8068 |           0.1049 |           28.7808 |           0.1385 |
| XGBoost with manual relational features                 |    292 | **19.4043** | **0.0934** | **23.9156** | **0.1151** |
| XGBoost with manual features and description embeddings |    332 |           19.5098 |           0.0939 |           24.1293 |           0.1161 |
| XGBoost with custom automatic features                  |     71 |           19.8783 |           0.0956 |           24.4093 |           0.1174 |
| XGBoost with Featuretools features                      |     41 |           20.1213 |           0.0968 |           24.5969 |           0.1183 |

Manual relational features reduce test MAE by **14.2%** relative to the historical mean. The two-input XGBoost improves validation MAE over the historical mean, while the mean scores better on test. This makes the historical mean a useful benchmark for judging the added value of transaction history and relational joins.

The selected embedding model uses eight components, which explain 31.7% of the variance in the PCA fitting data. It selects a mixing weight of zero, so the four rolling blocks use the sales-weighted subcommodity vectors while the static commodity block remains available. The retained trees use the rolling embeddings in 64 splits. Test MAE is **0.89% higher** than with manual features alone. The `balanced_absolute` profile improves validation MAE from 19.8533 to 19.5298 against its own matched control. Across all profiles, the lowest validation MAE is 19.4043 and belongs to a model whose trees make zero splits on embeddings.

## Reproduce the experiments

### 1. Set up the environment

Install uv and run these commands from the repository root. In VS Code, select `.venv/bin/python` as the notebook kernel. The project pins Python 3.11 in `.python-version` and uses `uv.lock` for dependencies. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv sync --locked
uv run --locked jupyter lab
```

### 2. Prepare the data and check the RelBench loader

Obtain *The Complete Journey* and place the eight input files in `data/raw_data/`. [dunnhumby source files](https://www.dunnhumby.com/source-files/)

```text
campaign_desc.csv     campaign_table.csv    causal_data.csv
coupon.csv            coupon_redempt.csv    hh_demographic.csv
product.csv           transaction_data.csv
```

Run the preparation command when starting from raw files. It writes the relational Parquets under `data/processed_data/db/` and the task Parquets under `data/processed_data/tasks/commodity-sales/`. For an existing processed dataset, run the load check directly. The loader displays the relational schema, split cutoffs, and an example target row. Its default database view is cut at the test boundary, so its event counts differ from the full Parquet counts above.

```bash
uv run --locked python src/data/prepare_data.py --raw_dir data/raw_data --out_dir data/processed_data
uv run --locked python src/data/load_example.py data/processed_data commodity-sales
```

To provide externally sourced descriptions during preparation, supply these CSVs. The script joins on the category names, checks unique keys and URL format, and writes `description` and `description_source` to the catalog tables.

| File                                            | Required columns                                                           |
| ----------------------------------------------- | -------------------------------------------------------------------------- |
| `data/external/commodity_descriptions.csv`    | `commodity_name`, `description`, `source_url`                        |
| `data/external/subcommodity_descriptions.csv` | `commodity_name`, `subcommodity_name`, `description`, `source_url` |

### 3. Run the notebooks

Run the exploration notebook and Baselines 1 and 2 from top to bottom. In Baseline 3, run the shared setup and Section 1.1 to write `manual_features_without_embeddings.parquet` under `data/processed_data/manual_features_data/`. Section 2 and its Featuretools subsection can run from the shared setup and Section 2 cells. Section 1.2 also requires the description export below. [Exploration](src/hw1/exploration.ipynb) · [Baseline 1](src/hw1/baseline_1.ipynb) · [Baseline 2](src/hw1/baseline_2.ipynb) · [Baseline 3](src/hw1/baseline_3.ipynb)

### 4. Export the description vectors for Section 1.2

To reproduce the recorded text experiment, use the matching enriched catalog Parquets and the original `commodity_embeddings.json` and `subcommodity_embeddings.json` snapshots in `data/processed_data/addings/`. The JSON mode uses the saved vectors.

```bash
uv run --locked python src/hw1/description_embeddings.py --source json
```

To generate vectors from the current catalog descriptions, start a local Ollama server and pull the model. Both catalogs must have a description for every entity.

```bash
ollama pull qwen3-embedding:8b-q8_0
uv run --locked python src/hw1/description_embeddings.py --source ollama
```

The exporter writes normalized vectors, PCA coordinates, PCA loadings, the centering mean, and metadata to `data/processed_data/manual_features_data/description_embeddings/`. The PCA export defaults to rank 96. Section 1.2 uses selectable component counts within that rank. Run the shared setup and Section 1.2 after export to generate the cumulative variance plot, the validation results CSV, and `manual_features_with_embeddings.parquet` alongside the original manual feature table.

The Git ignore rules keep the entire `data/` directory local, including raw CSVs, generated manifests and Parquets, and embedding artifacts. The preparation command recreates the manifests and task splits from the raw inputs. [Git ignore rules](.gitignore)
