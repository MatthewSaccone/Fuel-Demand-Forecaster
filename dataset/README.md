# Dataset inventory and provenance

## New weekly U.S. experiment

For reproduction use the frozen raw and processed files supplied by the group. Only for a new, separately documented experiment, run `python -m fuel_forecaster.data` from the repository root. The downloader uses official EIA historical XLS workbooks (no API key), writes each workbook and a normalized two-column CSV to `raw/`, and creates a source manifest with units, dates and SHA-256 checksums. The processed dataset and metadata are stored in `processed/`. Run with `--offline` to rebuild from the saved CSVs.

| Series | Description | Unit | EIA history |
|---|---|---|---|
| WGFUPUS2 | Finished motor gasoline product supplied (target, consumption proxy) | Thousand barrels/day | [History](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=WGFUPUS2) |
| EMM_EPMR_PTE_NUS_DPG | U.S. regular all-formulations retail gasoline price | USD/gallon | [History](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=EMM_EPMR_PTE_NUS_DPG) |
| RWTC | Cushing, OK WTI spot price, weekly | USD/barrel | [History](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=RWTC) |
| WGTSTUS1 | U.S. ending stocks of total gasoline | Thousand barrels | [History](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=WGTSTUS1) |

Default raw period: 1991-02-08 to 2025-12-26. A 52-week warm-up supports annual lag features. With complete observations, the expected modeling period is 1992-02-07 to 2025-12-26 (1,769 weeks; actual count is printed by the pipeline). Dates are Friday week-ending labels, not release dates. Monday retail prices map to the Friday of the same week. All observed features are delayed two or more weeks relative to the target; target-week calendar features are deterministic. Weekly demand is an estimate of gasoline leaving the primary supply system, not direct retail sales or total energy demand.

The clean snapshot includes the real EIA workbooks and normalized CSVs, including the extra weeks through November 27, 2026, and the frozen 1,769-row processed dataset. Do not refresh the source data when reproducing final results. Tests use generated fixtures only and do not create research results. The current historical vintage may include revisions; the lag convention is not a full reconstruction of historical publication timing. Holiday counts use observed U.S. federal holidays (not a complete travel-holiday calendar).

## Legacy datasets

`legacy/` contains the original workbook and its nine CSV exports unchanged. They are retained for reference and historical experiments; no Canadian or global observations are merged into the U.S. target series. The Ontario price demonstration is separate and is not a demand result.
