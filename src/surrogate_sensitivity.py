import os
import sys
import pandas as pd
import numpy as np
import geopandas as gpd
import xarray as xr

import matplotlib.pyplot as plt

import sesame as ssm
from FlowNetwork import FlowNetwork

raw_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'raw/')
output_path = os.path.join(os.path.dirname(os.getcwd()),'data', 'output/')
plot_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'plot/')
netcdf_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'netcdf/')
atlas_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'atlas/')


# Preprocessing Gridded Data

ds_iron = xr.open_dataset(netcdf_path + "L.iron_ore.2000-2022.a.nc")
ds_steel = xr.open_dataset(netcdf_path + "T.steel.2000-2022.a.nc")
ds_gas = xr.open_dataset(output_path + "T.iron_enduse.gas.popw.2000.2016.nc")
ds_eol = xr.open_dataset(output_path + "T.iron_enduse.eol.popw.2000.2016.nc")

ds_grid = ds_iron[["grid_area", "land_frac"]]
ds_iron = ds_iron.sel(time=slice("2000-01-01", "2016-01-01")) * ds_grid["grid_area"] * 1e-6 # g to tonne
ds_iron = ds_iron[["iron_metal"]]

ds_steel = ds_steel.drop_vars(["steel_plants_capacity", "grid_area", "land_frac"])
ds_steel = ds_steel.sel(time=slice("2000-01-01", "2016-01-01")) * ds_grid["grid_area"] * 1e-6 # g to tonne
ds_steel = ds_steel * 0.97 # assuming 97% of Fe content in steel

ds_steel["crude_steel_from_iron_ore"].isel(time=-1).sum().item() * 1e-6

ds_eol = ds_eol[["Scrap_from_eol"]] * ds_grid["grid_area"] * 0.97 * 1e-6 # g to tonne
print(ds_steel["post_consumer_scrap"].isel(time=-1).sum().item())
print(ds_eol["Scrap_from_eol"].isel(time=-1).sum().item())

source_1 = ds_iron["iron_metal"].fillna(0) + ds_steel["pre_consumer_scrap"].fillna(0) + ds_eol["Scrap_from_eol"].fillna(0)
source_1 = source_1.where(source_1 !=0, np.nan)
print(source_1.isel(time=-1).sum().item() * 1e-6)
source_1 = source_1.to_dataset(name="source_1")

sink_1 = ds_steel["crude_steel"].to_dataset(name="sink_1")
source_2 = ds_steel["crude_steel"].to_dataset(name="source_2")
print(sink_1["sink_1"].isel(time=-1).sum().item() * 1e-6)
print(source_2["source_2"].isel(time=-1).sum().item() * 1e-6)


ds_gas = ds_gas[["GAS_total"]] * ds_grid["grid_area"] * 0.97 * 1e-6 # g to tonne
sink_2 = ds_gas["GAS_total"].to_dataset(name="sink_2")
print(sink_2["sink_2"].isel(time=-1).sum().item() * 1e-6)


ds_flow_raw = xr.merge([source_1, sink_1, source_2, sink_2])

attrs_source_1 = {
    'long_name': 'Iron (Fe) outflow to steel plants from extraction and scrap sources',
    'units': 'tonnes Fe per grid'
}

attrs_sink_1 = {
    'long_name': 'Iron (Fe) inflow to steel production from extraction and scrap sources',
    'units': 'tonnes Fe per grid'
}

attrs_source_2 = {
    'long_name': 'Iron (Fe) outflow from steel plants',
    'units': 'tonnes Fe per grid'
}

attrs_sink_2 = {
    'long_name': 'Iron (Fe) inflow to end-use sectors from steel production',
    'units': 'tonnes Fe per grid'
}

ds_flow_raw["source_1"].attrs = attrs_source_1
ds_flow_raw["sink_1"].attrs = attrs_sink_2
ds_flow_raw["source_2"].attrs = attrs_source_2
ds_flow_raw["sink_2"].attrs = attrs_sink_2

ds_flow_raw.to_netcdf(netcdf_path + "L.T.iron_flows.popw.2000.2016.raw.nc")


# =========================================================
# STEP 1 — Compute Z-matrix country totals
# =========================================================

def compute_zmatrix_country_totals(df_bilateral, years, min_flow=1.0, verbose=True):
    """
    Compute country-level output and input totals directly from the raw
    Z-matrix bilateral DataFrame. These replace all CVXPY optimization output.

    Parameters
    ----------
    df_bilateral : pd.DataFrame
        Required columns: exp_ISO3, imp_ISO3, year, tonnes, stage.
        Must include domestic rows (exp_ISO3 == imp_ISO3).
    years : list[int]
    min_flow : float
        Rows with |tonnes| < min_flow are treated as zero.
    verbose : bool

    Returns
    -------
    pd.DataFrame with columns:
        ISO3, year, z_output, z_input, z_domestic,
        z_intl_export, z_intl_import
    """
    df = df_bilateral.copy()
    df = df[df["year"].isin(years)].copy()
    df["tonnes"] = df["tonnes"].fillna(0.0)
    df.loc[df["tonnes"].abs() < min_flow, "tonnes"] = 0.0

    # Row sums: total output per country (includes domestic)
    output = (
        df.groupby(["exp_ISO3", "year"], as_index=False)["tonnes"]
        .sum()
        .rename(columns={"exp_ISO3": "ISO3", "tonnes": "z_output"})
    )

    # Column sums: total input per country (includes domestic)
    input_ = (
        df.groupby(["imp_ISO3", "year"], as_index=False)["tonnes"]
        .sum()
        .rename(columns={"imp_ISO3": "ISO3", "tonnes": "z_input"})
    )

    # Diagonal: domestic flows Z_ii
    domestic = (
        df[df["exp_ISO3"] == df["imp_ISO3"]]
        .groupby(["exp_ISO3", "year"], as_index=False)["tonnes"]
        .sum()
        .rename(columns={"exp_ISO3": "ISO3", "tonnes": "z_domestic"})
    )

    intl = df[df["exp_ISO3"] != df["imp_ISO3"]].copy()

    intl_export = (
        intl.groupby(["exp_ISO3", "year"], as_index=False)["tonnes"]
        .sum()
        .rename(columns={"exp_ISO3": "ISO3", "tonnes": "z_intl_export"})
    )
    intl_import = (
        intl.groupby(["imp_ISO3", "year"], as_index=False)["tonnes"]
        .sum()
        .rename(columns={"imp_ISO3": "ISO3", "tonnes": "z_intl_import"})
    )

    totals = (
        output
        .merge(input_,      on=["ISO3", "year"], how="outer")
        .merge(domestic,    on=["ISO3", "year"], how="outer")
        .merge(intl_export, on=["ISO3", "year"], how="outer")
        .merge(intl_import, on=["ISO3", "year"], how="outer")
        .fillna(0.0)
    )

    # ---- Global balance check (read-only — never modifies data) ----
    if verbose:
        print("\n=== Z-matrix global balance check ===")
        for year in sorted(totals["year"].unique()):
            y = totals[totals["year"] == year]
            total_out = y["z_output"].sum()
            total_in  = y["z_input"].sum()
            gap       = abs(total_out - total_in)
            pct       = gap / max(total_out, 1.0) * 100

            if pct < 0.5:
                status = "\u2713"
            elif pct < 1.0:
                status = "\u26a0 WARNING: gap >0.5% — inspect Z-matrix source data"
            else:
                status = "\u2717 ERROR: gap >1% — do not proceed without fixing source data"

            print(f"  {year}: output={total_out*1e-9:.3f} Gt  "
                  f"input={total_in*1e-9:.3f} Gt  "
                  f"gap={pct:.4f}%  {status}")

    return totals

# =========================================================
# STEP 2 — Build Z-anchored grid marginals
# =========================================================

def build_zanchored_grid_marginals(
    df_grid,
    z_totals,
    country_to_grouped_region,
    source_sat_col,
    sink_sat_col,
    out_source_col,
    out_sink_col,
    ssm_module,
    coverage_tol=0.01,
    verbose=True,
):
    """
    Allocate Z-matrix country totals to individual grid cells using
    satellite spatial shares.

    The Z-matrix uses 32 base regions (individual countries + 6 RoW aggregates).
    RoW aggregates are expanded to their constituent ISO3 countries by splitting
    their z_output/z_input equally across member countries that have grid cells.
    Within each country, mass is allocated proportional to the satellite signal.
    Countries with zero satellite signal get a uniform distribution across their
    grid cells as a fallback.

    All output rows carry individual ISO3 codes — no RoW labels — so that
    ssm.table_2_grid can map them back to the grid.
    """
    import pandas as pd

    df = df_grid.copy()

    if "Year" in df.columns and "year" not in df.columns:
        df = df.rename(columns={"Year": "year"})
    df["year"] = df["year"].astype(int)

    df[source_sat_col] = df[source_sat_col].fillna(0.0).clip(lower=0)
    df[sink_sat_col]   = df[sink_sat_col].fillna(0.0).clip(lower=0)

    # ---- Expand z_totals: RoW groups -> individual ISO3 countries ----
    # Build inverse mapping: group_label -> [member ISO3s]
    grouped_to_countries = {}
    for iso3, group in country_to_grouped_region.items():
        grouped_to_countries.setdefault(group, []).append(iso3)

    grid_iso3s = set(df["ISO3"].unique())

    expanded_rows = []
    for _, row in z_totals.iterrows():
        iso3 = row["ISO3"]
        year = row["year"]                       

        if iso3 in grouped_to_countries:
            members = [c for c in grouped_to_countries[iso3] if c in grid_iso3s]
            if not members:
                continue

            df_y = df[df["year"] == year]           

            member_source_signal = {
                m: df_y.loc[df_y["ISO3"] == m, source_sat_col].clip(lower=0).sum()
                for m in members
            }
            member_sink_signal = {
                m: df_y.loc[df_y["ISO3"] == m, sink_sat_col].clip(lower=0).sum()
                for m in members
            }

            total_source = sum(member_source_signal.values())
            total_sink   = sum(member_sink_signal.values())

            for member in members:
                src_share = (member_source_signal[member] / total_source
                            if total_source > 0 else 1.0 / len(members))
                snk_share = (member_sink_signal[member]   / total_sink
                            if total_sink   > 0 else 1.0 / len(members))

                new_row             = row.copy()
                new_row["ISO3"]     = member
                new_row["z_output"] = row["z_output"] * src_share
                new_row["z_input"]  = row["z_input"]  * snk_share
                expanded_rows.append(new_row)
        else:
            expanded_rows.append(row)
    z_expanded = pd.DataFrame(expanded_rows).reset_index(drop=True)

    # ---- Satellite shares at individual ISO3 level ----
    df["_country_source_total"] = df.groupby(["ISO3", "year"])[source_sat_col].transform("sum")
    df["_country_sink_total"]   = df.groupby(["ISO3", "year"])[sink_sat_col].transform("sum")
    df["_country_cell_count"]   = df.groupby(["ISO3", "year"])[source_sat_col].transform("count")

    # Use satellite proportions where signal exists; uniform fallback otherwise
    df["_source_share"] = np.where(
        df["_country_source_total"] > 0,
        df[source_sat_col] / df["_country_source_total"],
        1.0 / df["_country_cell_count"],
    )
    df["_sink_share"] = np.where(
        df["_country_sink_total"] > 0,
        df[sink_sat_col] / df["_country_sink_total"],
        1.0 / df["_country_cell_count"],
    )

    # ---- Merge expanded z_totals onto grid ----
    df = df.merge(
        z_expanded[["ISO3", "year", "z_output", "z_input"]],
        on=["ISO3", "year"],
        how="left",
    )
    df["z_output"] = df["z_output"].fillna(0.0)
    df["z_input"]  = df["z_input"].fillna(0.0)

    df[out_source_col] = df["z_output"] * df["_source_share"]
    df[out_sink_col]   = df["z_input"]  * df["_sink_share"]

    df = df.drop(columns=[
        "_country_source_total", "_country_sink_total",
        "_country_cell_count", "_source_share", "_sink_share",
        "z_output", "z_input",
    ])

    # ---- Coverage check ----
    if verbose:
        print(f"\n=== Grid marginal coverage: {out_source_col} / {out_sink_col} ===")
        for year in sorted(df["year"].unique()):
            y_df  = df[df["year"] == year]
            z_y   = z_totals[z_totals["year"] == year]
            z_out = z_y["z_output"].sum()
            z_in  = z_y["z_input"].sum()
            src   = y_df[out_source_col].sum()
            snk   = y_df[out_sink_col].sum()
            s_err = abs(src - z_out) / max(z_out, 1.0)
            n_err = abs(snk - z_in)  / max(z_in,  1.0)

            def flag(e): return "\u2713" if e < 0.005 else ("\u26a0" if e < coverage_tol else "\u2717")

            print(f"  {year}: source {flag(s_err)} {src*1e-9:.3f} Gt / Z={z_out*1e-9:.3f} Gt "
                  f"(unallocated {s_err*100:.2f}%)  "
                  f"sink {flag(n_err)} {snk*1e-9:.3f} Gt / Z={z_in*1e-9:.3f} Gt "
                  f"(unallocated {n_err*100:.2f}%)")

            if s_err > coverage_tol or n_err > coverage_tol:
                raise AssertionError(
                    f"Unallocated mass >{coverage_tol*100:.0f}% in {year}: "
                    f"source={s_err*100:.2f}%, sink={n_err*100:.2f}%."
                )

        print("  All years verified \u2713")

    return df

# =========================================================
# STEP 3 — Write updated NetCDF
# =========================================================

def write_zanchored_netcdf(
    df_grid_with_marginals,
    ds_surrogate,
    out_path,
    years,
    var_pairs,
    ssm_module,
    verbose=True,
):
    """
    Write a NetCDF identical in structure to the original raw NetCDF but
    with Z-anchored marginals as the source/sink variables.

    Parameters
    ----------
    df_grid_with_marginals : pd.DataFrame
        Output of build_zanchored_grid_marginals(), must have 'year' column.
    ds_surrogate : xr.Dataset
        The original raw NetCDF (L.T.iron_flows.*.raw*.nc). Used as a spatial
        template — we inherit its lat/lon grid and write new variable values.
    out_path : str
        Path to save the new NetCDF.
    years : list[int]
    var_pairs : list of (tabular_col, netcdf_var_name)
        e.g. [('source_1_adj', 'source_1_adj'), ('sink_1_adj', 'sink_1_adj'), ...]
    ssm_module :
        The sesame (ssm) module.
    verbose : bool
    """
    dataset_list = []

    for year in years:
        year_str = f"{year}-01-01"
        df_y = df_grid_with_marginals[
            df_grid_with_marginals["year"] == year
        ].copy()

        for tabular_col, nc_var in var_pairs:
            if verbose:
                total = df_y[tabular_col].sum()
                print(f"  {year} {nc_var}: {total*1e-9:.3f} Gt")

            # Find a surrogate variable that has the right spatial template
            # (any variable from the raw NetCDF works — we overwrite values)
            surrogate_var = nc_var.replace("_adj", "")  # e.g. source_1_adj → source_1
            if surrogate_var not in ds_surrogate:
                # Fall back to first available variable
                surrogate_var = list(ds_surrogate.data_vars)[0]

            ds_y = ssm_module.table_2_grid(
                surrogate_data=ds_surrogate,
                surrogate_variable=surrogate_var,
                tabular_column=tabular_col,
                tabular_data=df_y,
                time=year_str,
                long_name=tabular_col,
                units="tonne Fe per grid cell",
                verbose=True,
            )
            dataset_list.append(ds_y)

    merged_ds = xr.merge(dataset_list)

    # ---- Final FlowNetwork compatibility check ----
    # FlowNetwork.__init__ asserts source.sum() == sink.sum()
    if verbose:
        print("\n=== FlowNetwork compatibility check ===")
        for stage in [1, 2]:
            src_var = f"source_{stage}_adj"
            snk_var = f"sink_{stage}_adj"
            if src_var in merged_ds and snk_var in merged_ds:
                src_sum = float(merged_ds[src_var].sum())
                snk_sum = float(merged_ds[snk_var].sum())
                diff    = abs(src_sum - snk_sum) / max(src_sum, 1.0)
                status  = "✓ will pass assert" if diff < 1e-4 else "✗ will FAIL assert"
                print(f"  Stage {stage}: source={src_sum*1e-9:.4f} Gt  "
                      f"sink={snk_sum*1e-9:.4f} Gt  diff={diff:.2e}  {status}")

    merged_ds = merged_ds.fillna(0)
    merged_ds.to_netcdf(out_path)
    print(f"\nSaved: {out_path}")
    return merged_ds

# =========================================================
# STEP 4 — Prepare raw bilateral CSVs for PPML + validation
# =========================================================

def prepare_bilateral_csvs(
    df_bilateral_raw,
    stage_filter,
    out_train_path,
    out_val_path,
    train_years,
    val_years,
    val_min_tonnes=100.0,
    verbose=True,
):
    """
    Produce two CSVs from the raw Z-matrix bilateral:

    1. Training CSV (for PPML): all positive flows, zero pairs handled
       separately in the PPML panel build. No filter applied here — the
       PPML panel builder will construct the full N×N panel with zeros.

    2. Validation CSV (for scatter plots): filtered to val_min_tonnes to
       remove MRIO balancing residuals. Used ONLY for validate_bilateral().

    Parameters
    ----------
    df_bilateral_raw : pd.DataFrame
        Output of extract_year() for all years. Raw — no adjustments.
    stage_filter : str or list[str]
        Stage label(s) to keep, e.g. 'stage1_ore_to_steel_plants' or
        ['stage1_ore_to_steel_plants', 'stage1_eol_scrap_to_steel_plants'].
    out_train_path : str
        Path for training CSV (positive flows only, no tonnage filter).
    out_val_path : str
        Path for validation CSV (filtered to val_min_tonnes).
    train_years, val_years : list[int]
    val_min_tonnes : float
        Minimum tonnes to include in the VALIDATION file. Does NOT affect
        training. 1000 t is a defensible threshold for iron ore.
    verbose : bool

    Returns
    -------
    (df_train, df_val)
    """
    if isinstance(stage_filter, str):
        stage_filter = [stage_filter]

    df = df_bilateral_raw[df_bilateral_raw["stage"].isin(stage_filter)].copy()
    df["tonnes"] = df["tonnes"].fillna(0.0)

    # ---- Training CSV ----
    # Keep all positive flows across train years.
    # The PPML panel builder adds zero rows separately (from the N×N universe).
    df_train = (
        df[df["year"].isin(train_years) & (df["tonnes"] > 0)]
        [["exp_ISO3", "imp_ISO3", "year", "tonnes"]]
        .groupby(["exp_ISO3", "imp_ISO3", "year"], as_index=False)["tonnes"]
        .sum()
    )
    df_train.to_csv(out_train_path, index=False)

    # ---- Validation CSV ----
    # Filtered version for scatter plots. Never used for training.
    # The column is named 'tonnes' (NOT tonnes_adj_*) — raw Z-matrix value.
    df_val = (
        df[df["year"].isin(val_years) & (df["tonnes"] >= val_min_tonnes)]
        [["exp_ISO3", "imp_ISO3", "year", "tonnes"]]
        .groupby(["exp_ISO3", "imp_ISO3", "year"], as_index=False)["tonnes"]
        .sum()
    )
    df_val.to_csv(out_val_path, index=False)

    if verbose:
        print("\n=== Bilateral CSV summary ===")
        for year in sorted(df_train["year"].unique()):
            y = df_train[df_train["year"] == year]
            print(f"  Train {year}: {len(y)} positive pairs, "
                  f"{y['tonnes'].sum()*1e-9:.3f} Gt")
        for year in sorted(df_val["year"].unique()):
            y = df_val[df_val["year"] == year]
            print(f"  Val   {year}: {len(y)} pairs (>={val_min_tonnes:.0f} t), "
                  f"{y['tonnes'].sum()*1e-9:.3f} Gt")

    return df_train, df_val

# =========================================================
# STEP 5 — Full orchestration: replaces the entire notebook
# =========================================================

def run_pipeline(
    df_bilateral_raw,          # DataFrame OR path to CSV
    df_grid,                   # DataFrame OR path to CSV
    ds_flow_raw,               # xr.Dataset OR path to NetCDF
    country_to_grouped_region, # dict OR path to JSON
    ssm_module,
    output_path,
    netcdf_path,
    train_years=list(range(2008, 2015)),
    val_years=None,
    stage1_filters=None,
    stage2_filters=None,
    grade_csv_path=None,       # optional: path to iron_ore_merged_grade_added.csv
):
    """
    Full replacement for the mass conservation notebook.
    Runs all 4 steps in sequence. No CVXPY, no RAS.

    Inputs can be passed as already-loaded objects or as file paths —
    the function loads from disk if it receives a string.

    grade_csv_path : str or None
        Path to the iron ore grade CSV (iron_ore_merged_grade_added.csv).
        Required columns: exp_ISO3 (grouped region), year, grade.
        If provided, stage 1 tonnes are multiplied by the Fe grade so that
        all stage 1 flows are in tonnes Fe rather than tonnes ore.
    """
    import os, json as _json
    import pandas as pd
    import xarray as xr

    # ---- Load inputs if paths were passed ----
    if isinstance(df_bilateral_raw, str):
        print(f"Loading bilateral CSV: {df_bilateral_raw}")
        df_bilateral_raw = pd.read_csv(df_bilateral_raw)

    if isinstance(df_grid, str):
        print(f"Loading grid CSV: {df_grid}")
        df_grid = pd.read_csv(df_grid)

    if isinstance(ds_flow_raw, str):
        print(f"Loading surrogate NetCDF: {ds_flow_raw}")
        ds_flow_raw = xr.open_dataset(ds_flow_raw)

    if isinstance(country_to_grouped_region, str):
        print(f"Loading region mapping: {country_to_grouped_region}")
        with open(country_to_grouped_region, "r") as f:
            country_to_grouped_region = _json.load(f)

    # ---- Normalise bilateral column names ----
    # z_bilateral_full_2008_2016.csv is saved before the ISO3 renaming step
    # (see T.iron_steel_io.ipynb cell 70 vs 71), so origin_region/dest_region
    # need to be mapped to exp_ISO3/imp_ISO3 here.
    if "origin_region" in df_bilateral_raw.columns and "exp_ISO3" not in df_bilateral_raw.columns:
        df_bilateral_raw = ssm_module.add_iso3_column(df_bilateral_raw, "origin_region")
        df_bilateral_raw["ISO3"] = df_bilateral_raw["ISO3"].fillna(df_bilateral_raw["origin_region"])
        df_bilateral_raw = df_bilateral_raw.rename(columns={"ISO3": "exp_ISO3"})
        # since our iron extraction data do not have any extraction history for ITA and GBR and SVK after 2008 
        drop_iso3 = ['GBR', 'ITA', 'SVK']
        df_bilateral_raw = df_bilateral_raw[~((df_bilateral_raw['stage'] == "stage1_ore_to_steel_plants") & (df_bilateral_raw['exp_ISO3'].isin(["ITA"])))]
        df_bilateral_raw = df_bilateral_raw[~((df_bilateral_raw['stage'] == "stage1_ore_to_steel_plants") & (df_bilateral_raw['year'] > 2008) & (df_bilateral_raw['exp_ISO3'].isin(drop_iso3)))]

    if "dest_region" in df_bilateral_raw.columns and "imp_ISO3" not in df_bilateral_raw.columns:
        df_bilateral_raw = ssm_module.add_iso3_column(df_bilateral_raw, "dest_region")
        df_bilateral_raw["ISO3"] = df_bilateral_raw["ISO3"].fillna(df_bilateral_raw["dest_region"])
        df_bilateral_raw = df_bilateral_raw.rename(columns={"ISO3": "imp_ISO3"})

    if val_years is None:
        val_years = [2015, 2016]

    if stage1_filters is None:
        stage1_filters = [
            "stage1_ore_to_steel_plants",
            "stage1_eol_scrap_to_steel_plants",
            "stage1_preconsumer_scrap_to_steel_plants",
        ]

    if stage2_filters is None:
        stage2_filters = ["stage2_steel_to_final_use"]

    all_years = sorted(set(train_years) | set(val_years))

    # ---- Stage 1 ----
    print("\n" + "="*60)
    print("STAGE 1")
    print("="*60)

    df_stage1 = df_bilateral_raw[
        df_bilateral_raw["stage"].isin(stage1_filters)
    ].copy()

    # ---- Apply iron ore grade adjustment (ore → Fe tonnes) ----
    # Only applied to stage1_ore_to_steel_plants. Scrap flows are already in Fe tonnes.
    # The grade CSV has columns: ISO3 (individual country), year (datetime), grade.
    # Mirrors T.iron_steel_io.ipynb cells 72-79.
    if grade_csv_path is not None:
        print(f"Applying iron ore grade adjustment from: {grade_csv_path}")
        grade_df = pd.read_csv(grade_csv_path)

        # Year is stored as a datetime string e.g. '2016-01-01'
        grade_df["year"] = pd.to_datetime(grade_df["year"], format="%Y-%m-%d").dt.year

        # Map individual ISO3 → grouped region (same mapping used everywhere)
        grade_df["exp_ISO3"] = grade_df["ISO3"].map(country_to_grouped_region)

        grade_by_exp = (
            grade_df.groupby(["exp_ISO3", "year"], as_index=False)["grade"].mean()
        )
        global_avg_grade = 0.62 # documented in USGS statistics

        ore_mask = df_stage1["stage"] == "stage1_ore_to_steel_plants"
        df_ore   = df_stage1[ore_mask].copy()
        df_other = df_stage1[~ore_mask].copy()

        df_ore = df_ore.merge(grade_by_exp, on=["exp_ISO3", "year"], how="left")
        df_ore["grade"]  = df_ore["grade"].fillna(global_avg_grade)
        df_ore["tonnes"] = df_ore["tonnes"] * df_ore["grade"]
        df_ore = df_ore.drop(columns="grade")

        df_stage1 = pd.concat([df_ore, df_other], ignore_index=True)

        ore_total = df_ore["tonnes"].sum()
        print(f"  Grade-adjusted ore total: {ore_total*1e-9:.3f} Gt Fe")
    else:
        ore_mask = df_stage1["stage"] == "stage1_ore_to_steel_plants"
        df_stage1.loc[ore_mask, "tonnes"] *= 0.62

    # ---- Apply 0.97 Fe content factor to scrap flows ----
    # Scrap (eol + preconsumer) is ~97% Fe by weight.
    scrap_mask = df_stage1["stage"].isin([
        "stage1_eol_scrap_to_steel_plants",
        "stage1_preconsumer_scrap_to_steel_plants",
    ])
    df_stage1.loc[scrap_mask, "tonnes"] *= 0.97

    z1 = compute_zmatrix_country_totals(df_stage1, years=all_years, verbose=True)

    df_grid_stage1 = build_zanchored_grid_marginals(
        df_grid=df_grid,
        z_totals=z1,
        country_to_grouped_region=country_to_grouped_region,
        source_sat_col="source_1",
        sink_sat_col="sink_1",
        out_source_col="source_1_adj",
        out_sink_col="sink_1_adj",
        ssm_module=ssm_module,
        verbose=True,
    )

    df_train_1, df_val_1 = prepare_bilateral_csvs(
        df_bilateral_raw=df_stage1,
        stage_filter=stage1_filters,
        out_train_path=os.path.join(output_path, "iron_io_stage1_train.csv"),
        out_val_path=os.path.join(output_path, "iron_io_stage1_val.csv"),
        train_years=train_years,
        val_years=val_years,
        val_min_tonnes=10.0,
        verbose=True,
    )

    # ---- Stage 2 ----
    print("\n" + "="*60)
    print("STAGE 2")
    print("="*60)

    df_stage2 = df_bilateral_raw[
        df_bilateral_raw["stage"].isin(stage2_filters)
    ].copy()

    # ---- Apply 0.97 Fe content factor to steel flows ----
    # Steel is ~97% Fe by weight.
    df_stage2["tonnes"] *= 0.97

    z2 = compute_zmatrix_country_totals(df_stage2, years=all_years, verbose=True)

    df_grid_stage2 = build_zanchored_grid_marginals(
        df_grid=df_grid,
        z_totals=z2,
        country_to_grouped_region=country_to_grouped_region,
        source_sat_col="source_2",
        sink_sat_col="sink_2",
        out_source_col="source_2_adj",
        out_sink_col="sink_2_adj",
        ssm_module=ssm_module,
        verbose=True,
    )

    df_train_2, df_val_2 = prepare_bilateral_csvs(
        df_bilateral_raw=df_stage2,
        stage_filter=stage2_filters,
        out_train_path=os.path.join(output_path, "iron_io_stage2_train.csv"),
        out_val_path=os.path.join(output_path, "iron_io_stage2_val.csv"),
        train_years=train_years,
        val_years=val_years,
        val_min_tonnes=10.0,
        verbose=True,
    )

    # ---- Merge and write NetCDF ----
    print("\n" + "="*60)
    print("WRITING NetCDF")
    print("="*60)

    merge_cols = ["ISO3", "year", "region_3"]
    if "region_3" not in df_grid_stage1.columns:
        merge_cols = ["ISO3", "year"]

    df_grid_merged = df_grid_stage1.merge(
        df_grid_stage2[merge_cols + ["source_2_adj", "sink_2_adj"]],
        on=merge_cols,
        how="outer",
    )

    nc_out = os.path.join(netcdf_path, "L.T.iron_flows.2008.2016_zanchored_full.popw.nc")
    merged_ds = write_zanchored_netcdf(
        df_grid_with_marginals=df_grid_merged,
        ds_surrogate=ds_flow_raw,
        out_path=nc_out,
        years=all_years,
        var_pairs=[
            ("source_1_adj", "source_1_adj"),
            ("sink_1_adj",   "sink_1_adj"),
            ("source_2_adj", "source_2_adj"),
            ("sink_2_adj",   "sink_2_adj"),
        ],
        ssm_module=ssm_module,
        verbose=True,
    )

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"NetCDF:          {nc_out}")
    print(f"Stage 1 train:   iron_io_stage1_train.csv")
    print(f"Stage 1 val:     iron_io_stage1_val.csv")
    print(f"Stage 2 train:   iron_io_stage2_train.csv")
    print(f"Stage 2 val:     iron_io_stage2_val.csv")
    print("\nValidation: use column='tonnes' (raw Z-matrix) in validate_bilateral()")
    print("Training:   use iron_io_stage1_train.csv in fit_country_ppml_train()")

    return {
        "z_totals_stage1": z1,
        "z_totals_stage2": z2,
        "df_grid_marginals": df_grid_merged,
        "netcdf": merged_ds,
        "df_train_1": df_train_1,
        "df_val_1": df_val_1,
        "df_train_2": df_train_2,
        "df_val_2": df_val_2,
    }

run_pipeline(
    df_bilateral_raw=output_path + "z_bilateral_full_2008_2016.csv",          # from extract_year() for ALL years 2008-2016
    df_grid=output_path + "L.T.iron_flows.2000-2016.raw.a.csv",                   # from ssm.grid_2_table()
    ds_flow_raw=netcdf_path + "L.T.iron_flows.popw.2000.2016.raw.nc",              # raw NetCDF (spatial template)
    country_to_grouped_region=output_path + 'grouped_region.json', # dict ISO3 → grouped region
    ssm_module=ssm,                # sesame module
    output_path=output_path,               # directory for outputs
    netcdf_path=netcdf_path,               # directory for NetCDF outputs
    train_years=list(range(2008, 2016)),
    val_years=[2016],            # defaults to [2015, 2016]
    stage1_filters=None,       # defaults to all stage1 sub-stages
    stage2_filters=None,       # defaults to stage2
    grade_csv_path=None
)


print(xr.open_dataset(netcdf_path + 'L.T.iron_flows.popw.2000.2016.raw.nc'))
# ---- 1. Rescale the raw (not bilateral-adjusted) satellite grid so each source matches its sink total per year
# These come from independent data sources and are not expected to balance on their own
ds_raw_rescaled_s1 = FlowNetwork.rescale_raw_marginals(
    ds_flow_raw=netcdf_path + 'L.T.iron_flows.popw.2000.2016.raw.nc',
    source_sink_pairs=[('source_1', 'sink_1', 'source_1_rescaled')],
    out_path=None,
    verbose=True,
)
ds_raw_rescaled_s2 = FlowNetwork.rescale_raw_marginals(
    ds_flow_raw=netcdf_path + 'L.T.iron_flows.popw.2000.2016.raw.nc',
    source_sink_pairs=[('source_2', 'sink_2', 'source_2_rescaled')],
    out_path=None,
    verbose=True,
)
ds_raw_rescaled = xr.merge([ds_raw_rescaled_s1, ds_raw_rescaled_s2])
ds_raw_rescaled.to_netcdf(netcdf_path + 'L.T.iron_flows.2000.2016.popw.raw_rescaled_full.nc')
print(ds_raw_rescaled)

# ---- 2. Settings
test_year = 2016
grid_data_path = netcdf_path + 'L.T.iron_flows.2000.2016.popw.raw_rescaled_full.nc'
json_path = output_path + 'grouped_region.json'
controls_s1 = output_path + 'gravity_controls_stage1_grouped_full_v2.csv'
controls_s2 = output_path + 'gravity_controls_stage2_grouped_full_v2.csv'

# ---- 3. Fit the gravity model once per stage on 2008 to 2016
fn_train_s1 = FlowNetwork(
    netcdf_path + 'L.T.iron_flows.2008-2016_zanchored_full.a.nc',
    'source_1_adj', 'sink_1_adj', time='2008-01-01',
)
fn_train_s1.fit_country_ppml_train(
    bilateral_csv_path = output_path + 'iron_io_stage1_train.csv',
    train_years        = list(range(2008, 2017)),
    controls_csv_path  = controls_s1,
    flow_col           = 'tonnes',
    distance_col       = 'distwces',
    drop_domestic      = False,
    verbose            = True,
)

fn_train_s2 = FlowNetwork(
    netcdf_path + 'L.T.iron_flows.2008-2016_zanchored_full.a.nc',
    'source_2_adj', 'sink_2_adj', time='2008-01-01',
)
fn_train_s2.fit_country_ppml_train(
    bilateral_csv_path = output_path + 'iron_io_stage2_train.csv',
    train_years        = list(range(2008, 2017)),
    controls_csv_path  = controls_s2,
    flow_col           = 'tonnes',
    distance_col       = 'distwces',
    drop_domestic      = False,
    verbose            = True,
)

# ---- 4. Stage 1, extraction and scrap to production
fn_s1 = FlowNetwork(grid_data_path, 'source_1_rescaled', 'sink_1', time=test_year, verbose=True)
fn_s1.country_ppml_results = fn_train_s1.country_ppml_results
fn_s1.country_ppml_params  = fn_train_s1.country_ppml_params

kernel_s1 = fn_s1.build_grid_kernel_from_ppml(
    year=test_year,
    include_fixed_effects=False,
    country_to_grouped_region=json_path,
    distance_source='grid',
    trade_tariff_path=controls_s1,
    exporter_col='exp_ISO3',
    importer_col='imp_ISO3',
    tariff_col='tariff',
    verbose=True,
)
fn_s1.balance_kernel_to_marginals(kernel=kernel_s1, max_iters=500, tol=1e-6, verbose=True)
fn_s1.truncate_flow(min_flow=10.0, verbose=True)
mass_disp_s1 = fn_s1.mass_displacement()
fn_s1.save_to_netcdf(output_dir=output_path, filename=f"gravity_model_output_s1_{test_year}_rawgrid.popw.nc")

# ---- 5. Stage 2, production to in-use
fn_s2 = FlowNetwork(grid_data_path, 'source_2_rescaled', 'sink_2', time=test_year, verbose=True)
fn_s2.country_ppml_results = fn_train_s2.country_ppml_results
fn_s2.country_ppml_params  = fn_train_s2.country_ppml_params

kernel_s2 = fn_s2.build_grid_kernel_from_ppml(
    year=test_year,
    include_fixed_effects=False,
    country_to_grouped_region=json_path,
    distance_source='grid',
    trade_tariff_path=controls_s2,
    exporter_col='exp_ISO3',
    importer_col='imp_ISO3',
    tariff_col='tariff',
    verbose=True,
)
fn_s2.balance_kernel_to_marginals(kernel=kernel_s2, max_iters=500, tol=1e-6, verbose=True)
fn_s2.truncate_flow(min_flow=10.0, verbose=True)
mass_disp_s2 = fn_s2.mass_displacement()
fn_s2.save_to_netcdf(output_dir=output_path, filename=f"gravity_model_output_s2_{test_year}_rawgrid.popw.nc")

# ---- 6. Mass displacement in Tt km (1 Tt km = 1e12 tonne-km), both stages and combined
t1 = mass_disp_s1["mass_displacement"].sum().item() * 1e-12
t2 = mass_disp_s2["mass_displacement"].sum().item() * 1e-12
print(f"Mass displacement {test_year}, stage 1: {t1:.2f} Tt km")
print(f"Mass displacement {test_year}, stage 2: {t2:.2f} Tt km")
print(f"Mass displacement {test_year}, combined: {t1 + t2:.2f} Tt km")



