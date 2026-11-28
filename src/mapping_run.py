
import os
import pandas as pd
import geopandas as gpd
import xarray as xr

import warnings
import geopandas as gpd
import xarray as xr
from shapely.geometry import Point

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import sesame as ssm

warnings.simplefilter('ignore', category=pd.errors.PerformanceWarning)

raw_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'raw/')
output_path = os.path.join(os.path.dirname(os.getcwd()),'data', 'output/')
plot_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'plot/')
netcdf_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'netcdf/')
atlas_path = os.path.join(os.path.dirname(os.getcwd()), 'data', 'atlas/')

def check_plant_geometries(gdf, name="plants_gdf"):
    print(f"\n=== GEOMETRY CHECK: {name} ===")
    total = len(gdf)
    null_geom = gdf.geometry.isna().sum()
    empty_geom = gdf.geometry.is_empty.sum()
    valid_mask = gdf.geometry.notna() & ~gdf.geometry.is_empty
    invalid_geom = (~gdf.loc[valid_mask, 'geometry'].is_valid).sum()
 
    # coordinates outside valid lon/lat range
    coords = gdf.loc[valid_mask, 'geometry']
    bad_bounds = coords.apply(lambda g: not (-180 <= g.x <= 180 and -90 <= g.y <= 90)).sum()
 
    # exact (0,0) — classic sign of a failed geocode / missing coordinate
    null_island = coords.apply(lambda g: g.x == 0 and g.y == 0).sum()
 
    # missing ISO3 after spatial join — these plants have coordinates but
    # will never match a country total in the dasymetric function
    missing_iso3 = gdf['ISO3'].isna().sum() if 'ISO3' in gdf.columns else None
 
    print(f"  Total rows:        {total}")
    print(f"  Null geometry:     {null_geom}")
    print(f"  Empty geometry:    {empty_geom}")
    print(f"  Invalid geometry:  {invalid_geom}")
    print(f"  Out-of-bounds lon/lat: {bad_bounds}")
    print(f"  Exactly (0,0):     {null_island}")
    if missing_iso3 is not None:
        print(f"  Missing ISO3:      {missing_iso3}")
 
    bad_mask = (gdf.geometry.isna() | gdf.geometry.is_empty
               | (~gdf.geometry.is_valid.fillna(False)))
    if 'ISO3' in gdf.columns:
        bad_mask = bad_mask | gdf['ISO3'].isna()
    if bad_mask.sum() > 0:
        cols = [c for c in ['Plant name (English)', 'Country/Area', 'ISO3',
                            'Coordinates_X', 'Coordinates_Y'] if c in gdf.columns]
        print(f"\n  Affected rows ({bad_mask.sum()}):")
        print(gdf.loc[bad_mask, cols].to_string())
 
    return gdf[bad_mask] if bad_mask.sum() > 0 else None
# =========================================================================
# STEP 1: Assemble and Clean Plant Layer (GEM Tracker + Missing Plants)
# =========================================================================
print("--- Step 1: Assembling Plant Footprint Layer ---")
 
# 1. Load GEM Steel Plant Tracker
gem_only = pd.read_excel(
    raw_path + "Global-Steel-Plant-Tracker-April-2024-Standard-Copy-V1.xlsx",
    sheet_name="Steel Plants"
)
gem_only.replace(["unknown", "N/A"], np.nan, inplace=True)
gem_only = gem_only[~gem_only['Capacity operating status'].eq('cancelled')]
gem_only = ssm.add_iso3_column(gem_only, 'Country/Area')
gem_only['Plant name (English)'] = gem_only['Plant name (English)'].astype(str).str.strip()
 
# 1a. Fix two GEM plants with missing coordinates in the source file
benxi_mask = gem_only['Plant name (English)'].str.contains('Benxi Beiying', case=False, na=False)
electra_mask = gem_only['Plant name (English)'].str.contains('Electra iron', case=False, na=False)
gem_only.loc[benxi_mask, 'Coordinates_X'] = 123.78599360076812
gem_only.loc[benxi_mask, 'Coordinates_Y'] = 41.28578865340147
gem_only.loc[electra_mask, 'Coordinates_X'] = -105.20462608657319
gem_only.loc[electra_mask, 'Coordinates_Y'] = 40.071745753773804
 
# 2. Load missing-plants supplement (no country column — ISO3 via spatial join)
df_m = pd.read_csv(raw_path + "missing_steel_plants.csv", encoding='ISO-8859-1')
df_m['Plant name (English)'] = df_m['Plant name (English)'].astype(str).str.strip()
 
# Drop unnamed Ecuador duplicate of ANDEC (~50m apart, no name)
dup_mask = ((df_m['Coordinates_X'].round(2) == -79.87)
           & (df_m['Coordinates_Y'].round(2) == -2.26)
           & df_m['Plant name (English)'].isin(['nan', '']))
df_m = df_m[~dup_mask]
 
# Fill name/country for unnamed rows, matched by rounded coordinates
name_country_fixes = [
    (10.288372, 36.801710, 'STE Intermetal SA', 'Tunisia'),
    (79.843968, 6.932548, 'Confab Steel Pvt. Ltd.', 'Sri Lanka'),
    (39.657546, -4.046707, 'Tarmal Steel', 'Kenya'),
    (39.284347, -6.817278, 'Kamal Steel Head office', 'Tanzania'),
]
for x, y, name, country in name_country_fixes:
    mask = (df_m['Coordinates_X'].round(3) == round(x, 3)) & (df_m['Coordinates_Y'].round(3) == round(y, 3))
    df_m.loc[mask, 'Plant name (English)'] = name
    df_m.loc[mask, 'Country/Area'] = country
 
# 2a. New plants confirmed needed by the ISO3 gap check (ECU, HRV)
new_rows = pd.DataFrame([
    {'Plant name (English)': 'ABS Sisak d.o.o. (Acciaierie Bertoli Safau)', 'Coordinates_X': 16.392774250106147, 'Coordinates_Y': 45.452426619247454},
    {'Plant name (English)': 'Adelca - Planta Aloag', 'Coordinates_X': -78.57962605988033, 'Coordinates_Y': -0.46599109982486614},
    {'Plant name (English)': 'ADELCA (Acería del Ecuador) – Milagro Plant', 'Coordinates_X': -79.56491789260251, 'Coordinates_Y': -2.1905590164852775},
    {'Plant name (English)': 'ANDEC (Acerías Nacionales del Ecuador)', 'Coordinates_X': -79.86932239071174, 'Coordinates_Y': -2.260725506102444},
    {'Plant name (English)': 'Novacero – Lasso Plant', 'Coordinates_X': -78.61585623188954, 'Coordinates_Y': -0.7916777171347396}
])
df_m = pd.concat([df_m, new_rows], ignore_index=True)
 
# 3. Spatial join to resolve ISO3
gdf_m = gpd.GeoDataFrame(
    df_m,
    geometry=[Point(xy) for xy in zip(df_m['Coordinates_X'], df_m['Coordinates_Y'])],
    crs="EPSG:4326"
)
world = gpd.read_file("https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip").to_crs("EPSG:4326")
df_missing = gpd.sjoin(gdf_m, world[["ADM0_A3", "geometry"]], how="left", predicate="within").rename(columns={"ADM0_A3": "ISO3"})
 
# 3a. Manual ISO3 fallback for coastal/boundary points the spatial join misses
manual_iso3 = {
    (10.288372, 36.801710): 'TUN',   # STE Intermetal SA, Tunisia
    (79.843968, 6.932548): 'LKA',    # Confab Steel Pvt. Ltd., Sri Lanka
    (39.657546, -4.046707): 'KEN',   # Tarmal Steel, Kenya
    (39.284347, -6.817278): 'TZA',   # Kamal Steel Head office, Tanzania
}
for (x, y), iso in manual_iso3.items():
    mask = (df_missing['Coordinates_X'].round(3) == round(x, 3)) & (df_missing['Coordinates_Y'].round(3) == round(y, 3))
    df_missing.loc[mask, 'ISO3'] = iso
 
# 4. Merge plant layers and clean capacity/dates
plants = pd.concat([gem_only, df_missing], ignore_index=True)
plants = plants[~plants['Capacity operating status'].eq('cancelled')]
 
CAP = 'Nominal crude steel capacity (ttpa)'
plants[CAP] = pd.to_numeric(plants[CAP].astype(str).str.replace(',', '', regex=False).str.strip(), errors='coerce')
plants[CAP] = plants[CAP].fillna(plants.groupby('Country/Area')[CAP].transform('mean')).fillna(plants[CAP].mean())
 
plants['Start date']   = pd.to_numeric(plants['Start date'],   errors='coerce')
plants['Retired Date'] = pd.to_numeric(plants['Retired Date'], errors='coerce')
 
plants_gdf = gpd.GeoDataFrame(
    plants,
    geometry=[Point(xy) for xy in zip(plants['Coordinates_X'], plants['Coordinates_Y'])],
    crs="EPSG:4326"
)
 
print(f"Plant layer ready: {len(plants_gdf)} active/announced/construction plants.")
check_plant_geometries(plants_gdf)
# =========================================================================
# STEP 2: Dasymetric Point Allocation Function
# =========================================================================
def point_dasymetric_capacity_nearest_year(
    gdf, df, columns, years, capacity_col="Capacity_filled",
    start_col="Start year", retire_col="Retired year", iso_col="ISO3", year_col_df="year",
    verbose=False
):
    gdf = gdf.copy()
    df = df.copy()
 
    gdf[start_col]  = pd.to_numeric(gdf[start_col], errors="coerce").fillna(1991).astype(int)
    gdf[retire_col] = pd.to_numeric(gdf[retire_col], errors="coerce").fillna(2100).astype(int)
    gdf[capacity_col] = pd.to_numeric(gdf[capacity_col], errors="coerce")
    gdf = gdf.reset_index(drop=False).rename(columns={"index": "_plant_id"})
 
    df_sum = df.groupby([iso_col, year_col_df], as_index=False)[columns].sum()
    rename_map = {col: f"{col}_country_total" for col in columns}
    df_sum = df_sum.rename(columns=rename_map)
 
    active_rows = []
    for _, row in gdf[["_plant_id", iso_col, start_col, retire_col]].iterrows():
        for y in range(int(row[start_col]), int(row[retire_col]) + 1):
            active_rows.append({"_plant_id": row["_plant_id"], iso_col: row[iso_col], "active_year": y})
 
    active_df = pd.DataFrame(active_rows)
    available_years_by_iso = active_df.groupby(iso_col)["active_year"].apply(lambda s: sorted(s.unique())).to_dict()
 
    def nearest_year(year_list, target_year):
        return min(year_list, key=lambda y: abs(y - target_year))
 
    all_year_results = []
    for year in years:
        df_y = df_sum[df_sum[year_col_df] == year].copy()
        if df_y.empty: continue
 
        yearly_parts = []
        for _, country_row in df_y.iterrows():
            iso = country_row[iso_col]
            exact_ids = active_df.loc[(active_df[iso_col] == iso) & (active_df["active_year"] == year), "_plant_id"].unique()
 
            if len(exact_ids) > 0:
                plants_use = gdf[gdf["_plant_id"].isin(exact_ids)].copy()
                plants_use["allocation_flag"] = "normal"
                plants_use["matched_year"] = year
            else:
                year_list = available_years_by_iso.get(iso, [])
                if len(year_list) == 0: continue
                near_y = nearest_year(year_list, year)
                near_ids = active_df.loc[(active_df[iso_col] == iso) & (active_df["active_year"] == near_y), "_plant_id"].unique()
                if len(near_ids) == 0: continue
                plants_use = gdf[gdf["_plant_id"].isin(near_ids)].copy()
                plants_use["allocation_flag"] = "nearest_year"
                plants_use["matched_year"] = near_y
 
            plants_use["Year"] = year
            for total_col in rename_map.values():
                plants_use[total_col] = country_row[total_col]
            yearly_parts.append(plants_use)
 
        if not yearly_parts: continue
        merged = pd.concat(yearly_parts, ignore_index=True)
 
        cap_sum = merged.groupby([iso_col, "Year"])[capacity_col].sum(min_count=1).rename("capacity_sum").reset_index()
        counts = merged.groupby([iso_col, "Year"]).size().rename("n_plants").reset_index()
 
        merged = merged.merge(cap_sum, on=[iso_col, "Year"], how="left").merge(counts, on=[iso_col, "Year"], how="left")
        merged["alloc_weight"] = merged[capacity_col] / merged["capacity_sum"]
 
        fallback_mask = merged["capacity_sum"].isna() | (merged["capacity_sum"] <= 0)
        merged.loc[fallback_mask, "alloc_weight"] = 1 / merged.loc[fallback_mask, "n_plants"]
        merged["alloc_weight"] = merged["alloc_weight"].fillna(0)
 
        weight_sum = merged.groupby([iso_col, "Year"])["alloc_weight"].transform("sum")
        merged["alloc_weight"] = merged["alloc_weight"] / weight_sum
 
        for col in columns:
            merged[f"{col}_alloc"] = merged[f"{col}_country_total"] * merged["alloc_weight"]
 
        all_year_results.append(merged)
 
    if not all_year_results:
        return gpd.GeoDataFrame(columns=list(gdf.columns) + ["Year"], crs=gdf.crs)
 
    result = gpd.GeoDataFrame(pd.concat(all_year_results, ignore_index=True), geometry="geometry", crs=gdf.crs)
 
    if verbose:
        print("=== RECONCILIATION: tabular input vs allocated gdf ===")
        for col in columns:
            tabular_total = df_sum[f"{col}_country_total"].sum()
            gdf_total = result[f"{col}_alloc"].sum()
            gap = tabular_total - gdf_total
            match = "OK" if abs(gap) < 1e-6 * max(abs(tabular_total), 1) else "MISMATCH"
            print(f"  {col}: tabular={tabular_total:,.3f}  gdf={gdf_total:,.3f}  "
                  f"gap={gap:,.6f}  [{match}]")
 
    return result
# =========================================================================
# STEP 3: Perform Dasymetric Allocation for Total Steel Fe and Pre-consumer Scrap
# =========================================================================
print("\n--- Step 3: Dasymetric Allocation Across SSPs ---")
# Use the downscaled_p DataFrame created in previous steps
downscaled_df = pd.read_csv(output_path + "fe_projection_downscaled_country.csv")
 
# TARGET_COLS = ['country_total_Fe_Mt', 'country_preconsumer_Fe_Mt']
TARGET_COLS = ['country_crude_steel_Mt', 'country_finished_Fe_Mt', 'country_preconsumer_Fe_Mt']
 
alloc_by_ssp = {}
for ssp in sorted(downscaled_df['SSP'].unique()):
    sc = downscaled_df[downscaled_df['SSP'] == ssp]
    alloc_by_ssp[ssp] = point_dasymetric_capacity_nearest_year(
        gdf=plants_gdf, 
        df=sc, 
        columns=TARGET_COLS,
        years=sorted(sc['year'].unique()), 
        capacity_col=CAP,
        start_col='Start date', 
        retire_col='Retired Date',
        iso_col='ISO3', 
        year_col_df='year',
        verbose=True
    )
    print(f"  Allocated {ssp} successfully.")
 
 
import os
from pathlib import Path
 
# =========================================================================
# STEP 4: Spatial Gridding (point_2_grid) & NetCDF Generation
# =========================================================================
print("\n--- Step 4: Spatial Gridding to NetCDF ---")
 
source_metadata = (
    "Primary source: IMAGE 3.4 steel production (IIASA export) for SSP1, SSP2, SSP3 and SSP5, "
    "with the iron flow projection of this study. Regional flows split to countries by observed "
    "country shares and gridded dasymetrically onto the GEM Global Steel Plant Tracker footprint."
)
 
ds_crude_prod_ssp = {}
ds_finished_prod_ssp = {}
ds_scrap_ssp = {}
 
for ssp, a in alloc_by_ssp.items():
    a = a.copy()
    # Convert Mt Fe -> g Fe (1 Mt = 1e12 g)
    a['crude_fe_g']       = a['country_crude_steel_Mt_alloc']    * 1e12
    a['finished_fe_g']    = a['country_finished_Fe_Mt_alloc']    * 1e12
    a['preconsumer_fe_g'] = a['country_preconsumer_Fe_Mt_alloc'] * 1e12
    
    yearly_crude_prod  = []
    yearly_finished_prod = []
    yearly_scrap = []
    
    for yr in sorted(a['Year'].unique()):
        pts = a[a['Year'] == yr]
        
        # Grid Total Steel Production (Fe)
        ds_y_prod = ssm.point_2_grid(
            point_data=pts, 
            variable_name=f"crude_steel_prod_fe_{ssp.lower()}",
            long_name=f"Projected Total Crude Steel Production ({ssp})", 
            units="g m-2 y-1",
            source=source_metadata,
            time=f"{yr}-01-01", 
            agg_column='crude_fe_g', 
            agg_function='sum', 
            normalize_by_area=True, 
            verbose=False
        )
        yearly_crude_prod.append(ds_y_prod)
        
        # Grid Finished Steel Generation (Fe)
        ds_y_finished = ssm.point_2_grid(
            point_data=pts, 
            variable_name=f"finished_steel_prod_fe_{ssp.lower()}",
            long_name=f"Projected Finished Steel Production ({ssp})", 
            units="g m-2 y-1",
            source=source_metadata,
            time=f"{yr}-01-01", 
            agg_column='finished_fe_g', 
            agg_function='sum', 
            normalize_by_area=True, 
            verbose=True
        )
        yearly_finished_prod.append(ds_y_finished)
        
        # Grid Pre-consumer Scrap Generation (Fe)
        ds_y_scrap = ssm.point_2_grid(
            point_data=pts, 
            variable_name=f"preconsumer_scrap_fe_{ssp.lower()}",
            long_name=f"Projected Pre-consumer Scrap Generation ({ssp})", 
            units="g m-2 y-1",
            source=source_metadata,
            time=f"{yr}-01-01", 
            agg_column='preconsumer_fe_g', 
            agg_function='sum', 
            normalize_by_area=True, 
            verbose=True
        )
        yearly_scrap.append(ds_y_scrap)
 
    ds_crude_prod_ssp[ssp]    = xr.concat(yearly_crude_prod, dim='time')
    ds_finished_prod_ssp[ssp] = xr.concat(yearly_finished_prod, dim='time')
    ds_scrap_ssp[ssp]         = xr.concat(yearly_scrap, dim='time')
 
# Merge all SSPs into single NetCDF Datasets
ds_crude_prod_ssp_fe     = xr.merge(ds_crude_prod_ssp.values())
ds_finished_steel_prod_fe = xr.merge(ds_finished_prod_ssp.values())
ds_preconsumer_fe        = xr.merge(ds_scrap_ssp.values())
 
# Helper function to clean datasets
def clean_dataset(ds):
    ds = ds.sel(time=slice('2020-01-01', '2100-01-01'))
    ds["grid_area"] = ds["grid_area"].isel(time=0).drop_vars("time")
    ds["land_frac"] = ds["land_frac"].isel(time=0).drop_vars("time")
    return ds
 
ds_crude_prod_ssp_fe     = clean_dataset(ds_crude_prod_ssp_fe)
ds_finished_steel_prod_fe = clean_dataset(ds_finished_steel_prod_fe)
ds_preconsumer_fe        = clean_dataset(ds_preconsumer_fe)

# =========================================================================
# STEP 5: Export NetCDF Files
# =========================================================================
out_dir = Path(netcdf_path)
out_dir.mkdir(parents=True, exist_ok=True)
 
file_crude_prod    = out_dir / "T.crude_Steel_prod_fe.all_SSPs.2020-2100.a.nc"
file_finished_prod = out_dir / "T.finished_steel_prod_fe.all_SSPs.2020-2100.a.nc"
file_scrap         = out_dir / "T.preconsumer_scrap_fe.all_SSPs.2020-2100.a.nc"
 
ds_crude_prod_ssp_fe.to_netcdf(file_crude_prod)
ds_finished_steel_prod_fe.to_netcdf(file_finished_prod)
ds_preconsumer_fe.to_netcdf(file_scrap)
 
print(f"\nPipeline execution finished successfully!")
print(f" Saved Total Steel Production Fe NetCDF  -> {file_crude_prod}")
print(f" Saved Finished Steel Production Fe NetCDF -> {file_finished_prod}")
print(f" Saved Pre-consumer Scrap Fe NetCDF      -> {file_scrap}")
# =========================================================================
# STEP 1: Build Combined Mine Footprint Layer (GEM + ICMM + USGS + Manual)
# =========================================================================
print("--- Step 1: Building Iron Ore Mine Point Layer ---")
 
# 1. Load GEM Global Iron Ore Mines Tracker
df_gem = pd.read_excel(raw_path + "GEM/Global-Iron-Ore-Mines-Tracker-August-2025-V1.xlsx", sheet_name="Main Data")
df_gem = df_gem[df_gem["Operating status"].isin(['operating', 'proposed', 'mothballed'])].copy()
df_gem = ssm.add_iso3_column(df_gem, "Country/Area")
 
df_gem[['lat', 'lon']] = df_gem['Coordinates'].str.split(',', expand=True).astype(float)
 
_MISSING = {'', 'unknown', 'none', 'n/a', 'na', '-', 'nd', 'not available'}
def _to_float(s):
    try:
        s2 = str(s).replace(',', '').strip().lower()
        return np.nan if s2 in _MISSING else float(s2)
    except (ValueError, TypeError):
        return np.nan
 
CAP = 'capacity'
RES = 'Total reserves (proven and probable, thousand metric tonnes)'
TOT = 'Total resource (inferred, indicated and measured, thousand metric tonnes)'
 
df_gem['capacity'] = df_gem['Design capacity (ttpa)'].apply(_to_float)
for c in [RES, TOT]:
    df_gem[c] = df_gem[c].apply(_to_float)
df_gem['res'] = df_gem[TOT].fillna(df_gem[RES])
 
# Compute surrogate weight (geometric mean of capacity and reserves/resources)
both = (df_gem[CAP] > 0) & (df_gem['res'] > 0)
df_gem['surrogate'] = np.nan
df_gem.loc[both, 'surrogate'] = np.sqrt(df_gem.loc[both, CAP] * df_gem.loc[both, 'res'])
m = df_gem['surrogate'].isna() & (df_gem[CAP] > 0)
df_gem.loc[m, 'surrogate'] = df_gem.loc[m, CAP]
m = df_gem['surrogate'].isna() & (df_gem['res'] > 0)
df_gem.loc[m, 'surrogate'] = df_gem.loc[m, 'res']
 
gdf_gem = gpd.GeoDataFrame(
    df_gem[['ISO3', 'Asset name (English)', 'Operating status', 'capacity', 'surrogate']]
        .rename(columns={'Asset name (English)': 'mine_name'})
        .assign(source='GEM'),
    geometry=gpd.points_from_xy(df_gem['lon'], df_gem['lat']),
    crs='EPSG:4326'
)
 
# 2. Identify missing ISO3 coverage in GEM vs historical extraction
obs_extr = pd.read_csv(output_path + "iron_ore_merged.csv")
obs_extr['year'] = pd.to_datetime(obs_extr['year'], errors='coerce').dt.year
obs_extr = obs_extr[obs_extr['year'].between(2000, 2022) & (obs_extr['iron_ore'] > 0)].dropna(subset=['iron_ore'])
 
diff_gem = set(obs_extr["ISO3"].unique()) - set(df_gem["ISO3"].dropna().unique())
 
# Load ICMM for missing GEM countries
df_icmm = pd.read_excel(raw_path + "global-mining-dataset.xlsx", sheet_name="External")
df_mine = df_icmm[df_icmm["Asset Type"].str.contains("Mine", na=False)].copy()
cols = ["Primary Commodity", "Secondary Commodity", "Other Commodities"]
df_mine = df_mine[df_mine[cols].apply(lambda row: row.str.contains("iron", na=False)).any(axis=1)]
df_mine = ssm.add_iso3_column(df_mine, "Country or Region")
 
covered_by_icmm = set(diff_gem) & set(df_mine["ISO3"].dropna().unique())
df_mine_fill = df_mine[df_mine['ISO3'].isin(covered_by_icmm)].copy()
 
gdf_icmm = gpd.GeoDataFrame(
    df_mine_fill[['ISO3', 'Mine Name ']]
        .rename(columns={'Mine Name ': 'mine_name'})
        .assign(source='ICMM', capacity=np.nan, surrogate=np.nan),
    geometry=gpd.points_from_xy(df_mine_fill['Longitude'], df_mine_fill['Latitude']),
    crs='EPSG:4326'
)
print(gdf_icmm)

# 3. Load USGS fallback + manual point addition (Tchotougou)
missing = set(diff_gem) - covered_by_icmm
usgs_point = gpd.read_file(raw_path + "iron_ore_mining.shp")
new_row = gpd.GeoDataFrame(
    {'geometry': [Point(0.8128893893573983, 9.316452005259045)], "SITE_NAME": "Tchotougou iron ore mine"},
    crs=usgs_point.crs
)
usgs_point = gpd.GeoDataFrame(pd.concat([usgs_point, new_row], ignore_index=True), crs=usgs_point.crs)
 
world = gpd.read_file("https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip").to_crs(usgs_point.crs)
usgs_with_country = gpd.sjoin(usgs_point, world[["ADM0_A3", "geometry"]], how="left", predicate="within").rename(columns={"ADM0_A3": "ISO3"})
 
covered_by_usgs = set(missing) & set(usgs_with_country["ISO3"].dropna().unique())
gdf_usgs_raw = (
    usgs_with_country[usgs_with_country['ISO3'].isin(covered_by_usgs)]
    [['ISO3', 'SITE_NAME', 'URL', 'geometry']]
    .to_crs('EPSG:4326')
    .rename(columns={'SITE_NAME': 'mine_name'})
    .assign(capacity=np.nan, surrogate=np.nan)
    .copy()
)
gdf_usgs_raw['source'] = gdf_usgs_raw['URL'].apply(lambda u: 'USGS' if pd.notna(u) and u else 'manual')
gdf_usgs_raw = gdf_usgs_raw.drop(columns='URL')
 
# 4. Combine layer and log-scale geomean imputation for missing surrogates
mine_points = gpd.GeoDataFrame(
    pd.concat([gdf_gem, gdf_icmm, gdf_usgs_raw], ignore_index=True),
    crs='EPSG:4326'
)
 
valid = mine_points[mine_points['surrogate'] > 0]
ctry  = np.exp(np.log(valid['surrogate']).groupby(valid['ISO3']).mean())
glob  = np.exp(np.log(valid['surrogate']).mean())
 
mine_points['surrogate_filled'] = mine_points.apply(
    lambda r: r['surrogate'] if pd.notna(r['surrogate']) and r['surrogate'] > 0
    else ctry.get(r['ISO3'], glob), axis=1
)
 
print("Mine points assembled successfully:")
print(mine_points.groupby('source').size())
#=========================================================================
# STEP 2: Grid Composite Mine Point Layer to Spatial Surrogate
# =========================================================================
print("\n--- Step 2: Gridding Mine Points to Spatial Raster Surrogate ---")
 
source_mines = (
    "Primary: GEM Global Iron Ore Mines Tracker (Aug 2025), operating + proposed + mothballed.\n"
    "Supplement: ICMM Global Mining Dataset.\n"
    "Fallback: USGS MRDS + manual point locations.\n"
    "Cell weight: geometric mean of design capacity (ttpa) and resource (reserves/total resource, kt); "
    "imputed by country/global log-geomean where capacity/resource absent."
)
 
ds_mine_proj = ssm.point_2_grid(
    mine_points,
    variable_name="iron_ore_surrogate",
    long_name="Iron ore mine surrogate (capacity-resource composite, projection)",
    units="composite weight per grid",
    source=source_mines,
    agg_column="surrogate_filled",
    agg_function="sum",
    verbose=True
)
 
surrogate_file = output_path + "iron_mines_surrogate_proj.nc"
ds_mine_proj.to_netcdf(surrogate_file)
print(f"Spatial mine surrogate saved -> {surrogate_file}")
# =========================================================================
# STEP 3: Downscale Country Extraction Fe Mass onto Mine Surrogate
# =========================================================================
print("\n--- Step 3: Dasymetric Spatial Allocation of Fe Extraction Across SSPs ---")
 
# Load country-level extraction in Fe units (from downscaled p step)
extraction_country = pd.read_csv(output_path + "extraction_fe_downscaled_country.csv")
 
source_proj = (
    "Country-level Fe extraction downscaled from SSP steel-demand projections "
    "(this study), gridded dasymetrically onto the GEM/ICMM/USGS mine footprint "
    "weighted by a capacity-resource composite surrogate."
)
 
MT_TO_G = 1e12   # Mt Fe -> g Fe
 
ssp_datasets = []
for ssp in ['SSP1', 'SSP2', 'SSP3', 'SSP5']:
    sub = extraction_country[extraction_country['SSP'] == ssp]
    years = sorted(sub['year'].unique())
 
    dataset_list = []
    for time in years:
        df_y = sub[sub['year'] == time].reset_index(drop=True).copy()
        
        # Convert Mt Fe -> g Fe
        df_y['extraction_Fe_g'] = df_y['country_ore_Fe_mined_Mt'] * MT_TO_G
 
        ds = ssm.table_2_grid(
            surrogate_data     = ds_mine_proj,
            surrogate_variable = "iron_ore_surrogate",
            tabular_column     = "extraction_Fe_g",
            tabular_data       = df_y,
            variable_name      = f"iron_ore_Fe_{ssp.lower()}",
            long_name          = f"Projected Fe Extraction ({ssp})",
            units              = "gFe m-2 y-1",
            source             = source_proj,
            normalize_by_area  = True,
            verbose            = True
        )
        ds = ds.expand_dims(time=[pd.Timestamp(f"{time}-01-01")])
        dataset_list.append(ds)
 
    ssp_datasets.append(xr.merge(dataset_list))
    print(f"  Gridded {len(years)} years for {ssp}")
 
# Combine all SSPs into a single NetCDF dataset
merged_all = xr.merge(ssp_datasets)
 
# Filter horizon 2020-2100 and clean static grid variables
merged_all_y = merged_all.sel(time=slice("2020-01-01", "2100-01-01"))
merged_all_y["grid_area"] = merged_all_y["grid_area"].isel(time=0).drop_vars("time")
merged_all_y["land_frac"] = merged_all_y["land_frac"].isel(time=0).drop_vars("time")
 
# =========================================================================
# STEP 4: Export Final NetCDF
# =========================================================================
final_nc_path = netcdf_path + "L.iron_ore_Fe_proj.all_SSPs.2020-2100.a.nc"
merged_all_y.to_netcdf(final_nc_path)
 
print(f"\nPipeline finished successfully!")
print(f" Saved Final Iron Ore Fe Extraction NetCDF -> {final_nc_path}")

ds_merged = xr.open_dataset(netcdf_path + "population_projection_regridded.2020-2100.a.nc")
# =========================================================================
# STEP 1: Load Country Projections & Interpolate SEDAC Population Grids
# =========================================================================
# Load downscaled country-level datasets created in previous steps
inflow_country       = pd.read_csv(output_path + "inflow_fe_downscaled_country.csv")
postconsumer_country = pd.read_csv(output_path + "postconsumer_fe_downscaled_country.csv")
 
# Filter horizon >= 2020
inflow_country       = inflow_country[inflow_country["year"] >= 2020]
postconsumer_country = postconsumer_country[postconsumer_country["year"] >= 2020]
 
target_years = sorted(inflow_country['year'].unique())
target_times = pd.to_datetime([f"{y}-01-01" for y in target_years])
 
pop_vars = ["pop_ssp1", "pop_ssp2", "pop_ssp3", "pop_ssp5"]
 
# Interpolate decadal SEDAC population grids linearly to annual/5-year target projection years
ds_merged = xr.open_dataset(netcdf_path + "population_projection_regridded.2020-2100.a.nc")
ds_pop_interp = ds_merged[pop_vars].interp(time=target_times, method="linear")
ds_pop = ds_pop_interp.merge(ds_merged[["grid_area", "land_frac"]].isel(time=0).drop_vars("time"))

# =========================================================================
# STEP 3: Dasymetric Gridding — In-Use Stock Additions (inflow_Fe)
# =========================================================================
print("\n--- Processing In-Use Stock Additions (inflow_Fe) ---")
 
source_inflow = (
    "Country-level in-use steel stock additions downscaled from SSP steel-demand projections "
    "(this study), gridded dasymetrically onto Jones, B., & O’Neill, B. C. (2019) Global Population "
    "Projection Grids Based on SSPs, Downscaled 1-km Grids, 2010-2100 [SEDAC], "
    "weighted by population count surrogate."
)
 
MT_TO_G = 1e12  # Mt Fe -> g Fe
 
ssp_datasets_inflow = []
for ssp in ['SSP1', 'SSP2', 'SSP3', 'SSP5']:
    sub = inflow_country[inflow_country['SSP'] == ssp]
    years = sorted(sub['year'].unique())
    surrogate = f"pop_{ssp.lower()}"
 
    dataset_list = []
    for time in years:
        ds_pop_y = ds_pop.sel(time=f"{time}-01-01").drop_vars("time")
        df_y = sub[sub['year'] == time].reset_index(drop=True).copy()
        
        # Convert Mt Fe -> g Fe
        df_y['inflow_Fe_g'] = df_y['country_inflow_Fe_Mt'] * MT_TO_G
 
        ds = ssm.table_2_grid(
            surrogate_data     = ds_pop_y,
            surrogate_variable = surrogate,
            tabular_column     = "inflow_Fe_g",
            tabular_data       = df_y,
            variable_name      = f"inflow_fe_{ssp.lower()}",
            long_name          = f"Projected In-Use Steel Stock Additions ({ssp})",
            units              = "gFe m-2 y-1",
            source             = source_inflow,
            normalize_by_area  = True,
            verbose            = False,
        )
        ds = ds.expand_dims(time=[pd.Timestamp(f"{time}-01-01")])
        dataset_list.append(ds)
 
    ssp_datasets_inflow.append(xr.merge(dataset_list))
    print(f"  {ssp}: gridded {len(years)} years for inflow_fe")
 
# Combine all SSPs into single NetCDF dataset
merged_inflow = xr.merge(ssp_datasets_inflow)
merged_inflow["grid_area"] = merged_inflow["grid_area"].isel(time=0).drop_vars("time")
merged_inflow["land_frac"] = merged_inflow["land_frac"].isel(time=0).drop_vars("time")
 
# Export to NetCDF
file_inflow_nc = netcdf_path + "T.inflow_fe_proj.all_SSPs.2020-2100.a.nc"
merged_inflow.to_netcdf(file_inflow_nc)
print(f" Saved In-Use Stock Additions NetCDF -> {file_inflow_nc}")
# =========================================================================
# STEP 4: Dasymetric Gridding — Post-Consumer EOL Scrap (postconsumer_Fe)
# =========================================================================
print("\n--- Processing Post-Consumer EOL Scrap (postconsumer_Fe) ---")
 
source_postconsumer = (
    "Country-level post-consumer scrap supply downscaled from SSP steel-demand projections "
    "(this study), gridded dasymetrically onto Jones, B., & O’Neill, B. C. (2019) Global Population "
    "Projection Grids Based on SSPs, Downscaled 1-km Grids, 2010-2100 [SEDAC], "
    "weighted by population count surrogate."
)
 
ssp_datasets_postconsumer = []
for ssp in ['SSP1', 'SSP2', 'SSP3', 'SSP5']:
    sub = postconsumer_country[postconsumer_country['SSP'] == ssp]
    years = sorted(sub['year'].unique())
    surrogate = f"pop_{ssp.lower()}"
 
    dataset_list = []
    for time in years:
        ds_pop_y = ds_pop.sel(time=f"{time}-01-01").drop_vars("time")
        df_y = sub[sub['year'] == time].reset_index(drop=True).copy()
        
        # Convert Mt Fe -> g Fe
        df_y['postconsumer_Fe_g'] = df_y['country_postconsumer_Fe_Mt'] * MT_TO_G
 
        ds = ssm.table_2_grid(
            surrogate_data     = ds_pop_y,
            surrogate_variable = surrogate,
            tabular_column     = "postconsumer_Fe_g",
            tabular_data       = df_y,
            variable_name      = f"postconsumer_scrap_fe_{ssp.lower()}",
            long_name          = f"Projected Post-Consumer Scrap Supply ({ssp})",
            units              = "gFe m-2 y-1",
            source             = source_postconsumer,
            normalize_by_area  = True,
            verbose            = False,
        )
        ds = ds.expand_dims(time=[pd.Timestamp(f"{time}-01-01")])
        dataset_list.append(ds)
 
    ssp_datasets_postconsumer.append(xr.merge(dataset_list))
    print(f"  {ssp}: gridded {len(years)} years for postconsumer_scrap_fe")
 
# Combine all SSPs into single NetCDF dataset
merged_postconsumer = xr.merge(ssp_datasets_postconsumer)
merged_postconsumer["grid_area"] = merged_postconsumer["grid_area"].isel(time=0).drop_vars("time")
merged_postconsumer["land_frac"] = merged_postconsumer["land_frac"].isel(time=0).drop_vars("time")
 
# Export to NetCDF
file_postconsumer_nc = netcdf_path + "T.postconsumer_fe_proj.all_SSPs.2020-2100.a.nc"
merged_postconsumer.to_netcdf(file_postconsumer_nc)
print(f" Saved Post-Consumer Scrap NetCDF -> {file_postconsumer_nc}")
# Mass Conservation Check: SSP5 in 2100
# 1. In-Use Stock
df_inflow_2100 = inflow_country[(inflow_country["SSP"] == "SSP5") & (inflow_country["year"] == 2100)]["country_inflow_Fe_Mt"].sum()
nc_inflow_2100 = (merged_inflow["inflow_fe_ssp5"].sel(time="2100-01-01") * merged_inflow["grid_area"]).sum().item() * 1e-12
 
print("\n--- Mass Balance Validation (SSP5, Year 2100) ---")
print(f"In-Use Stock National Tabular  : {df_inflow_2100:.3f} Mt Fe")
print(f"In-Use Stock Gridded NetCDF     : {nc_inflow_2100:.3f} Mt Fe")
print(f"Difference                     : {abs(df_inflow_2100 - nc_inflow_2100):.6e} Mt Fe")
 
# 2. Post-Consumer Scrap
df_pos_2100 = postconsumer_country[(postconsumer_country["SSP"] == "SSP5") & (postconsumer_country["year"] == 2100)]["country_postconsumer_Fe_Mt"].sum()
nc_pos_2100 = (merged_postconsumer["postconsumer_scrap_fe_ssp5"].sel(time="2100-01-01") * merged_postconsumer["grid_area"]).sum().item() * 1e-12
 
print(f"\nPost-Consumer Scrap Tabular   : {df_pos_2100:.3f} Mt Fe")
print(f"Post-Consumer Scrap Gridded    : {nc_pos_2100:.3f} Mt Fe")
print(f"Difference                     : {abs(df_pos_2100 - nc_pos_2100):.6e} Mt Fe")
# =========================================================================
# STEP 1: Load All Distinct Spatial Layers
# =========================================================================
print("--- Loading Distinct Spatial Datasets ---")
 
ds_ore   = xr.open_dataset(netcdf_path + 'L.iron_ore_Fe_proj.all_SSPs.2020-2100.a.nc')
ds_pre   = xr.open_dataset(netcdf_path + 'T.preconsumer_scrap_fe.all_SSPs.2020-2100.a.nc')
ds_post  = xr.open_dataset(netcdf_path + 'T.postconsumer_fe_proj.all_SSPs.2020-2100.a.nc')
ds_crude_prod  = xr.open_dataset(netcdf_path + 'T.crude_Steel_prod_fe.all_SSPs.2020-2100.a.nc')
ds_finished_prod = xr.open_dataset(netcdf_path + 'T.finished_steel_prod_fe.all_SSPs.2020-2100.a.nc')
ds_inflow = xr.open_dataset(netcdf_path + 'T.inflow_fe_proj.all_SSPs.2020-2100.a.nc')
 
 
grid_area = ds_ore["grid_area"]
 
# Convert units to Tonnes Fe per cell
src_ore   = ds_ore.drop_vars(["grid_area", "land_frac"], errors="ignore") * grid_area * 1e-6
src_pre   = ds_pre.drop_vars(["grid_area", "land_frac"], errors="ignore") * grid_area * 1e-6
src_post  = ds_post.drop_vars(["grid_area", "land_frac"], errors="ignore") * grid_area * 1e-6
snk_crude_prod  = ds_crude_prod.drop_vars(["grid_area", "land_frac"], errors="ignore") * grid_area * 1e-6
src_finished_prod = ds_finished_prod.drop_vars(["grid_area", "land_frac"], errors="ignore") * grid_area * 1e-6
snk_inflow= ds_inflow.drop_vars(["grid_area", "land_frac"], errors="ignore") * grid_area * 1e-6

# =========================================================================
# STEP 2: Stage 1 — Combine Mines + Pre-Scrap + Post-Scrap Spatially
# =========================================================================
print("--- Assembling Stage 1 Spatial Mixture ---")
 
ssps = ["ssp1", "ssp2", "ssp3", "ssp5"]
s1_dict = {}
 
for s in ssps:
    ore_da  = src_ore[f'iron_ore_Fe_{s}']
    pre_da  = src_pre[f'preconsumer_scrap_fe_{s}']
    post_da = src_post[f'postconsumer_scrap_fe_{s}']
    sink_da = snk_crude_prod[f'crude_steel_prod_fe_{s}']
 
    # 1. Spatial overlay of all three source layers
    valid_mask = ore_da.notnull() | pre_da.notnull() | post_da.notnull()
    raw_source = (ore_da.fillna(0) + pre_da.fillna(0) + post_da.fillna(0)).where(valid_mask)
 
    # 2. Scale so the global source total equals the global sink total
    # The regional balance already closes (ore mined + pre-consumer scrap + scrap used = crude steel), so the factor must be 1
    # Any other value is mass lost in gridding, for example a country with flow but no plant or mine point
    scale_factor = sink_da.sum(dim=['lat', 'lon']) / raw_source.sum(dim=['lat', 'lon'])
    print(f"  Stage 1 {s}: scale factor min {float(scale_factor.min()):.6f}, max {float(scale_factor.max()):.6f}")
    source_1_balanced = raw_source * scale_factor
 
    s1_dict[f'source_1_{s}'] = source_1_balanced
    s1_dict[f'sink_1_{s}']   = sink_da
 
combined_s1 = xr.Dataset(s1_dict)
# =========================================================================
# STEP 3: Stage 2 — Finished Steel Production to Gross Addition to Stock
# =========================================================================
print("--- Assembling Stage 2 Spatial Mixture ---")
 
s2_dict = {}
 
for s in ssps:
    src_da    = src_finished_prod[f'finished_steel_prod_fe_{s}']
    inflow_da = snk_inflow[f'inflow_fe_{s}']
 
    # The sink is gross addition to stock only. Pre-consumer scrap is the fabrication loss and belongs to neither side of Stage 2
    raw_sink = inflow_da
 
    # World finished steel equals world gross addition, so the factor must be 1
    scale_factor = src_da.sum(dim=['lat', 'lon']) / raw_sink.sum(dim=['lat', 'lon'])
    print(f"  Stage 2 {s}: scale factor min {float(scale_factor.min()):.6f}, max {float(scale_factor.max()):.6f}")
    sink_2_balanced = raw_sink * scale_factor
 
    s2_dict[f'source_2_{s}'] = src_da
    s2_dict[f'sink_2_{s}']   = sink_2_balanced
 
combined_s2 = xr.Dataset(s2_dict)
print(combined_s2)

# =========================================================================
# STEP 4: Export Final NetCDF
# =========================================================================
merged_ds = xr.merge([combined_s1, combined_s2])
merged_ds = merged_ds.sel(time=slice('2020-01-01', '2100-01-01'))

print(merged_ds["source_1_ssp2"].sel(time="2050-01-01").sum().item() * 1e-6)
print(merged_ds["sink_1_ssp2"].sel(time="2050-01-01").sum().item() * 1e-6)
print(merged_ds["source_2_ssp2"].sel(time="2050-01-01").sum().item() * 1e-6)
print(merged_ds["sink_2_ssp2"].sel(time="2050-01-01").sum().item() * 1e-6)

output_nc_file = netcdf_path + "L.T.iron_model_proj.all_SSPs.2020-2100.a.nc"
merged_ds.to_netcdf(output_nc_file)
 
print(f"\nFlowNetwork Input File Saved -> {output_nc_file}")
print("\nVariables in Final Dataset:")
for var in merged_ds.data_vars:
    print(f" - {var}")