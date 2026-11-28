"""
test_fe_only_marginals.py — extra/ad-hoc test, NOT part of FlowNetwork.

Referee-adjacent question: if you fit PPML with exporter+importer fixed
effects on ONE year of country-level bilateral data, and validate on that
SAME year, at the country level (no grid downscaling at all), do you still
need IPF to hit the observed export/import totals — or does the FE first-
order condition already give you that for free?

Theory: for Poisson MLE, the score equation for a fixed-effect dummy forces
sum(fitted) == sum(observed) within every level of that dummy, at
convergence. With both an exporter FE and an importer FE in the model, that
means sum(fitted) == sum(observed) simultaneously for every exporter AND
every importer — which is exactly what IPF enforces by construction. So
in-sample, same-year, country-level, FE-on, IPF should be close to a no-op.
This script checks that numerically instead of asserting it.

Deliberately decoupled from FlowNetwork.py / any grid or netCDF machinery:
just gme's PPML fit + pandas, so it isolates the FE-vs-IPF question from
anything downscaling-related. Mirrors the same data prep
FlowNetwork.prepare_country_gravity_data does (controls-CSV-as-backbone,
zero-filled panel) so the comparison is apples-to-apples with the class,
but does not import or touch FlowNetwork.

Only checks the marginal (per-exporter / per-importer TOTAL) identity —
see plot_marginal_fit's docstring for why that's the one FE actually
guarantees. No dyad-level bilateral check here.

Paths below are the only things that should need editing.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gme
from pathlib import Path


ROOT = Path(__file__).resolve().parent
data_dir = ROOT / "data"
output_path = ROOT / "output"

# ── EDIT THESE ──────────────────────────────────────────────────────────
BILATERAL_CSV = data_dir / "iron_io_stage1_val.csv"
CONTROLS_CSV  = data_dir / "gravity_controls_stage1_grouped_full_v2.csv"
YEAR          = 2016    # same year used for both fit and check
FLOW_COL      = "tonnes"
DROP_DOMESTIC = False    # match fit_country_ppml_train's default training config


def _prepare_single_year(bilateral_csv, controls_csv, year, flow_col, drop_domestic):
    """Country-level zero-inclusive panel for one year."""
    controls_df = pd.read_csv(controls_csv)
    controls_df = controls_df[controls_df["year"] == year].copy()

    flow_df = pd.read_csv(bilateral_csv)
    flow_df = flow_df[flow_df["year"] == year].copy()
    flow_df = flow_df.rename(columns={flow_col: "flow"})

    df = controls_df.merge(
        flow_df[["exp_ISO3", "imp_ISO3", "year", "flow"]],
        on=["exp_ISO3", "imp_ISO3", "year"],
        how="left",
    )
    df["flow"] = df["flow"].fillna(0.0)

    if drop_domestic:
        df = df[df["exp_ISO3"] != df["imp_ISO3"]].copy()

    if "tariff" in df.columns:
        df["tariff"] = pd.to_numeric(df["tariff"], errors="coerce").fillna(0)
        df["log1p_tariff"] = np.log1p(df["tariff"].clip(lower=0))

    df["dist_km"] = pd.to_numeric(df["distwces"], errors="coerce").clip(lower=1e-6)
    df["log_dist"] = np.log(df["dist_km"].clip(lower=1.0))

    df["exporter"] = df["exp_ISO3"]
    df["importer"] = df["imp_ISO3"]
    return df


def test_fe_reproduces_marginals(bilateral_csv, controls_csv, year,
                                  flow_col="tonnes", drop_domestic=False,
                                  verbose=True):
    """
    Fit PPML+FE on `year` at the country level and check, on that same
    year, whether per-exporter and per-importer totals of the fitted
    values already match the observed totals WITHOUT running IPF.

    Returns
    -------
    report : dict of summary diagnostics
    fitted : pd.DataFrame  (gme's modified_data['all'], with 'predicted_trade')
    """
    reg_df = _prepare_single_year(bilateral_csv, controls_csv, year, flow_col, drop_domestic)

    rhs_vars = ["log_dist"]
    if "log1p_tariff" in reg_df.columns and reg_df["log1p_tariff"].notna().any():
        rhs_vars.append("log1p_tariff")

    est_data = gme.EstimationData(
        data_frame=reg_df,
        imp_var_name="importer",
        exp_var_name="exporter",
        year_var_name="year",
        trade_var_name="flow",
    )

    gme_model = gme.EstimationModel(
        estimation_data=est_data,
        lhs_var="flow",
        rhs_var=rhs_vars,
        fixed_effects=["exporter", "importer"],
        drop_intratrade=drop_domestic,
        std_errors="HC1",
        drop_missing=True,
        full_results=True,
        retain_modified_data=True,
    )
    gme_model.estimate()

    # modified_data['all'] is the frame gme actually fit on (post any
    # internal row-dropping), carrying a 'predicted_trade' column — the
    # in-sample fitted values, no IPF involved anywhere.
    fitted = gme_model.modified_data["all"]

    exp_actual = fitted.groupby("exporter")["flow"].sum()
    exp_fitted = fitted.groupby("exporter")["predicted_trade"].sum()
    imp_actual = fitted.groupby("importer")["flow"].sum()
    imp_fitted = fitted.groupby("importer")["predicted_trade"].sum()

    exp_diff = exp_fitted - exp_actual
    imp_diff = imp_fitted - imp_actual

    # Relative diff is NaN for any node with zero observed total on that
    # side (e.g. an importer-only node) — expected, not a bug; abs diff
    # below still covers it.
    report = {
        "n_rows_fit": len(fitted),
        "n_exporters": exp_actual.shape[0],
        "n_importers": imp_actual.shape[0],
        "exporter_max_abs_diff": exp_diff.abs().max(),
        "exporter_max_rel_diff": (exp_diff.abs() / exp_actual.replace(0, np.nan)).max(),
        "importer_max_abs_diff": imp_diff.abs().max(),
        "importer_max_rel_diff": (imp_diff.abs() / imp_actual.replace(0, np.nan)).max(),
        "total_actual": fitted["flow"].sum(),
        "total_fitted": fitted["predicted_trade"].sum(),
    }

    if verbose:
        print(f"\n=== FE-only marginal check, year {year} (no IPF, no grid) ===")
        for k, v in report.items():
            print(f"  {k:>24}: {v}")
        print("\nWorst exporters by |fitted - actual|:")
        print(exp_diff.abs().sort_values(ascending=False).head(10))
        print("\nWorst importers by |fitted - actual|:")
        print(imp_diff.abs().sort_values(ascending=False).head(10))

    return report, fitted


def plot_marginal_fit(fitted, year, output_dir=None):
    """
    Scatter of per-exporter and per-importer TOTALS (actual vs fitted) —
    this is what the FE marginal identity actually guarantees, and should
    sit almost exactly on the 1:1 line (R2 ~ 1).

    This is NOT the same as a scatter of individual bilateral pairs (raw
    vs predicted flow for each exporter-importer dyad, like
    FlowNetwork.validate_bilateral's plot). That scatter reflects the
    model's predictive skill at the disaggregated dyad level and will NOT
    be 1:1 / R2=1 even when the marginals match exactly — fixed effects
    only guarantee row/column sums match, not individual cell accuracy.
    """
    exp_actual = fitted.groupby("exporter")["flow"].sum()
    exp_fitted = fitted.groupby("exporter")["predicted_trade"].sum()
    imp_actual = fitted.groupby("importer")["flow"].sum()
    imp_fitted = fitted.groupby("importer")["predicted_trade"].sum()

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
    for ax, actual, pred, label in [
        (axes[0], exp_actual, exp_fitted, "Exporter"),
        (axes[1], imp_actual, imp_fitted, "Importer"),
    ]:
        mask = (actual > 0) & (pred > 0)
        x = np.log10(actual[mask])
        y = np.log10(pred[mask])
        r2 = np.corrcoef(x, y)[0, 1] ** 2 if mask.sum() > 1 else np.nan

        ax.scatter(x, y, s=25, alpha=0.7, color="#1f4e79")
        lims = [min(x.min(), y.min()) - 0.5, max(x.max(), y.max()) + 0.5]
        ax.plot(lims, lims, color="black", lw=1.2, label="1:1")
        ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
        ax.set_xlabel(f"{label} actual total (log10 tonnes)")
        ax.set_ylabel(f"{label} fitted total (log10 tonnes)")
        ax.set_title(f"{label} marginals, {year}\n$R^2$ = {r2:.6f}")
        ax.legend()

    plt.tight_layout()
    if output_dir:
        fig.savefig(f"{output_dir}/fe_marginal_check_{year}.png", dpi=200, bbox_inches="tight")
    plt.show()
    return fig


if __name__ == "__main__":
    _, fitted_df = test_fe_reproduces_marginals(BILATERAL_CSV, CONTROLS_CSV, YEAR,
                                                 flow_col=FLOW_COL, drop_domestic=DROP_DOMESTIC)
    plot_marginal_fit(fitted_df, YEAR, output_path)
