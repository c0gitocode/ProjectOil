"""Visualization layer producing 300 DPI publication-ready figures."""
import matplotlib

matplotlib.use("Agg")  # Headless backend for servers and CI
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .config import BAND_START, END_DATE, EVENT_DATE, FILES, OUTPUTS_DIR, START_DATE  # noqa: E402
from .logger import get_logger  # noqa: E402

log = get_logger(__name__)
BLUE, ORANGE = "#2b5c8f", "#d95f02"


def _save(fig, name: str) -> None:
    path = OUTPUTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)  # Prevent open figures from accumulating in memory
    log.info("Saved figure: %s", path.name)


def _event_line(ax, label: str = "Invasion of Ukraine (Feb 2022)") -> None:
    ax.axvline(pd.Timestamp(EVENT_DATE), color="red", linestyle=":", alpha=0.7, label=label)


def plot_global() -> None:
    df = pd.read_csv(FILES["global"], index_col=0, parse_dates=True).sort_index().loc[START_DATE:END_DATE]
    if df.empty:
        log.warning("plot_global skipped: no observations in the selected window.")
        return
    end_label = df.index.max().strftime("%Y-%m")

    fig, ax = plt.subplots(figsize=(14, 8))
    post = df.loc[BAND_START:]
    if not post.empty:
        ax.fill_between(
            post.index,
            post["GLOBAL_PETROYUAN_Low_KBD"],
            post["GLOBAL_PETROYUAN_High_KBD"],
            color=ORANGE,
            alpha=0.2,
            label="Petroyuan ±5% assumption band",
        )
        ax.fill_between(
            post.index,
            post["GLOBAL_PETRODOLLAR_Low_KBD"],
            post["GLOBAL_PETRODOLLAR_High_KBD"],
            color=BLUE,
            alpha=0.15,
            label="Petrodollar ±5% assumption band",
        )
    ax.plot(df.index, df["GLOBAL_PETROYUAN"], label="Global Petroyuan Block", color=ORANGE, lw=2.5)
    ax.plot(df.index, df["GLOBAL_PETRODOLLAR"], label="Global Petrodollar Block", color=BLUE, lw=2.5)
    _event_line(ax)
    ax.set(
        title=f"Global Crude Oil Settlement Systems: Petrodollar vs. Petroyuan ({START_DATE[:4]}–{end_label})",
        ylabel="Daily Import Volume (KBD)",
        xlabel="Date",
    )
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    _save(fig, "petrodollar_vs_petroyuan_global.png")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df.index, df["PETROYUAN_SHARE_PCT"], color=ORANGE, lw=2.5, label="Petroyuan share (%)")
    _event_line(ax)
    ax.set(
        title=f"Petroyuan Share of Covered Global Crude Imports ({START_DATE[:4]}–{end_label})",
        ylabel="Share (%)",
        xlabel="Date",
    )
    ax.legend(loc="upper left")
    _save(fig, "petroyuan_share_global.png")


def plot_china_share() -> None:
    df = pd.read_csv(FILES["china_payment"], index_col=0, parse_dates=True).sort_index().loc[START_DATE:END_DATE]
    if df.empty:
        log.warning("plot_china_share skipped: no observations in the selected window.")
        return
    start_label = df.index.min().strftime("%Y")
    end_label = df.index.max().strftime("%Y-%m")
    total = df["China_Total_KBD"].replace(0, float("nan"))

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(df.index, df["China_Petroyuan_KBD"] / total * 100, label="China Petroyuan Share (%)", color=ORANGE, lw=2.5)
    ax.plot(df.index, df["China_Petrodollar_KBD"] / total * 100, label="China Petrodollar Share (%)", color=BLUE, lw=2.5)
    _event_line(ax)
    ax.set(
        title=f"China Crude Oil Import Currency Settlement Split ({start_label}–{end_label})",
        ylabel="Share (%)",
        xlabel="Date",
        ylim=(-5, 105),
    )
    ax.legend(loc="center right", frameon=True, fontsize=10)
    _save(fig, "china_currency_settlement_share.png")


def plot_india_share() -> None:
    df = pd.read_csv(FILES["india"], index_col=0, parse_dates=True).sort_index().loc[START_DATE:END_DATE]
    if df.empty:
        log.warning("plot_india_share skipped: no observations in the selected window.")
        return
    start_label = df.index.min().strftime("%Y")
    end_label = df.index.max().strftime("%Y-%m")
    rus = df["Russia_Imports_KBD"]
    yuan_pct = (df["Petroyuan_KBD"] / rus * 100).where(rus > 0)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df.index, 100 - yuan_pct, marker="o", lw=2.5, color=BLUE, label="USD + AED (within Russian crude imports)")
    ax.plot(df.index, yuan_pct, marker="s", lw=2.5, color=ORANGE, label="CNY + RUB/INR (alternative settlement)")
    _event_line(ax)
    ax.set(
        title=f"India's Russian Crude Oil Settlement Breakdown ({start_label}–{end_label})",
        ylabel="Share of Russian Crude Imports (%)",
        xlabel="Date",
        ylim=(-5, 110),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=11, frameon=True)
    _save(fig, "india_russian_crude_settlement_share.png")


def plot_zero_assumption() -> None:
    df = pd.read_csv(FILES["zero_global"], index_col=0, parse_dates=True).sort_index().loc[START_DATE:END_DATE]
    if df.empty:
        log.warning("plot_zero_assumption skipped: no observations in the selected window.")
        return
    end_label = df.index.max().strftime("%Y-%m")

    # 1) National & Global Zero-Assumption Shares (%)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    for col, lbl, color, ls in (
        ("CN_Strict_Share_Pct", "China Strict Share (Russia+Iran+Ven %)", ORANGE, "-"),
        ("CN_Broad_Share_Pct", "China Broad Share (+Malaysia+Indonesia %)", "#e7298a", "--"),
        ("TR_Russia_Share_Pct", "Turkiye Russia Share — EPDK (%)", BLUE, "-"),
        ("IN_Russia_Share_Pct", "India Russia Share — DGCIS/JODI, 2021-04+ (%)", "#1b9e77", "-"),
    ):
        if col in df.columns and df[col].notna().any():
            ax1.plot(df.index, df[col], label=lbl, color=color, lw=2.2, ls=ls)
    _event_line(ax1)
    ax1.set(
        title=f"Zero-Assumption Pillar: Sanctioned Crude Shares Among Major Buyers ({START_DATE[:4]}–{end_label})",
        ylabel="Share (%)",
    )
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)

    for col, lbl, color, ls in (
        ("CN_TR_Sanctioned_Broad_Share_Pct", "Global Covered Share — CN+TR Broad (2018+ %)", "#7570b3", "--"),
        ("Zero_Strict_Share_Pct", "Global Zero-Assumption — Strict: CN+IN+TR (2021-04+ %)", BLUE, "-"),
        ("Zero_Broad_Share_Pct", "Global Zero-Assumption — Broad: +Malaysia+Indonesia (2021-04+ %)", ORANGE, "-"),
    ):
        if col in df.columns and df[col].notna().any():
            ax2.plot(df.index, df[col], label=lbl, color=color, lw=2.3, ls=ls)
    _event_line(ax2)
    ax2.set(
        title="Directly Measured Sanctioned Crude Share of Covered Global Imports (%)",
        ylabel="Global Share (%)",
        xlabel="Date",
    )
    ax2.legend(loc="upper left", frameon=True, fontsize=9.5)
    _save(fig, "zero_assumption_shares.png")

    # 2) Price Mechanism: Russian Customs Discount (USD/bbl) vs. China Russia Share (%)
    if "CN_Russia_Discount_USD_bbl" in df.columns and df["CN_Russia_Discount_USD_bbl"].notna().sum() >= 2:
        fig, ax_l = plt.subplots(figsize=(14, 6.5))
        ax_r = ax_l.twinx()

        disc = df["CN_Russia_Discount_USD_bbl"].dropna()
        l1 = ax_l.plot(disc.index, disc, color=BLUE, lw=2.2, label="Russian Discount: Benchmark - Russia (USD/bbl)")
        ax_l.axhline(0.0, color="gray", lw=0.9, ls="--", alpha=0.6)
        ax_l.axvline(pd.Timestamp(EVENT_DATE), color="red", ls=":", alpha=0.7)

        lines = list(l1)
        if "CN_Russia_Share_Pct" in df.columns and df["CN_Russia_Share_Pct"].notna().any():
            r_share = df["CN_Russia_Share_Pct"].dropna()
            lines += ax_r.plot(r_share.index, r_share, color=ORANGE, lw=2.3, label="Russia Share in China Imports (%, right axis)")
        elif "CN_Strict_Share_Pct" in df.columns:
            s_share = df["CN_Strict_Share_Pct"].dropna()
            lines += ax_r.plot(s_share.index, s_share, color=ORANGE, lw=2.3, label="China Strict Share (%, right axis)")

        ax_l.set(
            title=f"Price Mechanism: Chinese Customs Russian Crude Discount vs. Import Share ({START_DATE[:4]}–{end_label})",
            ylabel="Price Discount (USD/bbl)",
            xlabel="Date",
        )
        ax_r.set_ylabel("Import Share (%)")
        ax_l.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, fontsize=9.5)
        _save(fig, "china_russia_discount_vs_share.png")


def plot_all() -> bool:
    sns.set_theme(style="whitegrid")
    ok = True
    for key, fn in (("global", plot_global), ("china_payment", plot_china_share), ("india", plot_india_share)):
        if not FILES[key].exists():
            log.warning("Skipping figure; missing input file: %s", FILES[key].name)
            ok = False
            continue
        try:
            fn()
        except Exception:  # noqa: BLE001
            log.exception("Plotting failed: %s", fn.__name__)
            ok = False

    if FILES["zero_global"].exists():
        try:
            plot_zero_assumption()
        except Exception:  # noqa: BLE001
            log.exception("Plotting failed: plot_zero_assumption")
            ok = False

    return ok
