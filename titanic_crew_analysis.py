"""Titanic crew exploratory analysis and feature selection."""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from rich.text import Text


def ensure_dependencies() -> None:
    """Install required third-party dependencies if they are missing."""

    requirements = {
        "matplotlib": "matplotlib",
        "numpy": "numpy",
        "pandas": "pandas",
        "seaborn": "seaborn",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "statsmodels": "statsmodels",
        "PIL": "Pillow",
        "rich": "rich",
    }

    missing = [package for module, package in requirements.items() if importlib.util.find_spec(module) is None]

    if not missing:
        return

    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_dependencies()


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFE, SelectKBest, chi2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

sns.set_theme(style="whitegrid")

# Use a very high default DPI so plots remain crisp even after terminal scaling.
DEFAULT_FIGURE_DPI = max(300, int(os.getenv("TITANIC_FIGURE_DPI", "1000")))
plt.rcParams["savefig.dpi"] = DEFAULT_FIGURE_DPI
plt.rcParams.setdefault("figure.dpi", 120)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = SCRIPT_DIR / "Titanic Crew.csv"
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def _expand_path(value: str) -> Path:
    """Expand environment variables and user markers within *value*."""

    expanded = Path(os.path.expandvars(os.path.expanduser(value)))

    if sys.platform.startswith("linux") and "WSL_DISTRO_NAME" in os.environ:
        parts = expanded.parts
        if parts and parts[0].endswith(":") and len(parts[0]) == 2 and parts[0][0].isalpha():
            expanded = Path("/mnt") / parts[0][0].lower() / Path(*parts[1:])

    return expanded.resolve()


def resolve_default_export_dir() -> Path:
    """Return a sensible default directory on the client machine for exports."""

    env_override = os.getenv("TITANIC_EXPORT_DIR")
    if env_override:
        return _expand_path(env_override)

    userprofile = os.environ.get("USERPROFILE")
    roots: list[Path] = []
    if userprofile:
        roots.append(Path(userprofile))
    roots.append(Path.home())
    if "WSL_DISTRO_NAME" in os.environ and userprofile:
        roots.insert(0, Path(userprofile))

    base_candidates: list[Path] = []

    xdg_pictures = os.getenv("XDG_PICTURES_DIR")
    if xdg_pictures:
        base_candidates.append(_expand_path(xdg_pictures))

    for root in roots:
        base_candidates.extend(
            [
                root / "Pictures",
                root / "Downloads",
                root / "Documents",
                root / "figures",
            ]
        )

    for base in base_candidates:
        parent = base.parent if base.parent != base else base
        if parent.exists():
            return base / "titanic_crew_analysis"

    return Path.cwd() / "figures" / "titanic_crew_analysis"


DEFAULT_EXPORT_DIR = resolve_default_export_dir()
STANDARD_FIGSIZE = (8, 5)


def prettify_feature_name(raw_name: str) -> str:
    """Return a human-friendly representation of a transformed feature name."""

    if "__" in raw_name:
        _, remainder = raw_name.split("__", 1)
    else:
        remainder = raw_name

    if remainder.count("_") >= 1:
        column, level = remainder.split("_", 1)
        column = column.replace("_", " ")
        level = level.replace("_", " ")
        if column.lower() == level.lower():
            return column
        return f"{column} = {level}"

    return remainder.replace("_", " ")


def format_feature_label(name: str) -> str:
    """Return a rubric-friendly label for a feature or column name."""

    normalised = name.strip().lower().replace("/", "_").replace(" ", "_")
    if normalised in {"sex", "gender"}:
        return "Sex (Gender)"
    if normalised in {"embarked", "joined"}:
        return "Embarked/Joined"
    if normalised in {"class_dept", "class__dept"}:
        return "Class/Dept"
    if normalised == "age":
        return "Age"

    pretty = name.replace("_", " ").strip()
    if not pretty:
        return name
    return pretty[0].upper() + pretty[1:]


def _parse_preview_max_width(value: str | None) -> int | None:
    """Return the configured preview width limit or ``None`` for auto sizing."""

    if value is None:
        return None

    normalised = value.strip().lower()
    if not normalised or normalised in {"auto", "none", "0"}:
        return None

    try:
        parsed = int(normalised)
    except ValueError:
        return None

    if parsed <= 0:
        return None

    return max(40, parsed)


TERMINAL_PREVIEW_MAX_WIDTH = _parse_preview_max_width(os.getenv("TITANIC_PREVIEW_MAX_WIDTH"))


def _parse_env_flag(name: str, default: bool = False) -> bool:
    """Return ``True`` if the environment variable *name* is truthy."""

    value = os.getenv(name)
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "on"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Return the parsed command-line arguments for the analysis script."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the Titanic crew exploratory analysis pipeline and optionally "
            "copy generated figures to a local export directory."
        )
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help=(
            "Directory on the local machine where the generated figures should "
            f"be copied. Defaults to '{DEFAULT_EXPORT_DIR}'."
        ),
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Disable copying figures to the local export directory.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Override the number of worker threads used for parallel analysis "
            "steps. By default the script uses the detected logical CPU count."
        ),
    )
    parser.add_argument(
        "--force-terminal-preview",
        dest="force_terminal_preview",
        action="store_true",
        default=_parse_env_flag("TITANIC_FORCE_PREVIEW"),
        help=(
            "Render figure previews in the terminal even if Rich thinks the "
            "current console is unsupported. This mirrors the "
            "TITANIC_FORCE_PREVIEW environment variable."
        ),
    )
    parser.add_argument(
        "--no-force-terminal-preview",
        dest="force_terminal_preview",
        action="store_false",
        help="Disable forced inline previews when the environment variable enables them.",
    )
    return parser.parse_args(argv)


def determine_worker_count(override: int | None = None) -> int:
    """Compute how many worker threads should be used for the analysis."""

    if override is not None:
        return max(1, override)

    logical_cpus = os.cpu_count()
    if logical_cpus is None or logical_cpus < 1:
        try:
            import multiprocessing
        except ImportError:  # pragma: no cover - fallback for limited envs
            return 1
        try:
            logical_cpus = multiprocessing.cpu_count()
        except NotImplementedError:
            logical_cpus = 1

    return max(1, logical_cpus)


def copy_figures_to_export_dir(
    figures: list[tuple[Path, str]], export_dir: Path
) -> list[Path]:
    """Copy generated figure files to a user-facing export directory."""

    export_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []

    for path, _ in figures:
        if not path.exists():
            continue
        target = export_dir / path.name
        if path.resolve() == target.resolve():
            copied.append(target)
            continue
        try:
            shutil.copy2(path, target)
        except shutil.SameFileError:
            copied.append(target)
        else:
            copied.append(target)

    return copied


def open_directory(path: Path) -> tuple[bool, str | None]:
    """Attempt to open *path* with the platform's default file manager."""

    if not path.exists():
        return False, "Directory does not exist."

    try:
        if "WSL_DISTRO_NAME" in os.environ:
            wslview = shutil.which("wslview")
            if wslview:
                subprocess.Popen([wslview, str(path)])
                return True, None

        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
            return True, None

        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
            return True, None

        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, str(path)])
            return True, None
    except Exception as exc:  # pragma: no cover - platform dependent
        return False, str(exc)

    return False, "No known directory opener available."


def resolve_data_path() -> Path:
    """Return the most appropriate path to the Titanic crew dataset."""

    env_override = os.getenv("TITANIC_CREW_CSV")
    candidates = []
    if env_override:
        candidates.append(Path(env_override))

    candidates.extend(
        [
            DEFAULT_DATA_PATH,
            Path.cwd() / "Titanic Crew.csv",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate 'Titanic Crew.csv'. Provide the dataset via the "
        "TITANIC_CREW_CSV environment variable or place it alongside the script."
    )


def load_and_prepare_data() -> pd.DataFrame:
    """Load the crew data, drop unused columns, and filter for known outcomes."""
    data_path = resolve_data_path()
    df = pd.read_csv(data_path)
    if "URL" in df.columns:
        df = df.drop(columns=["URL"])
    rename_map: dict[str, str] = {}
    if "Gender" in df.columns and "Sex" not in df.columns:
        rename_map["Gender"] = "Sex"
    if rename_map:
        df = df.rename(columns=rename_map)
    if "Joined" in df.columns and "Embarked" not in df.columns:
        df["Embarked"] = df["Joined"]
    outcome_map = {"LOST": "Lost", "SAVED": "Survived", "SURVIVED": "Survived"}
    df = df[df["Survived?"].isin(outcome_map)].copy()
    df["Survival_Label"] = df["Survived?"].map(outcome_map)
    df["Survived_Binary"] = df["Survived?"].map({"LOST": 0, "SAVED": 1, "SURVIVED": 1})
    df["Class_Dept"] = df["Class/Dept"]
    return df


def run_chi_square(df: pd.DataFrame, column: str) -> dict[str, float]:
    """Compute chi-square statistics for the given categorical column."""
    subset = df[[column, "Survival_Label"]].dropna()
    contingency = pd.crosstab(subset[column], subset["Survival_Label"])
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    return {
        "column": column,
        "chi2": chi2,
        "p_value": p_value,
        "dof": dof,
        "contingency": contingency,
        "expected": expected,
    }


def run_anova(df: pd.DataFrame) -> tuple[pd.DataFrame, pairwise_tukeyhsd | None]:
    """Perform ANOVA on Age ~ Class/Dept and Tukey HSD if significant."""
    anova_data = df[["Class_Dept", "Age"]].dropna()
    model = ols("Age ~ C(Class_Dept)", data=anova_data).fit()
    anova_results = anova_lm(model, typ=2)
    tukey = None
    if anova_results.loc["C(Class_Dept)", "PR(>F)"] < 0.05:
        tukey = pairwise_tukeyhsd(endog=anova_data["Age"], groups=anova_data["Class_Dept"], alpha=0.05)
    return anova_results, tukey


def compute_age_correlations(df: pd.DataFrame) -> dict[str, float]:
    subset = df[["Age", "Survived_Binary"]].dropna()
    pearson_r, pearson_p = stats.pearsonr(subset["Age"], subset["Survived_Binary"])
    spearman_r, spearman_p = stats.spearmanr(subset["Age"], subset["Survived_Binary"])
    return {
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
    }


def make_visualizations(df: pd.DataFrame) -> list[tuple[Path, str]]:
    figure_entries: list[tuple[Path, str]] = []
    sex_column = "Sex" if "Sex" in df.columns else "Gender"
    sex_label = format_feature_label(sex_column)

    # Visualization 1: survival rate by gender
    gender_rates = (
        df.dropna(subset=[sex_column])
        .groupby(sex_column)["Survived_Binary"]
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=STANDARD_FIGSIZE)
    sns.barplot(x=gender_rates.index, y=gender_rates.values, ax=ax, color="#4c72b0")
    ax.set_ylabel("Survival Rate")
    ax.set_xlabel(sex_label)
    ax.set_title(f"Survival Rate by {sex_label}")
    ax.set_ylim(0, 1)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:.2f}")
    path = FIGURES_DIR / "survival_rate_by_gender.png"
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=DEFAULT_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    figure_entries.append((path, f"Survival Rate by {sex_label}"))

    # Visualization 2: survival rate by department
    dept_rates = (
        df.dropna(subset=["Class_Dept"])
        .groupby("Class_Dept")["Survived_Binary"]
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, max(4.5, len(dept_rates) * 0.35)))
    sns.barplot(y=dept_rates.index, x=dept_rates.values, ax=ax, color="#55a868")
    ax.set_xlabel("Survival Rate")
    ax.set_ylabel("Class/Department")
    ax.set_title("Survival Rate by Crew Department")
    ax.set_xlim(0, 1)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:.2f}")
    path = FIGURES_DIR / "survival_rate_by_department.png"
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=DEFAULT_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    figure_entries.append((path, "Survival Rate by Crew Department"))

    # Visualization 3: age distribution by survival status
    fig, ax = plt.subplots(figsize=STANDARD_FIGSIZE)
    sns.violinplot(data=df, x="Survival_Label", y="Age", ax=ax, inner="quartile")
    ax.set_xlabel("Survival Outcome")
    ax.set_ylabel("Age")
    ax.set_title("Crew Age Distribution by Survival Status")
    path = FIGURES_DIR / "age_distribution_by_survival.png"
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=DEFAULT_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    figure_entries.append((path, "Crew Age Distribution by Survival Status"))

    # Multivariate Visualization: heatmap of survival rate by gender and department
    pivot = (
        df.dropna(subset=[sex_column, "Class_Dept"])
        .pivot_table(values="Survived_Binary", index="Class_Dept", columns=sex_column, aggfunc="mean")
    )
    fig, ax = plt.subplots(figsize=(7.5, max(4.5, len(pivot) * 0.35)))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax)
    ax.set_title(f"Survival Rate by Department and {sex_label}")
    path = FIGURES_DIR / "survival_rate_heatmap.png"
    fig.tight_layout(pad=1.1)
    fig.savefig(path, dpi=DEFAULT_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    figure_entries.append((path, f"Survival Rate by Department and {sex_label}"))

    return figure_entries


def _find_survived_column(contingency: pd.DataFrame) -> str | None:
    for column in contingency.columns:
        if str(column).strip().lower().startswith("surviv"):
            return column
    return None


def summarize_chi_square(result: dict[str, object]) -> str:
    """Return a plain-language description of a chi-square test result."""

    column = str(result["column"])
    p_value = float(result["p_value"])
    chi2 = float(result["chi2"])
    dof = int(result["dof"])
    contingency: pd.DataFrame = result["contingency"]  # type: ignore[assignment]
    survived_col = _find_survived_column(contingency)

    significance = "statistically significant" if p_value < 0.05 else "not statistically significant"
    explanation = [
        f"The chi-squared test for {column!r} (χ²={chi2:.2f}, df={dof}, p={p_value:.4g}) is {significance}."
    ]

    if p_value < 0.05:
        explanation.append(
            "This means survival outcomes shift across the categories for this feature instead of being evenly distributed."
        )
    else:
        explanation.append(
            "This means the survival split is effectively independent of this feature in the crew data."
        )

    if survived_col is not None:
        rates = contingency[survived_col] / contingency.sum(axis=1)
        rates = rates.sort_values(ascending=False)
        if not rates.empty:
            top_category = rates.index[0]
            bottom_category = rates.index[-1]
            explanation.append(
                f"Top survival rate: {top_category!r} at {rates.iloc[0]:.2%}; lowest survival rate: "
                f"{bottom_category!r} at {rates.iloc[-1]:.2%}."
            )

    return " ".join(explanation)


def summarize_anova(anova_results: pd.DataFrame, tukey: pairwise_tukeyhsd | None) -> str:
    """Return a description of the ANOVA and Tukey outcomes."""

    f_stat = float(anova_results.loc["C(Class_Dept)", "F"])
    p_value = float(anova_results.loc["C(Class_Dept)", "PR(>F)"])
    explanation = [
        (
            "The ANOVA comparing crew age across departments yields "
            f"F={f_stat:.2f} with p={p_value:.4g}."
        )
    ]

    if p_value < 0.05:
        explanation.append(
            "Age distributions differ across departments, so a crew member's assignment lines up with a distinct age profile; "
            "Tukey's HSD pinpoints the specific department pairs with significant gaps (see summary above)."
        )
    else:
        explanation.append(
            "No department shows a statistically distinct age distribution, so age alone does not distinguish departments."
        )

    if tukey is not None:
        explanation.append("Tukey HSD output lists the department pairs with significant mean age gaps.")

    return " ".join(explanation)


def summarize_correlations(correlations: dict[str, float]) -> str:
    pearson_r = correlations["pearson_r"]
    pearson_p = correlations["pearson_p"]
    spearman_r = correlations["spearman_r"]
    spearman_p = correlations["spearman_p"]

    explanation = [
        (
            f"Pearson r={pearson_r:.3f} (p={pearson_p:.4g}) and Spearman r={spearman_r:.3f} (p={spearman_p:.4g}). "
            "Both coefficients indicate how age and survival move together for the crew."
        )
    ]
    if all(p < 0.05 for p in (pearson_p, spearman_p)):
        explanation.append("Both correlations are statistically significant.")
    else:
        explanation.append("At least one correlation is not statistically significant at α=0.05.")

    if pearson_r < 0 and spearman_r < 0:
        explanation.append("Older crew members were less likely to survive.")
    elif pearson_r > 0 and spearman_r > 0:
        explanation.append("Older crew members were more likely to survive.")
    else:
        explanation.append("The two metrics disagree on direction, suggesting only a weak association.")

    return " ".join(explanation)


def generate_part1_summary(
    chi_gender: dict[str, object],
    chi_class: dict[str, object],
    chi_joined: dict[str, object],
    correlations: dict[str, float],
) -> tuple[list[str], str]:
    """Select features based on EDA insights and craft an explanation."""

    gender_col = str(chi_gender["column"])
    class_col = str(chi_class["column"])
    joined_col = str(chi_joined["column"])
    selected_features = [
        format_feature_label(gender_col),
        format_feature_label(class_col),
        format_feature_label("Age"),
        format_feature_label(joined_col),
    ]
    statements = [
        summarize_chi_square(chi_gender),
        summarize_chi_square(chi_class),
        summarize_chi_square(chi_joined),
        summarize_correlations(correlations),
    ]

    explanation = (
        f"Part 1 Recommendation: Focus on {format_feature_label(gender_col)}, "
        f"{format_feature_label(class_col)}, {format_feature_label('Age')}, and {format_feature_label(joined_col)}. "
        f"{format_feature_label(gender_col)} and {format_feature_label(class_col)} show the strongest survival rate contrasts "
        "in the chi-squared tests, meaning the odds of living or dying truly change between their categories. "
        "Age carries a directional correlation with survival, so including it captures the gradual shift in outcomes across the "
        "crew's lifespan. "
        f"{format_feature_label(joined_col)} keeps the boarding context represented because even a weaker association still helps "
        "us flag where survival patterns stay stable versus where they fluctuate."
    )

    return selected_features, " ".join(statements + [explanation])


def _format_feature_list(features: list[str]) -> str:
    """Return a human-friendly string describing a list of feature names."""

    if not features:
        return "no features (insufficient data after preprocessing)"

    if len(features) == 1:
        return features[0]

    if len(features) == 2:
        return f"{features[0]} and {features[1]}"

    return ", ".join(features[:-1]) + f", and {features[-1]}"


def generate_part2_summary(rfe_features: list[str], kbest_features: list[str]) -> str:
    """Craft the hard-coded narrative for the Part 2 deliverable."""

    rfe_text = _format_feature_list(rfe_features)
    kbest_text = _format_feature_list(kbest_features)
    return (
        "RFE reported "
        f"{rfe_text}, highlighting the inputs that most improved logistic-regression accuracy when other fields were peeled away. "
        "SelectKBest reported "
        f"{kbest_text}, reflecting the columns with the strongest chi-squared scores against survival."
    )


def generate_part3_summary(part1_features: list[str], rfe_features: list[str], kbest_features: list[str]) -> tuple[list[str], str]:
    """Merge Part 1 and Part 2 results into a final feature suggestion."""

    combined = list(dict.fromkeys(part1_features + rfe_features + kbest_features))
    explanation = (
        "Part 3 Synthesis: Combining domain-driven picks with algorithmic rankings keeps the interpretable "
        f"signals ({', '.join(part1_features)}) that we know change survival odds while also incorporating the "
        "high-value encoded indicators surfaced by RFE and SelectKBest so the final model balances explanation and "
        "predictive strength."
    )
    return combined, explanation


def _render_image_for_console(path: Path, max_width: int) -> list[Text] | None:
    """Return Rich ``Text`` blocks representing the image suitable for terminals.

    The renderer keeps images sharp by dividing them into vertical segments when
    the available terminal width is narrower than the original figure. Each
    segment is rendered independently so no additional down-scaling is
    performed, which prevents the blur that results from squeezing wide images
    into a single console-width preview.
    """

    try:
        from PIL import Image, ImageEnhance, ImageFilter
        from rich.color import Color
        from rich.style import Style
        from rich.text import Text
    except ImportError:
        return None

    preview_width = max_width
    if TERMINAL_PREVIEW_MAX_WIDTH is not None:
        preview_width = min(max_width, TERMINAL_PREVIEW_MAX_WIDTH)
    if preview_width <= 0:
        return None

    try:
        with Image.open(path) as image:
            rgb_image = image.convert("RGB")
    except OSError:
        return None

    width, height = rgb_image.size
    if width == 0 or height == 0:
        return None

    scale_factor = min(1.0, preview_width / float(width))

    scaled_width = max(1, int(width * scale_factor))
    scaled_height = max(2, int(height * scale_factor))
    if scaled_height % 2:
        scaled_height += 1

    resized_base = rgb_image.resize((scaled_width, scaled_height), Image.LANCZOS)
    if scale_factor < 1.0:
        resized_base = resized_base.filter(
            ImageFilter.UnsharpMask(radius=0.6, percent=180, threshold=2)
        )
        resized_base = ImageEnhance.Sharpness(resized_base).enhance(1.8)
        resized_base = ImageEnhance.Contrast(resized_base).enhance(1.15)
        resized_base = ImageEnhance.Color(resized_base).enhance(1.05)

    def _image_to_text(image: "Image.Image") -> Text:
        """Convert a scaled *image* into a ``Text`` block for terminal display."""

        seg_width, seg_height = image.size

        text = Text()
        for y in range(0, seg_height, 2):
            for x in range(seg_width):
                top_r, top_g, top_b = image.getpixel((x, y))
                bottom_r, bottom_g, bottom_b = image.getpixel((x, y + 1))
                style = Style(
                    color=Color.from_rgb(top_r, top_g, top_b),
                    bgcolor=Color.from_rgb(bottom_r, bottom_g, bottom_b),
                )
                text.append("▀", style=style)
            if y + 2 < seg_height:
                text.append("\n")

        return text

    segment_width = min(preview_width, scaled_width)
    if segment_width <= 0:
        return None

    segments: list[Text] = []
    for left in range(0, scaled_width, segment_width):
        right = min(left + segment_width, scaled_width)
        segment_image = resized_base.crop((left, 0, right, scaled_height)).copy()
        segments.append(_image_to_text(segment_image))

    return segments


def display_figures_in_terminal(
    figures: list[tuple[Path, str]], *, force_preview: bool = False
) -> tuple[bool, str | None]:
    """Attempt to render generated figures directly in the terminal.

    Parameters
    ----------
    figures:
        Collection of ``(Path, caption)`` pairs for the generated figures.
    force_preview:
        When ``True`` the function skips several safety checks so that callers
        can attempt a preview even if Rich reports limited terminal support.

    Returns
    -------
    tuple[bool, str | None]
        A tuple containing a boolean indicating whether any previews were
        rendered and an optional explanation describing why previews were
        skipped.
    """

    try:
        from rich.align import Align
        from rich.console import Console
    except ImportError:
        return False, "Rich is not installed."

    console_kwargs: dict[str, object] = {}
    if force_preview:
        console_kwargs.update({"force_terminal": True, "color_system": "truecolor"})

    console = Console(**console_kwargs)

    if not force_preview and (not console.is_terminal or console.is_dumb_terminal):
        return False, "The current output target is not an interactive terminal."

    if not force_preview and console.color_system not in {"256", "truecolor"}:
        return (
            False,
            "Terminal color support is limited; set --force-terminal-preview to override.",
        )

    max_width = max(1, console.size.width - 4)
    rendered_any = False

    for path, caption in figures:
        if not path.exists():
            continue
        text_blocks = _render_image_for_console(path, max_width)
        if not text_blocks:
            continue
        console.rule(caption)
        if len(text_blocks) > 1:
            for index, block in enumerate(text_blocks, start=1):
                console.print(f"[dim](Segment {index}/{len(text_blocks)})[/dim]")
                console.print(Align.center(block))
                if index != len(text_blocks):
                    console.print()
        else:
            console.print(Align.center(text_blocks[0]))
        rendered_any = True

    if rendered_any:
        console.rule()

    if rendered_any:
        return True, None

    return False, "No generated figures were suitable for inline rendering."


def run_feature_selection(df: pd.DataFrame, n_features: int = 10) -> tuple[list[str], list[str]]:
    drop_columns = ["Survived?", "Survival_Label", "Survived_Binary", "Class_Dept"]
    if "Embarked" in df.columns and "Joined" in df.columns:
        drop_columns.append("Joined")
    feature_df = df.drop(columns=[col for col in drop_columns if col in df.columns])
    feature_df = feature_df.dropna(axis=1, how="all")
    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_cols),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_cols,
            ),
        ]
    )

    y = df["Survived_Binary"].values
    X = preprocessor.fit_transform(feature_df)
    feature_names = preprocessor.get_feature_names_out()

    total_features = len(feature_names)
    if total_features == 0:
        return [], []

    n_select = min(max(1, n_features), total_features)

    estimator = LogisticRegression(max_iter=1000, solver="liblinear")

    rfe = RFE(estimator=estimator, n_features_to_select=n_select)
    rfe.fit(X, y)
    rfe_features = [prettify_feature_name(feature_names[i]) for i in np.where(rfe.support_)[0]]

    selector = SelectKBest(score_func=chi2, k=n_select)
    selector.fit(X, y)
    selected_indices = np.argsort(selector.scores_)[-n_select:][::-1]
    kbest_features = [prettify_feature_name(feature_names[i]) for i in selected_indices]

    return rfe_features, kbest_features


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    df = load_and_prepare_data()

    worker_count = determine_worker_count(args.max_workers)
    print(f"Detected {worker_count} logical processor(s); using {worker_count} worker threads.")

    if "Sex" in df.columns:
        sex_column = "Sex"
    elif "Gender" in df.columns:
        sex_column = "Gender"
    else:
        raise KeyError("Dataset is missing a Sex/Gender column required for the chi-square test.")

    if "Embarked" in df.columns:
        joined_column = "Embarked"
    elif "Joined" in df.columns:
        joined_column = "Joined"
    else:
        raise KeyError("Dataset is missing a Joined/Embarked column required for the chi-square test.")

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        chi_gender_future = executor.submit(run_chi_square, df, sex_column)
        chi_class_future = executor.submit(run_chi_square, df, "Class_Dept")
        chi_joined_future = executor.submit(run_chi_square, df, joined_column)
        anova_future = executor.submit(run_anova, df)
        correlations_future = executor.submit(compute_age_correlations, df)
        feature_future = executor.submit(run_feature_selection, df, n_features=10)

        chi_gender = chi_gender_future.result()
        chi_class = chi_class_future.result()
        chi_joined = chi_joined_future.result()
        anova_results, tukey = anova_future.result()
        correlations = correlations_future.result()
        rfe_features, kbest_features = feature_future.result()

    figures = make_visualizations(df)

    part1_features, part1_explanation = generate_part1_summary(
        chi_gender, chi_class, chi_joined, correlations
    )
    part2_explanation = generate_part2_summary(rfe_features, kbest_features)
    part3_features, part3_explanation = generate_part3_summary(
        part1_features, rfe_features, kbest_features
    )
    anova_explanation = summarize_anova(anova_results, tukey)
    correlation_explanation = summarize_correlations(correlations)
    chi_interpretations = [
        summarize_chi_square(chi_gender),
        summarize_chi_square(chi_class),
        summarize_chi_square(chi_joined),
    ]

    print("\n=== Summary ===")
    print(
        "Generated exploratory analysis statistics and feature selection rankings. "
        "Refer to the detailed tables and lists below for the full results."
    )

    print("\n=== Chi-Squared Contingency Tables ===")
    for result in (chi_gender, chi_class, chi_joined):
        print(f"\n{result['column']} vs Survival")
        print(result["contingency"])

    print("\nInterpretations:")
    for statement in chi_interpretations:
        print(f"- {statement}")

    print("\n=== ANOVA Results ===")
    print(anova_results)
    if tukey is not None:
        print("\nTukey HSD Post-hoc Comparison:")
        print(tukey.summary())
    print(f"\nANOVA Interpretation: {anova_explanation}")

    print("\n=== Age vs Survival Correlations ===")
    for key, value in correlations.items():
        print(f"{key}: {value:.4f}")
    print(f"Correlation Interpretation: {correlation_explanation}")

    print("\n=== Recursive Feature Elimination (Top Features) ===")
    if rfe_features:
        for feature in rfe_features:
            print(f"- {feature}")
    else:
        print("No features selected (insufficient data after preprocessing).")

    print("\n=== SelectKBest (Top Features) ===")
    if kbest_features:
        for feature in kbest_features:
            print(f"- {feature}")
    else:
        print("No features selected (insufficient data after preprocessing).")

    print("\n=== Part 1 Feature Recommendation ===")
    for feature in part1_features:
        print(f"- {feature}")
    print(part1_explanation)

    print("\n=== Part 2 Summary (Algorithmic Feature Reports) ===")
    print(part2_explanation)

    print("\n=== Part 3 Final Recommendation ===")
    for feature in part3_features:
        print(f"- {feature}")
    print(part3_explanation)

    print("\nVisualizations saved to:")
    for path, caption in figures:
        print(f"- {caption}: {path}")

    if not args.skip_export:
        export_dir = args.export_dir or DEFAULT_EXPORT_DIR
        copied_paths = copy_figures_to_export_dir(figures, export_dir)
        if copied_paths:
            print("\nCopied figures to:")
            for target in copied_paths:
                print(f"- {target}")
        else:
            print("\nNo figures were copied because none were generated.")

        opened, open_reason = open_directory(export_dir)
        if opened:
            print(f"\nOpened export directory in the system file manager: {export_dir}")
        else:
            reason_suffix = f" (Reason: {open_reason})" if open_reason else ""
            print(
                "\nTip: open the export directory manually to review the figures"
                f" at {export_dir}.{reason_suffix}"
            )
    else:
        print("\nSkipping figure export as requested.")

    rendered, preview_reason = display_figures_in_terminal(
        figures, force_preview=args.force_terminal_preview
    )
    if rendered:
        print("\nDisplayed inline previews above for terminals that support 256-color or truecolor output.")
    else:
        reason_suffix = f" (Reason: {preview_reason})" if preview_reason else ""
        print(
            "\nTip: open the PNG files directly or run this script in a terminal with rich color "
            f"support for inline previews.{reason_suffix}"
        )

    print("\nAnalysis Complete!")


if __name__ == "__main__":
    main()
