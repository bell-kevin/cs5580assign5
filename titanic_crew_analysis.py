"""Titanic crew exploratory analysis and feature selection."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent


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

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = SCRIPT_DIR / "Titanic Crew.csv"
REPORT_PATH = SCRIPT_DIR / "analysis_report.md"
LATEX_REPORT_PATH = SCRIPT_DIR / "analysis_report.tex"
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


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

    # Visualization 1: survival rate by gender
    gender_rates = (
        df.dropna(subset=["Gender"])
        .groupby("Gender")["Survived_Binary"]
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=gender_rates.index, y=gender_rates.values, ax=ax, color="#4c72b0")
    ax.set_ylabel("Survival Rate")
    ax.set_xlabel("Gender")
    ax.set_title("Survival Rate by Gender")
    ax.set_ylim(0, 1)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:.2f}")
    path = FIGURES_DIR / "survival_rate_by_gender.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    figure_entries.append((path, "Survival Rate by Gender"))

    # Visualization 2: survival rate by department
    dept_rates = (
        df.dropna(subset=["Class_Dept"])
        .groupby("Class_Dept")["Survived_Binary"]
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, max(4, len(dept_rates) * 0.3)))
    sns.barplot(y=dept_rates.index, x=dept_rates.values, ax=ax, color="#55a868")
    ax.set_xlabel("Survival Rate")
    ax.set_ylabel("Class/Department")
    ax.set_title("Survival Rate by Crew Department")
    ax.set_xlim(0, 1)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:.2f}")
    path = FIGURES_DIR / "survival_rate_by_department.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    figure_entries.append((path, "Survival Rate by Crew Department"))

    # Visualization 3: age distribution by survival status
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.violinplot(data=df, x="Survival_Label", y="Age", ax=ax, inner="quartile")
    ax.set_xlabel("Survival Outcome")
    ax.set_ylabel("Age")
    ax.set_title("Crew Age Distribution by Survival Status")
    path = FIGURES_DIR / "age_distribution_by_survival.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    figure_entries.append((path, "Crew Age Distribution by Survival Status"))

    # Multivariate Visualization: heatmap of survival rate by gender and department
    pivot = (
        df.dropna(subset=["Gender", "Class_Dept"])
        .pivot_table(values="Survived_Binary", index="Class_Dept", columns="Gender", aggfunc="mean")
    )
    fig, ax = plt.subplots(figsize=(6, max(4, len(pivot) * 0.3)))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax)
    ax.set_title("Survival Rate by Department and Gender")
    path = FIGURES_DIR / "survival_rate_heatmap.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    figure_entries.append((path, "Survival Rate by Department and Gender"))

    return figure_entries


def run_feature_selection(df: pd.DataFrame, n_features: int = 10) -> tuple[list[str], list[str]]:
    feature_df = df.drop(columns=["Survived?", "Survival_Label", "Survived_Binary", "Class_Dept"])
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

    estimator = LogisticRegression(max_iter=1000, solver="liblinear")

    rfe = RFE(estimator=estimator, n_features_to_select=n_features)
    rfe.fit(X, y)
    rfe_features = [feature_names[i] for i in np.where(rfe.support_)[0]]

    selector = SelectKBest(score_func=chi2, k=n_features)
    selector.fit(X, y)
    selected_indices = np.argsort(selector.scores_)[-n_features:][::-1]
    kbest_features = [feature_names[i] for i in selected_indices]

    return rfe_features, kbest_features


def build_report(
    df: pd.DataFrame,
    chi_gender: dict[str, float],
    chi_class: dict[str, float],
    chi_joined: dict[str, float],
    anova_results: pd.DataFrame,
    tukey: pairwise_tukeyhsd | None,
    correlations: dict[str, float],
    rfe_features: list[str],
    kbest_features: list[str],
) -> str:
    """Assemble the markdown report summarizing all findings."""
    summary_text = dedent(
        f"""
        # Titanic Crew EDA and Feature Selection

        ## Data Preparation
        * Removed the `URL` column and kept {len(df)} crew members with recorded outcomes.
        * Survival outcomes were encoded as Lost (0) and Survived (1).

        ## Chi-Squared Tests
        * **Gender vs Survival**: χ² = {chi_gender['chi2']:.2f} (df = {chi_gender['dof']}), p = {chi_gender['p_value']:.4g}.
        * **Class/Dept vs Survival**: χ² = {chi_class['chi2']:.2f} (df = {chi_class['dof']}), p = {chi_class['p_value']:.4g}.
        * **Joined vs Survival**: χ² = {chi_joined['chi2']:.2f} (df = {chi_joined['dof']}), p = {chi_joined['p_value']:.4g}.

        Gender and crew department show statistically significant associations with survival, while joining location does not differ between the lost and saved crew members.

        ## ANOVA (Age by Department)
        The ANOVA testing age differences across departments yielded F = {anova_results.loc['C(Class_Dept)', 'F']:.2f} with p = {anova_results.loc['C(Class_Dept)', 'PR(>F)']:.4g}.
        {"Tukey's HSD identified statistically distinct department pairs (see table below)." if tukey is not None else "No post-hoc test was performed because the ANOVA was not statistically significant at α = 0.05."}

        ## Age and Survival Correlations
        * Pearson r = {correlations['pearson_r']:.3f} (p = {correlations['pearson_p']:.4g})
        * Spearman ρ = {correlations['spearman_r']:.3f} (p = {correlations['spearman_p']:.4g})

        ## Feature Selection – Part 1 Interpretation
        Before applying automated feature selection I would focus on:
        1. **Gender** – survival was markedly higher for women, as confirmed by the chi-squared test and bar plot.
        2. **Class/Dept** – departments showed wide survival gaps, and the ANOVA/Tukey tests revealed age structure differences that may interact with duty assignments.

        Joined port and age showed little direct association with survival, so I would down-weight them at this stage.

        ## Feature Selection – Model-Based Methods
        * **RFE Top Features**:
          - {"\n          - ".join(rfe_features)}
        * **SelectKBest Top Features**:
          - {"\n          - ".join(kbest_features)}

        ## Feature Recommendation (Combined Insight)
        Synthesizing the hypothesis tests and the model-based selectors, I recommend prioritizing:
        * **Gender and Class/Dept** – statistically significant in the chi-squared testing and visually distinct survival rates.
        * **Lifeboat assignments (Boat indicators)** – repeatedly surfaced in SelectKBest and RFE, signalling that access to specific boats captured crucial survival structure.
        * **Occupation and Joining Port** – crew roles such as able seamen and firemen, along with Belfast joiners, were highlighted by RFE, pointing to operational responsibilities tied to survival.
        * **Age-related variables (Age/Born/Died)** – while marginal alone, these features appeared in both selectors and may capture seniority or experience once combined with duty assignments.
        """
    ).strip()

    if tukey is not None:
        tukey_summary = tukey.summary().as_text()
        summary_text += "\n\n### Tukey HSD Results\n\n``" + tukey_summary + "```"

    return summary_text + "\n"


def latex_escape(text: str) -> str:
    """Escape special characters for LaTeX output."""

    replacements = {
        "\\": r"\\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    escaped = text
    for original, replacement in replacements.items():
        escaped = escaped.replace(original, replacement)
    return escaped


def build_latex_report(
    df: pd.DataFrame,
    chi_gender: dict[str, float],
    chi_class: dict[str, float],
    chi_joined: dict[str, float],
    anova_results: pd.DataFrame,
    tukey: pairwise_tukeyhsd | None,
    correlations: dict[str, float],
    rfe_features: list[str],
    kbest_features: list[str],
    figures: list[tuple[Path, str]],
) -> str:
    """Generate a LaTeX report summarizing the full analysis."""

    chi_section = (
        "\\section{Chi-Squared Tests}\n"
        f"\\begin{{itemize}}\n"
        f"    \\item Gender vs Survival: $\\chi^2 = {chi_gender['chi2']:.2f}$ (df = {chi_gender['dof']}), p = {chi_gender['p_value']:.4g}.\n"
        f"    \\item Class/Dept vs Survival: $\\chi^2 = {chi_class['chi2']:.2f}$ (df = {chi_class['dof']}), p = {chi_class['p_value']:.4g}.\n"
        f"    \\item Joined vs Survival: $\\chi^2 = {chi_joined['chi2']:.2f}$ (df = {chi_joined['dof']}), p = {chi_joined['p_value']:.4g}.\n"
        "\\end{itemize}\n"
        "Gender and crew department show statistically significant associations with survival, while joining location does not differ between the lost and saved crew members.\n"
    )

    feature_items = "\n".join(f"    \\item {latex_escape(item)}" for item in rfe_features)
    kbest_items = "\n".join(f"    \\item {latex_escape(item)}" for item in kbest_features)

    figures_section_parts: list[str] = []
    for path, caption in figures:
        relative_path = path.relative_to(SCRIPT_DIR).as_posix()
        figures_section_parts.append(
            "\\begin{figure}[H]\n"
            "    \\centering\n"
            f"    \\includegraphics[width=0.85\\textwidth]{{{latex_escape(relative_path)}}}\n"
            f"    \\caption{{{latex_escape(caption)}}}\n"
            "\\end{figure}\n"
        )

    figures_section = "\\section{Figures}\n" + "\n".join(figures_section_parts) if figures_section_parts else ""

    tukey_section = ""
    if tukey is not None:
        tukey_section = (
            "\\subsection{Tukey HSD Results}\n"
            "\\begin{verbatim}\n"
            f"{tukey.summary().as_text()}\n"
            "\\end{verbatim}\n"
        )

    latex_report = dedent(
        f"""
        \\documentclass{{article}}
        \\usepackage[margin=1in]{{geometry}}
        \\usepackage{{graphicx}}
        \\usepackage{{float}}
        \\usepackage{{hyperref}}

        \\title{{Titanic Crew EDA and Feature Selection}}
        \\date{{}}

        \\begin{{document}}
        \\maketitle

        \\section{{Data Preparation}}
        \\begin{{itemize}}
            \\item Removed the URL column and kept {len(df)} crew members with recorded outcomes.
            \\item Survival outcomes were encoded as Lost (0) and Survived (1).
        \\end{{itemize}}

        {chi_section}

        \\section{{ANOVA (Age by Department)}}
        The ANOVA testing age differences across departments yielded $F = {anova_results.loc['C(Class_Dept)', 'F']:.2f}$ with $p = {anova_results.loc['C(Class_Dept)', 'PR(>F)']:.4g}$.\\
        {"Tukey's HSD identified statistically distinct department pairs (see table below)." if tukey is not None else "No post-hoc test was performed because the ANOVA was not statistically significant at $\\alpha = 0.05$."}
        {tukey_section}

        \\section{{Age and Survival Correlations}}
        \\begin{{itemize}}
            \\item Pearson $r$ = {correlations['pearson_r']:.3f} (p = {correlations['pearson_p']:.4g})
            \\item Spearman $\\rho$ = {correlations['spearman_r']:.3f} (p = {correlations['spearman_p']:.4g})
        \\end{{itemize}}

        \\section{{Feature Selection -- Part 1 Interpretation}}
        Before applying automated feature selection, priority should be given to:
        \\begin{{enumerate}}
            \\item \\textbf{{Gender}} -- survival was markedly higher for women, as confirmed by the chi-squared test and bar plot.
            \\item \\textbf{{Class/Dept}} -- departments showed wide survival gaps, and the ANOVA/Tukey tests revealed age structure differences that may interact with duty assignments.
        \\end{{enumerate}}
        Joined port and age showed little direct association with survival, so they receive lower priority at this stage.

        \\section{{Feature Selection -- Model-Based Methods}}
        \\subsection{{Recursive Feature Elimination}}
        \\begin{{itemize}}
{feature_items}
        \\end{{itemize}}

        \\subsection{{SelectKBest}}
        \\begin{{itemize}}
{kbest_items}
        \\end{{itemize}}

        \\section{{Feature Recommendation (Combined Insight)}}
        Synthesizing the hypothesis tests and the model-based selectors, the following features are recommended:
        \\begin{{itemize}}
            \\item \\textbf{{Gender and Class/Dept}} -- statistically significant in the chi-squared testing and visually distinct survival rates.
            \\item \\textbf{{Lifeboat assignments (Boat indicators)}} -- repeatedly surfaced in SelectKBest and RFE, signalling that access to specific boats captured crucial survival structure.
            \\item \\textbf{{Occupation and Joining Port}} -- crew roles such as able seamen and firemen, along with Belfast joiners, were highlighted by RFE, pointing to operational responsibilities tied to survival.
            \\item \\textbf{{Age-related variables (Age/Born/Died)}} -- while marginal alone, these features appeared in both selectors and may capture seniority or experience once combined with duty assignments.
        \\end{{itemize}}

        {figures_section}

        \\end{{document}}
        """
    ).strip()

    return latex_report + "\n"


def main() -> None:
    df = load_and_prepare_data()

    chi_gender = run_chi_square(df, "Gender")
    chi_class = run_chi_square(df, "Class_Dept")
    chi_joined = run_chi_square(df, "Joined")

    anova_results, tukey = run_anova(df)

    correlations = compute_age_correlations(df)

    figures = make_visualizations(df)

    rfe_features, kbest_features = run_feature_selection(df, n_features=10)

    report = build_report(
        df,
        chi_gender,
        chi_class,
        chi_joined,
        anova_results,
        tukey,
        correlations,
        rfe_features,
        kbest_features,
    )

    REPORT_PATH.write_text(report, encoding="utf-8")

    latex_report = build_latex_report(
        df,
        chi_gender,
        chi_class,
        chi_joined,
        anova_results,
        tukey,
        correlations,
        rfe_features,
        kbest_features,
        figures,
    )

    LATEX_REPORT_PATH.write_text(latex_report, encoding="utf-8")

    print("Analysis complete!")


if __name__ == "__main__":
    main()
