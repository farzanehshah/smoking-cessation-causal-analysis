"""
Visualization utilities for causal inference analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set consistent style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11


def plot_propensity_distribution(df, treatment_col, ps_col, save_path=None):
    """
    Plot propensity score distributions by treatment group

    Parameters:
    -----------
    df : DataFrame
        Dataset containing treatment and propensity scores
    treatment_col : str
        Name of treatment column
    ps_col : str
        Name of propensity score column
    save_path : str, optional
        Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ps_treated = df[df[treatment_col] == 1][ps_col]
    ps_control = df[df[treatment_col] == 0][ps_col]

    # Histogram
    ax1 = axes[0]
    ax1.hist(ps_control, bins=30, alpha=0.6, label='Control', color='blue', edgecolor='black')
    ax1.hist(ps_treated, bins=30, alpha=0.6, label='Treated', color='red', edgecolor='black')
    ax1.set_xlabel('Propensity Score')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Propensity Score Distribution', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.axvline(ps_control.mean(), color='blue', linestyle='--', linewidth=2, alpha=0.7)
    ax1.axvline(ps_treated.mean(), color='red', linestyle='--', linewidth=2, alpha=0.7)

    # Jitter plot
    ax2 = axes[1]
    np.random.seed(42)
    jitter = 0.05
    y_control = np.random.normal(0, jitter, size=len(ps_control))
    y_treated = np.random.normal(1, jitter, size=len(ps_treated))
    ax2.scatter(ps_control, y_control, alpha=0.3, s=20, color='blue', label='Control')
    ax2.scatter(ps_treated, y_treated, alpha=0.3, s=20, color='red', label='Treated')
    ax2.set_xlabel('Propensity Score')
    ax2.set_ylabel('Treatment Status')
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Control', 'Treated'])
    ax2.set_title('Common Support Region', fontsize=14, fontweight='bold')
    ax2.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    return fig


def plot_covariate_balance(smd_before, smd_after, covariates, save_path=None):
    """
    Create Love plot showing covariate balance before and after matching

    Parameters:
    -----------
    smd_before : dict
        Dictionary of SMD values before matching {var: {'smd': value}}
    smd_after : dict
        Dictionary of SMD values after matching
    covariates : list
        List of covariate names
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    smd_before_vals = [smd_before[var]['smd'] for var in covariates]
    smd_after_vals = [smd_after[var]['smd'] for var in covariates]
    y_pos = np.arange(len(covariates))

    # Plot before and after
    ax.scatter(smd_before_vals, y_pos, color='red', s=100, alpha=0.6,
               label='Before Matching', marker='o')
    ax.scatter(smd_after_vals, y_pos, color='green', s=100, alpha=0.6,
               label='After Matching', marker='s')

    # Connect with lines
    for i in range(len(covariates)):
        ax.plot([smd_before_vals[i], smd_after_vals[i]], [y_pos[i], y_pos[i]],
                'k-', alpha=0.3, linewidth=1)

    # Reference lines
    ax.axvline(0, color='black', linestyle='-', linewidth=1)
    ax.axvline(-0.1, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='|SMD| = 0.1')
    ax.axvline(0.1, color='gray', linestyle='--', linewidth=1, alpha=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(covariates)
    ax.set_xlabel('Standardized Mean Difference', fontsize=12)
    ax.set_title('Covariate Balance: Before vs After Matching', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    return fig


def plot_treatment_effect(att, ci_lower, ci_upper, control_mean, treated_mean,
                         p_value=None, save_path=None):
    """
    Visualize treatment effect with confidence intervals

    Parameters:
    -----------
    att : float
        Average Treatment Effect on Treated
    ci_lower : float
        Lower bound of 95% CI
    ci_upper : float
        Upper bound of 95% CI
    control_mean : float
        Mean outcome for control group
    treated_mean : float
        Mean outcome for treated group
    p_value : float, optional
        P-value from statistical test
    save_path : str, optional
        Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    labels = ['Control', 'Treated']
    means = [control_mean, treated_mean]
    colors = ['#3498db', '#e74c3c']

    # Bar plot
    ax1 = axes[0]
    bars = ax1.bar(labels, means, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Mean Outcome', fontsize=12)
    ax1.set_title('Outcome by Treatment Status', fontsize=14, fontweight='bold')
    ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)

    for bar, mean in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width()/2, mean + 0.5, f'{mean:.2f}',
                ha='center', va='bottom', fontweight='bold')

    # Treatment effect with CI
    ax2 = axes[1]
    ax2.errorbar([0], [att], yerr=[[att-ci_lower], [ci_upper-att]],
                fmt='o', markersize=12, capsize=10, capthick=2,
                color='#e74c3c', ecolor='#e74c3c', linewidth=2)
    ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlim(-0.5, 0.5)
    ax2.set_xticks([0])
    ax2.set_xticklabels(['ATT'])
    ax2.set_ylabel('Treatment Effect', fontsize=12)
    ax2.set_title('Average Treatment Effect on Treated\\n(with 95% CI)',
                 fontsize=14, fontweight='bold')
    ax2.text(0.05, att, f'{att:.2f}\\n[{ci_lower:.2f}, {ci_upper:.2f}]',
            fontsize=11, fontweight='bold')

    if p_value is not None:
        ax2.text(0, ci_lower - 0.5, f'p = {p_value:.4f}',
                ha='center', fontsize=10, style='italic')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    return fig


def plot_outcome_distributions(outcome_control, outcome_treated, save_path=None):
    """
    Plot outcome distributions for treatment and control groups

    Parameters:
    -----------
    outcome_control : Series or array
        Outcome values for control group
    outcome_treated : Series or array
        Outcome values for treated group
    save_path : str, optional
        Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    labels = ['Control', 'Treated']
    colors = ['#3498db', '#e74c3c']

    # Box plots
    ax1 = axes[0]
    bp = ax1.boxplot([outcome_control, outcome_treated], labels=labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax1.set_ylabel('Outcome', fontsize=12)
    ax1.set_title('Outcome Distribution by Treatment', fontsize=14, fontweight='bold')
    ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax1.grid(axis='y', alpha=0.3)

    # Histograms
    ax2 = axes[1]
    ax2.hist(outcome_control, bins=25, alpha=0.6, label='Control',
            color=colors[0], edgecolor='black')
    ax2.hist(outcome_treated, bins=25, alpha=0.6, label='Treated',
            color=colors[1], edgecolor='black')
    ax2.axvline(outcome_control.mean(), color=colors[0], linestyle='--', linewidth=2)
    ax2.axvline(outcome_treated.mean(), color=colors[1], linestyle='--', linewidth=2)
    ax2.set_xlabel('Outcome', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Outcome Distribution (Matched Sample)', fontsize=14, fontweight='bold')
    ax2.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    return fig


def plot_sensitivity_analysis(sensitivity_results, save_path=None):
    """
    Visualize sensitivity analysis results

    Parameters:
    -----------
    sensitivity_results : list of dict
        List of dictionaries with keys: 'Matching Ratio', 'ATT', 'CI Lower', 'CI Upper'
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    y_pos = np.arange(len(sensitivity_results))
    atts = [r['ATT'] for r in sensitivity_results]
    errors_lower = [r['ATT'] - r['CI Lower'] for r in sensitivity_results]
    errors_upper = [r['CI Upper'] - r['ATT'] for r in sensitivity_results]
    labels = [r['Matching Ratio'] for r in sensitivity_results]

    ax.errorbar(atts, y_pos, xerr=[errors_lower, errors_upper],
                fmt='o', markersize=10, capsize=8, capthick=2, linewidth=2)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Treatment Effect', fontsize=12)
    ax.set_ylabel('Matching Specification', fontsize=12)
    ax.set_title('Sensitivity Analysis: Treatment Effect Estimates',
                fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    return fig
