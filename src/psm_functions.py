"""
Propensity Score Matching utilities for causal inference
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy import stats


def estimate_propensity_scores(data, treatment_col, covariates, random_state=42):
    """
    Estimate propensity scores using logistic regression

    Parameters:
    -----------
    data : DataFrame
        Dataset containing treatment and covariates
    treatment_col : str
        Name of treatment column
    covariates : list
        List of covariate column names
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    propensity_scores : array
        Estimated propensity scores
    model : LogisticRegression
        Fitted logistic regression model
    scaler : StandardScaler
        Fitted scaler for covariates
    """
    X = data[covariates].values
    y = data[treatment_col].values

    # Standardize covariates
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit logistic regression
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_scaled, y)

    # Calculate propensity scores
    propensity_scores = model.predict_proba(X_scaled)[:, 1]

    return propensity_scores, model, scaler


def calculate_smd(data, treatment_col, covariates):
    """
    Calculate Standardized Mean Difference for covariates

    SMD = (mean_treated - mean_control) / pooled_std

    Parameters:
    -----------
    data : DataFrame
        Dataset containing treatment and covariates
    treatment_col : str
        Name of treatment column
    covariates : list
        List of covariate column names

    Returns:
    --------
    smd_results : dict
        Dictionary with covariate names as keys and dict of statistics as values
    """
    smd_results = {}

    for var in covariates:
        treated_data = data[data[treatment_col] == 1][var]
        control_data = data[data[treatment_col] == 0][var]

        mean_treated = treated_data.mean()
        mean_control = control_data.mean()
        var_treated = treated_data.var()
        var_control = control_data.var()

        pooled_std = np.sqrt((var_treated + var_control) / 2)
        smd = (mean_treated - mean_control) / pooled_std if pooled_std > 0 else 0

        smd_results[var] = {
            'smd': smd,
            'mean_treated': mean_treated,
            'mean_control': mean_control,
            'std_treated': np.sqrt(var_treated),
            'std_control': np.sqrt(var_control)
        }

    return smd_results


def nearest_neighbor_matching(treated_data, control_data, ps_col, n_neighbors=1):
    """
    Perform nearest neighbor matching based on propensity scores

    Parameters:
    -----------
    treated_data : DataFrame
        Data for treated units
    control_data : DataFrame
        Data for control units
    ps_col : str
        Name of propensity score column
    n_neighbors : int
        Number of control units to match to each treated unit

    Returns:
    --------
    matched_data : DataFrame
        Combined dataset of matched treated and control units
    distances : array
        Distances between matched pairs
    """
    # Prepare propensity scores for matching
    ps_treated = treated_data[ps_col].values.reshape(-1, 1)
    ps_control = control_data[ps_col].values.reshape(-1, 1)

    # Find nearest neighbors
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm='ball_tree')
    nn.fit(ps_control)
    distances, indices = nn.kneighbors(ps_treated)

    # Create matched control group
    matched_control = control_data.iloc[indices.flatten()].copy()
    matched_treated = treated_data.copy()

    # Add match distance
    matched_treated['match_distance'] = distances.flatten() if n_neighbors == 1 else distances.mean(axis=1)
    matched_control['match_distance'] = distances.flatten() if n_neighbors == 1 else np.repeat(distances.mean(axis=1), n_neighbors)

    # Combine matched pairs
    matched_data = pd.concat([matched_treated, matched_control], ignore_index=True)

    return matched_data, distances


def estimate_att(matched_data, treatment_col, outcome_col):
    """
    Estimate Average Treatment Effect on the Treated (ATT)

    Parameters:
    -----------
    matched_data : DataFrame
        Matched dataset
    treatment_col : str
        Name of treatment column
    outcome_col : str
        Name of outcome column

    Returns:
    --------
    results : dict
        Dictionary containing ATT, standard error, confidence intervals, and p-value
    """
    outcome_treated = matched_data[matched_data[treatment_col] == 1][outcome_col]
    outcome_control = matched_data[matched_data[treatment_col] == 0][outcome_col]

    # Calculate ATT
    att = outcome_treated.mean() - outcome_control.mean()

    # Standard error
    se = np.sqrt(outcome_treated.var()/len(outcome_treated) +
                 outcome_control.var()/len(outcome_control))

    # 95% confidence interval
    ci_lower = att - 1.96 * se
    ci_upper = att + 1.96 * se

    # T-test
    t_stat, p_value = stats.ttest_ind(outcome_treated, outcome_control)

    results = {
        'att': att,
        'se': se,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        't_stat': t_stat,
        'p_value': p_value,
        'n_treated': len(outcome_treated),
        'n_control': len(outcome_control),
        'mean_treated': outcome_treated.mean(),
        'mean_control': outcome_control.mean()
    }

    return results


def check_common_support(data, treatment_col, ps_col, trim=True):
    """
    Check and optionally enforce common support

    Parameters:
    -----------
    data : DataFrame
        Dataset with treatment and propensity scores
    treatment_col : str
        Name of treatment column
    ps_col : str
        Name of propensity score column
    trim : bool
        Whether to trim observations outside common support

    Returns:
    --------
    data_cs : DataFrame
        Dataset with common support enforced (if trim=True)
    support_info : dict
        Information about common support region
    """
    ps_treated = data[data[treatment_col] == 1][ps_col]
    ps_control = data[data[treatment_col] == 0][ps_col]

    min_treated = ps_treated.min()
    max_treated = ps_treated.max()
    min_control = ps_control.min()
    max_control = ps_control.max()

    # Common support region
    min_ps = max(min_treated, min_control)
    max_ps = min(max_treated, max_control)

    support_info = {
        'treated_range': (min_treated, max_treated),
        'control_range': (min_control, max_control),
        'common_support': (min_ps, max_ps),
        'n_original': len(data)
    }

    if trim:
        data_cs = data[(data[ps_col] >= min_ps) & (data[ps_col] <= max_ps)].copy()
        support_info['n_after_trim'] = len(data_cs)
        support_info['n_dropped'] = len(data) - len(data_cs)
    else:
        data_cs = data.copy()
        support_info['n_after_trim'] = len(data)
        support_info['n_dropped'] = 0

    return data_cs, support_info


def sensitivity_analysis(treated_data, control_data, ps_col, outcome_col,
                        treatment_col, k_values=[1, 2, 3, 4]):
    """
    Perform sensitivity analysis with different matching ratios

    Parameters:
    -----------
    treated_data : DataFrame
        Data for treated units
    control_data : DataFrame
        Data for control units
    ps_col : str
        Name of propensity score column
    outcome_col : str
        Name of outcome column
    treatment_col : str
        Name of treatment column
    k_values : list
        List of k values for k:1 matching

    Returns:
    --------
    sensitivity_results : list
        List of dictionaries with results for each k
    """
    sensitivity_results = []

    for k in k_values:
        # Perform matching
        matched_data, _ = nearest_neighbor_matching(treated_data, control_data, ps_col, k)

        # Estimate ATT
        results = estimate_att(matched_data, treatment_col, outcome_col)

        sensitivity_results.append({
            'Matching Ratio': f'1:{k}',
            'k': k,
            'ATT': results['att'],
            'SE': results['se'],
            'CI Lower': results['ci_lower'],
            'CI Upper': results['ci_upper'],
            'P-value': results['p_value']
        })

    return sensitivity_results


def create_balance_table(smd_before, smd_after, covariates):
    """
    Create a formatted balance table

    Parameters:
    -----------
    smd_before : dict
        SMD results before matching
    smd_after : dict
        SMD results after matching
    covariates : list
        List of covariate names

    Returns:
    --------
    balance_df : DataFrame
        Formatted balance table
    """
    balance_data = []

    for var in covariates:
        balance_data.append({
            'Variable': var,
            'SMD Before': smd_before[var]['smd'],
            'SMD After': smd_after[var]['smd'],
            'Abs SMD Before': abs(smd_before[var]['smd']),
            'Abs SMD After': abs(smd_after[var]['smd']),
            'Improvement': abs(smd_before[var]['smd']) - abs(smd_after[var]['smd'])
        })

    balance_df = pd.DataFrame(balance_data)

    # Summary statistics
    avg_abs_smd_before = balance_df['Abs SMD Before'].mean()
    avg_abs_smd_after = balance_df['Abs SMD After'].mean()
    pct_improvement = (avg_abs_smd_before - avg_abs_smd_after) / avg_abs_smd_before * 100

    summary = {
        'avg_abs_smd_before': avg_abs_smd_before,
        'avg_abs_smd_after': avg_abs_smd_after,
        'pct_improvement': pct_improvement,
        'n_good_balance_before': (balance_df['Abs SMD Before'] < 0.1).sum(),
        'n_good_balance_after': (balance_df['Abs SMD After'] < 0.1).sum(),
        'total_covariates': len(covariates)
    }

    return balance_df, summary
