# Does Smoking Cessation Cause Weight Gain? A Causal Inference Analysis

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/jupyter-notebooks-orange.svg)](https://jupyter.org/)

A rigorous causal inference analysis using **Propensity Score Matching (PSM)** to estimate the effect of smoking cessation on weight gain using the NHEFS dataset.

---

## Executive Summary

**Key Finding:** Smoking cessation causes statistically significant weight gain. Using propensity score matching to control for confounding, this analysis estimates that individuals who quit smoking gain **3.55 kg more weight** (95% CI: [2.55, 4.55], p < 0.0001) compared to those who continue smoking.

**Why This Matters:**
- Weight gain is a commonly cited barrier to quitting smoking
- Understanding the magnitude helps design better cessation interventions
- Informs cost-benefit analysis of tobacco control programs
- Supports evidence-based patient counseling
- Effect is clinically meaningful but modest compared to health benefits of quitting

---

## Research Question

**Does smoking cessation cause weight gain, and if so, by how much?**

This is a causal question that cannot be answered with simple comparisons because:
- People who quit smoking differ systematically from those who don't
- Selection bias confounds naive estimates
- We need rigorous causal inference methods to address this

---

## Dataset

### NHEFS (National Health and Nutrition Examination Survey Epidemiologic Follow-up Study)

**Source:** Harvard Causal Inference Book ([link](https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/))

**Description:**
- Longitudinal health survey following participants from 1971 to 1982
- 1,534 observations with complete data for analysis
- US adults aged 25-74 at baseline
- 391 individuals quit smoking (25.5%), 1,143 continued (74.5%)

**Key Variables:**
- **Treatment:** `qsmk` - Quit smoking between baseline and follow-up (binary)
- **Outcome:** `wt82_71` - Weight change from 1971 to 1982 (kg)
- **Confounders:** Age, sex, race, education, baseline weight, smoking intensity, exercise, etc.

**Citation:**
> Hernán MA, Robins JM. *Causal Inference: What If*. Boca Raton: Chapman & Hall/CRC, 2020.

---

## Methodology

### Propensity Score Matching (PSM)

**What is PSM?**

Propensity Score Matching is a statistical technique that reduces selection bias in observational studies by:
1. **Estimating** the probability of treatment (quitting) given observed characteristics
2. **Matching** treated individuals to similar control individuals based on these probabilities
3. **Comparing** outcomes on the matched sample to estimate causal effects

**Why PSM?**
- Creates "pseudo-randomization" by balancing treatment and control groups
- Intuitive and interpretable for stakeholders
- Nonparametric (doesn't assume linear relationships)
- Industry standard for causal inference in observational studies

### Implementation Steps

1. **Propensity Score Estimation**
   - Logistic regression modeling probability of quitting
   - Include key confounders: demographics, baseline health, smoking history

2. **Common Support Check**
   - Ensure overlap in propensity score distributions
   - Trim observations outside overlap region if necessary

3. **1:1 Nearest Neighbor Matching**
   - Match each quitter to most similar non-quitter
   - Based on propensity score distance

4. **Balance Assessment**
   - Calculate Standardized Mean Differences (SMD) for all covariates
   - Verify substantial improvement after matching (target: |SMD| < 0.1)

5. **Treatment Effect Estimation**
   - Calculate Average Treatment Effect on Treated (ATT)
   - Statistical inference with confidence intervals

6. **Sensitivity Analysis**
   - Test robustness to different matching specifications

### Key Assumptions

- **Unconfoundedness:** All important confounders are observed and measured
- **Common Support:** Overlap in propensity score distributions exists
- **SUTVA:** No interference between individuals; consistent treatment definition

---

## Key Results

### Covariate Balance

Matching substantially improved balance across all confounders:
- Average |SMD| reduced by **83.7%** after matching (0.148 → 0.024)
- All covariates achieved excellent balance (|SMD| < 0.1)
- Treatment and control groups now comparable on observed characteristics
- 391 matched pairs with average matching distance of 0.0006

![Covariate Balance](results/figures/03_covariate_balance.png)

*Love plot showing standardized mean differences before (red) and after (green) matching. Points closer to zero indicate better balance.*

### Propensity Score Distribution

Strong common support with good overlap between treatment and control groups:

![Propensity Scores](results/figures/01_propensity_score_distribution.png)

*Propensity score distributions showing overlap between those who quit smoking (red) and those who didn't (blue).*

### Treatment Effect

**Average Treatment Effect on Treated (ATT):**
- **Estimated effect: 3.55 kg** weight gain from quitting smoking
- **95% Confidence Interval: [2.55, 4.55] kg**
- **Statistical significance: p < 0.0001** (highly significant)
- T-statistic: 6.943
- Standard error: 0.51

**Comparison:**
- Naive estimate (before matching): 2.53 kg (biased downward)
- Causal estimate (after matching): 3.55 kg (unbiased)

![Treatment Effect](results/figures/04_treatment_effect.png)

*Treatment effect estimate with 95% confidence interval.*

### Interpretation

Individuals who quit smoking gain approximately **3.5 kg more weight** compared to those who continue smoking, after controlling for baseline differences in age, sex, race, education, smoking history, exercise, and other confounders.

This effect is:
- **Highly statistically significant** (p < 0.0001)
- **Clinically meaningful** but **modest** compared to health benefits of quitting
- **Robust** to different matching specifications (1:1, 1:2, 1:3, 1:4 ratios)
- **Consistent with existing literature** (typical range: 3-5 kg)

---

## Project Structure

```
smoking-cessation-causal-analysis/
├── README.md                          # Project documentation (this file)
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                        # Git ignore rules
│
├── data/
│   ├── raw/                          # Original NHEFS data (not tracked)
│   ├── processed/                    # Cleaned analysis dataset
│   └── data_sources.md               # Data provenance and links
│
├── notebooks/
│   ├── 01-data-exploration.ipynb     # EDA and data understanding
│   └── 02-causal-analysis.ipynb      # PSM implementation and results
│
├── src/
│   ├── __init__.py                   # Package initialization
│   ├── psm_functions.py              # Reusable PSM utilities
│   └── visualization.py              # Plotting functions
│
└── results/
    ├── figures/                      # Publication-quality plots
    └── tables/                       # Results tables
```

---

## How to Reproduce This Analysis

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/smoking-cessation-causal-analysis.git
cd smoking-cessation-causal-analysis
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required Python Version:** 3.8+

**Key Libraries:**
- `pandas`, `numpy` - Data manipulation
- `scikit-learn` - Machine learning (propensity scores, matching)
- `statsmodels` - Statistical models
- `matplotlib`, `seaborn` - Visualization
- `scipy` - Statistical tests
- `jupyter` - Interactive notebooks

### 3. Run Notebooks

Execute notebooks in order:

```bash
jupyter notebook
```

1. **01-data-exploration.ipynb** - Dataset exploration and cleaning
2. **02-causal-analysis.ipynb** - PSM implementation and treatment effect estimation

**Expected Runtime:** ~5-10 minutes total

---

## Technologies Used

- **Python 3.8+** - Programming language
- **Jupyter Notebook** - Interactive development
- **pandas** - Data manipulation
- **scikit-learn** - Propensity score estimation and matching
- **matplotlib/seaborn** - Publication-quality visualizations
- **statsmodels** - Statistical inference
- **scipy** - Statistical tests

---

## Implications

### Healthcare

**Clinical Practice:**
- Set realistic expectations: 3.5 kg weight gain is typical after quitting (range: 2.5-4.5 kg)
- Integrate weight management into smoking cessation programs
- Counsel patients that weight gain is far less harmful than continued smoking
- Use evidence-based estimate to reduce anxiety about post-cessation weight gain

**Health Systems:**
- Allocate resources for combined cessation + weight management programs
- Track both smoking status and weight in program evaluations
- Incorporate weight gain costs into economic evaluations

### Public Policy

**Tobacco Control:**
- Design programs that proactively address weight concerns
- Include weight management components in cessation initiatives
- Use findings to refine cost-benefit analyses of tobacco control policies

**Health Promotion:**
- Adopt integrated approach to smoking cessation and obesity prevention
- Target resources to populations most likely to experience weight gain

### Financial Sector

**Insurance & Risk Modeling:**
- Model long-term health costs accounting for both smoking and weight
- Design wellness programs addressing multiple risk factors
- Improve behavioral prediction for risk forecasting

---

## Limitations

1. **Unobserved Confounding**
   - Results assume all important confounders are observed
   - Genetics, psychological factors, or other unmeasured variables could bias estimates
   - This is inherent to all observational studies

2. **Generalizability**
   - Findings apply to NHEFS population (US adults in 1970s-1980s)
   - May not generalize to modern populations or other countries
   - Weight change patterns may differ with contemporary cessation methods

3. **Measurement**
   - Self-reported weight and smoking status
   - Potential for recall bias or social desirability bias

4. **Selection Bias**
   - Results estimate ATT (effect on those who quit), not ATE (population average)
   - Only applies to successful quitters, not those who attempted but failed

5. **Long-term Effects**
   - Analysis examines ~10-year follow-up
   - Longer-term weight trajectories may differ

---

## Future Work

### Immediate Extensions
- Heterogeneous treatment effects by subgroups (age, sex, baseline smoking intensity)
- Alternative methods comparison (Inverse Probability Weighting, doubly robust estimation)
- Additional outcomes (BMI, blood pressure, cholesterol)

### Advanced Extensions
- Machine learning for propensity scores (random forests, gradient boosting)
- Causal machine learning (causal forests, meta-learners)
- Mediation analysis (mechanisms: diet, exercise, metabolic changes)
- Interactive dashboard (Streamlit or Plotly Dash)

---

## References

### Academic Papers

**Propensity Score Matching:**
- Rosenbaum, P. R., & Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika*, 70(1), 41-55.

**Smoking and Weight Gain:**
- Aubin, H. J., et al. (2012). Weight gain in smokers after quitting cigarettes: meta-analysis. *BMJ*, 345, e4439.
- Filozof, C., et al. (2004). Smoking cessation and weight gain. *Obesity Reviews*, 5(2), 95-103.

**Causal Inference:**
- Hernán, M. A., & Robins, J. M. (2020). *Causal Inference: What If*. Chapman & Hall/CRC. [Free online](https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/)

### Online Resources

- [Python Causality Handbook](https://matheusfacure.github.io/python-causality-handbook/)
- [NHEFS Data Documentation](https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/)

---

## Author

**Your Name** | [LinkedIn](https://linkedin.com/in/yourprofile) | [Email](mailto:your.email@example.com)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- Harvard School of Public Health for making NHEFS data publicly available
- Miguel Hernán and James Robins for their excellent textbook on causal inference
- The open-source Python community for excellent statistical computing tools

---

## Questions or Feedback?

Feel free to open an issue or reach out directly. This project was created as a portfolio demonstration of causal inference skills in health economics.

**Keywords:** Causal Inference, Propensity Score Matching, Health Economics, Observational Studies, Smoking Cessation, Weight Gain, Python, Data Science
