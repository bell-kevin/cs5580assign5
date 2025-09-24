# Titanic Crew EDA and Feature Selection

## Data Preparation
* Removed the `URL` column and kept 891 crew members with recorded outcomes.
* Survival outcomes were encoded as Lost (0) and Survived (1).

## Chi-Squared Tests
* **Gender vs Survival**: χ² = 48.43 (df = 1), p = 3.418e-12.
* **Class/Dept vs Survival**: χ² = 82.97 (df = 7), p = 3.404e-15.
* **Joined vs Survival**: χ² = 0.00 (df = 1), p = 1.

Gender and crew department show statistically significant associations with survival, while joining location does not differ between the lost and saved crew members.

## ANOVA (Age by Department)
The ANOVA testing age differences across departments yielded F = 7.43 with p = 1.065e-08.
Tukey's HSD identified statistically distinct department pairs (see table below).

## Age and Survival Correlations
* Pearson r = -0.006 (p = 0.8559)
* Spearman ρ = -0.002 (p = 0.9442)

## Feature Selection – Part 1 Interpretation
Before applying automated feature selection I would focus on:
1. **Gender** – survival was markedly higher for women, as confirmed by the chi-squared test and bar plot.
2. **Class/Dept** – departments showed wide survival gaps, and the ANOVA/Tukey tests revealed age structure differences that may interact with duty assignments.

Joined port and age showed little direct association with survival, so I would down-weight them at this stage.

## Feature Selection – Model-Based Methods
* **RFE Top Features**:
  - numeric__Born
  - numeric__Died
  - numeric__Age
  - categorical__Class/Dept_Deck Crew
  - categorical__Class/Dept_Victualling Crew
  - categorical__Joined_Belfast
  - categorical__Occupation_Able Seaman
  - categorical__Occupation_Fireman
  - categorical__Boat_11
  - categorical__Nationality_Irish
* **SelectKBest Top Features**:
  - numeric__Died
  - categorical__Boat_11
  - categorical__Boat_15
  - categorical__Class/Dept_Deck Crew
  - categorical__Boat_13
  - categorical__Gender_Female
  - categorical__Boat_B
  - categorical__Occupation_Stewardess
  - categorical__Boat_9
  - categorical__Occupation_Able Seaman

## Feature Recommendation (Combined Insight)
Synthesizing the hypothesis tests and the model-based selectors, I recommend prioritizing:
* **Gender and Class/Dept** – statistically significant in the chi-squared testing and visually distinct survival rates.
* **Lifeboat assignments (Boat indicators)** – repeatedly surfaced in SelectKBest and RFE, signalling that access to specific boats captured crucial survival structure.
* **Occupation and Joining Port** – crew roles such as able seamen and firemen, along with Belfast joiners, were highlighted by RFE, pointing to operational responsibilities tied to survival.
* **Age-related variables (Age/Born/Died)** – while marginal alone, these features appeared in both selectors and may capture seniority or experience once combined with duty assignments.

### Tukey HSD Results

```                           Multiple Comparison of Means - Tukey HSD, FWER=0.05                           
=========================================================================================================
             group1                           group2              meandiff p-adj   lower    upper  reject
---------------------------------------------------------------------------------------------------------
                       Deck Crew       Deck Crew Titanic Officers   2.8491   0.99  -7.3286 13.0269  False
                       Deck Crew                 Engineering Crew  -2.4489 0.5317  -6.3077  1.4098  False
                       Deck Crew Engineering Crew Substitute Crew  -2.8528 0.9671 -11.1338  5.4282  False
                       Deck Crew                 Restaurant Staff   -8.544    0.0 -13.3513 -3.7367   True
                       Deck Crew                 Victualling Crew  -1.1273 0.9855  -4.9053  2.6508  False
                       Deck Crew    Victualling Crew Postal Clerk   5.8241 0.8542  -6.7538 18.4021  False
                       Deck Crew Victualling Crew Substitute Crew   1.7241    1.0 -17.6841 21.1324  False
      Deck Crew Titanic Officers                 Engineering Crew  -5.2981 0.7094 -14.9606  4.3645  False
      Deck Crew Titanic Officers Engineering Crew Substitute Crew  -5.7019  0.844 -17.8283  6.4245  False
      Deck Crew Titanic Officers                 Restaurant Staff -11.3931 0.0143 -21.4721 -1.3142   True
      Deck Crew Titanic Officers                 Victualling Crew  -3.9764  0.915  -13.607  5.6542  False
      Deck Crew Titanic Officers    Victualling Crew Postal Clerk    2.975  0.999 -12.4094 18.3594  False
      Deck Crew Titanic Officers Victualling Crew Substitute Crew   -1.125    1.0 -22.4594 20.2094  False
                Engineering Crew Engineering Crew Substitute Crew  -0.4038    1.0  -8.0428  7.2351  False
                Engineering Crew                 Restaurant Staff   -6.095    0.0  -9.6851  -2.505   True
                Engineering Crew                 Victualling Crew   1.3217 0.4859  -0.6912  3.3345  False
                Engineering Crew    Victualling Crew Postal Clerk   8.2731 0.4378  -3.8918 20.4379  False
                Engineering Crew Victualling Crew Substitute Crew   4.1731 0.9979   -14.97 23.3162  False
Engineering Crew Substitute Crew                 Restaurant Staff  -5.6912 0.4032 -13.8504  2.4681  False
Engineering Crew Substitute Crew                 Victualling Crew   1.7255 0.9973   -5.873   9.324  False
Engineering Crew Substitute Crew    Victualling Crew Postal Clerk   8.6769 0.5815  -5.5241 22.8779  False
Engineering Crew Substitute Crew Victualling Crew Substitute Crew   4.5769 0.9975 -15.9205 25.0743  False
                Restaurant Staff                 Victualling Crew   7.4167    0.0   3.9136 10.9198   True
                Restaurant Staff    Victualling Crew Postal Clerk  14.3681 0.0117     1.87 26.8663   True
                Restaurant Staff Victualling Crew Substitute Crew  10.2681 0.7433  -9.0885 29.6247  False
                Victualling Crew    Victualling Crew Postal Clerk   6.9514  0.661  -5.1881 19.0909  False
                Victualling Crew Victualling Crew Substitute Crew   2.8514 0.9998 -16.2756 21.9784  False
   Victualling Crew Postal Clerk Victualling Crew Substitute Crew     -4.1 0.9994 -26.6782 18.4782  False
---------------------------------------------------------------------------------------------------------
```
