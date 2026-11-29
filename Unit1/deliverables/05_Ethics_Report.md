# Ethics Report: Responsible AI Governance in Predictive HR Analytics

**Project Title:** Employee Attrition Problem Definition and Planning  
**Course / Track:** Advanced Data Science (Unit 1)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Standard:** IEEE Global AI Ethics Standards & EU AI Act High-Risk Employment AI Guidelines  

---

## 1. Executive Statement & Ethical Imperative

Deploying predictive algorithms within human capital management directly influences employee careers, livelihoods, compensation, and psychological well-being. Under the **European Union Artificial Intelligence Act (EU AI Act)**, machine learning systems used in **employment, worker management, and access to self-employment** are explicitly designated as **High-Risk AI Systems**.

Therefore, the objective of our predictive attrition model must strictly adhere to an ethical charter: **to support, retain, and develop employees, never to monitor, penalize, or preemptively disadvantage them.**

---

## 2. Protected Demographic Attributes & Bias Auditing

The IBM HR dataset includes demographic attributes that are legally protected under civil rights and equal employment legislation (e.g., U.S. Title VII of the Civil Rights Act, Equal Pay Act, Age Discrimination in Employment Act - ADEA, and international labor standards):

| Demographic Attribute | Legal / Ethical Classification | Baseline Sample Distribution | Potential Bias / Risk Exposure | Mandatory Governance Safeguard |
| :--- | :--- | :--- | :--- | :--- |
| **`Gender`** | Protected Characteristic | Female: 588 (40.0%)<br>Male: 882 (60.0%) | Historical gender wage gaps or unequal promotion velocity could cause the model to learn historical systemic bias as an attrition pattern. | Disparate Impact audit across model predictions. Gender will NOT be utilized as a direct decision lever for negative outcomes. |
| **`Age`** | Protected Characteristic (ADEA: Age $\ge 40$) | Range: 18 – 60 years<br>Median: 36.0 years | Model may associate younger age with flight risk, leading managers to withhold career development or project assignments from young talent. | Enforce Equal Opportunity across age cohorts (<30, 30–45, >45). |
| **`MaritalStatus`** | Sensitive Demographic Attribute | Married: 673 (45.8%)<br>Single: 470 (32.0%)<br>Divorced: 327 (22.2%) | Single employees exhibit 25.5% attrition vs 12.5% for married/divorced. Algorithms may penalize single workers by tagging them with higher unearned flight risk. | Prevent single status from serving as a proxy to deny flexible work arrangements or promotions. |

---

## 3. Algorithmic Fairness Metrics & Mathematical Definitions

To ensure the model does not propagate or amplify bias against protected groups ($A \in \{0, 1\}$), the modeling pipeline will evaluate the following formal fairness constraints:

### 1. Demographic Parity (Statistical Parity)
The probability of being flagged as a flight risk ($\hat{Y} = 1$) should be independent of group membership $A$:
$$P(\hat{Y} = 1 \mid A = 0) \approx P(\hat{Y} = 1 \mid A = 1)$$
We enforce the **Four-Fifths (80%) Rule**:
$$\text{Disparate Impact Ratio} = \frac{P(\hat{Y} = 1 \mid A = \text{Unprivileged})}{P(\hat{Y} = 1 \mid A = \text{Privileged})} \ge 0.80$$

### 2. Equal Opportunity (Equal False Negative Rates)
The model must identify actual departing employees with equal sensitivity across demographic groups:
$$P(\hat{Y} = 1 \mid Y = 1, A = 0) = P(\hat{Y} = 1 \mid Y = 1, A = 1)$$
This ensures that retention interventions are equally offered to all demographic groups when they are genuinely at risk.

### 3. Predictive Parity (Equal Positive Predictive Value)
The precision of a flight-risk alert must be consistent across groups:
$$P(Y = 1 \mid \hat{Y} = 1, A = 0) = P(Y = 1 \mid \hat{Y} = 1, A = 1)$$

---

## 4. The "Self-Fulfilling Prophecy" & Negative Feedback Loops

A dangerous behavioral failure mode in HR predictive analytics is the **Self-Fulfilling Prophecy (Pygmalion / Golem Effect)**:

```
[ Predictive Model flags Employee X as high flight risk ]
                         │
                         ▼
[ Manager subconsciously views Employee X as "on their way out" ]
                         │
                         ▼
[ Manager reallocates key projects, mentorship & bonuses away from X ]
                         │
                         ▼
[ Employee X experiences alienation, stagnation, and disenfranchisement ]
                         │
                         ▼
[ Employee X resigns voluntarily ]
                         │
                         ▼
[ Resignation falsely "validates" the model's accuracy in retraining data! ]
```

### Mitigation Protocol:
1. **Access Restriction:** Individual flight-risk probability scores must **never be directly exposed to line managers**.
2. **HRBP Mediation:** Scores are restricted to trained HR Business Partners who specialize in constructive retention conversations without disclosing algorithmic labels to the employee or manager.
3. **Double-Blind Audits:** Track career outcomes of flagged vs. non-flagged cohorts to ensure flagged individuals do not experience promotion slowdowns.

---

## 5. Prohibited Uses of the Predictive System (Hard Red Lines)

The following operational practices are strictly prohibited in the charter of this project:

1. **Preemptive Bonus or Stock Option Denial:** Management shall not deny earned bonuses, equity grants, or salary raises on the basis of high predicted flight risk.
2. **Discriminatory Layoff Selection:** Flight-risk scores shall never be used as criteria for workforce downsizing or restructuring decisions.
3. **Invasive Surveillance Integration:** The model shall rely strictly on structural HR metrics (tenure, compensation, survey ratings). It shall **never ingest intrusive surveillance feeds** (e.g., keystroke loggers, webcam monitoring, email sentiment analysis, or personal social media browsing).
4. **Autonomous Administrative Decisions:** Fully autonomous actions based on algorithmic scores without human review are forbidden. Every intervention requires human empathy, context, and confirmation.

---

## 6. Worker Privacy, Transparency & Regulatory Compliance

### General Data Protection Regulation (GDPR) & Workplace Privacy
- **Article 22 (Automated Individual Decision-Making):** Employees maintain the legal right not to be subjected to decisions based solely on automated processing.
- **Article 13–15 (Right to Explanation):** Employees are entitled to meaningful information regarding the logic and variables involved in any workforce predictive evaluation.
- **Data Minimization:** Only attributes strictly necessary for organizational retention modeling are stored and processed. Constant and sensitive surrogate identifiers (`EmployeeNumber`) are eliminated.

### Model Explainability via SHAP (SHapley Additive exPlanations)
To satisfy the "Right to Explanation" and empower HRBPs with actionable levers, the system will decompose predictions into feature-level attribution plots. For example, instead of a black-box output of *"82% Flight Risk"*, the system outputs:
> *"Employee risk is primarily driven by: +35% due to 60+ hours of Overtime, +20% due to 4 years without role advancement, -15% mitigated by strong equity stock options."*

---

## 7. Ethical Governance Checklist for Project Progression

- [x] Protected attributes identified and isolated for bias auditing (`Gender`, `Age`, `MaritalStatus`).
- [x] Zero-variance and non-predictive personal identifiers eliminated from training data.
- [x] Anti-surveillance policy codified (no keystroke, web-tracking, or private communication ingestion).
- [x] Prohibited punitive actions established (no bonus denial, no layoff targeting).
- [x] Mandatory Human-in-the-Loop (HITL) architecture adopted; scores restricted to HRBPs.
- [x] Fair AI evaluation framework locked: Demographic Parity $\ge 0.80$ and Equalized Opportunity across protected classes.
