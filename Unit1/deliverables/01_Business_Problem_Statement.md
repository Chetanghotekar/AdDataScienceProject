# Business Problem Statement: Employee Attrition & Retention Analytics

**Project Title:** Employee Attrition Problem Definition and Planning  
**Course / Track:** Advanced Data Science (Unit 1)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Status:** Completed Baseline Problem Definition & Strategy Formulation  

---

## 1. Executive Summary & Context

Voluntary employee turnover represents one of the most critical, silent value-destroyers in modern enterprises. Across global technology, research, and corporate sectors, replacing a knowledge worker costs between **50% and 200% of that employee's annual salary** when factoring in direct recruitment expenses, signing bonuses, vacancy coverage, and onboarding downtime.

Beyond the direct balance-sheet losses, attrition creates severe second-order disruptions:
- **Loss of Institutional Knowledge:** Proprietary operational tacit knowledge, codebase familiarity, and client-relationship continuity walk out the door.
- **Team Burnout Contagion:** Remaining team members absorb unallocated workloads, triggering cascading demoralization and secondary resignations.
- **Project Delays:** Engineering deadlines slip, customer delivery cycles lengthen, and sales pipeline momentum slows.

The objective of this initiative is to transition the People Operations (HR) division from **reactive exit-interview firefighting** to **proactive, machine-learning-driven retention intelligence**.

---

## 2. Business Case for HR Analytics

Human Resources organizations traditionally rely on lag indicators (e.g., annual employee satisfaction surveys and exit interview transcripts) collected after an employee has already decided to depart. 

Modern HR analytics evolves across four progressive maturity tiers:
1. **Descriptive Analytics:** *"What happened?"* — Tracking trailing attrition rates, department headcounts, and average tenure.
2. **Diagnostic Analytics:** *"Why did it happen?"* — Identifying retrospective root causes such as low salary increases or excessive overtime.
3. **Predictive Analytics (The Goal of this Project):** *"Who is at risk of leaving, and when?"* — Utilizing machine learning classifiers to score individual flight-risk probabilities 3 to 6 months before an employee resigns.
4. **Prescriptive Analytics:** *"What specific action will retain them?"* — Generating customized retention interventions (compensation review, mentorship, manager transition, project reassignment) tailored to each individual's key risk factors.

---

## 3. Impact Analysis of Employee Attrition

| Impact Dimension | Operational Manifestation | Financial / Organizational Cost |
| :--- | :--- | :--- |
| **Direct Replacement Cost** | Agency recruiting fees, advertising, interviewing hours, background checks, signing bonuses. | \$15,000 – \$60,000 per mid-tier professional (\$75k–\$120k salary). |
| **Productivity Deficit** | New hires take 6 to 9 months to reach 100% operational proficiency. | Lost output equivalent to 50–70% of first-year salary. |
| **Institutional Memory Drain** | Domain expertise, architecture history, and client trust are lost. | Client churn, delayed software releases, increased defect rates. |
| **Culture & Morale Erosion** | Surviving teammates experience stress from covering extra responsibilities. | Multiplier effect increasing team-level turnover by 15–25%. |

---

## 4. Key Business Stakeholders & Personas

Understanding stakeholder requirements is vital to ensure our predictive system produces actionable insights rather than academic predictions:

1. **Chief Human Resources Officer (CHRO):**
   - *Objective:* Lower overall voluntary organizational attrition from 16.1% to under 11.5% over the fiscal year.
   - *Needs:* Executive dashboards highlighting macro flight drivers, department hotspots, and measurable ROI of retention initiatives.

2. **HR Business Partners (HRBPs):**
   - *Objective:* Intervene proactively with at-risk high-performers.
   - *Needs:* Individual flight risk scorecards with feature attribution (e.g., SHAP explanations showing *why* an employee is flagged) to design personalized retention plans.

3. **Line Managers & Department Heads:**
   - *Objective:* Maintain project delivery velocity and retain critical subject matter experts.
   - *Needs:* Early-warning alerts regarding work-life balance strain, overtime accumulation, and compensation stagnation within their teams.

4. **Chief Financial Officer (CFO):**
   - *Objective:* Maximize ROI on human capital expenditure and reduce external agency recruitment spend.
   - *Needs:* Financial justification: ensuring retention bonuses or promotions target individuals who are both flight risks and high business-value contributors.

5. **Employees:**
   - *Objective:* Career progression, equitable compensation, psychological safety, and sustainable work-life balance.
   - *Needs:* Ethical governance guaranteeing that flight risk predictions are used solely to **support and develop** employees rather than marginalize or penalize them.

---

## 5. Strategic Employee Retention Framework

An effective predictive model must pair directly with targeted organizational interventions:

```
+-----------------------------------------------------------------------------------+
|                           Targeted Retention Playbook                             |
+-----------------------------------------------------------------------------------+
| Identified Risk Factor      | Proactive HR / Managerial Intervention              |
+-----------------------------+-----------------------------------------------------+
| Severe OverTime (>30% rate) | Workload redistribution, mandatory time-off buffer, |
|                             | headcount authorization for bottlenecks             |
| Below-Market Monthly Income | Market compensation benchmark review, equity grant, |
|                             | retention bonus adjustment                          |
| Role / Promotion Stagnation | Cross-department transfer, leadership development   |
| (>3-5 years no promotion)   | track, individual career progression milestones     |
| Poor Work-Life Balance      | Flexible remote work options, wellness allowances,   |
|                             | core-hour boundaries                                |
| Low Job Involvement / Stagn | Mentorship pairing, high-impact project rotation,   |
|                             | upskilling certification sponsorships               |
+-----------------------------------------------------------------------------------+
```

---

## 6. Business Problem Formulation & Machine Learning Translation

### Business Objective
Identify employees with a high probability of voluntary resignation at least 90 days prior to departure, allowing HRBPs and managers sufficient lead time to execute targeted retention strategies and decrease voluntary turnover by at least **25% annually**.

### Machine Learning Formulation
- **Learning Paradigm:** Supervised Binary Classification.
- **Unit of Analysis:** Individual employee snapshot at period $t$.
- **Target Variable ($Y$):** `Attrition` $\in \{0, 1\}$
  - $Y = 1$ (Positive Class): Employee leaves voluntarily within the observation window.
  - $Y = 0$ (Negative Class): Employee remains with the organization.
- **Feature Vector ($X$):** 31 actionable demographic, compensation, operational, satisfaction, and career velocity attributes.

---

## 7. Business & Machine Learning KPIs

### Primary Business KPIs
1. **Voluntary Attrition Rate (%):**
   $$\text{Attrition Rate} = \frac{\text{Voluntary Departures in Period}}{\text{Average Total Headcount}} \times 100$$
   *Baseline:* **16.12%** | *Target:* **$\le 11.0\%$**
2. **Cost of Turnover Avoided (\$):**
   $$\text{Savings} = (\text{True Positives Retained}) \times (\text{Average Replacement Cost}) - (\text{Cost of Retention Interventions})$$
3. **Intervention Success Rate (%):**
   Percentage of flagged at-risk employees who accept a retention offer and remain past 12 months.

### Machine Learning Optimization KPIs
Because missing a departing employee (False Negative) costs \$30,000+ while offering a retention conversation to an employee who was not planning to leave (False Positive) costs only modest management time:
- **Recall (Sensitivity) for Class 1 (Departed):** Target $\ge 80\%$.
- **Precision-Recall AUC (PR-AUC):** Essential due to the **16% : 84% class imbalance**.
- **$F_2$-Score:** Prioritizes Recall twice as heavily as Precision:
  $$F_2 = 5 \cdot \frac{\text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$$
- **ROC-AUC Score:** Target $\ge 0.85$.

---

## 8. Summary of Deliverables & Project Integration
This problem statement forms the operational foundation for Unit 1. It directly motivates the data validation rules in the **Feature Dictionary**, the empirical metrics audited in the **Dataset Report**, the pipeline stages in the **Workflow Diagram**, and the fairness safeguards detailed in the **Ethics Report**.
