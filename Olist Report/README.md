# Olist report: supporting files

Data: Olist Brazilian E-Commerce public dataset (Kaggle olistbr/brazilian-ecommerce), CSVs downloaded 2 Dec 2026 from github.com/olist/work-at-olist-data (datasets/ folder), identical row counts to Kaggle.

Run order (Python 3, pandas, statsmodels, unidecode), with DATA = folder of the CSVs and OUT = an output folder:
1. build.py DATA OUT   - builds the order-level table (orders.pkl) and the exclusion log
2. kpi.py OUT          - baseline KPIs and seller/category concentration
3. obj.py OUT          - Objective 1 segments, Objective 2 delivery vs reviews + regressions
4. obj34.py OUT        - Objective 3 seller scorecard, Objective 4 repeat purchase + cohorts
5. text.py OUT         - Objective 5 review themes and lexicon sentiment
6. robust.py DATA OUT  - sensitivity checks

tables/ holds the outputs used in the report (CSV for Excel / R Commander).
