# ChurnLens

**See which customers are about to leave, and exactly why.**

**[Try the live app](https://churn-radar-v1.streamlit.app/)**

![ChurnLens](images/app.png)

## What it does
Enter a customer's profile and ChurnLens returns:
- a **risk score** from 0 to 100%
- a **risk level** (low, medium, high)
- the **top reasons** behind the score, so your team knows what to fix, not just who to call

**Try it:** set a new customer on a month-to-month contract with fiber internet and electronic check, then switch to a two-year contract and watch the risk drop.

## Why it matters
Winning back a customer who has already left is expensive. ChurnLens flags them early, so you can send an offer while they're still there. The same approach works for any subscription business: telecom, SaaS, banking, streaming.

## Results
Tested on 1,409 customers the model had never seen:

> It flagged 38% of customers and **caught 77% of the ones who actually left**, about twice as good as contacting people at random.

## What drives churn
- **Month-to-month contracts:** 43% churn, versus 3% on two-year plans
- **New customers:** 47% churn in the first year, versus 10% after four years
- **Electronic check payers:** 45% churn, versus 15-19% for other methods

![What drives churn](images/shap_summary.png)

## Under the hood
Python, XGBoost, SHAP, SQL, Streamlit, Plotly

Trained on the public IBM Telco dataset (7,043 customers). The full analysis is in [`notebooks/`](notebooks/).

## Run it yourself
```bash
git clone https://github.com/hussnainshah/churn-lens.git
cd churn-lens
pip install -r requirements.txt
streamlit run app/app.py
```

## Built by
**Husnain Shah** | [GitHub](https://github.com/hussnainshah)
