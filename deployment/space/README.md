---
title: Payment Fraud Scoring
sdk: docker
app_port: 7860
colorFrom: green
colorTo: blue
---

# Payment fraud scoring demo

Enter a fictional payment amount and product code to score it with the project's two-feature logistic regression baseline. Use `/docs` for the FastAPI schema and interactive requests. The main [research project](https://github.com/shrutidoshi94/payment-fraud-classifier) evaluates a richer ensemble that requires historical transaction and identity features.

The Space build needs `app.py`, `index.html`, `Dockerfile`, `requirements.txt`, this README, and the small fitted `model.json` generated locally by the repository export script. The Space does not need any Kaggle CSVs.
