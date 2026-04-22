#Vendor Invoice Intelligence System
**Freight Cost Prediction & Invoice Risk Flagging**
## Table of Contents
<a href="#project-overview">Project Overview</a>
<a href="#business-objectives">Business Objectives</a>
<a href="#data-sources">Data Sources</a>
<a href="#eda">Exploratory Data Analysis</a>
<a href="#models-used">Models Used</a>
<a href="#metrics">Evaluation Metrics</a>
<a href="#application">Application</a>
<a href="#project-structure">Project Structure</a>
<a href="#how-to-run-this-project">How to Run This Project</a>
<a href="#author--contact">Author & Contact</a>
<h2><a class="anchor" id="project-overview"></a> Project Overview/h2
This project implements an **end-to-end machine learning system** designed to support finance teams by:
1. **Predicting expected freight cost** for vendor invoices.
2. **Flagging high-risk invoices that require manual review due to abnormal cost, freight, or operational patterns.
<h2><a class="anchor" id="business-objectives"></a> Business Objectives</h2>
<h1>1. Freight Cost Prediction (Regression)</h1>

<h2>Objective:</h2>
<p>
  Predict the expected freight cost for a vendor invoice using quantity,
  invoice value, and historical behavior.
</p>

<h2>Why it matters:</h2>
<ul>
  <li>Freight is a non-trivial component of landed cost.</li>
  <li>Poor freight estimation impacts margin analysis and budgeting.</li>
  <li>Early prediction improves procurement planning and vendor negotiation.</li>
</ul>
<h1>2. Invoice Risk Flagging (Classification)</h1>

<h2>Objective:</h2>
<p>
  Predict whether a vendor invoice should be flagged for manual approval
  due to abnormal cost, freight, or delivery patterns.
</p>

<h2>Why it matters:</h2>
<ul>
  <li>Manual invoice review does not scale.</li>
  <li>Financial leakage often occurs in large or complex invoices.</li>
  <li>Early risk detection improves audit efficiency and operational control.</li>
</ul>
<h1>📂 Data Sources</h1>

<p>
  Data is stored in a relational SQLite database (<b>inventory.db</b>)
  with the following tables:
</p>

<ul>
  <li><b>vendor_invoice</b> – Invoice-level financial and timing data</li>
  <li><b>purchases</b> – Item-level purchase details</li>
  <li><b>purchase_prices</b> – Reference purchase prices</li>
  <li><b>begin_inventory</b>, <b>end_inventory</b> – Inventory snapshots</li>
</ul>

<p>
  SQL aggregation is used to generate invoice-level features.
</p>

<h1>📊 Exploratory Data Analysis (EDA)</h1>

<p>
  EDA focuses on business-driven questions, such as:
</p>

<ul>
  <li>Do flagged invoices have higher financial exposure?</li>
  <li>Does freight scale linearly with quantity?</li>
  <li>Does freight cost depend on quantity?</li>
</ul>

<p>
  Statistical tests (t-tests) are used to confirm that flagged invoices
  differ meaningfully from normal invoices.
</p>
<h1>🤖 Models Used</h1>

<h2>Regression (Freight Prediction)</h2>
<ul>
  <li>Linear Regression (baseline)</li>
  <li>Decision Tree Regressor</li>
  <li>Random Forest Regressor (final model)</li>
</ul>

<h2>Classification (Invoice Flagging)</h2>
<ul>
  <li>Logistic Regression (baseline)</li>
  <li>Decision Tree Classifier</li>
  <li>Random Forest Classifier (final model with GridSearchCV)</li>
</ul>

<p>
  Hyperparameter tuning is performed using GridSearchCV with F1-score
  to handle class imbalance.
</p>

<h1>📈 Evaluation Metrics</h1>

<h2>Freight Prediction</h2>
<ul>
  <li>MAE</li>
  <li>RMSE</li>
  <li>R² Score</li>
</ul>

<h2>Invoice Flagging</h2>
<ul>
  <li>Accuracy</li>
  <li>Precision, Recall, F1-score</li>
  <li>Classification report</li>
</ul>
<h1>🖥️ End-to-End Application</h1>

<p>
  A Streamlit application demonstrates the complete pipeline:
</p>

<ul>
  <li>Input invoice details</li>
  <li>Predict expected freight</li>
  <li>Flag invoices in real time</li>
  <li>Provide human-readable explanations</li>
</ul>