# Thesis

[`Ali_Abuelkheir_thesis.pdf`](Ali_Abuelkheir_thesis.pdf) is the final submitted bachelor thesis from the German University in Cairo. It is the full write-up of the work in this repository.

It covers:

- **Problem framing:** asset-universe selection as its own stage before portfolio allocation, judged by how well it suits an investor's risk tolerance.
- **Literature review:** AI/ML asset preselection, investor-specific deep reinforcement learning, risk-tolerance finance, and classical and RL portfolio methods.
- **Data and features:** the Egyptian mixed-asset universe, point-in-time monthly features and leakage controls.
- **Method:** a month-level PPO agent with a masked shared scorer and a rank-plus-MSE reward.
- **Experiments:** framework comparison, feature ablations, PPO tuning and multi-seed reruns.
- **Results:** rank alignment, risk-bucket separation and bucket-method ablations on a held-out test window.
- **Limitations and future work:** return-aware suitability and live forward testing.

`assets/` holds the logos used on the title page. The LaTeX source isn't included.
