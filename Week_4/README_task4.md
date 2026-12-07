# Component C (Group 4) - Step 4, Task 4: map the published papers

```bash
pip install pandas numpy
cd src
python task4_map_papers.py          # reads ../data, writes ../results
```

| Folder | Content |
|---|---|
| `data/` | `audit_merged.csv` (Component D, Group 8's repo), `task3_logistic_coefficients.csv` (our Task 3 fit), `task2_calculator_table.csv` (our Task 2 table) |
| `results/` | `mapping.csv` (all 107 papers), `task4_headline.csv`, `task4_indeterminate_reasons.csv`, `task4_by_protocol.csv` |
| `src/` | `task4_map_papers.py` |
| `docs/` | `task4_summary.md` (headline, flags, what to say when presenting) |

`mapping.csv` holds paper_id, sample_size, protocol, observed_gap, estimated_reliability, verdict and flags, plus the sample size used, Nadeau-Bengio power (k-fold papers only), the verdict at 0.70 / 0.80 / 0.90, and the original protocol. Indeterminate papers are in the same file, with the reasons in `flags`. Rules and our own decisions are listed at the top of the script.
