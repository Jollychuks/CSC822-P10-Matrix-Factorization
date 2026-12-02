# Clean reproducible run, team-aligned

Open `notebook/Matrix_Factorization_Colab_Notebook.ipynb` in Colab and upload the
**complete independent project ZIP** on the first code cell.
Each execution creates its own temporary workspace; no Google Drive mounts,
results from past Colab runs, or previously saved checkpoints are imported.

Run notebook cells from top to bottom. It will download MovieLens-100K,
run tests, execute four independent experiments sequentially, show tables and
graphs, evaluate frozen validation-selected models only at the final step,
and export all newly generated outputs and checkpoints as a ZIP.

The four experiments can also be executed independently as command-line modules,
and can be rerun in separate Colab sessions without reading each other's results.
The final test is the sole intentional dependency on the tuning experiment.

GitHub: keep source code and lightweight READMEs. Do not commit large datasets,
trained model checkpoints, generated plots or CSVs. Compare conflicting model
interfaces carefully before merging branches.
