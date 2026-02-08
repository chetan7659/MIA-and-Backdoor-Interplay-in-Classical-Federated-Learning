# Creating a Jupyter notebook file that summarizes experiment plots and metrics.
# This will write the notebook to the project folder: notebooks/analysis_summary.ipynb
# It includes embedded images from results/plots and a link to the uploaded PDF at /mnt/data/...

import os, nbformat, json
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

ROOT = os.path.abspath(os.path.join(os.getcwd()))
notebooks_dir = os.path.join(ROOT, "notebooks")
os.makedirs(notebooks_dir, exist_ok=True)
nb_path = os.path.join(notebooks_dir, "analysis_summary.ipynb")

# Paths to expected plot files (relative to notebook)
plots_rel = {
    "training": "../results/plots/training_history.png",
    "mia_l2": "../results/plots/mia_l2_signature.png",
    "mia_cosine": "../results/plots/mia_cosine_delta.png",
    "norms": "../results/plots/update_norms.png"
}

# Path to metrics
metrics_rel = "../results/metrics/run_history.json"
mia_rel = "../results/metrics/mia_metrics.json"
# Uploaded project PDF path (from conversation history)
uploaded_pdf_path = "/mnt/data/Federated Learning (FL) Overview.pdf"

nb = new_notebook()
cells = []

# Title
cells.append(new_markdown_cell("# Federated FL — Analysis Summary\n\nThis notebook summarizes training results, membership-inference observability, and tampered-update analysis. Use the cells below to view plots and inspect metrics."))

# Link to PDF
cells.append(new_markdown_cell(f"**Reference project writeup (uploaded PDF):**\n\n[FL Project Overview]({uploaded_pdf_path})\n\n*(If your environment doesn't render the file link, open the PDF directly from the path above.)"))

# Plots section (markdown with images)
md_plots = "## Plots\n\n"
for title, path in plots_rel.items():
    md_plots += f"### {title.replace('_',' ').title()}\n\n"
    md_plots += f"![{title}]({path})\n\n"
cells.append(new_markdown_cell(md_plots))

# Add a code cell to load and display run history
code_history = f"""# Load and show run history (JSON)\nimport json, os, pandas as pd\nhist_path = os.path.join(os.path.dirname('..'), '{metrics_rel}')\n# allow direct relative path\nhist_path = '{metrics_rel}'\nif os.path.exists(hist_path):\n    with open(hist_path, 'r') as fh:\n        history = json.load(fh)\n    df = pd.DataFrame(history)\n    display(df.head())\nelse:\n    print('Run history not found at', hist_path)\n"""
cells.append(new_code_cell(code_history))

# Code cell to load and display MIA metrics (if present)
code_mia = f"""# Load and show MIA metrics (JSON)\nimport json, os, pandas as pd\nmia_path = '{mia_rel}'\nif os.path.exists(mia_path):\n    with open(mia_path, 'r') as fh:\n        mia = json.load(fh)\n    if isinstance(mia, list) and len(mia) > 0:\n        df_mia = pd.DataFrame(mia)\n        display(df_mia.head())\n    else:\n        print('MIA metrics file is empty or not a list')\nelse:\n    print('MIA metrics not found at', mia_path)\n"""
cells.append(new_code_cell(code_mia))

# Final notes cell
notes = """
## Notes & next steps

- This notebook uses image files stored in `results/plots/` and metrics stored in `results/metrics/`.\n- If images do not render, ensure the notebook's working directory is the project root in Jupyter (open the notebook from the project folder).\n- You can export this notebook to PDF or HTML for inclusion in reports.\n"""
cells.append(new_markdown_cell(notes))

nb['cells'] = cells

with open(nb_path, 'w', encoding='utf-8') as fh:
    nbformat.write(nb, fh)

nb_path

