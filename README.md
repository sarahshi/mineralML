<p align="center">
  <img alt="mineralML logo" width="260" src="https://raw.githubusercontent.com/SarahShi/mineralML/main/docs/_static/mineralML_logo.png">
</p>

# mineralML: Probabilistic Mineral Classification with Machine Learning

[![PyPI](https://badgen.net/pypi/v/mineralML)](https://pypi.org/project/mineralML/)
[![Build Status](https://github.com/SarahShi/mineralML/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/SarahShi/mineralML/actions/workflows/main.yml)
[![Documentation Status](https://readthedocs.org/projects/mineralml/badge/?version=latest)](https://mineralml.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/SarahShi/mineralML/branch/main/graph/badge.svg)](https://codecov.io/gh/SarahShi/mineralML/branch/main)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mineralml.streamlit.app)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SarahShi/mineralML/blob/main/mineralML_colab.ipynb)
[![Python 3.10](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-31022/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![DOI](https://zenodo.org/badge/567486761.svg)](https://doi.org/10.5281/zenodo.15741887)
![Visitors](https://api.visitorbadge.io/api/visitors?path=https%3A%2F%2Fgithub.com%2FSarahShi%2FmineralML&label=views&labelColor=%23d9e3f0&countColor=%23263759&style=flat)

> 💎 **I want to try mineralML. [Take me straight to the online app!](https://mineralml.streamlit.app)** No installation or Python needed.

## What is mineralML?

mineralML (mineral classification using Machine Learning) is an open-source Python
package that identifies common igneous minerals from their oxide chemistry. One can give it
EPMA or EDS analyses, and it returns the most likely mineral for each analysis, along
with a prediction score indicating how confident that prediction is.

This makes it quick to catch misclassified phases and poor-quality analyses, whether in
one's own data or in large geochemical databases, so that less time goes into cleaning
data and more into using it. Beyond classification, mineralML calculates chemical formulae
and crystallographic site occupancies for each mineral, and handles mapped EDS data.

mineralML is trained on ~128,000 curated analyses and classifies more than 23 mineral
groups and glass. See the [list of minerals](https://mineralml.readthedocs.io/en/latest/introduction.html#minerals)
in the documentation.

## Three ways to use mineralML

- **Web app, nothing to install.** Open **[mineralml.streamlit.app](https://mineralml.streamlit.app)**,
  upload a CSV or Excel file of oxide wt% (or type analyses in), and download the
  classifications and chemical formulae as an Excel workbook. If the app has been asleep,
  click the wake-up button and give it ~30 seconds. To run the app locally, see
  [webapp/README.md](webapp/README.md).
- **Google Colab, Python in the browser.** Open the
  [Colab notebook](https://colab.research.google.com/github/SarahShi/mineralML/blob/main/mineralML_colab.ipynb).
  It classifies more than 10,000 analyses in about 4 seconds.
- **On a local computer, fastest for large datasets.** With Python 3.10 to 3.14 installed, open a terminal and run:

  ```bash
  pip install mineralML
  ```

  Run `pip install mineralML --upgrade` from time to time to get the latest version.

## Quickstart

```python
import mineralML as mm

df = mm.load_df("my_analyses.csv")        # oxide wt%, one analysis per row
df = mm.prep_df(df)                       # tidy up columns and missing values
df_pred = mm.predict_class_prob(df)       # adds Predict_Mineral, Prediction_Score, ...
mm.export_predictions_to_excel(df_pred, filename="results.xlsx", stoichiometry=True)
```

## Documentation

- [Documentation](https://mineralml.readthedocs.io/en/latest/)
- [Installation](https://mineralml.readthedocs.io/en/latest/installation.html) and [importing data](https://mineralml.readthedocs.io/en/latest/importing_data.html)
- Worked examples for tabular data, mapped EDS and EBSD data, and chemical formula calculations
- [FAQs](https://mineralml.readthedocs.io/en/latest/FAQs.html)

## Citation

mineralML is in press at Geochemistry, Geophysics, Geosystems. Until it is published,
please cite the preprint below when using mineralML in published work. Building software
takes a lot of time, and citations are how that work gets recognized and supported.

```console
Shi, S., Wieser, P., Gordon, C., Toth, N., Antoshechkina, P.M., Gleeson, M., Lehnert, K., (2026) mineralML: Leveraging Machine Learning for Probabilistic Mineral Classification. Earth ArXiv. doi:10.31223/X53J2M
```

```
@article{Shietal2026,
  doi       = {10.31223/X53J2M},
  url       = {https://doi.org/10.31223/X53J2M},
  year      = {2026},
  author    = {Shi, Sarah C and Wieser, Penny E and Gordon, Charlotte and Toth, Norbert and Antoshechkina, Paula M and Gleeson, Matthew LM and Lehnert, Kerstin},
  title     = {mineralML: Leveraging Machine Learning for Probabilistic Mineral Classification},
  journal   = {Earth ArXiv},
}
```

## Get involved

mineralML keeps improving as more data come in. We welcome high-quality mineral analyses
to add to the training dataset (see [submitting data](https://mineralml.readthedocs.io/en/latest/submitting_data.html)).
Found a bug or have an idea? [Open an issue](https://github.com/SarahShi/mineralML/issues).

## License

mineralML is free software under the **GNU GPL v3**. See [LICENSE.txt](LICENSE.txt).
