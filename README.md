# _k_-Anonymity in Practice: How Generalisation and Suppression Affect Machine Learning Classifiers

This repository contains the Python code for applying different _k_-anonymisation algorithms, i.e., Optimal Lattice Anonymization (OLA), Mondrian, Top-Down Greedy Anonymisation (TDG), k-NN Clustering-Based (CB) Anonymisation,  on datasets and measuring their effects on Machine Learning (ML) classifiers as presented in [_k_-Anonymity in Practice: How Generalisation and Suppression Affect Machine Learning Classifiers](https://arxiv.org/abs/2102.04763).

```bibtex
@article{slijepvcevic2021k,
  title={k-Anonymity in practice: How generalisation and suppression affect machine learning classifiers},
  author={Slijep{\v{c}}evi{\'c}, Djordje and Henzl, Maximilian and Klausner, Lukas Daniel and Dam, Tobias and Kieseberg, Peter and Zeppelzauer, Matthias},
  journal={Computers \& Security},
  volume={111},
  pages={102488},
  year={2021},
  publisher={Elsevier}
}
```

## Setup

In order to install the necessary requirements either use `pipenv install` or `pip3 install -r requirements.txt`.
Then activate the virtual environment, e.g. with `pipenv shell`.

## Code & Usage
The code is written in Python 3 and conducts following steps for each experiment:

- read specified dataset
- measure specified ML algorithm performance using original dataset
- anonymise dataset with specified algorithm and current value _k_ for _k_-anonymity
- measure specified ML algorithm performance using anonymised dataset
- repeat previous steps for other configured values of _k_

The parameters, i.e., dataset, ML algorithm, _k_-anonymisation algorithm, and _k_ are defined via arguments as follows:

```txt
usage: baseline_with_repetitions.py [-h] [--start-k START_K] [--stop-k STOP_K] [--step-k STEP_K] [--debug] [--verbose] [{cmc,mgm,adult,cahousing}] [{rf,knn,svm,xgb}] {mondrian,ola,tdg,cb,mdav,datafly} ...

Anonymize data utilising different algorithms and analyse the effects of the anonymization on the data

positional arguments:
  {cmc,mgm,adult,cahousing}
                        the dataset used for anonymization
  {rf,knn,svm,xgb}      machine learning classifier
  {mondrian,ola,tdg,cb,mdav,datafly}
    mondrian            mondrian anonyization algorithm
    ola                 ola anonyization algorithm
    tdg                 tdg anonyization algorithm
    cb                  cb anonyization algorithm
    mdav                mdav microaggregation algorithm
    datafly             datafly anonymization algorithm

optional arguments:
  -h, --help            show this help message and exit
  --start-k START_K     initial value for k of k-anonymity
  --stop-k STOP_K       last value for k of k-anonymity
  --step-k STEP_K       step for increasing k of k-anonymity
  --debug, -d           enable debugging
  --verbose, -v
```

The _k_-anonymisation algorithms "_k_-NN Clustering-Based Anonymisation", "Mondrian" and "Top-Down Greedy Anonymisation" located in the folders `clustering_based`, `basic_mondrian` and `top_down_greedy` are based on the open-source implementation of [Qiyuan Gong](mailto:qiyuangong@gmail.com).

The original reporitories can be found on github.com:

- [Clustering Based k-Anonymization](https://github.com/qiyuangong/Clustering_based_K_Anon)
- [Basic Mondrian](https://github.com/qiyuangong/Basic_Mondrian)
- [Top Down Greedy Anonymization](https://github.com/qiyuangong/Top_Down_Greedy_Anonymization)

Our changes include the migration of Python 2 to Python 3, the option to leave non-QID attributes and the target variable non-anonymised, the ability to handle float numbers in datasets, removal and cleanup of files and code that were irrelevant to our project.

The `mdav` method runs the Java implementation of the MDAV microaggregation algorithm located in `mdav/` (requires a JDK 21+, see `mdav_wrapper/`). The quasi-identifiers are encoded numerically (numeric attributes scaled to [0, 1], categorical attributes one-hot encoded) to compute the clusters of at least _k_ records; then numeric attributes are replaced by the cluster mean and categorical attributes by the cluster mode. The Java sources are compiled automatically into `mdav/build/`. Example: `python baseline_with_repetitions.py --dataset adult --classifier knn --start-k 2 --stop-k 10 --step-k 2 mdav`.

The `datafly` method runs the [Python Datafly](https://github.com/alessiovierti/python-datafly) implementation located in `datafly/`, using the same generalization hierarchies as OLA and ARX (`generalization/hierarchies`). Datafly repeatedly generalizes, one level, the quasi-identifier with the most distinct values until at most _k_ records are in groups smaller than _k_; those records are suppressed and kept in the table with all their quasi-identifiers set to `*` (as ARX and OLA do). We fixed some bugs of the original code (the domain of a generalized attribute was not updated, so the same attribute was always chosen; modifying a dictionary while iterating over it when suppressing; debug messages always enabled) and replaced the hierarchy tree search by a look up table. Example: `python baseline_with_repetitions.py --dataset adult --classifier knn --start-k 2 --stop-k 10 --step-k 2 datafly`.

The `mondrian` method can also require l-diversity (`--l-diversity L --l-variant distinct|entropy`) and/or t-closeness (`--t-closeness T`, equal distance) on the sensitive attribute (`--sensitive`, by default the target variable). A partition is only split if all the resulting partitions satisfy _k_ and these models; records are never suppressed, so an error is raised if the whole table does not satisfy them. Example: `python baseline_with_repetitions.py --dataset adult --classifier knn --start-k 2 --stop-k 10 --step-k 2 mondrian --l-diversity 2 --l-variant entropy --t-closeness 0.5`.

The `incognito` method (`incognito/`, from the UTD Anonymization Toolbox, requires a JDK 21 and the sqlite-jdbc jar) accepts `--l-diversity L` with `--l-variant distinct|entropy|recursive` or `--t-closeness T`. Distinct l-diversity is the same as p-sensitive _k_-anonymity with _p_ = _l_. Example: `python baseline_with_repetitions.py --dataset adult --classifier knn --start-k 2 --stop-k 10 --step-k 2 incognito --l-diversity 2 --l-variant distinct`.

## Data
The repository contains following locations for data:

- `datasets`
  - contains all available datasets in separate folders
- `generalization/hierarchies`
  - contains our defined generalization hierarchies per attribute and dataset
- `results`
  - all computed results (anonymised datasets, ML performance, etc.) are stored inside a folder structure inside `results` for each experiment
- `paper_results`
  - contains the results we used for analyses and plots in our [paper]((https://arxiv.org/abs/2102.04763))
- `figures`
  - contains the figures used in our [paper]((https://arxiv.org/abs/2102.04763))
