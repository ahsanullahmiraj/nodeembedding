# Can Co-authors Reveal Where Researchers Publish?

**A node embedding study on DBLP with DeepWalk and Node2Vec**

Can you tell which conference or journal a computer scientist publishes in, knowing only who they write papers with? This project learns a 128-number vector for every author from the DBLP co-authorship network alone, then measures how well those vectors recover the authors' publication venues, where they fail, and why.

**Short answer: to a large extent, but not completely.** A simple classifier trained on these vectors picks the right one of 15 venues for 73.6% of authors, against 12.2% for always guessing the largest venue.

- **New here?** Start with the [beginner's guide](docs/nodeembedding_project_guide.md), which explains everything in plain language.
- **Full write-up:** [project report (PDF, 18 pages)](docs/report/nodeembedding_project_report.pdf)

<img src="gephi/network_by_venue.png" alt="Co-authorship network of 12,547 authors, coloured by venue" width="640">

*The 12,547 authors of the main connected component, coloured by venue and drawn in Gephi from the co-authorship links only. Venues 4790 (red) and 4867 (blue) are mixed together in the lower part, and they are also the pair the methods confuse most often. SNAP gives venues as numbers, not names.*

By Miraj Ahsan Ullah. Started as a course project in Computational Social Science at Northwestern Polytechnical University (NWPU), 2026.

## What it does

1. Builds a network of 14,188 authors and 62,303 co-authorships from the 15 largest venue communities in the SNAP DBLP data.
2. Trains **DeepWalk** and **Node2Vec** embeddings and draws them with **t-SNE**.
3. Groups the authors with k-Means and compares the groups with the real venues (NMI and ARI), with spectral clustering as a baseline.
4. Tests the same embeddings with a classifier, and against a simple "neighbour vote" that uses no embedding.
5. Analyses which authors are misplaced and where the mistakes come from.
6. Repeats the main pipeline (scripts `00` to `14`) from the raw data to check that the results hold.

The embedding methods never see the venue labels. Labels are used only to choose the 15 venues, to evaluate, and to train the classifier.

## Key results

Results are for the main connected component (12,547 authors) unless noted. Node2Vec uses p = 1, q = 0.5.

| Question | Result |
|---|---|
| Do embeddings beat spectral clustering? (NMI) | Yes: Node2Vec 0.445 and DeepWalk 0.421, against 0.372 (0.095 without row normalisation) |
| Is Node2Vec better than DeepWalk? | **No reliable difference.** The gap is within run-to-run variation, and which one is ahead changed in the rerun |
| Which walks work best? (all 14,188 authors) | Exploring ones: NMI falls from 0.413 at q = 0.25 to 0.355 at q = 4. The best setting averages 0.391 ± 0.020 over 3 runs |
| How much does k-Means miss? | k-Means places 52.9% of authors correctly; a classifier on the same embedding gets 73.6% |
| Is a simple neighbour vote enough? | **Often, yes:** it gets 84.5% when most venues are known. With only 10% known it drops to 46.6%, and the embeddings win with 63.8% |
| Who gets misplaced? | Authors whose co-authors are mostly elsewhere: 77.9% wrong when at most a quarter of them share the author's venue, against 40.9% when more than three-quarters do |
| Are well-connected or "bridge" authors harder? | **No.** Neither the number of co-authors nor betweenness makes an author harder to place |

Many of the mistakes come from k-Means rather than the embeddings: it leaves four venues without a cluster of their own. Two pairs of venues (4790/4867 and 4218/4658) are genuinely intertwined in the network.

## Limitations

- **One venue per author.** 15.9% of the authors belong to two or more of the 15 venues but keep only one label. Counting any of their venues as correct lowers the k-Means error from 47.1% to 39.8%.
- **Only the 15 largest venues** of SNAP's top 5,000 communities. The results may not hold for small venues.
- **k-Means is told the right number of groups** (15), which you wouldn't know in practice.
- **Training varies between runs** by about ±0.02 NMI, and most analyses use one saved embedding.
- **The neighbour vote uses known venues when it predicts**, so it isn't a like-for-like comparison with the embeddings.
- **No graph neural network was tested.**

The [guide](docs/nodeembedding_project_guide.md#part-9-honest-limitations) has the full list.

## Setup

Tested with Python 3.12 on Ubuntu (WSL), CPU only.

```bash
git clone https://github.com/ahsanullahmiraj/nodeembedding.git
cd nodeembedding
conda create -n nodeembedding python=3.12
conda activate nodeembedding
pip install -r requirements.txt
```

## Data

The raw data isn't included in this repository. Download both files from the [SNAP com-DBLP page](https://snap.stanford.edu/data/com-DBLP.html) into `data/`:

```bash
mkdir -p data
cd data
curl -O https://snap.stanford.edu/data/bigdata/communities/com-dblp.ungraph.txt.gz
curl -O https://snap.stanford.edu/data/bigdata/communities/com-dblp.top5000.cmty.txt.gz
gunzip com-dblp.ungraph.txt.gz com-dblp.top5000.cmty.txt.gz
cd ..
```

- `com-dblp.ungraph.txt`: the co-authorship network
- `com-dblp.top5000.cmty.txt`: the top 5,000 ground-truth communities

## Running the pipeline

Run the scripts in order from the repository root. Each one reads files written by earlier ones. Everything together takes about 35 minutes on an 8-core laptop, half of it for the p/q sweep.

```bash
python 00_convert_snap.py          # raw SNAP files -> clean edge list + one venue per author
python 01_get_data.py              # 15 largest venues, 5-core then 3-core -> 14,188 authors
python 02_deepwalk.py              # DeepWalk embeddings (128-d)
python 03_tsne_deepwalk.py         # t-SNE plot
python 04_node2vec.py              # Node2Vec embeddings (p=1, q=0.5)
python 05_tsne_node2vec.py         # t-SNE plot
python 06_evaluate.py              # k-Means + NMI/ARI
python 07_sweep.py                 # p/q sweep (slowest step)
python 08_stability_check.py       # 3 runs of the best setting
python check_components.py         # connected components
python 09_spectral.py              # spectral baseline (main component)
python 09b_spectral_normalized.py  # spectral with/without row normalisation
python 10_failure_analysis.py      # who is misplaced: degree vs neighbour agreement
python 12_true_membership.py       # recheck using authors' true (multiple) venues
python 13_confusion_matrix.py      # venue x cluster confusion matrix
python 14_classifier.py            # logistic regression, neighbour vote, learning curve
python 15_export_gephi.py          # export for Gephi
python 16_network_stats.py         # network statistics
python 17_betweenness.py           # betweenness vs error
```

There is no `11`: it was replaced by `12`.

**Reproducibility.** Every script that doesn't train embeddings gives identical results on every run. Scripts `02`, `04`, `07` and `08` train embeddings in parallel. Their results vary slightly between runs, about ±0.02 NMI, even with a fixed seed. A full rerun from the raw data confirmed that all the main conclusions hold (Section 4.9 of the [report](docs/report/nodeembedding_project_report.pdf)).

## Repository structure

```
├── 00_convert_snap.py … 17_betweenness.py   pipeline scripts
├── check_components.py    counts the connected components
├── data/                  raw + generated data (not tracked; see "Data")
├── results_*.csv          result tables
├── *.png                  figures (t-SNE, p/q sweep, failure analysis, confusion matrix, classifier curve)
├── gephi/                 Gephi project files and network images
├── docs/
│   ├── nodeembedding_project_guide.md   full explanation of every step and result
│   └── report/                          project report (PDF)
└── requirements.txt       library versions
```

## References

- Perozzi, Al-Rfou & Skiena (2014). DeepWalk: Online Learning of Social Representations. KDD.
- Grover & Leskovec (2016). node2vec: Scalable Feature Learning for Networks. KDD.
- van der Maaten & Hinton (2008). Visualizing Data using t-SNE. JMLR.
- Ng, Jordan & Weiss (2001). On Spectral Clustering: Analysis and an Algorithm. NIPS.
- Yang & Leskovec (2012). Defining and Evaluating Network Communities based on Ground-truth. ICDM.

The full list of references is in the [report](docs/report/nodeembedding_project_report.pdf).
