# Comparative Evaluation of CNN, LSTM, GRU and BERTweet for Three-Class Twitter Sentiment Analysis

A controlled comparison of convolutional, recurrent and pretrained-transformer classifiers on the TweetEval sentiment benchmark, measuring both predictive quality and computational cost on a single machine.

Machine Learning course, group research project (Group 14).

## Team

- Dennis Koros
- Akasukpe Oghenekaro Clinton
- Babasola Duduyemi

## Abstract

We compare a TF-IDF + logistic regression baseline, a one-dimensional convolutional network (TextCNN), unidirectional and bidirectional LSTM and GRU networks, and the pretrained transformer BERTweet on three-class (negative / neutral / positive) Twitter sentiment classification. All models are trained on the official TweetEval sentiment splits under a shared protocol (balanced class weights, validation-based model selection, five random seeds) and are trained, evaluated and timed on the same Apple M5 machine. BERTweet is the most accurate model, with a test macro-F1 of 0.709 ± 0.004 and a macro-recall of 0.740 ± 0.002, which is 7.9 macro-F1 points above the best lightweight model and 9.6 points above the CNN. This gain is costly: one BERTweet fine-tuning run takes about 17 times longer than one CNN run (1,089 s against 65 s), and single-tweet inference is about 12 times slower (6.66 ms against 0.55 ms). Among the lightweight models the bidirectional GRU performs best (macro-F1 0.630 ± 0.005), although the CNN, LSTM and GRU variants lie within about two macro-F1 points of one another. For every neural model the neutral class has the lowest recall, and roughly 90% or more of all errors involve the neutral class.

## Research question

How much classification quality does a pretrained, domain-specific transformer (BERTweet) gain over lightweight neural architectures (CNN, LSTM, GRU) with pretrained word embeddings on three-class Twitter sentiment analysis, and what does that gain cost in training time, inference latency and model size when all models are run on the same hardware?

## Dataset

We use the sentiment task of **TweetEval** ([`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval), subset `sentiment`), which is derived from SemEval-2017 Task 4, Subtask A. The official splits are used unchanged; the test split is never used for any training or model-selection decision. Parquet copies of the three splits are stored in [`dataset/sentiment/`](dataset/sentiment/).

| Split | Tweets | Negative (0) | Neutral (1) | Positive (2) |
|---|---:|---:|---:|---:|
| Train | 45,615 | 7,093 (15.5%) | 20,673 (45.3%) | 17,849 (39.1%) |
| Validation | 2,000 | 312 (15.6%) | 869 (43.4%) | 819 (41.0%) |
| Test | 12,284 | 3,972 (32.3%) | 5,937 (48.3%) | 2,375 (19.3%) |

The class distribution shifts markedly between training and test data: negative tweets make up about 16% of the training split but 32% of the test split, while positive tweets fall from 39% to 19%. This shift is one reason for using balanced class weights and for reporting macro-averaged metrics.

## Models

| Model | Input representation | Architecture summary |
|---|---|---|
| TF-IDF + LR | Word uni- and bigrams (shared tweet tokenizer), sublinear TF-IDF | Logistic regression with balanced class weights; `C` chosen on validation macro-F1 from {1, 10, 30} |
| CNN (TextCNN) | 200-d GloVe-Twitter embeddings | Kim-style 1D CNN: 200 filters per kernel size (2, 3, 4, 5), max-over-time pooling, dropout, linear output |
| Uni-LSTM / Bi-LSTM | 200-d GloVe-Twitter embeddings | Two-layer LSTM; final hidden state (forward and backward states concatenated for Bi-LSTM) fed to a linear classifier |
| Uni-GRU / Bi-GRU | 200-d GloVe-Twitter embeddings | Two-layer GRU with the same read-out; the tuned Bi-GRU keeps its embeddings frozen |
| BERTweet | Raw tweet text, BERTweet tokenizer with `normalization=True` | [`vinai/bertweet-base`](https://huggingface.co/vinai/bertweet-base) with a sequence-classification head, fully fine-tuned |

The GloVe-based models share one tokenizer ([`src/tweet_tokenizer.py`](src/tweet_tokenizer.py)), which separates punctuation and maps URLs, user mentions, hashtags and numbers to the special tokens used by GloVe-Twitter. The vocabulary is built from the training split only (minimum count 2), and sequences are truncated or padded to 40 tokens (the 99th percentile of training-tweet length). The tuned hyper-parameters of every model are stored in `results/apple_m5/<model>_artifacts.json`.

BERTweet receives the raw tweet text. Its tokenizer normalises user mentions and URLs and converts emojis to text (this requires the `emoji` package). Fine-tuning settings: maximum length 128 tokens, AdamW with learning rate 2e-5, linear schedule with 10% warm-up, batch size 32, 2 epochs.

## Experimental protocol

- **Seeds.** Every script first calls `set_seed(42)`; each of the five final runs per model is then re-seeded with seed 100, 101, 102, 103 or 104.
- **Class imbalance.** The cross-entropy loss of every neural model uses balanced class weights computed on the training split (the TF-IDF baseline uses `class_weight="balanced"`).
- **Model selection.** After each epoch the model is scored on the validation split, and the epoch with the highest validation macro-F1 is kept (early stopping with patience 5, at most 15 epochs for the CNN and RNNs). Runs that select the epoch by validation macro-recall are also stored (folder names without `_f1sel`); the main results use the macro-F1-selected runs.
- **Hyper-parameter search.** Random search on the validation split: 10 trials for the CNN and 8 trials for each recurrent model, with every trial averaged over two seeds. BERTweet was not tuned beyond a comparison of learning rates 2e-5 and 3e-5, which performed equally on validation; the default 2e-5 was kept.
- **Evaluation.** Every selected model is scored once on all 12,284 test tweets with [`src/eval_utils.py`](src/eval_utils.py). We report macro-F1 and macro-averaged recall (the official TweetEval sentiment metric), together with accuracy, macro-precision and per-class F1. Results are given as mean ± sample standard deviation over the five seeds.
- **Ensemble.** A five-seed ensemble averages the softmax probabilities of the five runs for each tweet and predicts the class with the highest mean probability.
- **Efficiency.** Training time is measured from the first epoch until the best checkpoint has been reloaded (including validation passes). Inference speed is measured with [`src/benchmark.py`](src/benchmark.py): 20 warm-up passes followed by 200 timed forward passes, at batch sizes 1 and 32, with GPU synchronisation before each timing.

## Hardware and reproducibility

Every result reported in this README and in [`results/paper/`](results/paper/) was trained, evaluated and timed on one machine, recorded in [`configs/env_specs.json`](configs/env_specs.json):

| Component | Specification |
|---|---|
| Processor | Apple M5 (10-core integrated GPU) |
| Memory | 24 GB unified memory, shared by CPU and GPU |
| Accelerator backend | PyTorch MPS (Metal) |
| Software | macOS 26.6, Python 3.14, PyTorch 2.15, Transformers 5.24, Datasets 5.2 |

All Python package versions are pinned in [`requirements.txt`](requirements.txt). GPU computation on MPS is not bit-for-bit deterministic, so re-running a script reproduces the reported numbers closely but not to the last digit. Model weights are not part of the repository (they are excluded by `.gitignore`; the BERTweet checkpoint alone is about 515 MB), but every run folder contains the test predictions, metrics and training log needed to rebuild all tables and figures.

## Results

### Classification performance

Test-set results, tuned hyper-parameters (default settings for BERTweet), best epoch selected by validation macro-F1, mean ± standard deviation over five seeds. The TF-IDF baseline is a single deterministic run.

| Model | Macro-F1 | Macro-recall | Accuracy | F1 negative | F1 neutral | F1 positive | 5-seed ensemble macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 0.585 | 0.598 | 0.590 | 0.577 | 0.609 | 0.569 | – |
| CNN | 0.613 ± 0.007 | 0.625 ± 0.007 | 0.616 ± 0.010 | 0.623 ± 0.015 | 0.617 ± 0.027 | 0.599 ± 0.007 | 0.625 |
| Uni-LSTM | 0.611 ± 0.011 | 0.624 ± 0.014 | 0.614 ± 0.010 | 0.626 ± 0.016 | 0.613 ± 0.016 | 0.593 ± 0.014 | 0.621 |
| Bi-LSTM | 0.607 ± 0.014 | 0.630 ± 0.008 | 0.607 ± 0.015 | 0.644 ± 0.008 | 0.573 ± 0.032 | 0.604 ± 0.008 | 0.618 |
| Uni-GRU | 0.620 ± 0.002 | 0.640 ± 0.003 | 0.620 ± 0.003 | 0.645 ± 0.004 | 0.602 ± 0.012 | 0.613 ± 0.002 | 0.625 |
| Bi-GRU | 0.630 ± 0.005 | 0.648 ± 0.006 | 0.632 ± 0.005 | 0.655 ± 0.010 | 0.620 ± 0.017 | 0.615 ± 0.009 | 0.645 |
| **BERTweet** | **0.709 ± 0.004** | **0.740 ± 0.002** | **0.706 ± 0.004** | **0.754 ± 0.002** | **0.655 ± 0.009** | **0.717 ± 0.004** | **0.712** |

Source: [`results/apple_m5/final_table.csv`](results/apple_m5/final_table.csv), which also contains the recall-selected and default-hyper-parameter variants.

### Computational cost

Training time is the mean ± standard deviation over the five final runs. Latency is the mean time of one forward pass on the M5 GPU; throughput is measured at batch size 32.

| Model | Parameters | Checkpoint size | Training time per run | Latency, batch 1 | Latency, batch 32 | Throughput (tweets/s) |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | – | – | 4.6 s (CPU) | – | – | – |
| CNN | 4.48 M | 17.1 MB | 65 ± 14 s | 0.55 ms | 1.63 ms | 19,607 |
| Uni-LSTM | 4.22 M | 16.1 MB | 143 ± 25 s | 1.43 ms | 5.38 ms | 5,943 |
| Bi-LSTM | 6.44 M | 24.6 MB | 387 ± 23 s | 2.76 ms | 12.45 ms | 2,571 |
| Uni-GRU | 4.15 M | 15.8 MB | 115 ± 9 s | 1.39 ms | 5.29 ms | 6,052 |
| Bi-GRU | 4.10 M (0.18 M trainable) | 15.6 MB | 494 ± 31 s | 2.00 ms | 9.91 ms | 3,229 |
| BERTweet | 134.9 M | 514.6 MB | 1,089 ± 10 s | 6.66 ms | 86.84 ms | 368 |

Sources: `results/apple_m5/<textcnn|unilstm|bilstm|unigru|bigru|bertweet>/benchmark.json` and the `train_time_sec` field of each run's `metrics.json`.

![Test macro-F1 against single-tweet inference latency on the Apple M5](results/paper/fig_f1_vs_latency.png)

The complete tables (including macro-precision, throughput and dataset statistics) are available as CSV and LaTeX files in [`results/paper/`](results/paper/), together with the confusion-matrix figure and the error-analysis files (agreement between models and a sample of tweets on which the models disagree).

### Main observations

1. BERTweet outperforms every other model on every metric, by 7.9 macro-F1 points over the Bi-GRU and 9.6 points over the CNN, and its five seeds vary very little.
2. The lightweight neural models form a tight group (macro-F1 0.607–0.630) only 2–5 points above the TF-IDF baseline. The Bi-GRU is the strongest of them, and averaging five seeds raises its macro-F1 to 0.645.
3. The CNN offers the best speed-to-quality ratio among the neural models: it trains fastest, has the lowest latency and is within two macro-F1 points of the Bi-GRU.
4. The neutral class is the hardest. Every neural model has its lowest recall on neutral tweets, neutral F1 is generally the least stable across seeds, and about 90% (lightweight models) to 96% (BERTweet) of all test errors confuse neutral with one of the polar classes.

## Repository structure

```text
.
├── README.md
├── requirements.txt               Pinned Python package versions
├── CNN_Pipeline.ipynb             Original Colab notebook: TF-IDF baseline and CNN (writes to results/colab/)
├── BERTweet_Pipeline.ipynb        BERTweet walkthrough; loads the saved results by default
├── configs/
│   └── env_specs.json             Hardware and software record of the Apple M5 machine
├── dataset/
│   └── sentiment/                 TweetEval sentiment splits (train / validation / test, Parquet)
├── src/
│   ├── data_loader.py             Data loading, set_seed, dataset statistics, text batching
│   ├── tweet_tokenizer.py         Shared tweet tokenizer and vocabulary builder for GloVe models
│   ├── glove_embeddings.py        Downloads GloVe-Twitter and builds the embedding matrix
│   ├── eval_utils.py              Shared test-set evaluation (metrics.json, test_predictions.csv)
│   ├── benchmark.py               Shared parameter count, checkpoint size and latency benchmark
│   ├── cnn_model.py               TextCNN definition and reload helpers
│   ├── rnn_model.py               LSTM / GRU definition and reload helpers
│   ├── train_tfidf.py             TF-IDF + logistic regression baselines
│   ├── train_cnn.py               CNN search, final runs and benchmark
│   ├── train_rnn.py               LSTM / GRU search, final runs, benchmark and convergence plots
│   ├── train_bertweet.py          BERTweet fine-tuning and benchmark
│   ├── summarize_runs.py          Builds final_table.csv / .tex (mean ± std and ensembles)
│   ├── analysis.py                Performance and efficiency tables, figures and error analysis
│   ├── build_paper_outputs.py     Builds everything in results/paper/
│   └── log_env.py                 Writes configs/env_specs.json
└── results/
    ├── apple_m5/                  Main results: every model trained, tested and timed on the M5
    │   ├── <model>_<config>_s<seed>/   One folder per run: metrics.json, test_predictions.csv, training_log.json
    │   ├── <model>/benchmark.json      Size and speed of one representative checkpoint per model
    │   ├── <model>_search_log.csv      Hyper-parameter search trials (copied from the Colab search)
    │   ├── <model>_final_runs*.csv     Per-run test scores
    │   ├── final_table.csv / .tex      Summary table of all models
    │   └── figures/                    Recurrent-model convergence curves
    ├── colab/                     Original Colab runs of TF-IDF, CNN and LSTM/GRU (cross-check)
    └── paper/                     Tables, figures and error-analysis files used in the report
```

## Reproducing the results

All commands are run from the repository root. Run times are approximate and refer to the Apple M5.

### 1. Environment

```bash
python3 -m venv .venv            # the reported runs used Python 3.14
source .venv/bin/activate
pip install -r requirements.txt
python src/log_env.py              # optional: record this machine in configs/env_specs.json
```

On first use, the GloVe-Twitter vectors (`glove.twitter.27B.zip`, about 1.5 GB) are downloaded from the Hugging Face Hub repository `stanfordnlp/glove` into the Hugging Face cache, and the 200-d embedding matrix for the vocabulary is cached in `glove_cache/glove_twitter_200d.npz`. The BERTweet weights are likewise downloaded from the Hugging Face Hub on first use. The scripts read the dataset from `dataset/sentiment/`; `--parquet_dir hf` downloads it from the Hugging Face Hub instead (TF-IDF, CNN and RNN scripts).

### 2. Training and evaluation

```bash
# TF-IDF + logistic regression (CPU, about 35 s); writes tfidf_lr/ and tfidf_lr_gloveTok/
python src/train_tfidf.py

# CNN: tuned and default settings x 5 seeds x 2 selection rules = 20 runs (~16 min),
# followed by the benchmark (results/apple_m5/textcnn/benchmark.json)
python src/train_cnn.py

# LSTM and GRU: tuned settings, F1-selected, 5 seeds per model (~1.5-2 h in total).
# --run_search reads the saved search logs in results/apple_m5/ and only trains
# trials that are missing, so the searched configurations are reused.
python src/train_rnn.py --configs tuned --selections f1 --run_search --resume

# BERTweet: one run per seed (~18 min each, ~1.5 h in total)
for s in 100 101 102 103 104; do python src/train_bertweet.py --seed $s; done
# Benchmark the recall-selected run with the highest validation macro-recall
python src/train_bertweet.py --benchmark_only bertweet_baseline_s104
```

Each training script accepts `--smoke` (CNN, RNN) or `--max_train_samples` / `--max_eval_samples` / `--epochs` (BERTweet) for a quick end-to-end check, and `--results_dir` / `--checkpoint_dir` to write elsewhere. The default results directory of every script is `results/apple_m5`.

### 3. Summary tables and paper outputs

```bash
# Summary table of all models (CSV and LaTeX)
python src/summarize_runs.py --results_dir results/apple_m5 \
    --family cnn=CNN --family unilstm=Uni-LSTM --family bilstm=Bi-LSTM \
    --family unigru=Uni-GRU --family bigru=Bi-GRU --family bertweet=BERTweet \
    --extra "TF-IDF + LR (C picked on val)=results/apple_m5/tfidf_lr_gloveTok/metrics.json" \
    --out results/apple_m5/final_table.csv --latex

# Paper tables, figures and error-analysis files in results/paper/
python src/build_paper_outputs.py
```

Neither step requires a GPU or model weights; both work directly from the committed result files. `BERTweet_Pipeline.ipynb` can likewise be run without retraining, since it loads the saved results by default (`RUN_TRAINING = False`).

## Cross-check against the original Colab runs

The TF-IDF, CNN and LSTM/GRU experiments were first run on Google Colab with an NVIDIA GPU (the exact GPU model was not recorded); those results are kept in [`results/colab/`](results/colab/), and the hyper-parameter searches were performed there. The final runs were then repeated on the Apple M5 with the same code, configurations and seeds so that all models could be compared on one machine.

- **Accuracy.** The five-seed mean macro-F1 of each model differs by at most 0.9 points between the two machines (for example Bi-GRU 0.630 on both, TF-IDF 0.585 against 0.586). Individual runs with the same seed differ by up to about 2 points, which is consistent with non-deterministic GPU kernels. On both machines the Bi-GRU is the strongest and TF-IDF the weakest of these models; the CNN, Uni-LSTM, Bi-LSTM and Uni-GRU lie within about one standard deviation of each other and change order.
- **Speed.** The recurrent models trained about 1.7 to 2.6 times more slowly on the M5 GPU than on Colab, which we attribute to the absence of fused recurrent kernels comparable to cuDNN on the MPS backend. The CPU-bound TF-IDF baseline, in contrast, trained about seven times faster on the M5 (4.6 s against 32.4 s).

## Limitations

- Results cover a single benchmark (TweetEval sentiment, English tweets) whose test split has a different class distribution from its training split; conclusions may not transfer to other domains or label distributions.
- The search budget was small and unequal: 8–10 random-search trials for the lightweight models, and only a two-value learning-rate check for BERTweet, so all models (BERTweet in particular) may be under-tuned.
- Efficiency figures come from one Apple-silicon machine with the MPS backend; absolute times, and the relative cost of recurrent models, differ on NVIDIA GPUs, as the Colab cross-check shows.
- Peak GPU memory is not reported, because `src/benchmark.py` records it only on NVIDIA (CUDA) GPUs.
- Five seeds give a useful estimate of run-to-run variation, but differences of about one macro-F1 point between the lightweight models are not statistically conclusive.

## References

- Barbieri, F., Camacho-Collados, J., Espinosa Anke, L., & Neves, L. (2020). TweetEval: Unified benchmark and comparative evaluation for tweet classification. In *Findings of the Association for Computational Linguistics: EMNLP 2020* (pp. 1644–1650).
- Nguyen, D. Q., Vu, T., & Nguyen, A. T. (2020). BERTweet: A pre-trained language model for English Tweets. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (pp. 9–14).
- Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1532–1543).
- Rosenthal, S., Farra, N., & Nakov, P. (2017). SemEval-2017 Task 4: Sentiment analysis in Twitter. In *Proceedings of the 11th International Workshop on Semantic Evaluation (SemEval-2017)* (pp. 502–518).
