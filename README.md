<div align="center">

<img src="assets/banner.png" alt="Collision Anticipation & Amazon Review Analytics" width="100%">

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white) ![Transformers](https://img.shields.io/badge/HF%20Transformers-4.57-FFD21E?logo=huggingface&logoColor=black) ![XGBoost](https://img.shields.io/badge/XGBoost-stacking-189FDD) ![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white) ![License](https://img.shields.io/badge/license-MIT-green)

**[Results](#results-at-a-glance)** · **[Dashboard](#interactive-dashboard)** · **[Exploration](#exploration)** · **[Warranty analysis](#warranty-experience-per-product)** · **[Rating model](#rating-model)** · **[Dashcam model](#dashcam-collision-anticipation)** · **[Reproduce](#reproducing-the-results)**

</div>

Two applied machine-learning projects built around one question: **how much does the way evidence is presented to a model decide the result?** For dashcam video, that means which frames and how long before the event. For product reviews, it means which part of a long review, which synonyms and typos, and which context about the reviewer and the product.

## Results at a glance

<table>
<tr>
<td width="25%" align="center"><h3>73.1%</h3><sub><b>expected test accuracy</b><br>1–5 stars, balanced test set<br>(majority class: ~20%)</sub></td>
<td width="25%" align="center"><h3>82.0%</h3><sub><b>accuracy on 100k held-out reviews</b><br>natural rating mix<br>(majority class: 55%)</sub></td>
<td width="25%" align="center"><h3>+3.0 pts</h3><sub><b>over the best single model</b><br>DeBERTa-v3-large 70.1%<br>→ stacked 73.1%</sub></td>
<td width="25%" align="center"><h3>−0.83★</h3><sub><b>warranty gap</b><br>18,637 warranty reviews<br>(98% precision)</sub></td>
</tr>
</table>

| Project | Goal | Result |
|---|---|---|
| **Review analytics · exploration** | Understand 830k reviews: ratings, language, reviewers, length, products and brands | [01_exploration.ipynb](review_analytics/notebooks/01_exploration.ipynb) |
| **Review analytics · warranty** | Find warranty-related reviews (synonyms, typos, context rules) and rate each product's warranty | 18,637 reviews · **98% precision** · ~66% recall · warranty reviews rate products **0.83★ lower** |
| **Review analytics · rating model** | Predict the 1–5 star rating of a review | **73.1%** expected accuracy on the balanced test set, **82.0%** on the natural mix |
| **Dashcam collision anticipation** | Predict a collision 0.5 / 1.0 / 1.5 s before it happens | **0.852** private / **0.801** public test mAP with one fine-tuned MViT-V2-S; see [Dashcam collision anticipation](#dashcam-collision-anticipation) |

All rating-model numbers are measured on **100,000 held-out reviews that no base model saw during training**.

## Interactive dashboard

<div align="center">
<img src="assets/dashboard.gif" alt="Tour of the interactive dashboard" width="100%">
</div>

[`dashboard/dashboard.html`](dashboard/dashboard.html) is a single file that works offline (download it and open it in a browser). It has five tabs:

* **Overview:** both projects at a glance.
* **Dashcam:** test AP per warning horizon on the public and private halves, and validation mAP per epoch.
* **Exploration:** switchable charts for ratings, words, reviewers, length, products, brands and trends.
* **Warranty:** a product explorer with a minimum-review slider, a brand filter and title search, plus a live gap table.
* **Rating model:** the pipeline, every stage's score, the confusion matrix and per-rating recall.

---

## Amazon review analytics

The data is the Electronics category of the public Amazon Review Data (2018), in three parts:

* 838,944 labelled reviews with the 1–5 star rating, text, summary, helpful votes, reviewer and product;
* 20,000 unlabelled reviews to score (the test set);
* a product table with titles and brands.

After removing duplicates (same reviewer, product and text) and decoding HTML, **830,390** reviews remain.

### Exploration

Notebook: [`01_exploration.ipynb`](review_analytics/notebooks/01_exploration.ipynb).

<table>
<tr>
<td width="55%"><img src="review_analytics/outputs/figures/rating_distribution.png"></td>
<td width="45%"><b>Rating imbalance.</b> 55% of reviews are 5-star, so always guessing 5 is already 55% accurate on training-like data. The test set, however, is estimated at <b>~20% per rating</b> (BBSE, see the rating model). Imbalance is therefore handled with a <b>prior correction</b> at prediction time, and models are judged by balanced accuracy.</td>
</tr>
</table>

<img src="review_analytics/outputs/figures/review_length.png" width="100%">

**Review length.** Lengths are strongly right-skewed (median 409 characters, maximum 29,146). Every review has at least 200 characters, so no lower cut is needed. For long reviews the transformer input keeps the **summary, head and tail**.

<img src="review_analytics/outputs/figures/words_distinctive.png" width="100%">

**Words.** Clouds of the most frequent words look alike: 34 of the top 50 positive and negative words are shared. Scoring words by how over-represented they are in each group separates the groups. It also shows that **"warranty" is 4.2× more frequent in negative reviews**, which motivates the warranty analysis.

<details>
<summary><b>Reviewers, products, brands and more</b></summary>
<br>

* **Reviewers:** reviewers are grouped by ID, since "Amazon Customer" is 10,691 different accounts.
* **Products:** the products with the most 5-star reviews are often just the best-selling ones, so the share of 5-star reviews is shown next to the count.
* **Brands:** brand spellings are normalised before ranking (Anker 4.24, AmazonBasics 4.20, NETGEAR 3.81).
* **More:** helpful votes by rating, verified purchases, the 2016–2018 trend, and the most common summaries.

<img src="review_analytics/outputs/figures/extra_analyses.png" width="100%">
</details>

### Warranty experience per product

Notebook: [`02_warranty_aspect.ipynb`](review_analytics/notebooks/02_warranty_aspect.ipynb).

<img src="review_analytics/outputs/figures/warranty_steps.png" width="100%">

| Step | What it does | Reviews |
|---|---|---:|
| 1. Baseline | exact `warranty` / `guarantee` | 17,238 |
| 2. Word2Vec on the reviews | skip-gram trained on the corpus finds misspellings (*warrenty, warrantee, waranty*) and warranty providers (*SquareTrade, Asurion*). GloVe has none of them; its neighbours come from finance and cars | |
| 3. difflib | adds one-off typos; ambiguous words (*warrant, warranted, guaranteed, policy*) are excluded after reading samples | |
| 4. Context rule | drops *guarantee* used as a verb ("I guarantee you…"); a hand check found only 1 of 50 dropped reviews was a real warranty mention | 17,257 |
| 5. Manual evaluation + `rma` | precision 49/50; adding `rma` (85% precision on 40 samples) raises recall from ~62% to ~66% | **18,637** |

<img src="review_analytics/outputs/figures/warranty_by_product.png" width="100%">

Warranty reviews average **3.08★, against 4.02★ for all reviews**. Take the 625 products with at least five warranty reviews. For them, the warranty rating sits **0.83★ below the product's own rating**, and 82% of the products fall below the diagonal. People mostly mention the warranty when something broke. The full table is in [`warranty_by_product.csv`](review_analytics/outputs/warranty/warranty_by_product.csv).

### Rating model

Notebook: [`03_rating_prediction.ipynb`](review_analytics/notebooks/03_rating_prediction.ipynb).

```mermaid
flowchart LR
    T["summary + review text"] --> L["DeBERTa-v3-large<br/>fine-tuned, 256 tokens"]
    T --> B["DeBERTa-v3-base<br/>fine-tuned"]
    T --> R["RoBERTa-base<br/>fine-tuned"]
    T --> F["TF-IDF 1–2 grams<br/>+ logistic regression"]
    H["reviewer & product history<br/>(leave-one-out), brand,<br/>verified, votes, length"] --> X
    L --> X["XGBoost stacker<br/>5-fold OOF on 100k<br/>held-out reviews"]
    B --> X
    R --> X
    F --> X
    X --> W["balanced-test<br/>class weights (BBSE)"]
    W --> D["exact-duplicate<br/>lookup"]
    D --> O(["rating 1–5"])
    classDef inp fill:#eef2f7,stroke:#94a3b8,color:#0f172a
    classDef txt fill:#e6f0fc,stroke:#2a78d6,color:#0f172a
    classDef stk fill:#14946a,stroke:#0b5e3e,color:#ffffff
    classDef post fill:#fdeee7,stroke:#eb6834,color:#0f172a
    classDef out fill:#0f2a52,stroke:#0f2a52,color:#ffffff
    class T,H inp
    class L,B,R,F txt
    class X stk
    class W,D post
    class O out
```

<img src="review_analytics/outputs/figures/model_results.png" width="100%">

| Model (100k held-out reviews) | Accuracy, natural mix | Balanced accuracy (= expected test accuracy) |
|---|---:|---:|
| TF-IDF + logistic regression | 73.3% | 60.9% |
| RoBERTa-base | 76.7% | 69.3% |
| DeBERTa-v3-base | 77.1% | 69.9% |
| DeBERTa-v3-large | 77.6% | 70.1% |
| Stack: text models | 80.0% | 70.6% |
| Stack: + reviewer/product history + metadata | **82.0%** | 73.0% |
| **Final: + exact-duplicate lookup** | | **73.1%** |

Key decisions:

* **Test-distribution shift.** BBSE (inverting the held-out confusion matrix) estimates the test labels at `[20.6, 18.6, 21.4, 19.5, 20.0]%`. Per-class decision weights are tuned for mean recall on one half of the held-out set and scored on the other half. The final predictions' rating shares match the estimate.
* **History features.** 82% of test reviewers and 97% of test products also appear in training. Their leave-one-out rating history adds **+2.5 points** over the text-only stack.
* **Duplicates.** 6.3% of test reviews have an identical text in training. On held-out data, that training label agrees with the true rating 99.6% of the time.
* **Long reviews.** The input is the summary (up to 32 tokens) followed by the first 75% and last 25% of the 256-token budget. This keeps both the opening and the conclusion of long reviews.
* **Laptop-safe training.** Everything ran on one RTX 3080 Laptop GPU, using:
  * bf16 and length-bucketed batches;
  * a temperature watchdog that pauses above 83 °C;
  * duty-cycled steps;
  * full checkpoints every 800 steps, so any interruption resumes exactly.

  See [`gpu_guard.py`](review_analytics/src/gpu_guard.py) and [`train_transformer.py`](review_analytics/src/train_transformer.py).

Predictions for the 20,000 unlabelled reviews: [`test_predictions.csv`](review_analytics/outputs/rating_model/test_predictions.csv) (one column, `predicted`).

---

## Dashcam collision anticipation

The data is the [Nexar Collision Prediction](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction) dataset:

* 1,500 training videos (750 collision or near-miss, 750 normal driving), each about 40 s at 30 fps, with event and alert times;
* a 1,344-video test set split into public and private halves, whose clips end 0.5, 1.0 or 1.5 s before the event.

The metric is the Kaggle challenge's: mean average precision over the three horizons.

| Step | Implementation |
|---|---|
| Frame cache | [`extract_frames.py`](collision_anticipation/src/extract_frames.py) decodes each video once to JPEG frames at 10 fps and 224 px. It keeps the last 7 s before the event for positives and three 7 s windows for negatives (~6 GB instead of ~150 GB) |
| Clips | 16 frames at 5 fps (3.2 s). Positive clips end a random 0.25–2.0 s before the event. Crop, flip and brightness jitter are applied identically to every frame |
| Model | [`train.py`](collision_anticipation/src/train.py): Kinetics-400 MViT-V2-S, fully fine-tuned, bf16, one-cycle LR, with the same GPU guard and resume logic |
| Validation | 80/20 split **by video**. Validation clips end at exactly 0.5 / 1.0 / 1.5 s and are scored with the challenge metric ([`common.py`](collision_anticipation/src/common.py)) |
| Test | 2 clip ends × horizontal flip, scored separately on the public and private halves |

### Results

The number of epochs was chosen on the validation split: validation mAP rose from 0.584 after epoch 1 to 0.771 by epoch 5 and then stayed flat, ending at 0.779 at epoch 12, so the final model was trained for 12 epochs on all 1,500 videos.

| Official test set | AP @ 0.5 s | AP @ 1.0 s | AP @ 1.5 s | **mAP** |
|---|---:|---:|---:|---:|
| Public half (667 videos) | 0.831 | 0.802 | 0.771 | **0.801** |
| Private half (677 videos) | 0.892 | 0.848 | 0.816 | **0.852** |
| Whole test set | 0.858 | 0.825 | 0.791 | **0.825** |
| *Sample submission shipped with the dataset* | | | | *0.841 public · 0.862 private* |

The scores are reproduced exactly by the dataset's own `evaluate_submission.py` on [`kaggle_submission.csv`](collision_anticipation/results/kaggle_submission.csv). Earlier warnings are harder: AP drops by about 0.07 from 0.5 s to 1.5 s. A single fine-tuned clip model is still behind the sample submission that ships with the dataset, so this part has room to improve (longer clips, more than one clip per video, ensembling).

---

## Repository layout

```
├── review_analytics/
│   ├── notebooks/        01_exploration · 02_warranty_aspect · 03_rating_prediction (executed, with outputs)
│   ├── src/              common, prepare, train_transformer, predict_transformer, tfidf_model,
│   │                     features, stack, gpu_guard, plotting
│   └── outputs/          figures/ · warranty/ (tables + hand-labelled checks) · rating_model/ (results, predictions)
├── collision_anticipation/
│   ├── src/              common (metric), download, extract_frames, train
│   └── results/
├── dashboard/            template.html · prepare_data.py · build_dashboard.py → dashboard.html
├── assets/               banner and dashboard tour
└── data/                 not tracked (see data/README.md)
```

## Reproducing the results

<details>
<summary><b>Review analytics</b></summary>

```bash
pip install -r requirements.txt
cd review_analytics/src
python prepare.py                                        # clean, split (730k fit / 100k held-out), tokenise
python tfidf_model.py
python train_transformer.py                              # DeBERTa-v3-base, ~2 h on a laptop RTX 3080, resumable
python predict_transformer.py
python prepare.py --model <roberta-base dir> --tag _roberta
python train_transformer.py --model <roberta-base dir> --out ../../artifacts/reviews/roberta --tok _roberta --lr 2.5e-5
python predict_transformer.py --run ../../artifacts/reviews/roberta --name roberta --tok _roberta
python train_transformer.py --model <deberta-v3-large dir> --out ../../artifacts/reviews/deberta_large --limit 240000 --epochs 1 --bs 8 --accum 4 --lr 1e-5
python predict_transformer.py --run ../../artifacts/reviews/deberta_large --name deberta_large
python features.py
# then run notebooks/03_rating_prediction.ipynb, and dashboard/prepare_data.py + build_dashboard.py
```
</details>

<details>
<summary><b>Dashcam collision anticipation</b></summary>

```bash
python -c "from huggingface_hub import login; login()"   # the dataset is gated: accept its licence first
python collision_anticipation/src/download.py
python collision_anticipation/src/extract_frames.py
python collision_anticipation/src/train.py --mode val          # choose the number of epochs
python collision_anticipation/src/train.py --mode full --epochs N
```
</details>

## Data and licences

The code is under the MIT licence. The review data is the Electronics category of the Amazon Review Data (2018) from Ni, Li and McAuley (EMNLP 2019). The Nexar dataset is used under the Nexar Open Data License; cite it as Moura, Daniel C., and Zvitia, Orly, "Nexar Collision Dataset," Hugging Face, 2025. The GloVe vectors are from Pennington, Socher and Manning (2014). No dataset is redistributed here; see [`data/README.md`](data/README.md).
