# Data

Datasets are not stored in the repository.

| Folder | Contents | Source |
|---|---|---|
| `data/amazon_reviews/` | `train_data.csv` (838,944 labelled reviews), `test_data.csv` (20,000 unlabelled reviews), `title_brand.csv` (product titles and brands), `glove.6B.100d.txt` | Electronics reviews from the Amazon Review Data (2018) collection; GloVe 6B vectors from Stanford NLP |
| `data/nexar/` | `train/`, `test-public/`, `test-private/`, `time_to_accident_test_map.csv` | [Nexar Collision Prediction dataset](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction) on Hugging Face (gated: accept the licence, then `huggingface_hub.login()` and `python collision_anticipation/src/download.py`) |

The paths can also be set with the environment variables `REVIEWS_DATA_DIR` and `NEXAR_DATA_DIR`.

## Attribution

- Ni, Jianmo, Jiacheng Li, and Julian McAuley. "Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects." EMNLP 2019 (Amazon Review Data, 2018).
- Moura, Daniel C., and Orly Zvitia. "Nexar Collision Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction. Used under the Nexar Open Data License.
- Pennington, Jeffrey, Richard Socher, and Christopher D. Manning. "GloVe: Global Vectors for Word Representation." EMNLP 2014.
