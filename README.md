# Urdu Sentence Generation for Non-verbal Children: LSTM vs Pretrained Multilingual Transformer

Non-verbal children, including many autistic children, can communicate by selecting picture cards. My undergraduate thesis built a mobile app that turns a child's selected cards (**subject**, **verb**, **object**) into a complete, grammatical **Urdu** sentence using an LSTM encoder-decoder. Urdu is a low-resource language, and Urdu sentences must agree in gender, number and person with the subject, so the task is harder than it looks.

This project asks whether a **pretrained multilingual transformer (mT5)** does better than the thesis LSTM, and in particular whether it can handle **words it never saw during training**, which happens whenever a new picture card is added to the app.

| Cards selected | Generated sentence |
|---|---|
| میں + پینا + دودھ | میں دودھ پینا چاہتا ہوں۔ |
| بڑی بہن + جانا + رکشا | بڑی بہن رکشے پر جانا چاہتی ہے۔ |

## Dataset

`data/sov_urdu_sentences.csv`: **12,722** card combinations and Urdu sentences, built for the thesis, covering 36 subjects, 113 verbs and about 250 objects (food, clothing, family members, places, activities).

Cleaning (`src/data.py`):
- Unicode NFKC normalisation, which maps Arabic presentation-form characters to standard Urdu letters.
- Duplicate rows removed, giving **11,829 unique inputs**. 689 inputs have more than one valid sentence, and all of them are kept as **multiple references** when scoring.
- About 1,200 rows have no verb or no object; the missing field is kept as `-` so the model learns those sentence patterns too.

## Two evaluation splits

| Split | Train / Val / Test | What it measures |
|---|---|---|
| **Random** | 9,463 / 1,182 / 1,184 | Reproducing patterns with words seen in training |
| **Unseen object** | 8,983 / 998 / 1,848 | 37 objects (15%) never appear in training. Measures generalisation to **new cards**. |

The random split alone overstates quality, because the dataset is built from templates and test sentences closely resemble training sentences. The unseen-object split is the realistic test for an app where new cards are added.

## Models

| Model | Description |
|---|---|
| **LSTM** (`src/lstm_baseline.py`) | Word-level encoder-decoder LSTM (256-dim embeddings, 512-dim hidden), the same model family as the thesis. Best epoch chosen by validation chrF. |
| **mT5-small** (`src/train_mt5.py`) | Google's pretrained multilingual T5 (300M parameters, trained on 101 languages including Urdu), fine-tuned for 8 epochs with beam search (4 beams). |

## Metrics (`src/scoring.py`)

| Metric | Meaning |
|---|---|
| **BLEU, chrF** | Standard generation metrics (sacreBLEU), scored against all references. chrF works at character level and suits Urdu morphology. |
| **Exact match %** | Output equals a reference sentence (ignoring diacritics and final punctuation). |
| **Object kept %** | The selected object word appears in the output. If the child picks "milk", the sentence must mention milk. The ceiling is about 96 to 97% because some references inflect the object (رکشا → رکشے). |
| **Ending match %** | The last two words (verb + auxiliary) match a reference. In Urdu these carry gender and number agreement, so this measures grammatical agreement. |

## Results

*Fill in after running the notebook.*

| Model | Split | BLEU | chrF | Exact match % | Object kept % | Ending match % |
|---|---|---|---|---|---|---|
| LSTM | Random | | | | | |
| mT5-small | Random | | | | | |
| LSTM | Unseen object | | | | | |
| mT5-small | Unseen object | | | | | |

![Comparison](results/comparison.png)

**Human rating** (20 unseen-object test inputs, blind A/B, 1 to 5 scale): LSTM fluency __ / meaning __, mT5 fluency __ / meaning __.

### Key findings
- *[e.g. On seen words both models are close (chrF X vs Y).]*
- *[e.g. On new objects the LSTM keeps the object in only X% of sentences, because a word-level model cannot produce words outside its training vocabulary; mT5 keeps it in Y%.]*
- *[e.g. Agreement (ending match) is high for both models, so the main gap is in content words.]*

### Error analysis
*[2 to 3 short examples from the predictions files showing typical LSTM and mT5 errors.]*

## Reproduce

Open `notebooks/run_colab.ipynb` in Google Colab with a T4 GPU and run all cells. Or locally:

```bash
pip install -r requirements.txt
python src/data.py
python src/lstm_baseline.py --split random
python src/lstm_baseline.py --split unseen_obj
python src/train_mt5.py --split random
python src/train_mt5.py --split unseen_obj
python src/report.py
```

## Related work
Original thesis: *Urdu Sentence Generation for Assisting Autistic and Non-verbal Children*, BS Computer Science, UET Lahore (New Campus), supervised by Dr. Qurat ul Ain Akram. App code: [FYP-Autism-Assistive-App](https://github.com/ch-ayesha/FYP-Autism-Assistive-App).

## Author
Ayesha Aslam · [GitHub](https://github.com/ch-ayesha) · [LinkedIn](https://www.linkedin.com/in/ayesha-ch00/)
