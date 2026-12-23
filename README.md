# Financial Tweet Sentiment

**Objective:** I built a model that labels financial tweets as bearish, bullish or neutral.

## Problem

Market news appears on social media faster than anyone can read it. The task is to label each short text by the direction it implies. Two thirds of the texts are neutral, so a model can look accurate while missing the signals that matter. I therefore rank models by macro F1, which counts every class equally.

## Data

9,543 labelled texts for training and 2,388 for testing. The sizes and labels match the public [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) dataset (MIT licence). No data is stored here.

![Number of texts per class](figures/class_balance.png)

*Neutral texts dominate: always answering neutral is already right 64.7% of the time.*

## Approach

1. **Clean:** I lowercased the text, removed links, mapped stock symbols to one token, kept negations and lemmatised.
2. **Represent:** I turned the text into numbers with TF IDF, Word2Vec, GloVe and DistilBERT.
3. **Compare** (`sentiment_experiments.ipynb`): I trained seven models and scored them on the same 1,909 validation texts.
4. **Ship** (`sentiment_final.ipynb`): I built one simple pipeline and retrained it on all labelled texts.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF IDF with linear SVM | 0.813 | 0.743 |
| TF IDF with logistic regression (final) | 0.803 | 0.742 |
| DistilBERT, fine tuned | 0.783 | 0.705 |
| TF IDF with random forest | 0.799 | 0.693 |
| DistilBERT, frozen, with logistic regression | 0.713 | 0.642 |
| GloVe with logistic regression | 0.661 | 0.600 |
| Word2Vec with logistic regression | 0.673 | 0.599 |

![Macro F1 of the seven models](figures/model_comparison.png)

*The two linear models on TF IDF lead, and are practically tied.*

I trained DistilBERT on small samples to run without a graphics card: 1,500 texts and one epoch when fine tuned, 2,000 texts when frozen. The other models used all 7,634 training texts, so DistilBERT could improve with more training.

![Confusion matrix of the final model](figures/confusion_matrix.png)

*Final model: most mistakes are between neutral and the other two classes.*

The final model scores F1 0.64 on bearish, 0.72 on bullish and 0.87 on neutral texts.

## Conclusions

* **Simple wins here.** A light linear model beat every other approach I ran, trains in seconds and needs no special hardware, so it is cheap to put into use.
* **Bad news is the hardest to catch.** About one in three bearish texts is missed. For an investor this is the most expensive mistake, so the tool should support an analyst and not trade alone.
* **Accuracy alone misleads.** The final model is about 16 points more accurate than always answering neutral, and only the score per class shows where it is still weak.
* **The best next step is more bearish examples**, followed by training DistilBERT on the full data.

The experiments notebook also contains optional code for a large language model classifier and an agent. They need a paid Azure key and were not run, so no score is given.

## Tech stack

Python, `scikit-learn`, NLTK, gensim, Hugging Face Transformers, PyTorch, LangChain (optional), pandas, Matplotlib, Seaborn

## How to run

1. Run `pip install -r requirements.txt`.
2. Place `train.csv` (columns `text`, `label`) and `test.csv` (columns `id`, `text`) in a `data` folder.
3. Run `sentiment_final.ipynb`. It takes about a minute on a laptop.
4. Run `sentiment_experiments.ipynb` to compare all models. Allow about 10 to 15 minutes without a graphics card, or set `RUN_TRANSFORMERS = False` to skip DistilBERT.

The optional sections need `RUN_EXTRAS = True`, the variables `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_DEPLOYMENT`, and a key file.
