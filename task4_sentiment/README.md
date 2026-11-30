# Task 3: Sentiment Analysis with TF-IDF, Naive Bayes and Logistic Regression

## Objective
Build an NLP text classifier that labels reviews as positive or negative. Reviews are cleaned (lowercasing, HTML and punctuation removal, stopword removal, lemmatization), converted to TF-IDF vectors, and used to train and compare Multinomial Naive Bayes and Logistic Regression. The notebook also includes a `predict_sentiment()` function and an interactive test helper.

## Datasets

### Datheon starter file
Source: https://www.datheon.in/datasets/sentiment_reviews.csv

- Only **10 reviews**: 5 positive, 4 negative and 1 neutral
- The neutral review is not used, leaving **9 usable reviews**
- An 80/20 split would leave about 2 test reviews, so one wrong prediction would change accuracy by 50 percentage points. This is too small for a reliable benchmark.

### Benchmark dataset: NLTK movie reviews
Because the starter file is too small, the models were trained and benchmarked on the NLTK `movie_reviews` corpus, which fits the task's "customer product or movie review records".

- **2,000 reviews**: 1,000 positive and 1,000 negative (perfectly balanced)
- Average review length: **746 words**, reduced to **358 words** after cleaning
- The 9 usable Datheon reviews were kept for an extra check at the end

## Method
1. **Cleaning:** lowercase, remove HTML tags, expand contractions (for example "didn't" becomes "did not"), remove punctuation and digits, tokenize
2. **Stopword removal** with the NLTK English list. The negation words `not`, `no`, `nor` and `never` were **kept**, because removing them would turn "not good" into "good"
3. **Lemmatization** with `WordNetLemmatizer` (verb form first, then noun form)
4. **Split** 80/20, stratified: 1,600 train and 400 test reviews (800/800 train, 200/200 test)
5. **TF-IDF** with `TfidfVectorizer(max_features=5000)`, giving a 1,600 × 5,000 training matrix. It sits inside a scikit-learn `Pipeline`, so it is fitted on training data only (no leakage)
6. **Models:** `MultinomialNB` and `LogisticRegression`
7. **Evaluation:** accuracy, precision, recall, F1, confusion matrices, and the most influential words
8. **Helpers:** `predict_sentiment()` for single phrases and `interactive_test()` for live typing

Example of the cleaning:
```
Before: <br />I didn't like the acting, and the 2 actors were boring!
After:  not like act actor bore
```

## Results

### Test set performance (400 reviews)
Precision, recall and F1 are for the positive class.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.802 | 0.827 | 0.765 | 0.795 |
| Logistic Regression | **0.835** | 0.813 | 0.870 | **0.841** |

Logistic Regression classified **334 of 400** reviews correctly and Naive Bayes **321 of 400**, a difference of 13 reviews (3.3 percentage points).

### Per-class scores
| Model | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | negative | 0.78 | 0.84 | 0.81 |
| Naive Bayes | positive | 0.83 | 0.77 | 0.79 |
| Logistic Regression | negative | 0.86 | 0.80 | 0.83 |
| Logistic Regression | positive | 0.81 | 0.87 | 0.84 |

### Confusion matrices (rows = actual, columns = predicted)
| | Naive Bayes: pred. negative | Naive Bayes: pred. positive | Logistic Regression: pred. negative | Logistic Regression: pred. positive |
|---|---|---|---|---|
| **Actual negative** | 168 | 32 | 160 | 40 |
| **Actual positive** | 47 | 153 | 26 | 174 |

Naive Bayes is better at catching negative reviews (168 of 200), while Logistic Regression is better at catching positive ones (174 of 200).

### Most influential words (Logistic Regression weights)
| Pushes toward negative | Weight | Pushes toward positive | Weight |
|---|---|---|---|
| bad | -2.96 | great | +1.64 |
| bore | -1.79 | performance | +1.31 |
| worst | -1.75 | well | +1.16 |
| waste | -1.67 | excellent | +1.08 |
| no | -1.61 | | |
| not | -1.56 | | |

### Live test phrases
| Phrase | Naive Bayes | Logistic Regression |
|---|---|---|
| "This movie was fantastic, I loved every minute of it!" | positive (58%) | positive (56%) |
| "Terrible film. Boring plot and awful acting." | negative (85%) | negative (88%) |
| "I did not enjoy this at all, a complete waste of time." | negative (68%) | negative (67%) |
| "It was not bad, actually quite good." | negative (63%), wrong | negative (75%), wrong |
| "The product arrived on time." | negative (56%) | positive (53%) |

### Extra check on the Datheon starter reviews (9 usable reviews)
Both models classified **6 of 9 (66.7%)** correctly.
- Both missed "Stopped working after two days..." and "Customer support helped resolve my setup question..."
- Naive Bayes also missed "Not worth the money..."
- Logistic Regression also missed "Delivery was slow and package was missing one adapter cable."

## Conclusions

1. **Logistic Regression performed best.** It reached 83.5% accuracy (F1 0.841) against 80.2% (F1 0.795) for Naive Bayes, a gap of 13 reviews on a 400-review test set. This is a modest but real difference, unlike Task 1, where the models tied.
2. **The two models make different kinds of mistakes.** Naive Bayes misses more positive reviews (47 of 200 wrong), while Logistic Regression misses more negative ones (40 of 200 wrong).
3. **The learned words make sense.** Words such as `bad`, `worst` and `waste` push toward negative, and `great` and `excellent` toward positive. `no` and `not` are among the strongest negative words, which supports keeping negations during stopword removal.
4. **Some weights reflect dataset quirks, not sentiment.** For example `plot` (-1.69) is negative because reviewers often criticize plots, and `war` (+1.36) is positive because well-reviewed war films are common in this corpus.
5. **The Datheon file is too small to benchmark.** With 9 usable reviews, the test set would hold about 2 reviews, so a larger corpus was used for the accuracy benchmarks.
6. **The models do not transfer perfectly across domains.** Trained on movie reviews, both scored 6 of 9 (66.7%) on product reviews. Product words such as "working", "support" and "delivery" are rare in movie reviews.
7. **Negated phrases are a weakness.** "It was not bad, actually quite good" was predicted negative by both models, because TF-IDF treats words independently and cannot tell that "not" flips "bad".
8. **Neutral text is forced into a side.** "The product arrived on time" got only 53% to 56% confidence, because the models can only answer positive or negative.

## Limitations
- The benchmark uses movie reviews, not product reviews, because the starter dataset has only 10 rows.
- Results come from a single 80/20 split with `random_state=42`, so another split would give slightly different numbers.
- TF-IDF with single words ignores word order, so negation and sarcasm are often misread.
- Only two classes are supported, so neutral reviews cannot be identified.

## Future work
- Add word pairs with `TfidfVectorizer(ngram_range=(1, 2))`, which can capture phrases such as "not bad"
- Train on a larger set of product reviews for better results on product text
- Use cross-validation to compare the models more reliably than a single split
- Add a neutral class using a three-way label
- Try stronger models, such as a linear SVM or a pretrained transformer

## How to run
1. Open `task4.ipynb` in Google Colab or Jupyter and run all cells. The NLTK data downloads automatically, and the Datheon file loads from its URL (with a built-in copy of the same 10 rows as a fallback).
2. To test your own reviews, run `interactive_test()` in a new cell and type a review. Type `quit` to stop. You can also call `predict_sentiment("your text here")` directly.

**Libraries:** pandas, numpy, scikit-learn, nltk, seaborn, matplotlib

## Files
- `sentiment.ipynb`: the full notebook with outputs and plots
- `README.md`: this file
