"""
sentiment.py scores the sentiment of every aspect-tagged sentence with the
pretrained VADER model, then checks VADER against the review star ratings
(KAN-4 Steps 11 and 12).

How the functions in this file connect:

    build_sentiment_analyser()
        Loads VADER and adds the charger words from
        config.VADER_LEXICON_ADDITIONS to its word list.

    score_sentences(sentence_table)
        Runs VADER on every sentence and labels it positive, negative or
        neutral from the compound score.

    check_against_star_ratings(sentence_table)
        Step 12. Treats the review's star rating as a weak label
        (4-5 stars positive, 1-2 stars negative) and reports how often VADER
        agrees, as accuracy and macro-F1.

build_features.py calls score_sentences() and then
check_against_star_ratings().
"""

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config


# Step 11: VADER sentiment

def build_sentiment_analyser():
    """Return a VADER analyser that also knows our charger words."""
    sentiment_analyser = SentimentIntensityAnalyzer()
    # The lexicon is a plain dictionary of word -> score from -4 to +4.
    sentiment_analyser.lexicon.update(config.VADER_LEXICON_ADDITIONS)
    return sentiment_analyser


def label_from_compound_score(compound_score):
    """Turn VADER's compound score (from -1 to +1) into a label, using the
    standard VADER thresholds of +0.05 and -0.05."""
    if compound_score >= config.VADER_POSITIVE_THRESHOLD:
        return "positive"
    if compound_score <= config.VADER_NEGATIVE_THRESHOLD:
        return "negative"
    return "neutral"


def score_sentences(sentence_table):
    """
    Add the columns vader_compound and sentiment to the sentence table.

    Input:  the tagged sentence table from sentences.split_and_tag_reviews().
    Output: a copy of the table with the two new columns.
    """
    sentiment_analyser = build_sentiment_analyser()
    sentence_table = sentence_table.copy()

    # VADER flips the sentiment after negations such as "doesn't", but only
    # recognises them with a straight apostrophe. Many reviews use the curly
    # one ("doesn’t overheat"), so we straighten it before scoring.
    sentence_table["vader_compound"] = [
        sentiment_analyser.polarity_scores(sentence.replace("’", "'"))["compound"]
        for sentence in sentence_table["sentence"]
    ]
    sentence_table["sentiment"] = sentence_table["vader_compound"].apply(label_from_compound_score)

    label_counts = sentence_table["sentiment"].value_counts().to_dict()
    print(f"  Step 11: VADER labels {label_counts}")
    return sentence_table


# Step 12: weak-label sanity check

def star_rating_to_weak_label(star_rating):
    """Map a review's star rating to a weak sentiment label, or None for
    3-star reviews, which are mixed and left out of the check."""
    if star_rating in config.POSITIVE_STAR_RATINGS:
        return "positive"
    if star_rating in config.NEGATIVE_STAR_RATINGS:
        return "negative"
    return None


def check_against_star_ratings(sentence_table):
    """
    Compare VADER's sentence labels with the star rating of the review each
    sentence came from, and write the results to config.SENTIMENT_CHECK_FILE.

    Star ratings are WEAK labels: a 5-star review can still contain a
    complaint ("it gets a bit warm"), so some disagreement is expected even
    when VADER is right. The report must say so.

    Two views are reported:
        All sentences. VADER's "neutral" counts as a miss, because the weak
        label is always positive or negative.
        Opinion sentences only. Sentences VADER calls neutral are left out,
        which shows how often VADER picks the right direction when it does
        commit to one.

    Also saves a sample of sentences where VADER and the stars disagree, for
    the error discussion in the report.
    """
    check_table = sentence_table.copy()
    check_table["weak_label"] = check_table["rating"].apply(star_rating_to_weak_label)
    check_table = check_table.dropna(subset=["weak_label"])

    two_labels = ["positive", "negative"]
    all_three_labels = ["positive", "negative", "neutral"]

    # View 1: every sentence that has a weak label.
    accuracy_all = accuracy_score(check_table["weak_label"], check_table["sentiment"])
    macro_f1_all = f1_score(check_table["weak_label"], check_table["sentiment"],
                            labels=two_labels, average="macro", zero_division=0)

    # View 2: only sentences VADER did not call neutral.
    opinion_table = check_table[check_table["sentiment"] != "neutral"]
    accuracy_opinion = accuracy_score(opinion_table["weak_label"], opinion_table["sentiment"])
    macro_f1_opinion = f1_score(opinion_table["weak_label"], opinion_table["sentiment"],
                                labels=two_labels, average="macro", zero_division=0)

    # Rows are the star-based label, columns are VADER's label.
    matrix = confusion_matrix(check_table["weak_label"], check_table["sentiment"],
                              labels=all_three_labels)
    matrix_table = pd.DataFrame(matrix, index=[f"stars say {label}" for label in all_three_labels],
                                columns=[f"VADER says {label}" for label in all_three_labels])
    matrix_table = matrix_table.drop(index="stars say neutral")

    weak_label_counts = check_table["weak_label"].value_counts().to_dict()
    left_out_count = len(sentence_table) - len(check_table)

    report_lines = [
        "Step 12: VADER sentence labels compared with review star ratings (weak labels)",
        "",
        "Weak label: 4-5 star review = positive, 1-2 star review = negative.",
        f"3-star sentences left out: {left_out_count:,}",
        f"Sentences checked: {len(check_table):,} {weak_label_counts}",
        "",
        "All checked sentences (VADER neutral counts as a miss)",
        f"  accuracy  {accuracy_all:.3f}",
        f"  macro-F1  {macro_f1_all:.3f}",
        "",
        f"Opinion sentences only ({len(opinion_table):,} where VADER is not neutral)",
        f"  accuracy  {accuracy_opinion:.3f}",
        f"  macro-F1  {macro_f1_opinion:.3f}",
        "",
        "Confusion matrix",
        matrix_table.to_string(),
        "",
        "Caution: star ratings describe the whole review, not the sentence, so",
        "these numbers are a sanity check, not a true accuracy measurement.",
    ]
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.SENTIMENT_CHECK_FILE.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Save examples where VADER confidently disagrees with the stars.
    disagreements = opinion_table[opinion_table["weak_label"] != opinion_table["sentiment"]]
    disagreement_sample = disagreements.sample(
        n=min(config.DISAGREEMENT_SAMPLE_SIZE, len(disagreements)), random_state=config.SEED)
    disagreement_sample[["rating", "weak_label", "sentiment", "vader_compound",
                         "aspects", "sentence"]].to_csv(config.SENTIMENT_DISAGREEMENTS_FILE,
                                                        index=False)

    print(f"  Step 12: accuracy {accuracy_all:.3f}, macro-F1 {macro_f1_all:.3f} (all); "
          f"accuracy {accuracy_opinion:.3f}, macro-F1 {macro_f1_opinion:.3f} (opinion only)")
    print(f"           details in {config.SENTIMENT_CHECK_FILE.name}")
    return {"accuracy_all": accuracy_all, "macro_f1_all": macro_f1_all,
            "accuracy_opinion_only": accuracy_opinion, "macro_f1_opinion_only": macro_f1_opinion}
