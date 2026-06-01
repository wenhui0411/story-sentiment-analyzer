import re

import matplotlib.pyplot as plt
import pandas as pd
import spacy
import streamlit as st
from transformers import pipeline


# Adapted from the notebook for Streamlit:
# keep the same lightweight spaCy sentencizer used for sentence segmentation.
nlp_preprocess = spacy.blank("en")
nlp_preprocess.add_pipe("sentencizer")


def clean_text(text):
    """
    Clean raw story input by removing extra spaces,
    empty lines, and unnecessary line breaks.
    """
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Normalize different line break formats
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove empty lines and strip each line
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    # Join lines into one paragraph
    text = " ".join(lines)

    # Remove repeated spaces
    text = re.sub(r"\s+", " ", text)

    # Remove spaces before punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)

    return text.strip()


def split_into_sentences(text):
    """
    Split cleaned story text into ordered English sentences.
    """
    cleaned_text = clean_text(text)

    if cleaned_text == "":
        return []

    doc = nlp_preprocess(cleaned_text)

    sentences = []
    for sent in doc.sents:
        sentence = sent.text.strip()
        if sentence:
            sentences.append(sentence)

    return sentences


def preprocess_story(text):
    """
    Full preprocessing pipeline.

    Input:
        Raw English story text.

    Output:
        A DataFrame with sentence_id and sentence columns.
    """
    sentences = split_into_sentences(text)

    result = []
    for index, sentence in enumerate(sentences, start=1):
        result.append({
            "sentence_id": index,
            "sentence": sentence
        })

    return pd.DataFrame(result)


@st.cache_resource
def load_sentiment_models():
    """
    Adapted from the notebook for Streamlit:
    st.cache_resource prevents the Hugging Face models from reloading
    every time the user clicks the Analyze button.
    """
    model_stars = pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        top_k=None,
    )

    model_binary = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        top_k=None,
    )

    return model_stars, model_binary


def analyze_ensemble(sentences, model_stars=None, model_binary=None,
                     weight_stars=0.7, weight_binary=0.3):
    """
    Notebook logic preserved.

    Streamlit adaptation:
    model_stars and model_binary can be passed in from load_sentiment_models()
    so cached model objects are reused. If not passed, they are loaded through
    the same cached function. Both models are now called in batch mode so a
    long story is analyzed in two Hugging Face calls instead of 2*N.
    """
    if model_stars is None or model_binary is None:
        model_stars, model_binary = load_sentiment_models()

    if not sentences:
        return []

    batched_stars = model_stars(sentences, truncation=True, max_length=512)
    batched_binary = model_binary(sentences, truncation=True, max_length=512)

    results = []
    for sentence, scores_stars, scores_bin in zip(
        sentences, batched_stars, batched_binary
    ):
        # Stars model (normalize to 1-5 then 0-1)
        weighted = sum(int(s["label"].split()[0]) * s["score"] for s in scores_stars)
        norm_stars = (weighted - 1) / 4  # normalize to 0-1

        # Binary model — fallback to 0.5 if the POSITIVE label is missing
        # so the pipeline never crashes on unexpected model output.
        pos_score = next(
            (s["score"] for s in scores_bin if s["label"] == "POSITIVE"),
            0.5,
        )

        # Combine
        final_score = (norm_stars * weight_stars) + (pos_score * weight_binary)
        sentiment = "POSITIVE" if final_score > 0.6 else "NEGATIVE" if final_score < 0.35 else "NEUTRAL"

        results.append({
            "sentence": sentence,
            "final_score": round(final_score, 4),
            "sentiment": sentiment
        })
    return results


def convert_to_sentiment_table(output):
    table_results = []

    for i, item in enumerate(output, start=1):
        final_score = item["final_score"]
        sentiment_score = (final_score * 2) - 1

        if abs(sentiment_score) >= 0.7:
            strength = "Strong"
        elif abs(sentiment_score) >= 0.3:
            strength = "Moderate"
        else:
            strength = "Weak / Neutral"

        table_results.append({
            "Sentence No.": i,
            "Sentence": item["sentence"],
            "Final Score (0 to 1)": round(final_score, 4),
            "Predicted Sentiment": item["sentiment"],
            "Sentiment Score (-1 to +1)": round(sentiment_score, 4),
            "Sentiment Strength": strength
        })

    return pd.DataFrame(table_results)


def apply_moving_average_smoothing(sentiment_df):
    """
    Adapted from the notebook for Streamlit:
    the original df_smoothing creation and rolling(window=3, min_periods=1)
    logic is wrapped in a function so it can run after button clicks.
    """
    df_smoothing = pd.DataFrame({
        "Sentence No.": sentiment_df["Sentence No."],
        "Sentence": sentiment_df["Sentence"],
        "Raw Sentiment Score": sentiment_df["Sentiment Score (-1 to +1)"]
    })

    # Window size = 3
    # min_periods=1 prevents NaN on first and last rows
    df_smoothing["Smoothed Sentiment Score"] = (
        df_smoothing["Raw Sentiment Score"]
        .rolling(window=3, min_periods=1)
        .mean()
        .round(4)
    )

    df_smoothing["Raw Sentiment Score"] = (
        df_smoothing["Raw Sentiment Score"].round(4)
    )

    return df_smoothing


def compute_sentiment_distribution(sentiment_df):
    """
    Return a small DataFrame describing how many sentences fall into each
    sentiment label, plus the percentage of the story.
    """
    counts = sentiment_df["Predicted Sentiment"].value_counts()
    # Keep a stable ordering so the bar chart and badges line up regardless
    # of which labels happen to appear in the story.
    ordered = ["POSITIVE", "NEUTRAL", "NEGATIVE"]
    rows = []
    total = len(sentiment_df)
    for label in ordered:
        count = int(counts.get(label, 0))
        pct = round((count / total) * 100, 1) if total else 0.0
        rows.append({"Sentiment": label, "Count": count, "Percentage": pct})
    return pd.DataFrame(rows)


def count_words(text):
    """
    Streamlit demo guard only:
    counts words before analysis without changing preprocessing logic.
    """
    return len(re.findall(r"\b[\w']+\b", text))


def plot_sentiment_arc(sentence_numbers, raw_scores, smoothed_scores,
                       show_raw=True, show_smoothed=True):
    fig, ax = plt.subplots(figsize=(11, 5.5))

    # Neutral baseline at 0 separates positive vs negative regions
    ax.axhline(0, color="gray", linestyle="--", linewidth=1,
               label="Neutral (0)", zorder=1)

    # Shade positive / negative regions for readability
    ax.axhspan(0, 1.05, facecolor="#e6f4ea", alpha=0.45, zorder=0)
    ax.axhspan(-1.05, 0, facecolor="#fce8e6", alpha=0.45, zorder=0)

    # Raw sentiment line (sentence-level)
    if show_raw:
        ax.plot(sentence_numbers, raw_scores,
                marker="o", linestyle="-", linewidth=1.5,
                color="#1f77b4", alpha=0.65,
                label="Raw Sentiment", zorder=2)

    # Smoothed sentiment line (overall emotional arc)
    if show_smoothed:
        ax.plot(sentence_numbers, smoothed_scores,
                marker="s", linestyle="-", linewidth=2.5,
                color="#d62728",
                label="Smoothed Sentiment (Arc)", zorder=3)

    # Title and axis labels
    ax.set_title("Sentiment Arc Across the Narrative",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Story Progression / Sentence Number", fontsize=11)
    ax.set_ylabel("Sentiment Score", fontsize=11)

    # Y-axis fixed between -1 and +1 so the scale is always meaningful
    ax.set_ylim(-1.05, 1.05)

    # Show sentence numbers on the x-axis, thinning automatically for long
    # stories so the labels remain readable.
    n = len(sentence_numbers)
    if n <= 20:
        tick_step = 1
    elif n <= 50:
        tick_step = 5
    elif n <= 100:
        tick_step = 10
    else:
        tick_step = 20
    ax.set_xticks(sentence_numbers[::tick_step])

    # Light grid for readability
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0)

    ax.legend(loc="best", framealpha=0.9)

    plt.tight_layout()

    # Streamlit adaptation:
    # the notebook used plt.show(); here we return fig for st.pyplot(fig).
    return fig


def _classify_arc_shape(scores):
    """
    Classify the overall shape of the smoothed sentiment arc by comparing
    the average of the middle third against the beginning and ending thirds.
    Returns a short human-readable label.
    """
    n = len(scores)
    if n < 3:
        return "flat"

    third = max(1, n // 3)
    begin_avg = sum(scores[:third]) / third
    middle_avg = sum(scores[third:n - third]) / max(1, n - 2 * third)
    end_avg = sum(scores[-third:]) / third

    drop_to_middle = middle_avg - begin_avg
    rise_from_middle = end_avg - middle_avg
    overall = end_avg - begin_avg

    # U-shape: starts high, dips, recovers.
    if drop_to_middle < -0.15 and rise_from_middle > 0.15:
        return "u-shaped"
    # Inverted U: starts low, peaks, falls.
    if drop_to_middle > 0.15 and rise_from_middle < -0.15:
        return "inverted-u"
    if overall > 0.15:
        return "rising"
    if overall < -0.15:
        return "falling"
    return "stable"


def interpret_sentiment_arc(smoothed_scores):
    """
    Rule-based narrative interpretation that considers the full arc:
    beginning vs ending, peak and valley sentences, average tone,
    volatility, and overall arc shape.
    """
    if not smoothed_scores:
        return "Not enough sentence-level scores were produced for interpretation."

    n = len(smoothed_scores)
    beginning_score = smoothed_scores[0]
    ending_score = smoothed_scores[-1]
    average_score = sum(smoothed_scores) / n
    peak_score = max(smoothed_scores)
    valley_score = min(smoothed_scores)
    peak_index = smoothed_scores.index(peak_score) + 1
    valley_index = smoothed_scores.index(valley_score) + 1

    # Simple standard deviation for volatility.
    variance = sum((s - average_score) ** 2 for s in smoothed_scores) / n
    volatility = variance ** 0.5

    change = ending_score - beginning_score
    if change > 0.05:
        trend = "The narrative shows an upward emotional trend."
    elif change < -0.05:
        trend = "The narrative shows a downward emotional trend."
    else:
        trend = "The emotional tone remains relatively stable."

    if ending_score > 0.1:
        final_tone = "The final tone is positive."
    elif ending_score < -0.1:
        final_tone = "The final tone is negative."
    else:
        final_tone = "The final tone is near neutral."

    if average_score > 0.1:
        overall_mood = "Overall, the narrative leans positive."
    elif average_score < -0.1:
        overall_mood = "Overall, the narrative leans negative."
    else:
        overall_mood = "Overall, the narrative is emotionally balanced."

    if volatility < 0.15:
        volatility_note = "Emotional intensity stays fairly consistent."
    elif volatility < 0.35:
        volatility_note = "The story has moderate emotional swings."
    else:
        volatility_note = "The story is emotionally turbulent, with large swings."

    shape = _classify_arc_shape(smoothed_scores)
    shape_descriptions = {
        "u-shaped": "The arc resembles a U-shape: a hopeful start, a low middle, and a recovery toward the end.",
        "inverted-u": "The arc resembles an inverted-U: a slow build to an emotional high, followed by a decline.",
        "rising": "The arc trends upward across the narrative.",
        "falling": "The arc trends downward across the narrative.",
        "stable": "The arc remains relatively level throughout.",
        "flat": "The arc is too short to assign a meaningful shape.",
    }
    shape_note = shape_descriptions.get(shape, "")

    return (
        f"{trend} {final_tone} {overall_mood} {volatility_note} {shape_note} "
        f"Beginning score: {beginning_score:.4f}; ending score: {ending_score:.4f}; "
        f"average: {average_score:.4f}. "
        f"Peak sentiment at sentence {peak_index} ({peak_score:.4f}); "
        f"lowest at sentence {valley_index} ({valley_score:.4f})."
    )


def style_sentiment_table(df):
    """
    Color sentence rows by predicted sentiment so the table is scannable.
    """
    def row_style(row):
        sentiment = row["Predicted Sentiment"]
        if sentiment == "POSITIVE":
            color = "background-color: #d4edda; color: #155724"
        elif sentiment == "NEGATIVE":
            color = "background-color: #f8d7da; color: #721c24"
        else:
            color = "background-color: #e2e3e5; color: #383d41"
        return [color] * len(row)

    return df.style.apply(row_style, axis=1).format({
        "Final Score (0 to 1)": "{:.4f}",
        "Sentiment Score (-1 to +1)": "{:.4f}",
        "Smoothed Sentiment Score": "{:.4f}",
    })


def request_clear_analysis():
    """
    Streamlit UI reset only.
    Sets a pending flag so the actual reset happens at the top of the next
    rerun, BEFORE the text_area widget is instantiated. This avoids
    "session_state cannot be modified after the widget is instantiated".
    """
    st.session_state["pending_clear"] = True


def main():
    st.set_page_config(page_title="Story Sentiment Analyzer", layout="wide")

    # Apply any pending clear BEFORE the text_area is instantiated. Modifying
    # session_state for a widget key after the widget exists is illegal in
    # Streamlit, so the Clear button only sets a flag and reruns.
    if st.session_state.get("pending_clear"):
        st.session_state["story_input"] = ""
        st.session_state["analysis_result"] = None
        st.session_state["pending_clear"] = False

    if "story_input" not in st.session_state:
        st.session_state["story_input"] = ""

    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None

    st.title("Story Sentiment Analyzer")
    st.write(
        "Analyze an English story sentence by sentence and visualize its "
        "sentiment arc using the original notebook pipeline."
    )

    # Streamlit UI addition only:
    # project/topic and team details are shown here without changing
    # the original NLP pipeline.
    with st.expander("About Us"):
        st.markdown("**Topic:** Story Sentiment Analyzer: Tracking Sentiment Arc Across a Narrative")
        st.markdown(
            """
            **Team Members**

            - ZHANG YONGBIN (23051100)
            - TENG JING TIAN (22105916)
            - CHEU ZI YUAN (22056646)
            - CHEW YING YING (22121893)
            - LEE WEN HUI (23004925)
            - TAN LIAN (22119388)
            """
        )

    st.caption(
        "Tip: use proper punctuation (periods, question marks, exclamation marks) "
        "for clean sentence segmentation. The story should contain between "
        "**10 and 5000 words** and be split into **2 to 120 sentences**."
    )

    story_input = st.text_area(
        "Enter an English story",
        height=260,
        placeholder="Paste or type your story here...",
        key="story_input"
    )

    # Streamlit compatibility note:
    # handle Clear before any analysis happens so the text area resets cleanly
    # via session_state on the next rerun.
    button_col1, button_col2, _ = st.columns([1, 1, 4])
    with button_col1:
        analyze_button = st.button("Analyze Sentiment Arc", type="primary",
                                   use_container_width=True)
    with button_col2:
        if st.button("Clear / Reset", use_container_width=True):
            request_clear_analysis()
            st.rerun()

    if analyze_button:
        st.session_state["analysis_result"] = None

        if not story_input.strip():
            st.warning("Please enter an English story before analyzing.")
        else:
            word_count = count_words(story_input)

            if word_count < 10:
                st.warning("The story is too short. Please enter around 10 words or at least 2 sentences.")
                return

            if word_count > 5000:
                st.warning("The story is too long for this demo. Please keep it around 5000 words or less.")
                return

            sentence_df = preprocess_story(story_input)

            if sentence_df.empty:
                st.warning("No sentences were detected. Please enter a longer story.")
                return

            sentences = sentence_df["sentence"].tolist()
            sentence_count = len(sentences)

            if word_count > 30 and sentence_count == 1:
                st.warning(
                    "Only one sentence was detected. Please add punctuation "
                    "for a clearer sentence-level sentiment arc."
                )

            if sentence_count < 2:
                st.warning("Please enter at least 2 detected sentences for a clearer sentiment arc.")
                return

            if sentence_count > 120:
                st.warning("Too many sentences were detected for this demo. Please keep it to 120 sentences or less.")
                return

            with st.spinner("Loading cached models and analyzing sentiment..."):
                model_stars, model_binary = load_sentiment_models()
                output = analyze_ensemble(sentences, model_stars, model_binary)

            sentiment_df = convert_to_sentiment_table(output)
            df_smoothing = apply_moving_average_smoothing(sentiment_df)

            sentence_numbers = df_smoothing["Sentence No."].tolist()
            raw_scores = df_smoothing["Raw Sentiment Score"].tolist()
            smoothed_scores = df_smoothing["Smoothed Sentiment Score"].tolist()

            # "Sentiment Score (-1 to +1)" already holds the raw per-sentence
            # score, so only the smoothed column needs to be merged in.
            display_df = sentiment_df.copy()
            display_df["Smoothed Sentiment Score"] = df_smoothing["Smoothed Sentiment Score"]

            distribution_df = compute_sentiment_distribution(sentiment_df)

            peak_idx = (
                sentiment_df["Sentiment Score (-1 to +1)"].idxmax()
            )
            valley_idx = (
                sentiment_df["Sentiment Score (-1 to +1)"].idxmin()
            )

            st.session_state["analysis_result"] = {
                "display_df": display_df,
                "distribution_df": distribution_df,
                "sentence_numbers": sentence_numbers,
                "raw_scores": raw_scores,
                "smoothed_scores": smoothed_scores,
                "total_sentences": sentence_count,
                "average_score": round(
                    sum(raw_scores) / len(raw_scores), 4
                ) if raw_scores else 0.0,
                "peak_sentence_no": int(sentiment_df.loc[peak_idx, "Sentence No."]),
                "peak_sentence_score": float(
                    sentiment_df.loc[peak_idx, "Sentiment Score (-1 to +1)"]
                ),
                "valley_sentence_no": int(
                    sentiment_df.loc[valley_idx, "Sentence No."]
                ),
                "valley_sentence_score": float(
                    sentiment_df.loc[valley_idx, "Sentiment Score (-1 to +1)"]
                ),
                "summary": interpret_sentiment_arc(smoothed_scores),
            }

    analysis_result = st.session_state["analysis_result"]

    if analysis_result is not None:
        st.subheader("Story Overview")
        metric_cols = st.columns(4)
        metric_cols[0].metric(
            "Total sentences", analysis_result["total_sentences"]
        )
        metric_cols[1].metric(
            "Average sentiment",
            f"{analysis_result['average_score']:+.3f}",
            help="Mean of raw per-sentence scores on a -1 to +1 scale.",
        )
        metric_cols[2].metric(
            f"Most positive (sentence #{analysis_result['peak_sentence_no']})",
            f"{analysis_result['peak_sentence_score']:+.3f}",
        )
        metric_cols[3].metric(
            f"Most negative (sentence #{analysis_result['valley_sentence_no']})",
            f"{analysis_result['valley_sentence_score']:+.3f}",
        )

        st.subheader("Sentiment Distribution")
        dist_col1, dist_col2 = st.columns([2, 3])
        with dist_col1:
            st.dataframe(
                analysis_result["distribution_df"],
                use_container_width=True,
                hide_index=True,
            )
        with dist_col2:
            chart_df = (
                analysis_result["distribution_df"]
                .set_index("Sentiment")[["Count"]]
            )
            st.bar_chart(chart_df, height=180)

        st.subheader("Sentiment Arc")
        # Checkbox lives next to the chart it controls so the relationship
        # is obvious.
        show_smoothed_only = st.checkbox(
            "Show smoothed arc only", value=False, key="show_smoothed_only"
        )
        fig = plot_sentiment_arc(
            analysis_result["sentence_numbers"],
            analysis_result["raw_scores"],
            analysis_result["smoothed_scores"],
            show_raw=not show_smoothed_only,
            show_smoothed=True,
        )
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Sentence-Level Sentiment Results")
        st.dataframe(
            style_sentiment_table(analysis_result["display_df"]),
            use_container_width=True,
            hide_index=True,
        )
        csv_data = analysis_result["display_df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download results as CSV",
            data=csv_data,
            file_name="sentiment_analysis.csv",
            mime="text/csv",
        )

        st.subheader("Interpretation Summary")
        st.write(analysis_result["summary"])


if __name__ == "__main__":
    main()
