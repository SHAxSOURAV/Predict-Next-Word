"""Streamlit web app for Next-Word Prediction & Text Generation (Hamlet LSTM)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import generate_text, load_bundle, predict_top_k

st.set_page_config(
    page_title="Next-Word Prediction (LSTM)",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_PROMPTS = [
    "To be or not to",
    "Look where it come",
    "O my lord I",
    "What is the matter",
    "Good night sweet",
]


@st.cache_resource(show_spinner="Loading LSTM language model...")
def get_bundle() -> dict:
    return load_bundle()


def main() -> None:
    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    if "seed_input" not in st.session_state:
        st.session_state["seed_input"] = SAMPLE_PROMPTS[0]

    # Sidebar
    with st.sidebar:
        st.header("Model Info")
        mode_label = (
            "Native Keras (`next_word.keras` + `tokenizer.json`)"
            if bundle["mode"] == "keras"
            else "Legacy (`next_word.h5` + `tokenizer.pickle`)"
        )
        st.caption(f"**Artifact mode:** {mode_label}")
        c1, c2 = st.columns(2)
        c1.metric("Vocab Size", f"{bundle['vocab_size']:,}")
        c2.metric("Context Window", f"{bundle['max_sequence_len'] - 1} words")

        metrics = bundle.get("metrics")
        if metrics:
            st.caption(
                f"Val Accuracy: **{metrics['best_val_accuracy'] * 100:.2f}%** · "
                f"Val Loss: **{metrics['best_val_loss']:.3f}**"
            )

        st.divider()
        st.subheader("Generation Settings")
        top_k = st.slider("Top-K suggestions", min_value=3, max_value=10, value=5)
        temperature = st.slider(
            "Temperature",
            min_value=0.2,
            max_value=1.5,
            value=0.8,
            step=0.1,
            help="Lower = more conservative/deterministic; higher = more creative.",
        )

        st.divider()
        st.subheader("Sample Hamlet Prompts")
        for prompt in SAMPLE_PROMPTS:
            if st.button(prompt, use_container_width=True):
                st.session_state["seed_input"] = prompt
                st.rerun()

    st.title("Next-Word Prediction with LSTM")
    st.markdown(
        "Trained on Shakespeare's *Hamlet*. Predict the most likely next word with probabilities "
        "or generate multi-word continuations."
    )

    tab_next, tab_gen = st.tabs(["Next-Word Suggestions", "Multi-Word Generator"])

    with tab_next:
        seed_text = st.text_input(
            "Enter a phrase:",
            key="seed_input",
            placeholder="e.g., To be or not to",
        )
        if st.button("Predict Next Word", type="primary"):
            try:
                candidates = predict_top_k(
                    seed_text,
                    bundle,
                    top_k=top_k,
                    temperature=temperature,
                )
            except Exception as exc:
                st.warning(str(exc))
            else:
                best = candidates[0]
                col_a, col_b = st.columns([1.0, 1.4], gap="large")
                with col_a:
                    st.metric("Top Prediction", best["word"])
                    st.metric("Probability", f"{best['percentage']:.2f}%")
                    st.success(f"**Preview:** {seed_text.strip()} **{best['word']}**")
                with col_b:
                    st.subheader(f"Top {len(candidates)} Candidates")
                    df_chart = pd.DataFrame(
                        [{"Word": c["word"], "Probability (%)": c["percentage"]} for c in candidates]
                    ).set_index("Word")
                    st.bar_chart(df_chart)
                    st.dataframe(df_chart, use_container_width=True)

    with tab_gen:
        gen_seed = st.text_input(
            "Starting phrase:",
            value=st.session_state["seed_input"],
            key="gen_seed_input",
        )
        c1, c2 = st.columns([2, 1])
        with c1:
            num_words = st.slider("Words to generate", min_value=1, max_value=25, value=10)
        with c2:
            greedy = st.checkbox("Greedy (always pick #1)", value=False)

        if st.button("Generate Continuation", type="primary"):
            try:
                output = generate_text(
                    gen_seed,
                    bundle,
                    num_words=num_words,
                    temperature=temperature,
                    greedy=greedy,
                )
            except Exception as exc:
                st.warning(str(exc))
            else:
                st.subheader("Generated Text")
                st.info(output)


if __name__ == "__main__":
    main()
