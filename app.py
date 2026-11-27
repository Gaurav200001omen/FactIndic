import streamlit as st
from src.preprocess import clean_text
from src.summarizer import FactIndicSummarizer
from src.factuality_verifier import FactualityVerifier

st.set_page_config(page_title="FactIndic", layout="wide")

st.title("FactIndic")
st.caption(
    ""
    ""
)


@st.cache_resource
def load_models(model_name: str, use_nli: bool):
    summarizer = FactIndicSummarizer(model_name=model_name)
    verifier = FactualityVerifier(use_nli=use_nli)
    return summarizer, verifier


with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox(
        "LLM Model (RTX 3050 4GB Friendly)",
        ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"],
        index=0,
    )
    use_nli = st.checkbox("Enable Multilingual NLI in HFS-Indic", value=True)
    threshold = st.slider("Self-Correction Trigger Threshold (HFS-Indic)", 0.50, 0.95, 0.75, 0.05)
    st.info("First run downloads models from HuggingFace (~3 GB for Qwen 1.5B + ~550 MB for mDeBERTa NLI).")

sample_texts = {
    "Hinglish (Code-Mixed)": (
        "ISRO ne 14 August 2025 ko Sriharikota se ek naya weather satellite successfully "
        "launch kiya. Is satellite ka weight 2275 kg hai aur yeh agle 10 years tak cyclone "
        "aur monsoon ka accurate data provide karega."
    ),
    "Hindi (Monolingual)": (
        "भारत में 2025 के दौरान सौर ऊर्जा उत्पादन में 28 प्रतिशत की वृद्धि दर्ज की गई है। "
        "राजस्थान और गुजरात ने कुल उत्पादन में 45 प्रतिशत का योगदान दिया। "
        "सरकार का लक्ष्य 2030 तक 500 गीगावाट नवीकरणीय ऊर्जा क्षमता हासिल करना है।"
    ),
    "Banglish (Code-Mixed)": (
        "2025 saale West Bengal er IT sector e export 22 percent increase hoyeche. "
        "Kolkata r Salt Lake ar New Town e notun 15 ti IT company tader office open koreche, "
        "jar fole pray 12000 notun jobs create hoyeche."
    ),
}

preset = st.selectbox("Load a Sample Document:", ["Custom Input"] + list(sample_texts.keys()))
default_val = sample_texts.get(preset, "")
input_text = st.text_area("Enter Indic or Code-Mixed Document:", value=default_val, height=140)

if st.button("Run 3-Way Comparison & Self-Correction", type="primary"):
    if not input_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(input_text)
        src_words = len(cleaned.split())

        with st.spinner("Running Standard, Factuality-Aware, and FactIndic-Refine..."):
            summarizer, verifier = load_models(model_choice, use_nli)

            std_sum, std_time = summarizer.summarize(cleaned, strategy="standard")
            std_ver = verifier.verify(cleaned, std_sum)

            fact_sum, fact_time = summarizer.summarize(cleaned, strategy="factuality")
            fact_ver = verifier.verify(cleaned, fact_sum)

            ref_sum, ref_time, ref_ver, triggered = summarizer.summarize_with_refine(
                cleaned, verifier=verifier, threshold=threshold
            )

        st.markdown(f"**Source Length:** `{src_words} words`")
        col1, col2, col3 = st.columns(3)

        def render_card(col, title, summary, ver, inf_time, extra_badge=None):
            with col:
                st.subheader(title)
                if extra_badge:
                    st.caption(extra_badge)
                st.write(summary)
                st.metric("HFS-Indic Score", f"{ver['hfs_indic_score']:.2f}", delta=ver["verdict"])
                st.caption(
                    f"Num F1: {ver['num_f1']} | Tok Prec: {ver['tok_precision']} | "
                    f"Compression: {len(summary.split())/src_words:.2f} | Time: {inf_time}s"
                )
                if ver["hallucinated_numbers"]:
                    st.error(f"Hallucinated Numbers: {', '.join(ver['hallucinated_numbers'])}")
                if ver["missing_numbers"]:
                    st.warning(f"Missing Numbers: {', '.join(ver['missing_numbers'])}")

        render_card(col1, "1. Standard Prompt", std_sum, std_ver, std_time)
        render_card(col2, "2. Factuality Prompt", fact_sum, fact_ver, fact_time)
        badge = "Self-Correction Triggered" if triggered else "Draft Passed Verification"
        render_card(col3, "3. FactIndic-Refine (Proposed)", ref_sum, ref_ver, ref_time, extra_badge=badge)
