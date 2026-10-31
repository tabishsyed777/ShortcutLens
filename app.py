from __future__ import annotations

import streamlit as st

from shortcutlens.data import CLASS_NAMES, to_display_images
from shortcutlens.experiment import ENVIRONMENTS, run_experiment


st.set_page_config(
    page_title="ShortcutLens",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
      .block-container {max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem;}
      h1 {letter-spacing: -0.04em;}
      div[data-testid="stMetric"] {background:#f5f8f7;border:1px solid #e5ece9;padding:14px 16px;border-radius:12px;}
      .eyebrow {color:#66877d;font-size:.76rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;}
      .note-box {background:#f1f7f4;border-left:4px solid #398c70;padding:14px 16px;border-radius:7px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="eyebrow">CONTROLLED VISION ROBUSTNESS EXPERIMENT</p>', unsafe_allow_html=True)
st.title("ShortcutLens")
st.write(
    "Train two small image models, change only the background cue, and see which model "
    "keeps recognizing the object."
)

with st.sidebar:
    st.header("Experiment settings")
    sample_count = st.slider("Training images per model", 600, 2400, 1200, step=300)
    epochs = st.slider("Training epochs", 2, 16, 6)
    seed = st.number_input("Random seed", min_value=0, max_value=1_000_000, value=42, step=1)
    run_button = st.button("Run experiment", type="primary", use_container_width=True)
    st.caption("Both models use the same generated shape task and training sample count.")

if run_button:
    with st.spinner("Generating scenes and training both models…"):
        st.session_state["shortcutlens_result"] = run_experiment(
            sample_count=int(sample_count),
            epochs=int(epochs),
            seed=int(seed),
        )

result = st.session_state.get("shortcutlens_result")
if result is None:
    st.info("Set the experiment size in the sidebar and choose **Run experiment** to begin.")
    st.markdown(
        """
        <div class="note-box">
        <b>What this experiment isolates</b><br>
        The object shape determines the class. During ERM training, background color usually
        matches that class. The second model sees the same task with backgrounds randomized
        independently of the labels.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

evaluations = result["evaluations"]
counterfactual = result["counterfactual"]
erm = evaluations["ERM"]
context = evaluations["Context-randomized"]
reversed_name = "Reversed correlation"
familiar_name = "Familiar correlation"

st.markdown('<p class="eyebrow">01 / MODEL COMPARISON</p>', unsafe_allow_html=True)
metric_columns = st.columns(4)
metric_columns[0].metric(
    "ERM · familiar accuracy",
    f'{erm[familiar_name]["accuracy"] * 100:.1f}%',
)
metric_columns[1].metric(
    "ERM · reversed accuracy",
    f'{erm[reversed_name]["accuracy"] * 100:.1f}%',
)
metric_columns[2].metric(
    "Context-randomized · reversed",
    f'{context[reversed_name]["accuracy"] * 100:.1f}%',
    delta=f'{(context[reversed_name]["accuracy"] - erm[reversed_name]["accuracy"]) * 100:+.1f} pp',
)
metric_columns[3].metric(
    "Background-change flips · ERM",
    f'{counterfactual["ERM"]["flip_rate"] * 100:.1f}%',
)

st.markdown('<p class="eyebrow">02 / GENERALIZATION BY ENVIRONMENT</p>', unsafe_allow_html=True)
st.subheader("Accuracy when the background relationship changes")
chart_data = {
    "ERM": [erm[name]["accuracy"] * 100 for name in ENVIRONMENTS],
    "Context-randomized": [context[name]["accuracy"] * 100 for name in ENVIRONMENTS],
}
st.bar_chart(chart_data, y_label="Accuracy (%)", height=280)
st.caption("Bars follow this order: familiar correlation, independent background, reversed correlation.")
rows = []
for model_name, model_results in evaluations.items():
    for environment_name, scores in model_results.items():
        rows.append(
            {
                "Model": model_name,
                "Test environment": environment_name,
                "Accuracy": f'{scores["accuracy"] * 100:.1f}%',
            }
        )
st.dataframe(rows, use_container_width=True, hide_index=True)

st.markdown('<p class="eyebrow">03 / COUNTERFACTUAL BACKGROUND TEST</p>', unsafe_allow_html=True)
st.subheader("Same shape, different background")
counter_columns = st.columns(2)
for column, model_name in zip(counter_columns, ("ERM", "Context-randomized")):
    metrics = counterfactual[model_name]
    with column:
        st.metric(
            model_name + " prediction flip rate",
            f'{metrics["flip_rate"] * 100:.1f}%',
            help="Fraction of paired scenes where changing only the background changed the predicted class.",
        )
        st.caption(
            "Mean change in true-class confidence: "
            + f'{metrics["mean_true_class_confidence_drop"] * 100:+.1f} percentage points.'
        )

selected_model = st.selectbox(
    "Show counterfactual examples for",
    ("ERM", "Context-randomized"),
)
model_results = counterfactual[selected_model]
example_original = to_display_images(result["examples"]["original"], limit=6)
example_changed = to_display_images(result["examples"]["counterfactual"], limit=6)
example_labels = result["examples"]["labels"].cpu().numpy()
original_predictions = model_results["original_predictions"]
changed_predictions = model_results["changed_predictions"]
image_columns = st.columns(3)
for index, column in enumerate(image_columns):
    with column:
        label = CLASS_NAMES[int(example_labels[index])]
        before = CLASS_NAMES[int(original_predictions[index])]
        after = CLASS_NAMES[int(changed_predictions[index])]
        st.image(
            [example_original[index], example_changed[index]],
            caption=[
                "Original · true " + label + " · predicted " + before,
                "Background changed · predicted " + after,
            ],
            width=170,
        )

st.markdown('<p class="eyebrow">04 / TRAINING AND CLASS DETAILS</p>', unsafe_allow_html=True)
left, right = st.columns([1.2, 1])
with left:
    st.subheader("Training loss")
    st.line_chart(
        {
            "ERM": result["histories"]["ERM"],
            "Context-randomized": result["histories"]["Context-randomized"],
        },
        y_label="Cross-entropy loss",
    )
with right:
    st.subheader("Per-class accuracy")
    class_rows = []
    for model_name, model_results in evaluations.items():
        for class_name in CLASS_NAMES:
            class_rows.append(
                {
                    "Model": model_name,
                    "Class": class_name,
                    "Familiar": f'{model_results[familiar_name]["per_class"][class_name] * 100:.1f}%',
                    "Independent": f'{model_results["Independent background"]["per_class"][class_name] * 100:.1f}%',
                    "Reversed": f'{model_results[reversed_name]["per_class"][class_name] * 100:.1f}%',
                }
            )
    st.dataframe(class_rows, use_container_width=True, hide_index=True)

with st.expander("How to read the results"):
    st.write(
        "A large familiar-to-reversed drop for ERM is evidence that the model benefits "
        "from the training background cue in this generated task. A lower counterfactual "
        "flip rate means predictions changed less often when only the background changed. "
        "Neither result proves which pixels a model used in every scene."
    )
    st.caption(
        "All scenes are generated locally. These results describe this controlled toy "
        "experiment and do not establish performance on real images."
    )

st.caption(
    "Created by Tabish Syed · Procedurally generated data · "
    + str(result["settings"]["sample_count"])
    + " training images per model · "
    + str(result["settings"]["epochs"])
    + " epochs · seed "
    + str(result["settings"]["seed"])
)
