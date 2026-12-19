import streamlit as st
import pandas as pd
from pathlib import Path
from groq import Groq

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Insurance Claim Intelligence",
    page_icon="📋",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.main { background-color: #f5f7fb; }
[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
.stButton button, .stDownloadButton button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("📋 Insurance Claim Intelligence Dashboard")
st.caption("Document completeness analysis | Claim monitoring | Human review | Groq AI assistance")

# ---------------- DOCUMENT RULES ----------------
DOCUMENT_RULES = {
    "motor": [
        "Driving Licence",
        "Vehicle Registration Certificate",
        "Repair Estimate",
        "Incident Report"
    ],
    "health": [
        "Hospital Bill",
        "Discharge Summary",
        "Medical Report",
        "Prescription"
    ],
    "home": [
        "Property Proof",
        "Repair Estimate",
        "Incident Report",
        "Photographs"
    ]
}

REQUIRED_COLUMNS = [
    "claim_id", "policy_type", "claim_amount", "incident_date",
    "filed_date", "documents", "description"
]

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

uploaded_file = st.file_uploader(
    "📂 Upload Insurance Claims CSV",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = load_csv(uploaded_file)
    else:
        csv_path = Path(__file__).parent / "data" / "claims.csv"
        if not csv_path.exists():
            st.warning(
                "Please upload your claims.csv file or place it inside the data folder."
            )
            st.stop()
        df = load_csv(csv_path)
except Exception as error:
    st.error(f"Unable to load CSV: {error}")
    st.stop()

# ---------------- VALIDATION ----------------
if df.empty:
    st.error("The dataset is empty.")
    st.stop()

df.columns = df.columns.astype(str).str.strip()
missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

if missing_columns:
    st.error("Missing columns: " + ", ".join(missing_columns))
    st.stop()

df = df.copy()

# ---------------- DATA CLEANING ----------------
for column in ["policy_type", "claim_id", "documents", "description",
               "incident_date", "filed_date"]:
    df[column] = df[column].fillna("").astype(str).str.strip()

df["claim_amount"] = pd.to_numeric(df["claim_amount"], errors="coerce")

# ---------------- DOCUMENT CHECKER ----------------
def check_documents(row):
    policy = str(row["policy_type"]).strip().lower()
    submitted_text = str(row["documents"])

    submitted = {
        item.strip().lower()
        for item in submitted_text.split(";")
        if item.strip()
    }

    required = DOCUMENT_RULES.get(policy)
    if required is None:
        return pd.Series({
            "status": "Needs Attention",
            "missing_documents": "Policy rules unavailable",
            "document_score": 0.0
        })

    missing = [
        document for document in required
        if document.lower() not in submitted
    ]
    completed = len(required) - len(missing)
    score = round((completed / len(required)) * 100, 2)

    return pd.Series({
        "status": "Incomplete" if missing else "Complete",
        "missing_documents": ", ".join(missing) if missing else "None",
        "document_score": score
    })

checked = df.apply(check_documents, axis=1)
df["status"] = checked["status"]
df["missing_documents"] = checked["missing_documents"]
df["document_score"] = checked["document_score"]

# ---------------- DATE VALIDATION ----------------
incident_dates = pd.to_datetime(df["incident_date"], errors="coerce")
filed_dates = pd.to_datetime(df["filed_date"], errors="coerce")

df["date_flag"] = (
    incident_dates.isna()
    | filed_dates.isna()
    | (filed_dates < incident_dates)
)

df["review_note"] = df["date_flag"].map({
    True: "Invalid or inconsistent dates",
    False: "No date inconsistency"
})

# ---------------- HUMAN REVIEW FLAG ----------------
df["human_review"] = (
    df["date_flag"]
    | (df["status"] == "Needs Attention")
    | df["claim_amount"].isna()
    | (df["claim_amount"] < 0)
)

# ---------------- DASHBOARD SUMMARY ----------------
st.divider()
st.subheader("📊 Dashboard Overview")

total = len(df)
complete = int((df["status"] == "Complete").sum())
incomplete = int((df["status"] == "Incomplete").sum())
human_review_count = int(df["human_review"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Claims", total)
c2.metric("Complete Claims", complete)
c3.metric("Incomplete Claims", incomplete)
c4.metric("Human Review", human_review_count)

# ---------------- ANALYTICS ----------------
st.divider()
st.subheader("📈 Claim Analytics")
left, right = st.columns(2)

with left:
    st.markdown("**Claim Status Distribution**")
    status_counts = (
        df["status"].value_counts()
        .rename_axis("Status").to_frame("Claims")
    )
    st.bar_chart(status_counts)

with right:
    st.markdown("**Claims by Policy Type**")
    policy_counts = (
        df["policy_type"].replace("", "Unknown").value_counts()
        .rename_axis("Policy Type").to_frame("Claims")
    )
    st.bar_chart(policy_counts)

# ---------------- SEARCH AND FILTER ----------------
st.divider()
st.subheader("🔍 Search and Filter Claims")

search = st.text_input("Search using Claim ID")
status_filter = st.selectbox(
    "Filter by Claim Status",
    ["All", "Complete", "Incomplete", "Needs Attention"]
)

filtered_df = df.copy()
if search:
    filtered_df = filtered_df[
        filtered_df["claim_id"].str.contains(
            search, case=False, na=False, regex=False
        )
    ]
if status_filter != "All":
    filtered_df = filtered_df[filtered_df["status"] == status_filter]

st.dataframe(filtered_df, use_container_width=True, hide_index=True)
st.caption(f"Showing {len(filtered_df)} of {len(df)} claims.")

# ---------------- INDIVIDUAL CLAIM DETAILS ----------------
st.divider()
st.subheader("📄 Individual Claim Details")

claim_ids = df["claim_id"].drop_duplicates().tolist()

if claim_ids:
    selected_claim = st.selectbox("Select Claim ID", claim_ids)
    claim = df.loc[df["claim_id"] == selected_claim].iloc[0]

    a, b, c = st.columns(3)
    a.metric("Claim ID", selected_claim)
    b.metric("Claim Status", claim["status"])
    c.metric("Document Completeness", f"{claim['document_score']:.0f}%")

    if pd.notna(claim["claim_amount"]):
        st.metric("Claim Amount", f"₹{claim['claim_amount']:,.2f}")
    else:
        st.metric("Claim Amount", "Unavailable")

    st.write("**Policy Type:**", claim["policy_type"])
    st.write("**Description:**", claim["description"])

    if claim["status"] == "Complete":
        st.success("All required documents are available.")
    elif claim["status"] == "Incomplete":
        st.warning("The following documents are missing:")
        st.write(claim["missing_documents"])

        message = f"""Dear Claimant,

We are reviewing your insurance claim {selected_claim}.

Please provide the following missing documents:

{claim['missing_documents']}

Kindly submit these documents for further processing.

This is a document completeness request, not a claim approval or rejection.

Regards,
Claims Support Team
"""
        st.text_area("Missing Document Request", message, height=200)
        st.download_button(
            "📥 Download Request",
            message,
            file_name=f"{selected_claim}_request.txt",
            mime="text/plain"
        )
    else:
        st.warning(
            "Document rules are unavailable for this policy type. "
            "Manual verification is required."
        )

    if bool(claim["human_review"]):
        st.error("⚠️ This claim requires human review.")
    else:
        st.success("No additional human review flags detected.")

    # ---------------- GROQ AI ASSISTANT ----------------
    st.divider()
    st.subheader("✨ AI Claim Explanation (Groq)")
    st.write(
        "Get an AI-generated explanation of document gaps and review flags. "
        "This is an assistance feature only; it does not make claim decisions."
    )

    privacy_confirmed = st.checkbox(
        "I confirm this dataset uses dummy or anonymized information and contains "
        "no real customer identity, contact, policy, or medical details."
    )

    if st.button("✨ Analyze Selected Claim with AI", type="primary"):
        if not privacy_confirmed:
            st.warning(
                "Please confirm that the data is dummy/anonymized before sending "
                "claim details to the AI service."
            )
        else:
            try:
                api_key = st.secrets.get("GROQ_API_KEY", "")
                if not api_key:
                    st.error(
                        "Groq API key not found. Add GROQ_API_KEY to "
                        ".streamlit/secrets.toml."
                    )
                else:
                    client = Groq(api_key=api_key)

                    # Do not send claim ID or direct identifiers to the AI service.
                    claim_context = {
                        "policy_type": str(claim["policy_type"]),
                        "claim_amount": (
                            float(claim["claim_amount"])
                            if pd.notna(claim["claim_amount"]) else None
                        ),
                        "document_status": str(claim["status"]),
                        "document_completeness_percent": float(claim["document_score"]),
                        "missing_documents": str(claim["missing_documents"]),
                        "date_validation_flag": bool(claim["date_flag"]),
                        "human_review_flag": bool(claim["human_review"]),
                        "review_note": str(claim["review_note"])
                    }

                    with st.spinner("Groq AI is analyzing the claim..."):
                        response = client.chat.completions.create(
                            model="openai/gpt-oss-120b",
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are an insurance document-completeness "
                                        "assistant. Explain only the supplied facts, "
                                        "identify missing documents and possible "
                                        "reasons for human review, and suggest "
                                        "administrative next steps. Do not approve, "
                                        "reject, price, or determine claim validity. "
                                        "Do not invent facts. State when information "
                                        "is insufficient. Use clear, simple language."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        "Explain this anonymized claim information:\n"
                                        + str(claim_context)
                                    )
                                }
                            ],
                            temperature=0.2,
                            max_completion_tokens=900
                        )

                    ai_text = response.choices[0].message.content
                    if ai_text:
                        st.markdown(ai_text)
                    else:
                        st.warning("The AI service returned an empty response.")

            except Exception as error:
                st.error(
                    "AI analysis could not be completed. Check your internet "
                    "connection, Groq API key, account limits, and model access. "
                    f"Technical detail: {error}"
                )

# ---------------- HUMAN REVIEW SECTION ----------------
st.divider()
st.subheader("🚨 Claims Requiring Human Review")

review_df = df[df["human_review"]]

if review_df.empty:
    st.success("No claims currently require additional review.")
else:
    st.warning(f"{len(review_df)} claims require manual verification.")
    st.dataframe(
        review_df[
            [
                "claim_id", "policy_type", "claim_amount",
                "status", "date_flag", "review_note"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

# ---------------- EXPORT RESULTS ----------------
st.divider()
st.subheader("📥 Export Reports")

col1, col2 = st.columns(2)

with col1:
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Complete Claims Report",
        csv_data,
        file_name="checked_claims_report.csv",
        mime="text/csv"
    )

with col2:
    review_data = review_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Human Review Report",
        review_data,
        file_name="human_review_report.csv",
        mime="text/csv"
    )

# ---------------- RESPONSIBLE AI ----------------
st.divider()
st.info("""
**Responsible AI Notice**

This application checks insurance document completeness using predefined rules
and provides optional AI-generated explanations through Groq.

AI output may be incorrect and must be independently reviewed. The application
does not approve, reject, or determine the validity of insurance claims.
All final decisions must be made by authorized human reviewers.
""")

st.caption("Insurance Claim Intelligence Dashboard | Version 3.0")
