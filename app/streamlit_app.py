import streamlit as st
import pandas as pd
import plotly.express as px
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.vader_sentiment import get_vader_sentiment, analyze_dataframe

st.set_page_config(
    page_title="Real Estate Sentiment Dashboard",
    page_icon="🏠",
    layout="wide"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E86AB;
        text-align: center;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-header">🏠 Real Estate Telecalling Dashboard</div>',
    unsafe_allow_html=True
)
st.markdown("### AI-Powered Sentiment Analysis for Your Sales Team")
st.markdown("---")

st.sidebar.image(
    "https://img.icons8.com/color/96/000000/real-estate.png",
    width=100
)
st.sidebar.title("⚙️ Controls")
st.sidebar.markdown("---")

agent_filter = st.sidebar.multiselect(
    "Filter by Agent",
    options=[
        "All", "Ravi Kumar", "Priya Sharma",
        "Amit Singh", "Sneha Reddy",
        "Rohit Verma", "Divya Nair"
    ],
    default=["All"]
)

st.sidebar.markdown("---")
show_live = st.sidebar.toggle("🔴 Live Analysis Mode", value=False)

# ── Load Data ──────────────────────────────────────────────
@st.cache_data
def load_data():
    # Generate data if CSV doesn't exist
    os.makedirs("data", exist_ok=True)
    csv_path = "data/realestate_calls.csv"

    if not os.path.exists(csv_path):
        import random
        from faker import Faker
        from datetime import datetime, timedelta

        fake = Faker('en_IN')
        random.seed(42)

        AGENTS = [
            "Ravi Kumar", "Priya Sharma", "Amit Singh",
            "Sneha Reddy", "Rohit Verma", "Divya Nair"
        ]
        PROPERTIES = [
            "2BHK Flat in Kondapur", "3BHK Villa in Gachibowli",
            "Plot in Shamshabad", "Commercial Space in HITEC City",
            "1BHK Apartment in Kukatpally", "4BHK Duplex in Jubilee Hills"
        ]
        POSITIVE = [
            "Agent was very helpful and explained everything clearly",
            "Excellent service! Very interested in the property",
            "Great experience, planning to visit the site this weekend",
            "Very professional, loved the way details were explained",
            "Amazing support, I am definitely going to buy this",
            "The agent understood my budget and gave perfect options",
            "Very satisfied with the call, will recommend to friends",
            "Superb communication, looking forward to next steps"
        ]
        NEUTRAL = [
            "Will think about it and get back",
            "Need some more time to decide",
            "Okay call, need to discuss with family first",
            "Send me more details on WhatsApp",
            "Price seems okay, will compare with other options",
            "Not sure yet, maybe next month",
            "Call was fine, nothing special",
            "Will let you know after visiting the site"
        ]
        NEGATIVE = [
            "Too many calls, please stop calling",
            "Agent was very pushy and rude",
            "Not interested at all, remove my number",
            "Price is way too high, not worth it",
            "Very poor experience, agent had no knowledge",
            "Stop calling, I already said NO",
            "Worst experience ever, very unprofessional",
            "Agent was not listening to my requirements"
        ]

        data = []
        start_date = datetime.now() - timedelta(days=30)

        for i in range(500):
            sentiment_type = random.choices(
                ["positive", "neutral", "negative"],
                weights=[55, 30, 15], k=1
            )[0]

            feedback = random.choice(
                POSITIVE if sentiment_type == "positive"
                else NEUTRAL if sentiment_type == "neutral"
                else NEGATIVE
            )

            call_date = start_date + timedelta(
                days=random.randint(0, 30),
                hours=random.randint(9, 18),
                minutes=random.randint(0, 59)
            )

            data.append({
                "call_id"           : f"CALL{1000 + i}",
                "agent_name"        : random.choice(AGENTS),
                "customer_name"     : fake.name(),
                "customer_phone"    : f"+91 {random.randint(7000000000, 9999999999)}",
                "customer_city"     : random.choice([
                    "Hyderabad", "Secunderabad",
                    "Warangal", "Nizamabad", "Karimnagar"
                ]),
                "property_interest" : random.choice(PROPERTIES),
                "budget_lakhs"      : random.choice([
                    "30-50", "50-80", "80-120", "120-200", "200+"
                ]),
                "call_duration_min" : random.randint(2, 25),
                "feedback"          : feedback,
                "actual_sentiment"  : sentiment_type.capitalize(),
                "call_date"         : call_date.strftime("%Y-%m-%d"),
                "call_time"         : call_date.strftime("%H:%M"),
                "deal_status"       : random.choice([
                    "Open", "Follow-up",
                    "Site Visit Scheduled",
                    "Closed Won", "Closed Lost"
                ])
            })

        df = pd.DataFrame(data)
        df.to_csv(csv_path, index=False)
        return df

    return pd.read_csv(csv_path)

@st.cache_data
def load_vader_results():
    try:
        return pd.read_csv("data/vader_results.csv")
    except:
        return None

df_raw = load_data()
df     = load_vader_results()

if df is None:
    st.warning("⏳ Running sentiment analysis...")
    df = analyze_dataframe(df_raw, "feedback")
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/vader_results.csv", index=False)
    st.success("✅ Analysis Complete!")

if "All" not in agent_filter and len(agent_filter) > 0:
    df = df[df['agent_name'].isin(agent_filter)]

st.markdown("## 📊 Today's Overview")

total     = len(df)
positive  = len(df[df['vader_label'] == 'Positive'])
neutral   = len(df[df['vader_label'] == 'Neutral'])
negative  = len(df[df['vader_label'] == 'Negative'])
hot_leads = positive

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("📞 Total Calls", total)
col2.metric("😊 Positive",    positive,  f"{round(positive/total*100)}%")
col3.metric("😐 Neutral",     neutral,   f"{round(neutral/total*100)}%")
col4.metric("😠 Negative",    negative,  f"{round(negative/total*100)}%")
col5.metric("🔥 Hot Leads",   hot_leads, "Follow up NOW!")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🥧 Sentiment Distribution")
    counts  = df['vader_label'].value_counts()
    fig_pie = px.pie(
        values=counts.values,
        names=counts.index,
        color=counts.index,
        color_discrete_map={
            "Positive": "#2ecc71",
            "Neutral" : "#f39c12",
            "Negative": "#e74c3c"
        },
        hole=0.4
    )
    fig_pie.update_layout(height=350)
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    st.markdown("### 👥 Agent Performance")
    agent_sentiment = df.groupby(
        ['agent_name', 'vader_label']
    ).size().reset_index(name='count')
    fig_bar = px.bar(
        agent_sentiment,
        x='agent_name', y='count',
        color='vader_label',
        color_discrete_map={
            "Positive": "#2ecc71",
            "Neutral" : "#f39c12",
            "Negative": "#e74c3c"
        },
        barmode='group',
        title="Calls by Agent and Sentiment"
    )
    fig_bar.update_layout(height=350)
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📅 Daily Call Trend")
    daily    = df.groupby(
        ['call_date', 'vader_label']
    ).size().reset_index(name='count')
    fig_line = px.line(
        daily, x='call_date', y='count',
        color='vader_label',
        color_discrete_map={
            "Positive": "#2ecc71",
            "Neutral" : "#f39c12",
            "Negative": "#e74c3c"
        },
        title="Sentiment Trend Over 30 Days"
    )
    fig_line.update_layout(height=350)
    st.plotly_chart(fig_line, use_container_width=True)

with col2:
    st.markdown("### 💰 Budget vs Sentiment")
    budget_sentiment = df.groupby(
        ['budget_lakhs', 'vader_label']
    ).size().reset_index(name='count')
    fig_budget = px.bar(
        budget_sentiment,
        x='budget_lakhs', y='count',
        color='vader_label',
        color_discrete_map={
            "Positive": "#2ecc71",
            "Neutral" : "#f39c12",
            "Negative": "#e74c3c"
        },
        title="Customer Budget vs Sentiment"
    )
    fig_budget.update_layout(height=350)
    st.plotly_chart(fig_budget, use_container_width=True)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🔥 Hot Leads — Follow Up NOW!")
    hot_df = df[df['vader_label'] == 'Positive'][[
        'customer_name', 'customer_phone',
        'agent_name', 'property_interest',
        'budget_lakhs', 'vader_compound'
    ]].sort_values('vader_compound', ascending=False).head(10)
    st.dataframe(hot_df, use_container_width=True, height=300)

with col2:
    st.markdown("### 🚨 Needs Attention — Unhappy Customers")
    neg_df = df[df['vader_label'] == 'Negative'][[
        'customer_name', 'customer_phone',
        'agent_name', 'feedback', 'vader_compound'
    ]].sort_values('vader_compound').head(10)
    st.dataframe(neg_df, use_container_width=True, height=300)

st.markdown("---")
st.markdown("### 🏆 Agent Leaderboard")

agent_stats = df.groupby('agent_name').agg(
    Total_Calls    = ('call_id', 'count'),
    Positive_Calls = ('vader_label', lambda x: (x == 'Positive').sum()),
    Negative_Calls = ('vader_label', lambda x: (x == 'Negative').sum()),
    Avg_Score      = ('vader_compound', 'mean')
).reset_index()

agent_stats['Success_Rate'] = (
    round(agent_stats['Positive_Calls'] /
    agent_stats['Total_Calls'] * 100, 1)
    .astype(str) + '%'
)
agent_stats['Avg_Score'] = round(agent_stats['Avg_Score'], 3)
agent_stats = agent_stats.sort_values('Positive_Calls', ascending=False)
st.dataframe(agent_stats, use_container_width=True, height=250)

st.markdown("---")
st.markdown("### 🎯 Live Sentiment Tester")

user_text = st.text_area(
    "Enter customer feedback here...",
    placeholder="e.g. The agent was very helpful!"
)

if st.button("🧠 Analyze Sentiment", type="primary"):
    if user_text:
        result = get_vader_sentiment(user_text)
        label  = result['vader_label']
        if label == "Positive":
            st.success(f"😊 POSITIVE | Score: {result['vader_compound']}")
            st.balloons()
        elif label == "Negative":
            st.error(f"😠 NEGATIVE | Score: {result['vader_compound']}")
        else:
            st.warning(f"😐 NEUTRAL | Score: {result['vader_compound']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Positive", result['vader_positive'])
        c2.metric("Neutral",  result['vader_neutral'])
        c3.metric("Negative", result['vader_negative'])
    else:
        st.warning("Please enter some text first!")

st.markdown("---")
st.markdown("### ⬇️ Download Results")
col1, col2 = st.columns(2)

with col1:
    st.download_button(
        "⬇️ Download Full Results CSV",
        data=df.to_csv(index=False),
        file_name="sentiment_results.csv",
        mime="text/csv",
        use_container_width=True
    )
with col2:
    st.download_button(
        "🔥 Download Hot Leads CSV",
        data=df[df['vader_label'] == 'Positive'].to_csv(index=False),
        file_name="hot_leads.csv",
        mime="text/csv",
        use_container_width=True
    )

st.markdown("---")
st.markdown("Built with ❤️ using Python, VADER, BERT & Streamlit")