import pandas as pd
from transformers import pipeline

print("🔄 Loading BERT Model... (first time takes 2-3 mins)")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

print("✅ BERT Model Loaded!")

LABEL_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}

def get_bert_sentiment(text):
    """
    Analyze sentiment using BERT deep learning model
    """
    if not isinstance(text, str) or text.strip() == "":
        return {
            "bert_label": "Neutral",
            "bert_confidence": 0.0
        }
    try:
        text = text[:512]
        result = sentiment_pipeline(text)[0]
        label = LABEL_MAP.get(result['label'], result['label'])
        return {
            "bert_label"      : label,
            "bert_confidence" : round(result['score'], 4)
        }
    except Exception as e:
        return {
            "bert_label"      : "Neutral",
            "bert_confidence" : 0.0
        }

def analyze_dataframe(df, text_column):
    """
    Analyze entire dataframe with BERT
    """
    print(f"🔍 Running BERT on {len(df)} records...")
    print("⏳ This may take 3-5 minutes...")
    results = df[text_column].apply(get_bert_sentiment)
    results_df = pd.DataFrame(results.tolist())
    final_df = pd.concat([df.reset_index(drop=True), results_df], axis=1)
    print("✅ BERT Analysis Complete!")
    return final_df

def get_accuracy(df):
    """
    Compare BERT predictions vs actual sentiment
    """
    if 'actual_sentiment' not in df.columns:
        return None
    correct = (df['bert_label'] == df['actual_sentiment']).sum()
    total = len(df)
    accuracy = round((correct / total) * 100, 2)
    print(f"\n📊 BERT Accuracy: {accuracy}%")
    print(f"✅ Correct: {correct}/{total}")
    return accuracy

if __name__ == "__main__":
    # Test with sample texts
    test_texts = [
        "Agent was very helpful and explained everything clearly",
        "Will think about it and get back to you",
        "Too many calls, please stop calling me",
        "Amazing experience! Definitely buying this property",
        "Price is way too high, not interested at all"
    ]

    print("\n🧠 BERT Sentiment Analysis Test")
    print("=" * 50)

    for text in test_texts:
        result = get_bert_sentiment(text)
        print(f"\n📝 Text: {text}")
        print(f"🎯 Sentiment: {result['bert_label']}")
        print(f"📈 Confidence: {result['bert_confidence']}")

    print("\n" + "=" * 50)

    # Test on full dataset
    print("\n📂 Loading Real Estate Dataset...")
    df = pd.read_csv("data/realestate_calls.csv")
    result_df = analyze_dataframe(df, "feedback")
    get_accuracy(result_df)

    print("\n🔍 Sample Results:")
    print(result_df[['agent_name', 'feedback',
                      'bert_label', 'bert_confidence']].head(5).to_string())

    # Save results
    result_df.to_csv("data/bert_results.csv", index=False)
    print("\n💾 Results saved to data/bert_results.csv")