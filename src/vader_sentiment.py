import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()

def get_vader_sentiment(text):
    """
    Analyze sentiment of a single text
    Returns: label + scores
    """
    if not isinstance(text, str) or text.strip() == "":
        return {
            "vader_label": "Neutral",
            "vader_compound": 0.0,
            "vader_positive": 0.0,
            "vader_negative": 0.0,
            "vader_neutral": 1.0
        }

    scores = analyzer.polarity_scores(text)
    compound = scores['compound']

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "vader_label"    : label,
        "vader_compound" : round(compound, 4),
        "vader_positive" : round(scores['pos'], 4),
        "vader_negative" : round(scores['neg'], 4),
        "vader_neutral"  : round(scores['neu'], 4)
    }

def analyze_dataframe(df, text_column):
    """
    Analyze entire dataframe
    Returns: original df + sentiment columns added
    """
    print(f"🔍 Running VADER on {len(df)} records...")
    results = df[text_column].apply(get_vader_sentiment)
    results_df = pd.DataFrame(results.tolist())
    final_df = pd.concat([df.reset_index(drop=True), results_df], axis=1)
    print(f"✅ VADER Analysis Complete!")
    return final_df

def get_accuracy(df):
    """
    Compare VADER predictions vs actual sentiment
    """
    if 'actual_sentiment' not in df.columns:
        return None
    
    correct = (df['vader_label'] == df['actual_sentiment']).sum()
    total = len(df)
    accuracy = round((correct / total) * 100, 2)
    print(f"\n📊 VADER Accuracy: {accuracy}%")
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

    print("🧠 VADER Sentiment Analysis Test")
    print("=" * 50)
    
    for text in test_texts:
        result = get_vader_sentiment(text)
        print(f"\n📝 Text: {text}")
        print(f"🎯 Sentiment: {result['vader_label']}")
        print(f"📈 Score: {result['vader_compound']}")
    
    print("\n" + "=" * 50)
    
    # Test on full dataset
    print("\n📂 Loading Real Estate Dataset...")
    df = pd.read_csv("data/realestate_calls.csv")
    result_df = analyze_dataframe(df, "feedback")
    get_accuracy(result_df)
    
    print("\n🔍 Sample Results:")
    print(result_df[['agent_name', 'feedback', 
                      'vader_label', 'vader_compound']].head(5).to_string())
    
    # Save results
    result_df.to_csv("data/vader_results.csv", index=False)
    print("\n💾 Results saved to data/vader_results.csv")