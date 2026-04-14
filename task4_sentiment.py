import pandas as pd
from textblob import TextBlob

# Load dataset
df = pd.read_csv("ecommerce_dataset.csv")

# Function for sentiment
def get_sentiment(text):
    analysis = TextBlob(text)
    if analysis.sentiment.polarity > 0:
        return "Positive"
    else:
        return "Negative"

# Apply sentiment analysis
df['sentiment'] = df['review'].apply(get_sentiment)

# Show results
print(df[['review', 'sentiment']].head())

# Count sentiments
print("\nSentiment Count:")
print(df['sentiment'].value_counts())