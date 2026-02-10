import pandas as pd
import matplotlib.pyplot as plt
import re
from collections import Counter

# Set plot style
plt.style.use('ggplot')

def load_data(filepath):
    """
    Loads the survey data, extracts the data dictionary, and filters for consent.
    """
    # Read the first row to get column names (Variable Names)
    df_header = pd.read_csv(filepath, nrows=0)
    column_names = df_header.columns.tolist()

    # Read the second row to get Question Text
    df_questions = pd.read_csv(filepath, skiprows=1, nrows=1, header=None)
    question_texts = df_questions.iloc[0].tolist()

    # Create Data Dictionary
    data_dictionary = dict(zip(column_names, question_texts))

    # Read the data, skipping the first 3 rows (Header, Question Text, Import IDs)
    # Actually, we want to read with header=0 (Variable Names), then skip rows 1 and 2 (Question Text and Import ID)
    # But read_csv 'skiprows' logic can be tricky with headers.
    # Let's read normally with header=0, then drop rows 0 and 1.
    df = pd.read_csv(filepath, header=0)

    # Row 0 is Question Text, Row 1 is Import IDs (in the dataframe index)
    # So we drop index 0 and 1
    df_clean = df.drop([0, 1]).reset_index(drop=True)

    # Filter for Consent (Q61 == 'Yes')
    if 'Q61' in df_clean.columns:
        initial_count = len(df_clean)
        df_clean = df_clean[df_clean['Q61'] == 'Yes']
        print(f"Filtered data: {len(df_clean)} respondents consented out of {initial_count}.")
    else:
        print("Warning: Consent column Q61 not found.")

    return df_clean, data_dictionary

def analyze_demographics(df):
    """
    Analyzes and prints demographic summary (Q27: Undergrad vs Grad).
    """
    print("\n--- Demographic Summary ---")
    if 'Q27' in df.columns:
        counts = df['Q27'].value_counts()
        total = len(df)
        print(f"Total Respondents: {total}")
        for category, count in counts.items():
            print(f"  {category}: {count} ({count/total:.1%})")
    else:
        print("Q27 (Student Status) not found.")

def analyze_rq1_value(df, data_dict):
    """
    RQ1: Impact on perceived value of MAcc.
    Focus:
      - Q52 (Desire impact)
      - Q55 & Q44 (Lifetime earnings)
      - Q6 (Overall perception - matches user description for Q40/overall perception)
      - Q40 (CPA Prep - included just in case)
    Grouped by Q27 (Undergrad vs Grad).
    """
    print("\n--- RQ1: Perceived Value of MAcc ---")

    group_col = 'Q27'
    # List of cols to analyze
    cols_to_analyze = ['Q52', 'Q55', 'Q44', 'Q6', 'Q40']

    for col in cols_to_analyze:
        if col in df.columns and group_col in df.columns:
            title_text = data_dict.get(col, col)
            print(f"\nAnalysis of {col}: {title_text}")

            # Check if column has data
            if df[col].notna().sum() == 0:
                print(f"  (No data in {col})")
                continue

            ct = pd.crosstab(df[col], df[group_col], normalize='columns')
            print(ct)

            # Visualization
            if not ct.empty:
                plt.figure(figsize=(10, 6))
                ct.plot(kind='bar', stacked=True)

                # Wrap title
                short_title = title_text
                if len(short_title) > 60:
                    short_title = short_title[:60] + "..."

                plt.title(f'{col}: {short_title}')
                plt.ylabel('Proportion')
                plt.xlabel('Response')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                plt.savefig(f'rq1_{col}_analysis.png')
                plt.close()

def analyze_rq2_features(df, data_dict):
    """
    RQ2: Irreplaceable Features.
    Focus: Q24_1 to Q24_6 (Ranking).
    """
    print("\n--- RQ2: Irreplaceable MAcc Features ---")

    feature_cols = [f'Q24_{i}' for i in range(1, 7)]
    feature_names = {
        'Q24_1': 'CPA Exam Prep',
        'Q24_2': 'Networking',
        'Q24_3': 'Faculty Interaction',
        'Q24_4': 'Technical Skills',
        'Q24_5': 'Soft Skills',
        'Q24_6': 'Internship/Recruiting'
    }

    # Ensure columns are numeric
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Calculate Mean Rank
    mean_ranks = df[feature_cols].mean().sort_values()

    print("\nMean Ranking of Features (Lower is Better/More Irreplaceable):")
    for col, score in mean_ranks.items():
        print(f"  {feature_names.get(col, col)}: {score:.2f}")

    # Visualization
    plt.figure(figsize=(10, 6))
    mapped_labels = [feature_names.get(col, col) for col in mean_ranks.index]
    plt.barh(mapped_labels, mean_ranks.values, color='skyblue')
    plt.xlabel('Mean Rank (1 = Most Irreplaceable)')
    plt.title('Most Irreplaceable Graduate Program Features (Q24)')
    plt.gca().invert_yaxis()  # Best rank at top
    plt.tight_layout()
    plt.savefig('rq2_irreplaceable_features.png')
    plt.close()

def analyze_text(df):
    """
    Analyzes open-ended text.
    Combines Q56 and Q45 (Costs/Benefits).
    Analyzes Q9 (Improvements - based on Q45 user description mismatch).
    """
    print("\n--- Open-Ended Text Analysis ---")

    # Costs and Benefits (Q56 & Q45 in CSV)
    cost_benefit_text = []
    if 'Q56' in df.columns:
        cost_benefit_text.extend(df['Q56'].dropna().astype(str).tolist())
    if 'Q45' in df.columns:
        # Note: In the file, Q45 is "Please explain how you have personally thought about the costs and benefits..."
        cost_benefit_text.extend(df['Q45'].dropna().astype(str).tolist())

    # Improvement Ideas (Q9 in CSV, User likely meant Q9 when saying Q45 "Improvement ideas")
    # Q9: "Please share any thoughts on how the graduate program could be improved..."
    improvement_text = []
    if 'Q9' in df.columns:
        improvement_text.extend(df['Q9'].dropna().astype(str).tolist())

    # Q42: "If you believe that a graduate accounting degree is valuable... describe reasons..."
    # Q50: "Please explain your reasoning for the answer you selected above." (For Q6 Overall Perception)

    categories = {
        'Costs/Benefits (Q56 & Q45)': cost_benefit_text,
        'Improvement Ideas (Q9)': improvement_text
    }

    for category, text_list in categories.items():
        print(f"\nTop words in {category}:")
        if not text_list:
            print("  No text data found.")
            continue

        all_text = " ".join(text_list).lower()

        # Simple tokenization
        words = re.findall(r'\b\w+\b', all_text)

        # Stop words (basic list + context specific)
        stop_words = set(['the', 'and', 'to', 'of', 'a', 'in', 'is', 'that', 'for', 'it', 'i', 'on', 'with', 'as', 'be', 'are', 'this', 'have', 'but', 'not', 'my', 'or', 'would', 'will', 'an', 'so', 'if', 'me', 'more', 'can', 'do', 'we', 'at', 'about', 'from', 'they', 'what', 'you', 'was', 'am', 'has', 'graduate', 'school', 'degree', 'program', 'accounting', 'students', 'cpa', 'work', 'time', 'money', 'year', 'get', 'like', 'think', 'also', 'want', 'benefits', 'cost', 'job', 'higher', 'experience', 'career', 'tuition'])

        filtered_words = [w for w in words if w not in stop_words and len(w) > 2]

        common_words = Counter(filtered_words).most_common(20)
        for word, count in common_words:
            print(f"  {word}: {count}")

def main():
    filepath = 'Alternative CPA Pathways Survey_December 31, 2025_09.45.csv'
    try:
        df, data_dict = load_data(filepath)

        analyze_demographics(df)
        analyze_rq1_value(df, data_dict)
        analyze_rq2_features(df, data_dict)
        analyze_text(df)

        print("\nAnalysis Complete. Plots saved to current directory.")

    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
