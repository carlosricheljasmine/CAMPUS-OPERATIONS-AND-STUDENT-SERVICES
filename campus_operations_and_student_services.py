import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


np.random.seed(42)
random.seed(42)


print("="*75)
print("MODULE 1: CAMPUS LOST-AND-FOUND DATASET OVERVIEW")
print("="*75)

n_records = 1000
locations = ['Main Library', 'Student Center', 'Engineering Building', 'Cafeteria', 'Gymnasium', 'Science Hall', 'Admin Building']
categories = ['Electronics', 'ID/Wallet', 'Tumbler/Bottle', 'Umbrella', 'Books/Notes', 'Keys', 'Clothing/Bag']
time_slots = ['Morning (7AM-12PM)', 'Afternoon (12PM-5PM)', 'Evening (5PM-9PM)']
days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
colors = ['Black', 'Blue', 'Silver', 'Red', 'White', 'Green', 'Gray']

descriptions_map = {
    'Electronics': ['wireless earbuds in charging case', 'black powerbank 10000mah', 'scientific calculator casio', 'iphone charger cable and adapter', 'flash drive 64gb'],
    'ID/Wallet': ['student university id card with lanyard', 'leather bi-fold wallet with cash', 'coin pouch with transit card', 'cardholder with library card'],
    'Tumbler/Bottle': ['insulated stainless steel tumbler', 'clear plastic sports water bottle', 'hydroflask style bottle with stickers'],
    'Umbrella': ['foldable automatic umbrella', 'large golf umbrella', 'compact travel umbrella'],
    'Books/Notes': ['spiral notebook data structures', 'binder with printed handouts', 'textbook information systems'],
    'Keys': ['dorm room key with keychain', 'car key fob and padlock key', 'set of 3 brass keys on ring'],
    'Clothing/Bag': ['zip-up hoodie jacket', 'canvas tote bag', 'black backpack with pencil case', 'prescription eyeglasses in case']
}

records = []
start_date = datetime(2026, 1, 5)

for i in range(n_records):
    loc = np.random.choice(locations, p=[0.28, 0.22, 0.15, 0.15, 0.08, 0.07, 0.05])


    if loc == 'Main Library':
        cat = np.random.choice(categories, p=[0.25, 0.20, 0.25, 0.05, 0.15, 0.05, 0.05])
        ts = np.random.choice(time_slots, p=[0.25, 0.50, 0.25])
    elif loc == 'Cafeteria':
        cat = np.random.choice(categories, p=[0.10, 0.25, 0.30, 0.15, 0.05, 0.05, 0.10])
        ts = np.random.choice(time_slots, p=[0.20, 0.65, 0.15])
    elif loc == 'Gymnasium':
        cat = np.random.choice(categories, p=[0.15, 0.15, 0.35, 0.05, 0.02, 0.13, 0.15])
        ts = np.random.choice(time_slots, p=[0.20, 0.35, 0.45])
    else:
        cat = np.random.choice(categories)
        ts = np.random.choice(time_slots)

    day = np.random.choice(days)
    color = np.random.choice(colors)
    desc = f"{color} {random.choice(descriptions_map[cat])}"
    has_id_tag = np.random.choice([1, 0], p=[0.30, 0.70]) if cat != 'ID/Wallet' else 1
    hours_to_report = round(np.random.exponential(scale=6.0) + 0.5, 1)
    est_value = {
        'Electronics': np.random.randint(500, 15000),
        'ID/Wallet': np.random.randint(100, 2000),
        'Tumbler/Bottle': np.random.randint(200, 1500),
        'Umbrella': np.random.randint(150, 600),
        'Books/Notes': np.random.randint(100, 1200),
        'Keys': np.random.randint(50, 500),
        'Clothing/Bag': np.random.randint(300, 2500)
    }[cat]


    prob_recover = 0.25
    if has_id_tag == 1: prob_recover += 0.40
    if cat in ['ID/Wallet', 'Electronics', 'Keys']: prob_recover += 0.15
    if hours_to_report < 4.0: prob_recover += 0.12
    if loc in ['Main Library', 'Student Center']: prob_recover += 0.05
    prob_recover = min(max(prob_recover, 0.05), 0.95)

    recovered = np.random.choice([1, 0], p=[prob_recover, 1 - prob_recover])
    date_logged = start_date + timedelta(days=np.random.randint(0, 180))

    records.append({
        'Item_ID': f'LF-{1000+i}',
        'Date_Logged': date_logged.strftime('%Y-%m-%d'),
        'Day_of_Week': day,
        'Time_Slot': ts,
        'Location': loc,
        'Category': cat,
        'Color': color,
        'Description': desc,
        'Has_ID_or_Label': has_id_tag,
        'Hours_to_Turn_In': hours_to_report,
        'Est_Value_PHP': est_value,
        'Recovered': recovered
    })

df = pd.DataFrame(records)
df.to_csv('campus_lost_found_dataset.csv', index=False)

print(f"Total Logged Items: {len(df)}")
print(f"Overall Recovery Rate: {df['Recovered'].mean()*100:.2f}%")
print(f"Average Turn-In Delay: {df['Hours_to_Turn_In'].mean():.2f} hours")
print(f"Missing Values Count: {df.isnull().sum().sum()}")
print("\nSample Records:")
print(df.head(5).to_string(index=False))


print("\n" + "="*75)
print("MODULE 2A: ASSOCIATION RULE MINING (CO-OCCURRING LOSS PATTERNS)")
print("="*75)

basket_df = pd.get_dummies(df[['Location', 'Time_Slot', 'Category']]).astype(bool)
frequent_itemsets = apriori(basket_df, min_support=0.04, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.15)

rules['Antecedent (IF)'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['Consequent (THEN)'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
rules = rules.sort_values(by='lift', ascending=False)

print(rules[['Antecedent (IF)', 'Consequent (THEN)', 'support', 'confidence', 'lift']].head(8).round(3).to_string(index=False))

top_rule = rules.iloc[0]
print(f"\n[INTERPRETATION] Strongest Pattern: IF [{top_rule['Antecedent (IF)']}] -> THEN [{top_rule['Consequent (THEN)']}]")
print(f"Confidence: {top_rule['confidence']*100:.1f}% | Lift: {top_rule['lift']:.2f}x above random baseline.")


print("\n" + "="*75)
print("MODULE 2B: CLASSIFICATION MODEL (RANDOM FOREST RECOVERY PREDICTION)")
print("="*75)

features = ['Location', 'Time_Slot', 'Category', 'Has_ID_or_Label', 'Hours_to_Turn_In', 'Est_Value_PHP']
X = pd.get_dummies(df[features], drop_first=True)
y = df['Recovered']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf_model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

print(f"Accuracy : {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred)*100:.2f}%")
print(f"Recall   : {recall_score(y_test, y_pred)*100:.2f}%")
print(f"F1-Score : {f1_score(y_test, y_pred)*100:.2f}%")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.3f}")

feature_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop 5 Predictors of Item Recovery:")
print(feature_imp.head(5).round(4).to_string(index=False))


print("\n" + "="*75)
print("MODULE 2C: SMART ITEM MATCHING ENGINE")
print("="*75)

vectorizer = TfidfVectorizer(stop_words='english')
item_corpus = df['Description'] + " " + df['Location'] + " " + df['Category']
tfidf_matrix = vectorizer.fit_transform(item_corpus)

def smart_item_match(student_query, top_n=5):
    query_vec = vectorizer.transform([student_query])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = similarities.argsort()[-top_n:][::-1]

    matches = df.iloc[top_indices][['Item_ID', 'Date_Logged', 'Location', 'Category', 'Description', 'Recovered']].copy()
    matches['Match_Score_%'] = (similarities[top_indices] * 100).round(1)
    matches['Inventory_Status'] = matches['Recovered'].map({1: 'Already Claimed', 0: 'Unclaimed (In Vault)'})
    return matches[['Item_ID', 'Match_Score_%', 'Inventory_Status', 'Location', 'Description']]

sample_query = "Black wireless earbuds charging case Main Library"
print(f"Student Inquiry: '{sample_query}'\n")
print(smart_item_match(sample_query, top_n=5).to_string(index=False))


print("\n" + "="*75)
print("MODULE 3 & 4: GENERATING INTERACTIVE ANALYTICAL CHARTS...")
print("="*75)


loc_df = df.groupby(['Location', 'Recovered']).size().reset_index(name='Count')
loc_df['Status'] = loc_df['Recovered'].map({1: 'Recovered', 0: 'Unclaimed'})
fig1 = px.bar(loc_df, x='Location', y='Count', color='Status', barmode='group',
              title="1. Campus Loss Hotspots & Recovery Breakdown",
              color_discrete_map={'Recovered': '#2ecc71', 'Unclaimed': '#e74c3c'})
fig1.show()


fig2 = px.scatter(rules, x='support', y='confidence', size='lift', color='lift',
                  hover_data=['Antecedent (IF)', 'Consequent (THEN)'],
                  title="2. Association Rules: Support vs. Confidence (Hover to Inspect Rules)")
fig2.show()

# 3. Feature Importance Bar Chart
fig3 = px.bar(feature_imp.head(10).sort_values('Importance', ascending=True),
              x='Importance', y='Feature', orientation='h',
              title="3. Top 10 Factors Driving Item Recovery (Random Forest)")
fig3.show()


print("\n" + "="*75)
print("MODULE 5 & 6: DECISION SUPPORT MATRIX & POLICY RECOMMENDATIONS")
print("="*75)

decision_matrix = df.groupby('Location').agg(
    Total_Items=('Item_ID', 'count'),
    Unclaimed_Items=('Recovered', lambda x: (x == 0).sum()),
    Recovery_Rate_Pct=('Recovered', lambda x: round(x.mean() * 100, 1)),
    Avg_TurnIn_Hours=('Hours_to_Turn_In', lambda x: round(x.mean(), 1))
).reset_index().sort_values(by='Unclaimed_Items', ascending=False)

def recommend_policy(row):
    if row['Unclaimed_Items'] > 80 and row['Recovery_Rate_Pct'] < 50:
        return "HIGH PRIORITY: Deploy smart dropbox & QR claim posters at exits."
    elif row['Avg_TurnIn_Hours'] > 6.5:
        return "PROCESS FIX: Enforce end-of-shift custodian turn-in protocol."
    else:
        return "ROUTINE: Maintain current front-desk logging."

decision_matrix['Actionable_Recommendation'] = decision_matrix.apply(recommend_policy, axis=1)
decision_matrix.to_csv('Decision_Support_Action_Plan.csv', index=False)

print(decision_matrix.to_string(index=False))
print("\n✅ Reports exported: 'campus_lost_found_dataset.csv' and 'Decision_Support_Action_Plan.csv'")