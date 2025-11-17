import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import m2cgen as m2c
import os
import matplotlib.pyplot as plt
import seaborn as sns

def train_and_export_model(df):
    """
    Trains a Random Forest model, evaluates it, and exports
    it to a JavaScript file.
    """
    features = [
        'age', 'bmi', 'age_at_menarche', 'period_pain', 
        'chronic_pelvic_pain', 'pain_intercourse', 'heavy_bleeding',
        'cycle_irregularity', 'gi_symptoms_period', 
        'pain_bowel_urination', 'family_history', 'infertility'
    ]
    X = df[features]
    y = df['endometriosis']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # Scale the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # --- Train Random Forest ---
    print("Training Random Forest model...")
    # Use max_depth=10 to prevent overfitting and keep the model reasonable
    rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1, max_depth=10)
    rf_model.fit(X_train_scaled, y_train)
    y_pred_rf = rf_model.predict(X_test_scaled)
    
    print("\n--- Random Forest Evaluation (Trained on 50k) ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(classification_report(y_test, y_pred_rf, target_names=['No Endometriosis', 'Endometriosis']))
    
    # --- Generate Feature Importance Plot ---
    print("\nGenerating feature importance plot...")
    print("NOTE: Close the plot window to continue...")
    try:
        # Create a pandas Series for easy plotting
        importances = pd.Series(rf_model.feature_importances_, index=features)
        importances_sorted = importances.sort_values(ascending=False)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x=importances_sorted.values, y=importances_sorted.index, palette='viridis')
        plt.title('Feature Importance for Endometriosis Prediction', fontsize=16)
        plt.xlabel('Importance Score')
        plt.ylabel('Features')
        plt.tight_layout()
        
        plt.show() # Show the plot instead of saving
        
    except Exception as e:
        print(f"Error generating feature importance plot: {e}")
    # --- End of section ---

    # --- Generate Pair Plot (Top 5 Features + Target) ---
    print("\nGenerating pair plot for top features...")
    print("This may take 1-2 minutes...")
    print("NOTE: Close the plot window to continue...")
    try:
        # Select top features + target
        top_features = [
            'period_pain', 
            'chronic_pelvic_pain', 
            'pain_intercourse', 
            'pain_bowel_urination', 
            'gi_symptoms_period', 
            'endometriosis' # Include the target to color by
        ]
        
        # Use a smaller sample to speed it up, as 50k is too large for pairplot
        df_sample = df.sample(n=2500, random_state=42)
        
        sns.pairplot(df_sample[top_features], hue='endometriosis', palette='viridis', diag_kind='kde')
        
        plt.show() # Show the plot instead of saving

    except Exception as e:
        print(f"Error generating pair plot: {e}")
    # --- End of section ---

    # --- Export Model to JavaScript ---
    print("\nExporting model to JavaScript...")
    js_code = m2c.export_to_javascript(rf_model, function_name="predict_rf_model")
    
    # Create the full JS file content
    js_content = f"""
// --- EndoAware ML Model (V5 - Random Forest) ---
// This file contains the parameters and logic for the
// Endometriosis Risk Estimator, using a Random Forest model
// trained on 50,000 samples.

// 1. Scaler values (for standardizing inputs)
const scalerMean = {{
"""
    for i, feature in enumerate(features):
        js_content += f"    '{feature}': {scaler.mean_[i]:.4f},\n"
    js_content += "};\n\n"
    
    js_content += "const scalerStd = {\n"
    for i, feature in enumerate(features):
        js_content += f"    '{feature}': {scaler.scale_[i]:.4f},\n"
    js_content += "};\n\n"

    # 2. Core Prediction Functions
    js_content += """
/**
 * The Sigmoid function (Not used by RF, but good to keep for reference).
 */
function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
}

/**
 * Main prediction function called by the HTML.
 * It scales the user's features and passes them to the Random Forest model.
 * @param {object} features - A plain JS object with raw feature values from the form.
 * @returns {number} - The predicted probability (0 to 1) of having Endometriosis.
 */
function predictEndometriosis(features) {
    
    // 1. Create the 12-feature array in the correct order
    const ordered_features = [
        features['age'] || scalerMean['age'],
        features['bmi'] || scalerMean['bmi'],
        features['age_at_menarche'] || scalerMean['age_at_menarche'],
        features['period_pain'] || scalerMean['period_pain'],
        features['chronic_pelvic_pain'] || scalerMean['chronic_pelvic_pain'],
        features['pain_intercourse'] || scalerMean['pain_intercourse'],
        features['heavy_bleeding'] || scalerMean['heavy_bleeding'],
        features['cycle_irregularity'] || scalerMean['cycle_irregularity'],
        features['gi_symptoms_period'] || scalerMean['gi_symptoms_period'],
        features['pain_bowel_urination'] || scalerMean['pain_bowel_urination'],
        features['family_history'] || scalerMean['family_history'],
        features['infertility'] || scalerMean['infertility']
    ];

    // 2. Scale the features
    const scaled_features = [];
    for (let i = 0; i < ordered_features.length; i++) {
        const key = Object.keys(scalerMean)[i];
        // Use the feature's mean if input is invalid (e.g., empty or NaN)
        const rawValue = isNaN(ordered_features[i]) ? scalerMean[key] : ordered_features[i];
        const scaledValue = (rawValue - scalerMean[key]) / scalerStd[key];
        scaled_features.push(scaledValue);
    }
    
    // 3. Get prediction from the transpiled RF model
    // predict_rf_model returns an array of probabilities, e.g., [prob_class_0, prob_class_1]
    const probabilities = predict_rf_model(scaled_features);
    
    // We want the probability of "Endometriosis" (Class 1)
    const endo_probability = probabilities[1];
    
    return endo_probability;
}

// 3. The Transpiled Random Forest Model (Generated by m2cgen)
"""
    js_content += js_code
    
    # Save the combined file to 'endo_model.js'
    output_filename = "endo_model.js"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(js_content)
    print(f"Successfully saved model and scalers to '{output_filename}'")


# --- Main execution ---
if __name__ == "__main__":
    
    # --- Load Dataset from CSV ---
    csv_filename = 'endometriosis_dataset.csv'
    print(f"Step 1: Loading dataset from '{csv_filename}'...")
    try:
        dataset = pd.read_csv(csv_filename)
        print(f"Successfully loaded {len(dataset)} data points.")
        print(f"Endometriosis prevalence: {dataset['endometriosis'].mean():.2%}")
    except FileNotFoundError:
        print(f"Error: Dataset file '{csv_filename}' not found.")
        print("Please make sure the file is in the same directory as the script.")
        exit()
    except Exception as e:
        print(f"Error loading dataset: {e}")
        exit()

    # --- Generate Correlation Matrix ---
    print("\nStep 1.5: Generating correlation matrix heatmap...")
    print("NOTE: Close the plot window to continue...")
    try:
        corr_matrix = dataset.corr()
        plt.figure(figsize=(14, 10))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='viridis', linewidths=.5, annot_kws={"size": 8})
        plt.title('Correlation Matrix of All Features (Including Target)', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        plt.show() # Show the plot instead of saving
        
    except Exception as e:
        print(f"Error generating correlation matrix: {e}")
        print("Please ensure matplotlib and seaborn are installed: pip install matplotlib seaborn")
    # --- End of new section ---

    print("\nStep 2: Training and exporting Random Forest model...")
    print("This will also take a moment (n_estimators=100)...")
    train_and_export_model(dataset)
    print("\nDone! Your 'endo_model.js' file is now updated with the Random Forest model.")
    print("You can now open your 'endo_aware_site.html' file in a browser.")