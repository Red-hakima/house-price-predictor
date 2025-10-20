import gradio as gr
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from PIL import Image
import warnings

# Suppress sklearn feature name warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

# Load model and preprocessor
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

def create_feature_importance_plot():
    """Create feature importance visualization"""
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Feature Importance in Price Prediction', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img

def create_prediction_plot(input_df, predicted_price):
    """Create visualization comparing input to predictions"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Input Features Bar Chart
    features_display = {
        'Square Feet': input_df['square_feet'].values[0],
        'Bedrooms': input_df['bedrooms'].values[0],
        'Bathrooms': input_df['bathrooms'].values[0],
        'Age (years)': input_df['age_years'].values[0],
        'Lot Size': input_df['lot_size'].values[0],
        'Garage': input_df['garage_spaces'].values[0],
        'Location Score': input_df['location_score'].values[0]
    }
    
    ax1.barh(list(features_display.keys()), list(features_display.values()), color='coral')
    ax1.set_xlabel('Value', fontsize=11)
    ax1.set_title('Your House Features', fontsize=13, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Plot 2: Price Prediction with Confidence Interval
    predictions = []
    input_scaled = scaler.transform(input_df)
    
    for estimator in model.estimators_[:50]:  # Sample 50 trees
        pred = estimator.predict(input_scaled)
        predictions.append(pred[0])
    
    predictions = np.array(predictions)
    confidence_lower = np.percentile(predictions, 10)
    confidence_upper = np.percentile(predictions, 90)
    
    ax2.axhline(y=predicted_price, color='green', linewidth=3, label=f'Predicted: ${predicted_price:,.0f}')
    ax2.axhspan(confidence_lower, confidence_upper, alpha=0.2, color='green', label='80% Confidence')
    ax2.set_ylabel('Price ($)', fontsize=11)
    ax2.set_title('Price Prediction with Confidence Interval', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.get_xaxis().set_visible(False)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close()
    
    return img, confidence_lower, confidence_upper

def predict_price(square_feet, bedrooms, bathrooms, age_years, lot_size, garage_spaces, location_score):
    """Make prediction and create visualizations"""
    
    # Prepare input as DataFrame with correct feature names
    input_data = pd.DataFrame([[
        square_feet, bedrooms, bathrooms, age_years, 
        lot_size, garage_spaces, location_score
    ]], columns=feature_names)
    
    # Scale and predict
    input_scaled = scaler.transform(input_data)
    predicted_price = model.predict(input_scaled)[0]
    
    # Create visualizations
    prediction_plot, conf_lower, conf_upper = create_prediction_plot(
        input_data, predicted_price
    )
    importance_plot = create_feature_importance_plot()
    
    # Create result text
    result_text = f"""
    ## 🏠 Predicted House Price
    
    ### ${predicted_price:,.2f}
    
    **Confidence Interval (80%):**
    - Lower Bound: ${conf_lower:,.2f}
    - Upper Bound: ${conf_upper:,.2f}
    
    **Price Range:** ${conf_upper - conf_lower:,.2f}
    
    ---
    
    **Model Confidence:** The actual price is likely between ${conf_lower:,.2f} and ${conf_upper:,.2f}
    """
    
    return result_text, prediction_plot, importance_plot

# Create Gradio Interface
with gr.Blocks(theme=gr.themes.Soft(), title="🏠 House Price Predictor") as demo:
    
    gr.Markdown("""
    # 🏠 Smart House Price Predictor
    ### Powered by Machine Learning with Random Forest Regression
    
    Enter the house features below to get an instant price prediction with confidence intervals and visualizations!
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📝 House Features")
            
            square_feet = gr.Slider(
                minimum=800, maximum=4000, value=2000, step=50,
                label="Square Feet"
            )
            
            bedrooms = gr.Slider(
                minimum=1, maximum=6, value=3, step=1,
                label="Number of Bedrooms"
            )
            
            bathrooms = gr.Slider(
                minimum=1, maximum=4, value=2, step=1,
                label="Number of Bathrooms"
            )
            
            age_years = gr.Slider(
                minimum=0, maximum=50, value=10, step=1,
                label="House Age (years)"
            )
            
            lot_size = gr.Slider(
                minimum=2000, maximum=15000, value=6000, step=500,
                label="Lot Size (sq ft)"
            )
            
            garage_spaces = gr.Slider(
                minimum=0, maximum=3, value=2, step=1,
                label="Garage Spaces"
            )
            
            location_score = gr.Slider(
                minimum=1, maximum=10, value=7, step=1,
                label="Location Score (1-10)"
            )
            
            predict_btn = gr.Button("🔮 Predict Price", variant="primary", size="lg")
        
        with gr.Column(scale=2):
            gr.Markdown("### 💰 Prediction Results")
            result_text = gr.Markdown()
            
            gr.Markdown("### 📊 Prediction Analysis")
            prediction_plot = gr.Image(label="Your House Analysis")
            
            gr.Markdown("### 🔍 Model Insights")
            importance_plot = gr.Image(label="Feature Importance")
    
    # Set up prediction
    predict_btn.click(
        fn=predict_price,
        inputs=[square_feet, bedrooms, bathrooms, age_years, lot_size, garage_spaces, location_score],
        outputs=[result_text, prediction_plot, importance_plot]
    )
    
    gr.Markdown("""
    ---
    **About this model:** Random Forest Regressor trained on 1000+ house sales. 
    Predictions include 80% confidence intervals based on ensemble of decision trees.
    """)

# Launch
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)