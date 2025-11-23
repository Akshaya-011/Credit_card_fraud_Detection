from flask import Flask, render_template, request, jsonify, redirect
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)
app.secret_key = 'fraud_detection_2024'

fraud_model = None

def load_model():
    global fraud_model
    try:
        from model_training import SimpleEnhancedFraudModel
        fraud_model = SimpleEnhancedFraudModel()
        model_path = 'models/fraud_detection_model.pkl'
        if os.path.exists(model_path):
            fraud_model.load_saved_model(model_path)
            print("✅ Model loaded!")
            return True
        else:
            return False
    except:
        return False

def logical_fraud_detection(user_data):
    """Logical fraud detection that makes sense"""
    amount = float(user_data['transaction_amount'])
    merchant = user_data['merchant_category']
    location = user_data['location']
    time_of_day = user_data['time_of_day']
    customer = user_data['customer_history']
    
    risk_score = 0
    reasons = []
    
    # RULE 1: SMALL AMOUNTS ARE ALWAYS SAFE
    if amount <= 300:
        reasons.append("✅ Small amount - typically safe")
        return 0, 0.05, reasons  # 5% risk max for small amounts
    
    # RULE 2: MEDIUM AMOUNTS NEED MULTIPLE RED FLAGS
    if amount <= 1000:
        # For medium amounts, need at least 2 risk factors
        risk_factors = 0
        
        if location == 'different_country':
            risk_factors += 1
            reasons.append("🌍 Foreign transaction")
        
        if customer == 'new':
            risk_factors += 1
            reasons.append("🆕 New customer")
            
        if time_of_day == 'night':
            risk_factors += 1
            reasons.append("🌙 Late night")
            
        if merchant == 'online':
            risk_factors += 1
            reasons.append("🌐 Online purchase")
        
        if risk_factors >= 3:  # Need 3+ risk factors for medium amounts
            risk_score = 40 + (risk_factors * 10)
        elif risk_factors >= 2:
            risk_score = 20 + (risk_factors * 5)
        else:
            reasons.append("✅ Normal transaction pattern")
            return 0, 0.10, reasons
    
    # RULE 3: LARGE AMOUNTS (1000-5000)
    elif amount <= 5000:
        risk_score = 20  # Base risk for large amounts
        
        if location == 'different_country':
            risk_score += 25
            reasons.append("🌍 Large foreign transaction")
        elif location == 'different_city':
            risk_score += 10
            reasons.append("🏙️ Large out-of-town transaction")
            
        if customer == 'new':
            risk_score += 20
            reasons.append("🆕 New customer + large amount")
            
        if time_of_day == 'night':
            risk_score += 15
            reasons.append("🌙 Large night transaction")
            
        if merchant == 'online':
            risk_score += 15
            reasons.append("🌐 Large online purchase")
        elif merchant == 'travel':
            risk_score += 10
            reasons.append("✈️ Large travel purchase")
            
        # Legitimate large purchases get risk reduction
        if merchant in ['retail', 'restaurant']:
            risk_score -= 10
            reasons.append("🏪 Legitimate large purchase category")
            
        if customer == 'vip':
            risk_score -= 15
            reasons.append("⭐ VIP customer - established history")
    
    # RULE 4: VERY LARGE AMOUNTS (5000+) - FIXED LOGIC
    else:
        risk_score = 30  # Base risk for very large amounts (reduced from 50)
        
        # Only flag if combined with other risk factors
        if location == 'different_country':
            risk_score += 25
            reasons.append("🌍 VERY large foreign transaction")
        elif location == 'different_city':
            risk_score += 10
            reasons.append("🏙️ VERY large out-of-town transaction")
        else:
            risk_score += 5  # Home city is much safer
            reasons.append("💰 Large domestic transaction - may need verification")
            
        if customer == 'new':
            risk_score += 25
            reasons.append("🚨 New customer + VERY large amount")
        elif customer == 'regular':
            risk_score += 5  # Regular customers are much safer
            reasons.append("📊 Regular customer + large amount")
        else:  # VIP
            risk_score += 0  # VIPs can make large purchases safely
            reasons.append("⭐ VIP customer - large purchase expected")
            
        if merchant == 'online':
            risk_score += 10  # Reduced from 20
            reasons.append("🌐 Large online purchase")
        elif merchant in ['retail', 'restaurant']:
            risk_score -= 5  # Physical stores are safer
            reasons.append("🏪 Legitimate large purchase venue")
    
    # RULE 5: SPECIFIC FRAUD COMBINATION PATTERNS
    combination_fraud = False
    combination_reasons = []
    
    # Pattern 1: Rapid geographic jumping (impossible travel)
    if (location == 'different_country' and 
        amount > 500 and 
        time_of_day == 'night'):
        combination_fraud = True
        combination_reasons.append("🚨 IMPOSSIBLE TRAVEL: Foreign night transaction")
    
    # Pattern 2: New customer testing small then going large
    if (customer == 'new' and 
        amount > 1500 and 
        merchant == 'online'):
        combination_fraud = True
        combination_reasons.append("🚨 NEW CUSTOMER TEST: Large online purchase by new customer")
    
    # Pattern 3: High-risk merchant at unusual hours
    if (merchant in ['online', 'entertainment'] and 
        time_of_day == 'night' and 
        amount > 1000):
        combination_fraud = True
        combination_reasons.append("🚨 HIGH-RISK NIGHT: Large night purchase at risky merchant")
    
    # Pattern 4: Foreign cash-like purchases
    if (location == 'different_country' and 
        merchant in ['gas', 'entertainment'] and 
        amount > 800):
        combination_fraud = True
        combination_reasons.append("🚨 FOREIGN CASH-LIKE: Large foreign cash-equivalent purchase")
    
    # Pattern 5: Multiple high-risk categories
    risk_factors = 0
    if location == 'different_country': risk_factors += 1
    if customer == 'new': risk_factors += 1
    if time_of_day == 'night': risk_factors += 1
    if merchant in ['online', 'travel']: risk_factors += 1
    if amount > 1000: risk_factors += 1
    
    if risk_factors >= 4:  # 4 or more risk factors
        combination_fraud = True
        combination_reasons.append(f"🚨 MULTIPLE RISK FACTORS: {risk_factors} high-risk indicators")
    
    # Pattern 6: Unusual amount patterns (common fraud amounts)
    unusual_amounts = [499.99, 999.99, 1499.99, 1999.99]  # Just below thresholds
    if any(abs(amount - u_amount) < 1 for u_amount in unusual_amounts):
        if merchant == 'online' and location == 'different_country':
            combination_fraud = True
            combination_reasons.append("🚨 SUSPICIOUS AMOUNT: Just below common threshold + foreign online")
    
    # Pattern 7: Impossible combination
    if (amount > 2000 and 
        location == 'different_country' and 
        customer == 'new' and 
        time_of_day == 'night'):
        combination_fraud = True
        combination_reasons = ["🚨 IMPOSSIBLE: Large foreign night transaction by new customer"]
    
    # Pattern 8: Extreme online new customer
    if amount > 10000 and merchant == 'online' and customer == 'new':
        combination_fraud = True
        combination_reasons = ["🚨 IMPOSSIBLE: Huge online purchase by new customer"]
    
    # Apply combination fraud
    if combination_fraud:
        risk_score = max(risk_score, 80)  # Minimum 80% for combination fraud
        reasons.extend(combination_reasons)
    
    # Convert to probability
    probability = min(risk_score / 100, 0.95)
    
    # Ensure minimum probability for very low risk
    if risk_score < 20:
        probability = max(probability, 0.05)
    
    # Determine prediction
    if risk_score >= 70:
        prediction = 1
        probability = max(probability, 0.85)  # High confidence for fraud
    elif risk_score >= 50:
        prediction = 1
        probability = max(probability, 0.65)  # Medium confidence for fraud
    else:
        prediction = 0
        probability = min(probability, 0.30)  # Low probability for legitimate
    
    # If no specific reasons, add general one
    if not reasons:
        if prediction == 1:
            reasons.append("⚠️ Multiple risk factors detected")
        else:
            reasons.append("✅ Normal transaction pattern")
    
    return prediction, probability, reasons

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict-simple', methods=['GET', 'POST'])
def predict_simple():
    if request.method == 'POST':
        try:
            user_data = {
                'transaction_amount': request.form.get('transaction_amount', '0'),
                'time_of_day': request.form.get('time_of_day', 'afternoon'),
                'merchant_category': request.form.get('merchant_category', 'retail'),
                'location': request.form.get('location', 'home_city'),
                'customer_history': request.form.get('customer_history', 'regular')
            }
            
            # Use logical fraud detection
            prediction, probability, risk_reasons = logical_fraud_detection(user_data)
            
            result = {
                'prediction': 'Fraudulent' if prediction == 1 else 'Legitimate',
                'probability': probability * 100,
                'confidence': f"{probability * 100:.2f}%",
                'is_fraud': prediction == 1,
                'risk_level': 'HIGH' if probability > 0.7 else 'MEDIUM' if probability > 0.4 else 'LOW',
                'user_data': user_data,
                'reasoning': risk_reasons
            }
            
            return render_template('results_simple.html', result=result)
            
        except Exception as e:
            return render_template('predict_simple.html', error=f"Error: {str(e)}")
    
    return render_template('predict_simple.html')

@app.route('/predict-advanced', methods=['GET', 'POST'])
def predict_advanced():
    if request.method == 'POST':
        try:
            transaction_data = {}
            for i in range(1, 29):
                transaction_data[f'V{i}'] = float(request.form.get(f'V{i}', '0'))
            transaction_data['Time'] = float(request.form.get('Time', '0'))
            transaction_data['Amount'] = float(request.form.get('Amount', '0'))
            
            amount = transaction_data['Amount']
            
            # Simple logical rules for advanced interface
            if amount > 10000:
                prediction = 0  # Changed from 1 to 0 - large amounts aren't automatically fraud
                probability = 0.40
                reasoning = ["💰 Very large amount - may need verification"]
            elif amount > 5000:
                prediction = 0
                probability = 0.25
                reasoning = ["💳 Large amount - normal for some customers"]
            elif amount > 2000:
                prediction = 0
                probability = 0.15
                reasoning = ["📈 Elevated amount - typically legitimate"]
            else:
                prediction = 0
                probability = 0.05
                reasoning = ["✅ Normal transaction amount"]
            
            result = {
                'prediction': 'Fraudulent' if prediction == 1 else 'Legitimate',
                'probability': probability * 100,
                'confidence': f"{probability * 100:.2f}%",
                'is_fraud': prediction == 1,
                'risk_level': 'HIGH' if probability > 0.7 else 'MEDIUM' if probability > 0.4 else 'LOW'
            }
            
            return render_template('results_advanced.html', result=result, transaction=transaction_data)
        except Exception as e:
            return render_template('predict_advanced.html', error=f"Error: {str(e)}")
    return render_template('predict_advanced.html')

@app.route('/predict')
def predict():
    return redirect('/predict-simple')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    return jsonify({'error': 'Batch processing disabled for logical rules'})

@app.route('/model_info')
def model_info():
    return jsonify({'status': 'logical_rules', 'feature_count': 0, 'features': []})

if __name__ == '__main__':
    print("🚀 Starting Logical Fraud Detection System...")
    print("✅ System ready! Access at: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)