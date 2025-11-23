# retrain_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

class EnhancedFraudModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_data(self):
        """Load the dataset"""
        print("📁 Loading dataset...")
        data_path = 'creditcard.csv/creditcard.csv'
        df = pd.read_csv(data_path)
        print(f"✅ Dataset loaded! Shape: {df.shape}")
        return df
    
    def add_enhanced_features(self, df):
        """Add enhanced features"""
        print("🛠️ Adding enhanced features...")
        
        # Time-based features
        df['Hour'] = (df['Time'] // 3600) % 24
        df['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
        df['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
        
        # Amount-based features
        df['High_Amount'] = (df['Amount'] > 1000).astype(int)
        df['Very_High_Amount'] = (df['Amount'] > 2000).astype(int)
        df['Log_Amount'] = np.log1p(df['Amount'])
        
        # Time patterns
        df['Evening_Hour'] = ((df['Hour'] >= 18) | (df['Hour'] <= 6)).astype(int)
        df['Weekend_Hour'] = ((df['Hour'] >= 20) | (df['Hour'] <= 8)).astype(int)
        
        # Behavioral features
        df['Amount_Time_Ratio'] = df['Amount'] / (df['Time'] + 1)
        df['Amount_per_Hour'] = df['Amount'] / (df['Hour'] + 1)
        
        # Interaction features (fraud often has specific V patterns with high amounts)
        df['V1_Amount_Interaction'] = df['V1'] * df['Amount'] / 1000
        df['V10_Amount_Interaction'] = df['V10'] * df['Amount'] / 1000
        df['V12_Amount_Interaction'] = df['V12'] * df['Amount'] / 1000
        df['V17_Amount_Interaction'] = df['V17'] * df['Amount'] / 1000
        
        print("✅ Added 12 enhanced features")
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data"""
        print("\n🔧 Preprocessing data...")
        
        # Add enhanced features
        df = self.add_enhanced_features(df)
        
        # Separate features and target
        X = df.drop('Class', axis=1)
        y = df['Class']
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        print(f"📈 Total features: {len(self.feature_columns)}")
        print(f"🎯 Target - Legitimate: {sum(y==0):,}, Fraud: {sum(y==1):,}")
        print(f"📊 Fraud percentage: {(sum(y==1)/len(y)*100):.4f}%")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y
    
    def train_model(self, X, y):
        """Train the model with better parameters"""
        print("\n🤖 Training Enhanced Model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Handle imbalance with SMOTE - more aggressive for fraud
        print("⚖️ Applying aggressive SMOTE...")
        smote = SMOTE(random_state=42, sampling_strategy=0.8)  # More fraud samples
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        
        print(f"📈 After SMOTE - Training size: {X_train_res.shape}")
        print(f"🎯 After SMOTE - Fraud cases: {sum(y_train_res==1):,}")
        
        # Train Random Forest with better parameters for fraud detection
        print("🌲 Training Enhanced Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=200,           # More trees
            max_depth=20,               # Deeper trees
            min_samples_split=2,        # More sensitive
            min_samples_leaf=1,         # More sensitive  
            max_features='sqrt',        # Better for high dimensions
            random_state=42,
            class_weight='balanced_subsample',  # Better class handling
            n_jobs=-1,
            bootstrap=True
        )
        
        self.model.fit(X_train_res, y_train_res)
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        self.evaluate_model(y_test, y_pred, y_pred_proba)
        
        return X_test, y_test, y_pred, y_pred_proba
    
    def evaluate_model(self, y_true, y_pred, y_pred_proba):
        """Evaluate model performance"""
        print("\n" + "="*60)
        print("📊 ENHANCED MODEL EVALUATION")
        print("="*60)
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Legitimate', 'Fraudulent']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        print("\n🎯 Confusion Matrix:")
        print(cm)
        
        # AUC Score
        auc_score = roc_auc_score(y_true, y_pred_proba)
        print(f"\n⭐ AUC Score: {auc_score:.4f}")
        
        # Feature importance
        self.plot_feature_importance()
        
        # Plot confusion matrix
        self.plot_confusion_matrix(cm)
        
        # Test with known patterns
        self.test_known_patterns()
    
    def test_known_patterns(self):
        """Test with known fraud patterns"""
        print("\n🧪 Testing Known Patterns...")
        
        # Known fraud pattern
        fraud_pattern = {
            'Time': 0, 'Amount': 2500,
            'V1': -3.0, 'V2': 1.5, 'V3': -2.8, 'V4': 2.5, 'V5': 1.2, 'V6': -1.8, 
            'V7': -2.2, 'V8': 1.5, 'V9': -2.5, 'V10': -3.2, 'V11': 1.8, 'V12': -2.8,
            'V13': 0.8, 'V14': 2.2, 'V15': -1.2, 'V16': -2.0, 'V17': -2.5, 'V18': 0.5,
            'V19': -1.0, 'V20': 0.8, 'V21': -0.5, 'V22': 0.3, 'V23': -0.8, 'V24': 0.5,
            'V25': -0.3, 'V26': 0.2, 'V27': -0.1, 'V28': 0.1
        }
        
        # Add enhanced features to fraud pattern
        fraud_pattern['Hour'] = 2
        fraud_pattern['High_Amount'] = 1
        fraud_pattern['Very_High_Amount'] = 1
        fraud_pattern['Log_Amount'] = np.log1p(2500)
        fraud_pattern['Evening_Hour'] = 1
        fraud_pattern['Weekend_Hour'] = 1
        fraud_pattern['Amount_Time_Ratio'] = 2500
        fraud_pattern['Amount_per_Hour'] = 2500 / 3
        fraud_pattern['V1_Amount_Interaction'] = -3.0 * 2500 / 1000
        fraud_pattern['V10_Amount_Interaction'] = -3.2 * 2500 / 1000
        fraud_pattern['V12_Amount_Interaction'] = -2.8 * 2500 / 1000
        fraud_pattern['V17_Amount_Interaction'] = -2.5 * 2500 / 1000
        
        # Convert to DataFrame
        test_df = pd.DataFrame([fraud_pattern])
        
        # Ensure all columns are present
        for col in self.feature_columns:
            if col not in test_df.columns:
                test_df[col] = 0
        
        # Reorder columns
        test_df = test_df[self.feature_columns]
        
        # Scale and predict
        test_scaled = self.scaler.transform(test_df)
        prediction = self.model.predict(test_scaled)[0]
        probability = self.model.predict_proba(test_scaled)[0][1]
        
        print(f"🧪 Known Fraud Pattern Test:")
        print(f"   Prediction: {'FRAUD' if prediction == 1 else 'LEGITIMATE'}")
        print(f"   Probability: {probability:.4f} ({probability*100:.2f}%)")
        
        if prediction == 1 and probability > 0.8:
            print("   ✅ Model correctly identifies fraud patterns!")
        else:
            print("   ⚠️ Model may need further tuning")
    
    def plot_feature_importance(self):
        """Plot feature importance"""
        if hasattr(self.model, 'feature_importances_'):
            feature_imp = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            plt.figure(figsize=(12, 8))
            sns.barplot(data=feature_imp.head(20), x='importance', y='feature')
            plt.title('Top 20 Most Important Features - Enhanced Model', fontsize=14, fontweight='bold')
            plt.xlabel('Feature Importance', fontsize=12)
            plt.tight_layout()
            
            os.makedirs('static', exist_ok=True)
            plt.savefig('static/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✅ Feature importance plot saved!")
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Legitimate', 'Fraudulent'],
                    yticklabels=['Legitimate', 'Fraudulent'])
        plt.title('Confusion Matrix - Enhanced Fraud Detection', fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        
        os.makedirs('static', exist_ok=True)
        plt.savefig('static/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Confusion matrix saved!")
    
    def save_model(self, model_path='models/fraud_detection_model.pkl'):
        """Save the trained model"""
        os.makedirs('models', exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        
        joblib.dump(model_data, model_path)
        print(f"💾 Enhanced model saved to: {model_path}")

def main():
    """Main training function"""
    print("="*70)
    print("🚀 ENHANCED FRAUD DETECTION MODEL TRAINING")
    print("="*70)
    
    model = EnhancedFraudModel()
    
    try:
        # Load data
        df = model.load_data()
        
        # Preprocess and train
        X, y = model.preprocess_data(df)
        model.train_model(X, y)
        
        # Save model
        model.save_model()
        
        print("\n" + "="*70)
        print("🎉 ENHANCED TRAINING COMPLETED SUCCESSFULLY! 🎉")
        print("="*70)
        print("📋 Next steps:")
        print("   1. Run: python app.py")
        print("   2. Test the examples again")
        print("   3. Fraud should now be detected correctly!")
        
    except Exception as e:
        print(f"\n❌ ERROR during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()