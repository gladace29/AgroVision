"""
Machine Learning Models Training Script
Improved version with error handling, validation, cross-validation, and hyperparameter tuning
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    confusion_matrix, roc_auc_score, precision_score, recall_score
)
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('model_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG = {
    'models_dir': os.path.join(BASE_DIR, "models"),
    'dataset_dir': os.path.join(BASE_DIR, "dataset"),
    'test_size': 0.2,
    'random_state': 42,
    'cv_folds': 5,
}

def create_directories():
    """Create necessary directories"""
    try:
        os.makedirs(CONFIG['models_dir'], exist_ok=True)
        logger.info(f"✓ Models directory ready: {CONFIG['models_dir']}")
        return True
    except Exception as e:
        logger.error(f"Failed to create models directory: {e}")
        return False

def load_and_validate_data(file_path, name):
    """Load and validate CSV data"""
    try:
        if not os.path.exists(file_path):
            logger.error(f"{name} file not found: {file_path}")
            return None

        df = pd.read_csv(file_path)
        logger.info(f"✓ Loaded {name}: {df.shape[0]} rows, {df.shape[1]} columns")

        # Check for missing values
        missing = df.isnull().sum().sum()
        if missing > 0:
            logger.warning(f"  Found {missing} missing values in {name}")
            df = df.dropna()
            logger.info(f"  After removing nulls: {df.shape[0]} rows")

        # Standardize column names
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

        return df
    except Exception as e:
        logger.error(f"Error loading {name}: {e}")
        return None

def train_fertilizer_model():
    """Train and evaluate fertilizer recommendation model"""
    logger.info("\n" + "="*70)
    logger.info("TRAINING FERTILIZER RECOMMENDATION MODEL (XGBOOST)")
    logger.info("="*70)

    try:
        # Load and validate data
        fert_path = os.path.join(CONFIG['dataset_dir'], "fertilizer_prediction.csv")
        df_fert = load_and_validate_data(fert_path, "Fertilizer Dataset")

        if df_fert is None:
            return None

        logger.info(f"Columns: {df_fert.columns.tolist()}")

        # Encode categorical variables
        le_soil = LabelEncoder()
        le_crop = LabelEncoder()
        le_fert = LabelEncoder()

        df_fert['soil_type_enc'] = le_soil.fit_transform(df_fert.get('soil_type', df_fert.get('soil type', [])))
        df_fert['crop_type_enc'] = le_crop.fit_transform(df_fert.get('crop_type', df_fert.get('crop type', [])))
        df_fert['fertilizer_enc'] = le_fert.fit_transform(df_fert.get('fertilizer_name', df_fert.get('fertilizer name', [])))

        # Prepare features
        feature_cols = ['temparature', 'humidity', 'moisture', 'soil_type_enc', 'crop_type_enc', 'nitrogen', 'potassium', 'phosphorous']
        available_features = [f for f in feature_cols if f in df_fert.columns]

        logger.info(f"Using features: {available_features}")

        X_fert = df_fert[available_features]
        y_fert = df_fert['fertilizer_enc']

        # Standardize features
        scaler = StandardScaler()
        X_fert_scaled = scaler.fit_transform(X_fert)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_fert_scaled, y_fert,
            test_size=CONFIG['test_size'],
            random_state=CONFIG['random_state'],
            stratify=y_fert
        )

        logger.info(f"Training set: {X_train.shape[0]} samples")
        logger.info(f"Test set: {X_test.shape[0]} samples")

        # Hyperparameter tuning with GridSearchCV
        logger.info("Performing hyperparameter tuning for XGBoost...")
        param_grid = {
            'max_depth': [5, 6, 7],
            'learning_rate': [0.05, 0.1, 0.15],
            'n_estimators': [100, 150]
        }

        xgb_base = XGBClassifier(random_state=CONFIG['random_state'], eval_metric='mlogloss')
        grid_search = GridSearchCV(xgb_base, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)

        logger.info(f"✓ Best parameters: {grid_search.best_params_}")
        logger.info(f"✓ Best CV Score: {grid_search.best_score_:.4f}")

        xgb_model = grid_search.best_estimator_

        # Predictions
        y_pred_xgb = xgb_model.predict(X_test)

        # Metrics
        acc_xgb = accuracy_score(y_test, y_pred_xgb)
        f1_xgb = f1_score(y_test, y_pred_xgb, average='weighted')
        precision_xgb = precision_score(y_test, y_pred_xgb, average='weighted', zero_division=0)
        recall_xgb = recall_score(y_test, y_pred_xgb, average='weighted', zero_division=0)

        logger.info(f"\n[XGBoost Results]")
        logger.info(f"  Accuracy: {acc_xgb * 100:.2f}%")
        logger.info(f"  F1-Score: {f1_xgb:.4f}")
        logger.info(f"  Precision: {precision_xgb:.4f}")
        logger.info(f"  Recall: {recall_xgb:.4f}")

        # Cross-validation
        cv_scores = cross_val_score(xgb_model, X_train, y_train, cv=CONFIG['cv_folds'], scoring='f1_weighted')
        logger.info(f"  CV Scores (F1): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Baseline comparison
        logger.info("\nTraining Random Forest baseline...")
        rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=CONFIG['random_state'], n_jobs=-1)
        rf_model.fit(X_train, y_train)

        y_pred_rf = rf_model.predict(X_test)
        acc_rf = accuracy_score(y_test, y_pred_rf)
        f1_rf = f1_score(y_test, y_pred_rf, average='weighted')

        logger.info(f"\n[Random Forest Baseline Results]")
        logger.info(f"  Accuracy: {acc_rf * 100:.2f}%")
        logger.info(f"  F1-Score: {f1_rf:.4f}")

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': available_features,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)

        logger.info(f"\nTop 5 Important Features:")
        for idx, row in feature_importance.head(5).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")

        # Save pipeline
        fert_pipeline = {
            'model': xgb_model,
            'rf_baseline': rf_model,
            'le_soil': le_soil,
            'le_crop': le_crop,
            'le_fert': le_fert,
            'scaler': scaler,
            'features': available_features,
            'accuracy_xgb': float(acc_xgb),
            'f1_xgb': float(f1_xgb),
            'precision_xgb': float(precision_xgb),
            'recall_xgb': float(recall_xgb),
            'accuracy_rf': float(acc_rf),
            'f1_rf': float(f1_rf),
            'cv_score': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std())
        }

        fert_model_path = os.path.join(CONFIG['models_dir'], "fertilizer_model.joblib")
        joblib.dump(fert_pipeline, fert_model_path)
        logger.info(f"\n✓ Fertilizer model saved to: {fert_model_path}")

        return fert_pipeline

    except Exception as e:
        logger.error(f"Error training fertilizer model: {e}", exc_info=True)
        return None

def train_crop_model():
    """Train and evaluate crop recommendation model"""
    logger.info("\n" + "="*70)
    logger.info("TRAINING CROP RECOMMENDATION MODEL (XGBOOST)")
    logger.info("="*70)

    try:
        # Load and validate data
        crop_path = os.path.join(CONFIG['dataset_dir'], "crop_recommendation.csv")
        df_crop = load_and_validate_data(crop_path, "Crop Dataset")

        if df_crop is None:
            return None

        logger.info(f"Columns: {df_crop.columns.tolist()}")

        # Encode labels
        le_crop_label = LabelEncoder()
        df_crop['label_enc'] = le_crop_label.fit_transform(df_crop.get('label', df_crop.get('crop', [])))

        # Prepare features
        crop_features = ['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall']
        available_features = [f for f in crop_features if f in df_crop.columns]

        logger.info(f"Using features: {available_features}")

        X_c = df_crop[available_features]
        y_c = df_crop['label_enc']

        # Standardize features
        scaler = StandardScaler()
        X_c_scaled = scaler.fit_transform(X_c)

        # Split data
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(
            X_c_scaled, y_c,
            test_size=CONFIG['test_size'],
            random_state=CONFIG['random_state'],
            stratify=y_c
        )

        logger.info(f"Training set: {Xc_train.shape[0]} samples")
        logger.info(f"Test set: {Xc_test.shape[0]} samples")
        logger.info(f"Number of crop classes: {len(le_crop_label.classes_)}")

        # Hyperparameter tuning + Soft-Voting Ensemble (XGBoost + RandomForest + ExtraTrees + GaussianNB)
        logger.info("Performing hyperparameter tuning for crop model...")
        from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
        from sklearn.naive_bayes import GaussianNB

        param_grid = {
            'max_depth': [4, 6],
            'learning_rate': [0.05, 0.1],
            'n_estimators': [200, 300]
        }

        xgb_base = XGBClassifier(
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=CONFIG['random_state'],
            eval_metric='mlogloss'
        )
        grid_search = GridSearchCV(xgb_base, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=1)
        grid_search.fit(Xc_train, yc_train)

        logger.info(f"✓ Best XGB parameters: {grid_search.best_params_}")
        logger.info(f"✓ Best XGB CV Score: {grid_search.best_score_:.4f}")

        xgb_best = grid_search.best_estimator_
        rf_crop = RandomForestClassifier(n_estimators=150, max_depth=14, random_state=CONFIG['random_state'], n_jobs=-1)
        et_crop = ExtraTreesClassifier(n_estimators=150, max_depth=16, random_state=CONFIG['random_state'], n_jobs=-1)
        gnb_crop = GaussianNB()

        xgb_crop = VotingClassifier(
            estimators=[('rf', rf_crop), ('et', et_crop), ('xgb', xgb_best), ('gnb', gnb_crop)],
            voting='soft',
            weights=[2, 2, 1, 1]
        )
        xgb_crop.fit(Xc_train, yc_train)

        # Predictions
        yc_pred = xgb_crop.predict(Xc_test)

        # Metrics
        acc_crop = accuracy_score(yc_test, yc_pred)
        f1_crop = f1_score(yc_test, yc_pred, average='weighted')
        precision_crop = precision_score(yc_test, yc_pred, average='weighted', zero_division=0)
        recall_crop = recall_score(yc_test, yc_pred, average='weighted', zero_division=0)

        logger.info(f"\n[Crop Model XGBoost Results]")
        logger.info(f"  Accuracy: {acc_crop * 100:.2f}%")
        logger.info(f"  F1-Score: {f1_crop:.4f}")
        logger.info(f"  Precision: {precision_crop:.4f}")
        logger.info(f"  Recall: {recall_crop:.4f}")

        # Cross-validation
        cv_scores = cross_val_score(xgb_crop, Xc_train, yc_train, cv=CONFIG['cv_folds'], scoring='f1_weighted')
        logger.info(f"  CV Scores (F1): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Feature importance (from tuned XGBoost component)
        feature_importance = pd.DataFrame({
            'feature': available_features,
            'importance': xgb_best.feature_importances_
        }).sort_values('importance', ascending=False)

        logger.info(f"\nTop 5 Important Features:")
        for idx, row in feature_importance.head(5).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")

        # Save pipeline
        crop_pipeline = {
            'model': xgb_crop,
            'le_label': le_crop_label,
            'scaler': scaler,
            'features': available_features,
            'accuracy': float(acc_crop),
            'f1_score': float(f1_crop),
            'precision': float(precision_crop),
            'recall': float(recall_crop),
            'cv_score': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std())
        }

        crop_model_path = os.path.join(CONFIG['models_dir'], "crop_model.joblib")
        joblib.dump(crop_pipeline, crop_model_path, compress=3)
        logger.info(f"\n✓ Crop model saved to: {crop_model_path}")

        return crop_pipeline

    except Exception as e:
        logger.error(f"Error training crop model: {e}", exc_info=True)
        return None

def save_metadata(fert_pipeline, crop_pipeline):
    """Save model metadata for quick dashboard stats"""
    try:
        metadata = {
            "fertilizer_model": {
                "algorithm": "XGBoost Classifier",
                "baseline": "Random Forest",
                "xgb_accuracy": round(fert_pipeline['accuracy_xgb'] * 100, 2),
                "xgb_f1": round(fert_pipeline['f1_xgb'], 4),
                "xgb_precision": round(fert_pipeline['precision_xgb'], 4),
                "xgb_recall": round(fert_pipeline['recall_xgb'], 4),
                "rf_accuracy": round(fert_pipeline['accuracy_rf'] * 100, 2),
                "rf_f1": round(fert_pipeline['f1_rf'], 4),
                "cv_score": round(fert_pipeline['cv_score'], 4),
                "soil_types": fert_pipeline['le_soil'].classes_.tolist(),
                "crop_types": fert_pipeline['le_crop'].classes_.tolist(),
                "fertilizer_names": fert_pipeline['le_fert'].classes_.tolist()
            },
            "crop_model": {
                "algorithm": "XGBoost Classifier",
                "accuracy": round(crop_pipeline['accuracy'] * 100, 2),
                "f1_score": round(crop_pipeline['f1_score'], 4),
                "precision": round(crop_pipeline['precision'], 4),
                "recall": round(crop_pipeline['recall'], 4),
                "cv_score": round(crop_pipeline['cv_score'], 4),
                "supported_crops": crop_pipeline['le_label'].classes_.tolist()
            },
            "training_date": pd.Timestamp.now().isoformat()
        }

        meta_path = os.path.join(CONFIG['models_dir'], "model_metadata.json")
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"✓ Model metadata saved to: {meta_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving metadata: {e}")
        return False

def main():
    """Main execution function"""
    try:
        logger.info("\n" + "="*70)
        logger.info("ADAPTIVE AGRO-VISION: MACHINE LEARNING MODEL TRAINING")
        logger.info("="*70 + "\n")

        # Step 1: Create directories
        if not create_directories():
            return False

        # Step 2: Train fertilizer model
        fert_pipeline = train_fertilizer_model()
        if fert_pipeline is None:
            logger.error("Failed to train fertilizer model")
            return False

        # Step 3: Train crop model
        crop_pipeline = train_crop_model()
        if crop_pipeline is None:
            logger.error("Failed to train crop model")
            return False

        # Step 4: Save metadata
        if not save_metadata(fert_pipeline, crop_pipeline):
            logger.error("Failed to save metadata")
            return False

        logger.info("\n" + "="*70)
        logger.info("✓ MODEL TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("="*70 + "\n")
        return True

    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
