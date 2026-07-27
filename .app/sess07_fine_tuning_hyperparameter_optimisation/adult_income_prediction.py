"""
=================================================================================================
Adult Income Prediction with Hyperparameter Optimization
=================================================================================================

This script demonstrates:
1. Data loading and preprocessing for the Adult Income dataset
2. Exploratory data analysis
3. Feature engineering and encoding
4. Model training with hyperparameter optimization
5. Model evaluation and comparison
6. Visualization of results

Dataset: UCI Adult Income Dataset (Census Income)
Goal: Predict whether income exceeds $50K/year based on census data

Requirements:
    pip install numpy pandas matplotlib seaborn scikit-learn
"""

# -----------------------------------------------------------------------------------------------
# 0. Import required modules
# -----------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import warnings
import joblib

warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------------------------
# 1. Constants and Configuration
# -----------------------------------------------------------------------------------------------
RESULTS_DIR = Path("../files/results/adult_income")
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_RANDOM = 20

# Create results directory
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Column names for Adult Income dataset
COLUMN_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education', 'education_num',
    'marital_status', 'occupation', 'relationship', 'race', 'sex',
    'capital_gain', 'capital_loss', 'hours_per_week', 'native_country',
    'income'
]

# Categorical columns for encoding
CATEGORICAL_COLUMNS = [
    'workclass', 'education', 'marital_status', 'occupation',
    'relationship', 'race', 'sex', 'native_country'
]

NUMERICAL_COLUMNS = [
    'age', 'fnlwgt', 'education_num', 'capital_gain',
    'capital_loss', 'hours_per_week'
]

# -----------------------------------------------------------------------------------------------
# 2. Data Loading and Preprocessing
# -----------------------------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Adult Income dataset from UCI repository."""
    print("Loading Adult Income dataset...")

    # URL for the dataset
    url_train = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    url_test = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"

    try:
        # Load training data - fixed regex pattern
        df_train = pd.read_csv(
            url_train,
            names=COLUMN_NAMES,
            sep=r',\s*',  # Fixed: using raw string for regex
            engine='python',
            na_values='?'
        )

        # Load test data - fixed regex pattern
        df_test = pd.read_csv(
            url_test,
            names=COLUMN_NAMES,
            sep=r',\s*',  # Fixed: using raw string for regex
            engine='python',
            na_values='?',
            skiprows=1  # Skip the first row which has a note
        )

        # Combine for preprocessing
        df = pd.concat([df_train, df_test], ignore_index=True)

        print(f"Dataset loaded successfully!")
        print(f"Total samples: {len(df)}")
        print(f"Features: {len(df.columns) - 1}")

        return df, df_train, df_test

    except Exception as e:
        print(f"Error loading data: {e}")
        print("Attempting to load from local files...")

        # If downloading fails, try local files
        try:
            df_train = pd.read_csv('adult.data', names=COLUMN_NAMES, na_values='?')
            df_test = pd.read_csv('adult.test', names=COLUMN_NAMES, na_values='?', skiprows=1)
            df = pd.concat([df_train, df_test], ignore_index=True)
            print("Dataset loaded from local files!")
            return df, df_train, df_test
        except:
            raise FileNotFoundError(
                "Dataset not found. Please download from:\n"
                "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
            )


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    """Clean and preprocess the dataset."""
    print("\nPreprocessing data...")

    # Make a copy to avoid modifying original
    df_clean = df.copy()

    # Handle missing values
    print(f"Missing values before cleaning:\n{df_clean.isnull().sum()}")

    # Remove rows with missing values
    df_clean = df_clean.dropna()
    print(f"\nAfter removing missing values: {len(df_clean)} samples")

    # Clean income target variable (remove trailing dots)
    df_clean['income'] = df_clean['income'].str.replace('.', '', regex=False)

    # Encode target variable
    le = LabelEncoder()
    y = le.fit_transform(df_clean['income'])
    print(f"Target classes: {le.classes_}")
    print(f"Class distribution:\n{pd.Series(y).value_counts()}")

    # Remove target column from features
    X = df_clean.drop('income', axis=1)

    return X, y, le


def explore_data(X: pd.DataFrame, y: np.ndarray) -> None:
    """Perform exploratory data analysis."""
    print("\n" + "="*70)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*70)

    # Basic statistics
    print("\nDataset Shape:", X.shape)
    print("\nFeature Types:")
    print(X.dtypes.value_counts())

    print("\nNumerical Features Summary:")
    print(X.describe())

    print("\nCategorical Features Summary:")
    categorical_cols = X.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        print(f"\n{col} value counts:")
        print(X[col].value_counts().head())

    print("\nTarget Distribution:")
    print(pd.Series(y).value_counts(normalize=True))

    # Create visualizations
    create_eda_plots(X, y)


def create_eda_plots(X: pd.DataFrame, y: np.ndarray) -> None:
    """Create exploratory data analysis visualizations."""
    print("\nCreating EDA visualizations...")

    # 1. Target distribution
    plt.figure(figsize=(8, 6))
    ax = pd.Series(y).value_counts().plot(kind='bar')
    plt.title('Income Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Income Level')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['<=50K', '>50K'], rotation=0)

    # Add value labels on bars
    for i, v in enumerate(pd.Series(y).value_counts()):
        ax.text(i, v + 50, str(v), ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'target_distribution.png', dpi=150)
    plt.close()

    # 2. Age distribution by income
    plt.figure(figsize=(12, 6))
    for income_val, label in enumerate(['<=50K', '>50K']):
        subset = X[y == income_val]['age']
        plt.hist(subset, alpha=0.6, label=label, bins=30)

    plt.title('Age Distribution by Income', fontsize=14, fontweight='bold')
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'age_distribution.png', dpi=150)
    plt.close()

    # 3. Education level by income
    plt.figure(figsize=(12, 6))
    education_income = pd.crosstab(X['education'], y)
    education_income_pct = education_income.div(education_income.sum(axis=1), axis=0)
    education_income_pct.plot(kind='bar', stacked=True, figsize=(12, 6))
    plt.title('Education Level by Income', fontsize=14, fontweight='bold')
    plt.xlabel('Education Level')
    plt.ylabel('Proportion')
    plt.legend(['<=50K', '>50K'], loc='upper right')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'education_income.png', dpi=150)
    plt.close()

    # 4. Correlation heatmap for numerical features
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
    plt.figure(figsize=(10, 8))
    correlation_matrix = X[numerical_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                fmt='.2f', square=True, linewidths=0.5)
    plt.title('Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'correlation_matrix.png', dpi=150)
    plt.close()

    print(f"EDA plots saved to {RESULTS_DIR}")


# -----------------------------------------------------------------------------------------------
# 3. Feature Engineering and Preprocessing Pipeline
# -----------------------------------------------------------------------------------------------
def create_preprocessing_pipeline() -> ColumnTransformer:
    """Create a preprocessing pipeline for the dataset."""
    print("\nCreating preprocessing pipeline...")

    # Preprocess numerical features
    numerical_transformer = StandardScaler()

    # Preprocess categorical features
    categorical_transformer = OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    )

    # Combine transformations
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, NUMERICAL_COLUMNS),
            ('cat', categorical_transformer, CATEGORICAL_COLUMNS)
        ]
    )

    return preprocessor


def prepare_data(
    X: pd.DataFrame,
    y: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split data into training and testing sets."""
    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    print(f"Training class distribution:\n{pd.Series(y_train).value_counts(normalize=True)}")
    print(f"Test class distribution:\n{pd.Series(y_test).value_counts(normalize=True)}")

    return X_train, X_test, y_train, y_test


# -----------------------------------------------------------------------------------------------
# 4. Model Definition and Hyperparameter Spaces
# -----------------------------------------------------------------------------------------------
def create_models() -> dict:
    """Create dictionary of models with their hyperparameter spaces."""

    models = {
        'LogisticRegression': {
            'model': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            'params': {
                'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
                'model__penalty': ['l1', 'l2'],
                'model__solver': ['liblinear', 'saga']
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            'params': {
                'model__n_estimators': [50, 100, 200],
                'model__max_depth': [10, 20, 30, None],
                'model__min_samples_split': [2, 5, 10],
                'model__min_samples_leaf': [1, 2, 4],
                'model__max_features': ['sqrt', 'log2', None]
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingClassifier(random_state=RANDOM_STATE),
            'params': {
                'model__n_estimators': [50, 100, 200],
                'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
                'model__max_depth': [3, 4, 5, 6],
                'model__min_samples_split': [2, 5, 10],
                'model__subsample': [0.8, 0.9, 1.0]
            }
        },
        'SVM': {
            'model': SVC(random_state=RANDOM_STATE, probability=True),
            'params': {
                'model__C': [0.1, 1, 10, 100],
                'model__gamma': ['scale', 'auto'],
                'model__kernel': ['rbf', 'poly', 'sigmoid']
            }
        }
    }

    return models


# -----------------------------------------------------------------------------------------------
# 5. Hyperparameter Optimization
# -----------------------------------------------------------------------------------------------
def optimize_hyperparameters(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor: ColumnTransformer,
    model_config: dict,
    search_type: str = 'random'
) -> tuple[Pipeline, dict]:
    """
    Perform hyperparameter optimization for a given model.

    Args:
        X_train: Training features
        y_train: Training target
        preprocessor: Preprocessing pipeline
        model_config: Model configuration dictionary
        search_type: 'grid' or 'random'

    Returns:
        Tuple of (best_pipeline, best_params)
    """
    print(f"\nOptimizing {model_config['model'].__class__.__name__}...")

    # Create pipeline with preprocessing and model
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model_config['model'])
    ])

    # Choose search strategy
    if search_type == 'grid':
        searcher = GridSearchCV(
            pipeline,
            model_config['params'],
            cv=CV_FOLDS,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=1
        )
    else:  # random search
        searcher = RandomizedSearchCV(
            pipeline,
            model_config['params'],
            n_iter=N_ITER_RANDOM,
            cv=CV_FOLDS,
            scoring='f1_weighted',
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=1
        )

    # Fit the search
    searcher.fit(X_train, y_train)

    print(f"Best parameters: {searcher.best_params_}")
    print(f"Best cross-validation score: {searcher.best_score_:.4f}")

    return searcher.best_estimator_, searcher.best_params_


# -----------------------------------------------------------------------------------------------
# 6. Model Evaluation
# -----------------------------------------------------------------------------------------------
def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str
) -> dict:
    """Evaluate the model and return metrics."""
    print(f"\nEvaluating {model_name}...")

    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1_score': f1_score(y_test, y_pred, average='weighted'),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }

    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print(f"ROC AUC:   {metrics['roc_auc']:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['<=50K', '>50K']))

    return metrics, y_pred, y_pred_proba


def plot_confusion_matrix(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Path
) -> None:
    """Plot confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['<=50K', '>50K'],
        yticklabels=['<=50K', '>50K']
    )
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(
    y_test: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    save_path: Path
) -> None:
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_feature_importance(
    model: Pipeline,
    preprocessor: ColumnTransformer,
    model_name: str,
    save_path: Path
) -> None:
    """Plot feature importance for tree-based models."""

    # Check if the model has feature_importances_ attribute
    if not hasattr(model.named_steps['model'], 'feature_importances_'):
        print(f"Model {model_name} does not have feature_importances_ attribute. Skipping...")
        return

    # Extract feature names
    feature_names = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == 'num':
            feature_names.extend(columns)
        elif name == 'cat':
            cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out(columns)
            feature_names.extend(cat_features)

    # Get feature importance
    importances = model.named_steps['model'].feature_importances_

    # Sort features by importance
    indices = np.argsort(importances)[::-1][:20]  # Top 20 features

    plt.figure(figsize=(10, 8))
    plt.barh(range(20), importances[indices][::-1])
    plt.yticks(range(20), [feature_names[i] for i in indices[::-1]])
    plt.xlabel('Feature Importance')
    plt.title(f'Top 20 Feature Importance - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Feature importance plot saved to {save_path}")


# -----------------------------------------------------------------------------------------------
# 7. Model Comparison
# -----------------------------------------------------------------------------------------------
def compare_models(all_metrics: dict, save_path: Path) -> pd.DataFrame:
    """Compare performance of all models."""
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)

    # Create comparison dataframe
    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df = comparison_df.round(4)

    print("\nModel Performance Comparison:")
    print(comparison_df)

    # Plot comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']

    for idx, metric in enumerate(metrics_to_plot):
        if idx < len(axes):
            ax = axes[idx]
            comparison_df[metric].plot(kind='bar', ax=ax)
            ax.set_title(f'{metric.upper()}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1)
            ax.axhline(y=0.8, color='r', linestyle='--', alpha=0.3, label='Good threshold')
            ax.legend(['Threshold', 'Model'], loc='lower right')
            ax.grid(True, alpha=0.3)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    # Remove empty subplot
    if len(metrics_to_plot) < len(axes):
        axes[-1].remove()

    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    # Save comparison to CSV
    comparison_df.to_csv(RESULTS_DIR / 'model_comparison.csv')
    print(f"\nComparison saved to {save_path}")

    return comparison_df


# -----------------------------------------------------------------------------------------------
# 8. Main Execution
# -----------------------------------------------------------------------------------------------
def main() -> None:
    """Main execution function."""
    print("="*70)
    print("ADULT INCOME PREDICTION WITH HYPERPARAMETER OPTIMIZATION")
    print("="*70)

    # 1. Load data
    df, df_train, df_test = load_data()

    # 2. Preprocess data
    X, y, label_encoder = preprocess_data(df)

    # 3. Explore data
    explore_data(X, y)

    # 4. Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline()

    # 5. Split data
    X_train, X_test, y_train, y_test = prepare_data(X, y)

    # 6. Get models and their hyperparameter spaces
    models = create_models()

    # 7. Optimize and train models
    best_models = {}
    all_metrics = {}

    for model_name, model_config in models.items():
        # Perform hyperparameter optimization
        best_model, best_params = optimize_hyperparameters(
            X_train, y_train,
            preprocessor,
            model_config,
            search_type='random'  # Use random search for efficiency
        )

        # Store best model
        best_models[model_name] = best_model

        # Evaluate on test set
        metrics, y_pred, y_pred_proba = evaluate_model(
            best_model, X_test, y_test, model_name
        )
        all_metrics[model_name] = metrics

        # Plot confusion matrix
        plot_confusion_matrix(
            y_test, y_pred,
            model_name,
            RESULTS_DIR / f'confusion_matrix_{model_name}.png'
        )

        # Plot ROC curve
        plot_roc_curve(
            y_test, y_pred_proba,
            model_name,
            RESULTS_DIR / f'roc_curve_{model_name}.png'
        )

        # Plot feature importance (for tree-based models)
        if 'RandomForest' in model_name or 'GradientBoosting' in model_name:
            plot_feature_importance(
                best_model, preprocessor,
                model_name,
                RESULTS_DIR / f'feature_importance_{model_name}.png'
            )

    # 8. Compare all models
    comparison_df = compare_models(
        all_metrics,
        RESULTS_DIR / 'model_comparison.png'
    )

    # 9. Find best model
    best_model_name = comparison_df['f1_score'].idxmax()
    best_f1_score = comparison_df.loc[best_model_name, 'f1_score']

    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"Best Model: {best_model_name}")
    print(f"Best F1 Score: {best_f1_score:.4f}")

    # 10. Save best model
    best_model = best_models[best_model_name]
    joblib.dump(best_model, RESULTS_DIR / 'best_model.pkl')
    joblib.dump(preprocessor, RESULTS_DIR / 'preprocessor.pkl')
    joblib.dump(label_encoder, RESULTS_DIR / 'label_encoder.pkl')

    print(f"\nBest model saved to {RESULTS_DIR / 'best_model.pkl'}")
    print(f"All results saved to {RESULTS_DIR}")
    print("="*70)

    # 11. Example prediction
    print("\nExample Prediction:")
    print("-"*50)

    # Get a sample from test set
    sample_idx = 0
    sample_features = X_test.iloc[[sample_idx]]
    sample_true = y_test[sample_idx]

    # Make prediction
    sample_pred = best_model.predict(sample_features)[0]
    sample_pred_proba = best_model.predict_proba(sample_features)[0]

    print(f"True Income: {label_encoder.inverse_transform([sample_true])[0]}")
    print(f"Predicted Income: {label_encoder.inverse_transform([sample_pred])[0]}")
    print(f"Prediction Confidence: {sample_pred_proba[sample_pred]:.4f}")
    print(f"Probability <=50K: {sample_pred_proba[0]:.4f}")
    print(f"Probability >50K: {sample_pred_proba[1]:.4f}")

    print("\nEND OF DEMO")


# -----------------------------------------------------------------------------------------------
# 9. Run the script
# -----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    main()