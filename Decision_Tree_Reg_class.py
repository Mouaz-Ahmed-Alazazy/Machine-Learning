import sys
import os
from contextlib import redirect_stdout 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    """
    ============================================================
    Handles data preprocessing: missing values, encoding, scaling
    ============================================================
    """

    def __init__(self, data):
        # Initialize with raw data
        self.data = data.copy()
        self.categorical_columns = None
        self.encoder = None
        self.scaler = None

    def handle_missing_values(self):
        # Handle missing values with appropriate imputation

        missing_count = self.data.isnull().sum().sum()

        if missing_count > 0:
            # Separate columns by type
            num_cols = self.data.select_dtypes(include=[np.number]).columns
            cat_cols = self.data.select_dtypes(include=['object']).columns

            # Impute numerical with median strategy
            if len(num_cols) > 0:
                num_imputer = SimpleImputer(strategy='median')
                self.data[num_cols] = num_imputer.fit_transform(
                    self.data[num_cols])

            # Impute categorical with most frequent value strategy
            if len(cat_cols) > 0:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                self.data[cat_cols] = cat_imputer.fit_transform(
                    self.data[cat_cols])
        else:
            print("No missing values detected")

        return self.data

    def encode_categorical_features(self):
        # Encode categorical features using One-Hot Encoding
        self.categorical_columns = self.data.select_dtypes(
            include=['object']).columns.tolist()

        if len(self.categorical_columns) == 0:
            print("No categorical features to encode.")
            return self.data

        # Apply OneHotEncoder with drop='first'
        self.encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_features = self.encoder.fit_transform(
            self.data[self.categorical_columns])
        encoded_feature_names = self.encoder.get_feature_names_out(
            self.categorical_columns)
        encoded_df = pd.DataFrame(
            encoded_features, columns=encoded_feature_names, index=self.data.index)

        # Replace original categorical columns with encoded versions
        self.data = self.data.drop(columns=self.categorical_columns)
        self.data = pd.concat([self.data, encoded_df], axis=1)

        return self.data

    def apply_feature_scaling(self):
        # Apply Min-Max Scaling to features

        # Separate target
        if 'charges' in self.data.columns:
            target = self.data['charges'].copy()
            features = self.data.drop('charges', axis=1)
        else:
            target = None
            features = self.data.copy()

        # Apply Min-Max Scaler to features only
        self.scaler = MinMaxScaler()
        scaled_features = self.scaler.fit_transform(features)
        scaled_df = pd.DataFrame(
            scaled_features, columns=features.columns, index=features.index)

        # Add back unscaled target
        if target is not None:
            scaled_df['charges'] = target

        self.data = scaled_df

        return self.data

    def create_classification_target(self):
        # Create binary classification target based on median charges

        charges = self.data['charges']
        median_charge = charges.median()
        mean_charge = charges.mean()

        # Binary classification: 0 = Low Cost, 1 = High Cost
        self.data['cost_category'] = (charges > median_charge).astype(int)

        # Display class distribution
        low_count = (self.data['cost_category'] == 0).sum()
        high_count = (self.data['cost_category'] == 1).sum()
        return self.data

    def get_processed_data(self):
        return self.data


class DecisionTreeBase:
    """
    Base class for Decision Tree models (shared utilities for classifier and regressor)
    """

    def __init__(self, data, X, y, n_splits=5):
        self.data = data
        self.n_splits = n_splits
        self.X = X
        self.y = y
        self.models = {}
        self.results = {}

    def _get_kfold(self):
        return KFold(n_splits=self.n_splits, shuffle=True, random_state=42)

    def _train_final_and_store(self, alpha, model):
        # Train a final model on the full dataset and store it in self.models.

        final_model = model
        final_model.fit(self.X, self.y)
        self.models[alpha] = final_model
        return final_model

    def _select_best_alpha_by(self, metric_key, higher_is_better=False):
        # Select the best ccp_alpha based on specified metric

        if len(self.results) == 0:
            raise ValueError("No results available to select best alpha")

        if higher_is_better:
            return max(self.results.keys(), key=lambda x: self.results[x][metric_key])
        else:
            return min(self.results.keys(), key=lambda x: self.results[x][metric_key])

    def visualize_best_tree(self, metric_key=None, higher_is_better=False, max_depth=3,
                            figsize=(20, 10), fname='decision_tree_visualization.png'):
        # Visualize the best decision tree based on specified metric

        if len(self.results) == 0:
            raise ValueError(
                "No results available. Run train_with_cross_validation first.")

        # Choose sensible default metric if none provided
        sample_alpha = next(iter(self.results))
        sample_metrics = self.results[sample_alpha]
        if metric_key is None:
            if 'test_rmse' in sample_metrics:
                metric_key = 'test_rmse'
                higher_is_better = False
                model_type = 'Regressor'
            elif 'test_accuracy' in sample_metrics:
                metric_key = 'test_accuracy'
                higher_is_better = True
                model_type = 'Classifier'
            else:
                # fallback to first metric in dict
                metric_key = list(sample_metrics.keys())[0]

        best_alpha = self._select_best_alpha_by(
            metric_key, higher_is_better=higher_is_better)
        best_model = self.models[best_alpha]

        plt.figure(figsize=figsize)
        plot_tree(best_model,
                  feature_names=self.X.columns,
                  filled=True,
                  rounded=True,
                  fontsize=8,
                  max_depth=max_depth)
        plt.title(
            f'Decision Tree {model_type} Visualization (ccp_alpha = {best_alpha}, metric={metric_key})', fontsize=14, fontweight='bold')
        plt.savefig(fname, dpi=300, bbox_inches='tight')
        plt.show()

    def get_feature_importance(self, metric_key=None, top_n=6, fname='feature_importance.png', show=True):
        # Return and plot feature importance from the best model chosen by metric_key.
        if len(self.results) == 0:
            raise ValueError("No results available. Run train_with_cross_validation first.")

        # choose default metric if not provided
        sample_alpha = next(iter(self.results))
        sample_metrics = self.results[sample_alpha]
        if metric_key is None:
            if 'test_rmse' in sample_metrics:
                metric_key = 'test_rmse'
                higher = False
            elif 'test_accuracy' in sample_metrics:
                metric_key = 'test_accuracy'
                higher = True
            else:
                metric_key = list(sample_metrics.keys())[0]
                higher = False
        else:
            higher = metric_key in ('test_accuracy', 'test_f1', 'test_r2')

        best_alpha = self._select_best_alpha_by(
            metric_key, higher_is_better=higher)
        best_model = self.models[best_alpha]

        importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)

        # Plot feature importance
        plt.figure(figsize=(10, 6))
        top = importance.head(top_n)
        plt.barh(range(len(top)), top['importance'])
        plt.yticks(range(len(top)), top['feature'])
        plt.xlabel('Importance', fontweight='bold')
        plt.ylabel('Feature', fontweight='bold')
        plt.title('Most Important Features', fontsize=12, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(fname, dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close()

        return importance

    def display_results_table(self, metric_key=None, higher_is_better=False):
        # Display comprehensive results
        if len(self.results) == 0:
            raise ValueError(
                "No results available.")

        results_df = pd.DataFrame(self.results).T
        results_df.index.name = 'ccp_alpha'
        results_df = results_df.round(4)
        print(results_df.to_string())

        # choose sensible default metric if none provided
        sample_alpha = next(iter(self.results))
        sample_metrics = self.results[sample_alpha]
        if metric_key is None:
            if 'test_rmse' in sample_metrics:
                metric_key = 'test_rmse'
                higher = False
            elif 'test_accuracy' in sample_metrics:
                metric_key = 'test_accuracy'
                higher = True
            else:
                metric_key = list(sample_metrics.keys())[0]
                higher = False
        else:
            higher = higher_is_better

        best_alpha = self._select_best_alpha_by(
            metric_key, higher_is_better=higher)

        print(f"\n{'='*80}")
        print(f"BEST MODEL: ccp_alpha = {best_alpha}")
        # Try to print a few common metrics if present
        if 'test_rmse' in self.results[best_alpha]:
            print(f"Test RMSE: ${self.results[best_alpha]['test_rmse']:,.2f}")
            print(f"Test MAE: ${self.results[best_alpha]['test_mae']:,.2f}")
            print(f"Test R²: {self.results[best_alpha]['test_r2']:.4f}")
        if 'test_accuracy' in self.results[best_alpha]:
            print(f"Test Accuracy: {self.results[best_alpha]['test_accuracy']:.4f}")
            print(f"Test F1: {self.results[best_alpha]['test_f1']:.4f}")
            print(f"Test Precision: {self.results[best_alpha]['test_precision']:.4f}")
            print(f"Test Recall: {self.results[best_alpha]['test_recall']:.4f}")


        return results_df


class DecisionTreeClassifierModel(DecisionTreeBase):
    """
    ============================================================
    Decision Tree Classifier with Entropy and Information Gain
    ============================================================
    """

    def __init__(self, data, n_splits=5):
        # Initialize classifier
        X = data.drop(['cost_category', 'charges'], axis=1)
        y = data['cost_category']
        super().__init__(data, X, y, n_splits=n_splits)

    def calculate_entropy(self, y):
        # Calculate entropy of labels
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        # Add small epsilon to avoid log(0)
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        return entropy

    def calculate_information_gain(self, X_col, y, threshold):
        # Calculate information gain from a split
        parent_entropy = self.calculate_entropy(y)

        # Create left and right splits
        left_split = X_col <= threshold
        right_split = ~left_split

        # Handle edge case: no split occurs
        if left_split.sum() == 0 or right_split.sum() == 0:
            return 0

        n = len(y)
        n_left = left_split.sum()
        n_right = right_split.sum()

        # Calculate weighted entropy of children
        entropy_left = self.calculate_entropy(y[left_split])
        entropy_right = self.calculate_entropy(y[right_split])

        weighted_entropy = (n_left/n) * entropy_left + \
            (n_right/n) * entropy_right

        # Information Gain = reduction in entropy
        information_gain = parent_entropy - weighted_entropy

        return information_gain

    def demonstrate_entropy_calculation(self):
        # Demonstrate entropy and information gain calculations

        # Root node entropy
        root_entropy = self.calculate_entropy(self.y)

        for class_val in [0, 1]:
            count = (self.y == class_val).sum()
            prob = count / len(self.y)
            label = 'Low Cost' if class_val == 0 else 'High Cost'
            contribution = -prob * np.log2(prob + 1e-10)

        # Find best split
        feature_gains = {}

        for col in self.X.columns:
            feature_values = self.X[col].values
            # Test splits at quartiles (25th, 50th, 75th percentile)
            thresholds = np.percentile(feature_values, [25, 50, 75])

            max_gain = 0
            best_threshold = None

            for threshold in thresholds:
                gain = self.calculate_information_gain(
                    feature_values, self.y.values, threshold)
                if gain > max_gain:
                    max_gain = gain
                    best_threshold = threshold

            feature_gains[col] = (max_gain, best_threshold)

        # Display top 5 features
        sorted_features = sorted(
            feature_gains.items(), key=lambda x: x[1][0], reverse=True)
        print(f"\nTop 5 features by Information Gain:")
        for i, (feature, (gain, thresh)) in enumerate(sorted_features[:5], 1):
            print(f"  {i}. {feature}: IG={gain:.4f}, threshold={thresh:.4f}")

        best_feature = sorted_features[0][0]
        best_gain, best_thresh = feature_gains[best_feature]

        print(f"\n{'='*60}")
        print(f"BEST FIRST SPLIT")
        print(f"{'='*60}")
        print(f"Feature: {best_feature}")
        print(f"Threshold: {best_thresh:.4f}")
        print(f"Information Gain: {best_gain:.4f}")
        print(f"Entropy reduction: {best_gain/root_entropy*100:.1f}%")

        return root_entropy, best_gain

    def train_with_cross_validation(self, ccp_alpha_values=[0.0, 0.001, 0.01, 0.1]):
        # Train classifier with k-fold cross-validation

        kf = self._get_kfold()

        for alpha in ccp_alpha_values:

            fold_metrics = {
                'train_accuracy': [], 'test_accuracy': [],
                'train_precision': [], 'test_precision': [],
                'train_recall': [], 'test_recall': [],
                'train_f1': [], 'test_f1': []
            }

            fold_num = 1
            for train_idx, test_idx in kf.split(self.X):
                X_train, X_test = self.X.iloc[train_idx], self.X.iloc[test_idx]
                y_train, y_test = self.y.iloc[train_idx], self.y.iloc[test_idx]

                # Train model
                model = DecisionTreeClassifier(
                    ccp_alpha=alpha, random_state=42)
                model.fit(X_train, y_train)

                # Predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)

                # Calculate metrics
                fold_metrics['train_accuracy'].append(
                    accuracy_score(y_train, y_train_pred))
                fold_metrics['test_accuracy'].append(
                    accuracy_score(y_test, y_test_pred))
                fold_metrics['train_precision'].append(
                    precision_score(y_train, y_train_pred, zero_division=0))
                fold_metrics['test_precision'].append(
                    precision_score(y_test, y_test_pred, zero_division=0))
                fold_metrics['train_recall'].append(
                    recall_score(y_train, y_train_pred, zero_division=0))
                fold_metrics['test_recall'].append(
                    recall_score(y_test, y_test_pred, zero_division=0))
                fold_metrics['train_f1'].append(
                    f1_score(y_train, y_train_pred, zero_division=0))
                fold_metrics['test_f1'].append(
                    f1_score(y_test, y_test_pred, zero_division=0))

            # Store average results
            self.results[alpha] = {
                'train_accuracy': np.mean(fold_metrics['train_accuracy']),
                'test_accuracy': np.mean(fold_metrics['test_accuracy']),
                'train_precision': np.mean(fold_metrics['train_precision']),
                'test_precision': np.mean(fold_metrics['test_precision']),
                'train_recall': np.mean(fold_metrics['train_recall']),
                'test_recall': np.mean(fold_metrics['test_recall']),
                'train_f1': np.mean(fold_metrics['train_f1']),
                'test_f1': np.mean(fold_metrics['test_f1']),
                'std_accuracy': np.std(fold_metrics['test_accuracy']),
                'std_f1': np.std(fold_metrics['test_f1'])
            }

            # Train final model on full dataset
            final_model = DecisionTreeClassifier(
                ccp_alpha=alpha, random_state=42)
            self._train_final_and_store(alpha, final_model)

            print(
                f"\n  Average Test Accuracy: {self.results[alpha]['test_accuracy']:.4f} (±{self.results[alpha]['std_accuracy']:.4f})")
            print(
                f"  Average Test F1: {self.results[alpha]['test_f1']:.4f} (±{self.results[alpha]['std_f1']:.4f})")
            print(
                f"  Tree depth: {final_model.get_depth()} (deeper = more complex)")
            print(
                f"  Number of leaves: {final_model.get_n_leaves()} (more leaves = more specific rules)")

        return self.results

    def display_results_table(self):
        # Display comprehensive results
        # Delegate to base implementation using classifier defaults
        return super().display_results_table(metric_key='test_accuracy', higher_is_better=True)

    def plot_results(self):
        # Plot Accuracy and F1 vs ccp_alpha

        alphas = list(self.results.keys())
        test_accuracy = [self.results[a]['test_accuracy'] for a in alphas]
        test_f1 = [self.results[a]['test_f1'] for a in alphas]
        test_recall = [self.results[a]['test_recall'] for a in alphas]
        test_precision = [self.results[a]['test_precision'] for a in alphas]

        fig, axes = plt.subplots(1, 4, figsize=(16, 5))

        # Accuracy
        axes[0].plot(alphas, test_accuracy, marker='o',
                     linewidth=2, markersize=8, color='#3498db')
        axes[0].set_xlabel('ccp_alpha', fontweight='bold')
        axes[0].set_ylabel('Test Accuracy', fontweight='bold')
        axes[0].set_title('Classifier: Accuracy vs Pruning', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xscale('log')

        # F1 Score
        axes[1].plot(alphas, test_f1, marker='o',
                     linewidth=2, markersize=8, color='#2ecc71')
        axes[1].set_xlabel('ccp_alpha', fontweight='bold')
        axes[1].set_ylabel('Test F1 Score', fontweight='bold')
        axes[1].set_title('Classifier: F1 Score vs Pruning', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xscale('log')

        # Recall
        axes[2].plot(alphas, test_recall, marker='o',
                     linewidth=2, markersize=8, color='#e74c3c')
        axes[2].set_xlabel('ccp_alpha', fontweight='bold')
        axes[2].set_ylabel('Test Recall', fontweight='bold')
        axes[2].set_title('Classifier: Recall vs Pruning', fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_xscale('log')

        # Precision
        axes[3].plot(alphas, test_precision, marker='o',
                     linewidth=2, markersize=8, color='#f1c40f')
        axes[3].set_xlabel('ccp_alpha', fontweight='bold')
        axes[3].set_ylabel('Test Precision', fontweight='bold')
        axes[3].set_title('Classifier: Precision vs Pruning', fontweight='bold')
        axes[3].grid(True, alpha=0.3)
        axes[3].set_xscale('log')

        plt.tight_layout()
        plt.show()


class DecisionTreeRegressorModel(DecisionTreeBase):
    """
    ============================================================
    Decision Tree Regressor for Continuous Cost Prediction
    ============================================================
    """

    def __init__(self, data, n_splits=5):
        # Initialize regressor
        cols_to_drop = ['charges']
        if 'cost_category' in data.columns:
            cols_to_drop.append('cost_category')

        X = data.drop(cols_to_drop, axis=1)
        y = data['charges']
        super().__init__(data, X, y, n_splits=n_splits)

    def train_with_cross_validation(self, ccp_alpha_values=[0.0, 0.001, 0.01, 0.1]):
        # Train regressor with k-fold cross-validation

        kf = self._get_kfold()

        for alpha in ccp_alpha_values:
            print(f"\n{'='*40}")
            print(f"ccp_alpha = {alpha}")
            print(f"{'='*40}")

            fold_metrics = {
                'train_rmse': [], 'test_rmse': [],
                'train_mae': [], 'test_mae': [],
                'train_r2': [], 'test_r2': []
            }

            fold_num = 1
            for train_idx, test_idx in kf.split(self.X):
                X_train, X_test = self.X.iloc[train_idx], self.X.iloc[test_idx]
                y_train, y_test = self.y.iloc[train_idx], self.y.iloc[test_idx]

                # Train model
                model = DecisionTreeRegressor(ccp_alpha=alpha, random_state=42)
                model.fit(X_train, y_train)

                # Predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)

                # Calculate metrics
                fold_metrics['train_rmse'].append(
                    np.sqrt(mean_squared_error(y_train, y_train_pred)))
                fold_metrics['test_rmse'].append(
                    np.sqrt(mean_squared_error(y_test, y_test_pred)))
                fold_metrics['train_mae'].append(
                    mean_absolute_error(y_train, y_train_pred))
                fold_metrics['test_mae'].append(
                    mean_absolute_error(y_test, y_test_pred))
                fold_metrics['train_r2'].append(
                    r2_score(y_train, y_train_pred))
                fold_metrics['test_r2'].append(r2_score(y_test, y_test_pred))

                print(
                    f"  Fold {fold_num}: RMSE=${fold_metrics['test_rmse'][-1]:,.0f}, R²={fold_metrics['test_r2'][-1]:.4f}")
                fold_num += 1

            # Store results
            self.results[alpha] = {
                'train_rmse': np.mean(fold_metrics['train_rmse']),
                'test_rmse': np.mean(fold_metrics['test_rmse']),
                'train_mae': np.mean(fold_metrics['train_mae']),
                'test_mae': np.mean(fold_metrics['test_mae']),
                'train_r2': np.mean(fold_metrics['train_r2']),
                'test_r2': np.mean(fold_metrics['test_r2']),
                'std_rmse': np.std(fold_metrics['test_rmse']),
                'std_r2': np.std(fold_metrics['test_r2'])
            }

            # Train final model
            final_model = DecisionTreeRegressor(
                ccp_alpha=alpha, random_state=42)
            self._train_final_and_store(alpha, final_model)

            print(
                f"\n  Average Test RMSE: ${self.results[alpha]['test_rmse']:,.0f} (±${self.results[alpha]['std_rmse']:,.0f})")
            print(
                f"  Average Test R²: {self.results[alpha]['test_r2']:.4f} (±{self.results[alpha]['std_r2']:.4f})")
            print(f"  Tree depth: {final_model.get_depth()}")
            print(f"  Number of leaves: {final_model.get_n_leaves()}")

        return self.results

    def display_results_table(self):
        # Display comprehensive results

        # inherit from base with regressor defaults
        return super().display_results_table(metric_key='test_rmse', higher_is_better=False)

    def plot_results(self):
        # Plot RMSE, R², MAE vs ccp_alpha

        alphas = list(self.results.keys())
        test_rmse = [self.results[a]['test_rmse'] for a in alphas]
        test_r2 = [self.results[a]['test_r2'] for a in alphas]
        test_mae = [self.results[a]['test_mae'] for a in alphas]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # RMSE
        axes[0].plot(alphas, test_rmse, marker='o',
                     linewidth=2, markersize=8, color='#e74c3c')
        axes[0].set_xlabel('ccp_alpha', fontweight='bold')
        axes[0].set_ylabel('Test RMSE ($)', fontweight='bold')
        axes[0].set_title('Regressor: RMSE vs Pruning', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xscale('log')

        # R²
        axes[1].plot(alphas, test_r2, marker='s', linewidth=2,
                     markersize=8, color='#2ecc71')
        axes[1].set_xlabel('ccp_alpha', fontweight='bold')
        axes[1].set_ylabel('Test R² Score', fontweight='bold')
        axes[1].set_title('Regressor: R² vs Pruning', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xscale('log')

        # MAE
        axes[2].plot(alphas, test_mae, marker='^', linewidth=2,
                     markersize=8, color='#3498db')
        axes[2].set_xlabel('ccp_alpha', fontweight='bold')
        axes[2].set_ylabel('Test MAE ($)', fontweight='bold')
        axes[2].set_title('Regressor: MAE vs Pruning', fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_xscale('log')

        plt.tight_layout()
        plt.savefig('regressor_performance.png', dpi=300, bbox_inches='tight')
        plt.show()

        return fig


def main():
    """

    steps:
    1. Load data
    2. Preprocess (missing values, encoding, scaling)
    3. Create classification target
    4. Train classifier with entropy demonstration
    5. Train regressor
    6. Compare results
    """

    # Load data
    data = pd.read_csv('insurance.csv')

    # ==================================================
    # PREPROCESSING
    # ==================================================

    preprocessor = DataPreprocessor(data)
    preprocessor.handle_missing_values()
    preprocessor.encode_categorical_features()
    processed_data = preprocessor.apply_feature_scaling()

    # Create classification target
    processed_data_with_classes = preprocessor.create_classification_target()

    # ==================================================
    # CLASSIFIER TRAINING
    # ==================================================

    classifier = DecisionTreeClassifierModel(
        processed_data_with_classes, n_splits=5)

    # Demonstrate entropy calculation
    classifier.demonstrate_entropy_calculation()

    # Train with different alpha values
    clf_results = classifier.train_with_cross_validation(
        ccp_alpha_values=[0.0, 0.001, 0.01, 0.1])

    # Display results
    clf_results_df = classifier.display_results_table()

    # Plot classifier results
    classifier.plot_results()

    # Visualize best classifier tree (saved to file)
    try:
        classifier.visualize_best_tree(
            fname='classifier_tree.png', max_depth=3)
    except Exception as e:
        print(f"Warning: could not visualize classifier tree: {e}")
    # Save classifier feature importance
    try:
        classifier.get_feature_importance(
            fname='classifier_feature_importance.png', show=True)
    except Exception as e:
        print(f"Warning: could not compute classifier feature importance: {e}")

    # ==================================================
    # REGRESSOR TRAINING
    # ==================================================

    regressor = DecisionTreeRegressorModel(
        processed_data_with_classes, n_splits=5)

    # Train with different alpha values
    reg_results = regressor.train_with_cross_validation(
        ccp_alpha_values=[0.0, 0.001, 0.01, 0.1])

    # Display results
    reg_results_df = regressor.display_results_table()

    # Plot regressor results
    regressor.plot_results()
    # Visualize best regressor tree (saved to file)
    try:
        regressor.visualize_best_tree(fname='regressor_tree.png', max_depth=3)
    except Exception as e:
        print(f"Warning: could not visualize regressor tree: {e}")
    # Save regressor feature importance
    try:
        regressor.get_feature_importance(
            fname='regressor_feature_importance.png', show=True)
    except Exception as e:
        print(f"Warning: could not compute regressor feature importance: {e}")

    # ==================================================
    # FINAL COMPARISON
    # ==================================================
    print("\n" + "="*80)
    print("CLASSIFIER vs REGRESSOR")
    print("="*80)

    best_clf_alpha = max(clf_results.keys(),
                         key=lambda x: clf_results[x]['test_accuracy'])
    best_reg_alpha = min(reg_results.keys(),
                         key=lambda x: reg_results[x]['test_rmse'])

    print(f"\nBEST CLASSIFIER (ccp_alpha={best_clf_alpha}):")
    print(f"  Accuracy: {clf_results[best_clf_alpha]['test_accuracy']:.4f}")
    print(f"  Precision: {clf_results[best_clf_alpha]['test_precision']:.4f}")
    print(f"  Recall: {clf_results[best_clf_alpha]['test_recall']:.4f}")
    print(f"  F1 Score: {clf_results[best_clf_alpha]['test_f1']:.4f}")
    print(f"  Tree Depth: {classifier.models[best_clf_alpha].get_depth()}")

    print(f"\nBEST REGRESSOR (ccp_alpha={best_reg_alpha}):")
    print(f"  RMSE: ${reg_results[best_reg_alpha]['test_rmse']:,.2f}")
    print(f"  MAE: ${reg_results[best_reg_alpha]['test_mae']:,.2f}")
    print(f"  R² Score: {reg_results[best_reg_alpha]['test_r2']:.4f}")
    print(f"  Tree Depth: {regressor.models[best_reg_alpha].get_depth()}")

    print(f"\n3. MODEL COMPLEXITY:")
    clf_depth = classifier.models[best_clf_alpha].get_depth()
    reg_depth = regressor.models[best_reg_alpha].get_depth()
    print(f"   - Classifier depth: {clf_depth}")
    print(f"   - Regressor depth: {reg_depth}")
    print(f"   - Both require similar complexity to capture patterns")


if __name__ == "__main__":

    with open('Decision_Tree_Model_Output.txt', 'w') as f:
        with redirect_stdout(f):
            main()
