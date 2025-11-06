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
