% tree_classifier.m
% Decision Tree classifier for Iris dataset

clear; clc; close all;

%% Step 1: Load the Data
fprintf('Loading Iris dataset...\n');
load fisheriris

X = meas;
y = species;

fprintf('Dataset loaded: %d samples, %d features\n\n', size(X, 1), size(X, 2));

%% Step 2: Split Data
fprintf('Splitting data into train/test sets...\n');

cv = cvpartition(y, 'HoldOut', 0.3);

X_train = X(training(cv), :);
y_train = y(training(cv));

X_test = X(test(cv), :);
y_test = y(test(cv));

fprintf('Training set: %d samples\n', size(X_train, 1));
fprintf('Test set: %d samples\n\n', size(X_test, 1));

%% Step 3: Train Decision Tree with Different Max Depths
fprintf('Training Decision Tree classifiers with different max depths...\n\n');

max_depths = [2, 3, 5, 10, 20];
models = cell(length(max_depths), 1);
accuracies = zeros(length(max_depths), 1);

for i = 1:length(max_depths)
    fprintf('Training Decision Tree with max depth = %d...\n', max_depths(i));
    
    models{i} = fitctree(X_train, y_train, 'MaxNumSplits', max_depths(i));
    
    y_pred = predict(models{i}, X_test);
    accuracies(i) = sum(strcmp(y_pred, y_test)) / length(y_test) * 100;
    
    fprintf('  Max depth %d accuracy: %.2f%%\n\n', max_depths(i), accuracies(i));
end

%% Step 4: Select Best Depth
[best_accuracy, best_idx] = max(accuracies);
best_depth = max_depths(best_idx);
best_model = models{best_idx};

fprintf('===== BEST DECISION TREE MODEL =====\n');
fprintf('Best max depth: %d\n', best_depth);
fprintf('Accuracy: %.2f%%\n\n', best_accuracy);

%% Step 5: Detailed Evaluation of Best Model
y_pred_best = predict(best_model, X_test);

figure;
confusionchart(y_test, y_pred_best);
title(sprintf('Decision Tree Confusion Matrix - Depth %d (%.2f%%)', best_depth, best_accuracy));

classes = unique(y);
fprintf('Per-Class Performance (max depth %d):\n', best_depth);
fprintf('%-15s %-10s %-10s %-10s\n', 'Class', 'Precision', 'Recall', 'F1-Score');
fprintf('================================================\n');

for i = 1:length(classes)
    currentClass = classes{i};
    
    TP = sum(strcmp(y_test, currentClass) & strcmp(y_pred_best, currentClass));
    FP = sum(~strcmp(y_test, currentClass) & strcmp(y_pred_best, currentClass));
    FN = sum(strcmp(y_test, currentClass) & ~strcmp(y_pred_best, currentClass));
    
    if (TP + FP) > 0
        precision = TP / (TP + FP);
    else
        precision = 0;
    end
    
    if (TP + FN) > 0
        recall = TP / (TP + FN);
    else
        recall = 0;
    end
    
    if (precision + recall) > 0
        f1_score = 2 * (precision * recall) / (precision + recall);
    else
        f1_score = 0;
    end
    
    fprintf('%-15s %-10.2f %-10.2f %-10.2f\n', ...
        currentClass, precision, recall, f1_score);
end

fprintf('\n');

%% Step 6: Compare All Depths
figure;
plot(max_depths, accuracies, 'go-', 'LineWidth', 2, 'MarkerSize', 10, 'MarkerFaceColor', 'g');
xlabel('Maximum Tree Depth');
ylabel('Accuracy (%)');
title('Decision Tree Performance vs. Maximum Depth');
grid on;
ylim([min(accuracies)-5, 100]);

% Mark best depth
hold on;
plot(best_depth, best_accuracy, 'r*', 'MarkerSize', 20, 'LineWidth', 3);
text(best_depth, best_accuracy+2, sprintf('Best: %d', best_depth), ...
    'HorizontalAlignment', 'center', 'FontWeight', 'bold');
legend('Accuracy', 'Best Depth', 'Location', 'best');
hold off;

%% Step 7: Visualize Decision Tree Structure
fprintf('Visualizing decision tree structure...\n');

figure;
view(best_model, 'Mode', 'graph');
title(sprintf('Decision Tree Structure (Max Depth = %d)', best_depth));

%% Step 8: Feature Importance
fprintf('\n===== FEATURE IMPORTANCE =====\n');

% Get feature importance
imp = predictorImportance(best_model);

feature_names = {'Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'};

fprintf('Feature importance scores:\n');
for i = 1:length(feature_names)
    fprintf('  %s: %.4f\n', feature_names{i}, imp(i));
end

% Plot feature importance
figure;
bar(imp);
set(gca, 'XTickLabel', feature_names);
xlabel('Features');
ylabel('Importance Score');
title('Feature Importance in Decision Tree');
grid on;
xtickangle(45);

% Add values on bars
for i = 1:length(imp)
    text(i, imp(i)+0.01, sprintf('%.3f', imp(i)), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold');
end

fprintf('\n');

%% Step 9: Test on New Samples
fprintf('===== PREDICTING NEW SAMPLES =====\n');

new_flowers = [
    5.1, 3.5, 1.4, 0.2;
    6.2, 2.9, 4.3, 1.3;
    7.3, 3.0, 6.3, 1.8
];

new_predictions = predict(best_model, new_flowers);

fprintf('New flower predictions (using depth %d tree):\n', best_depth);
for i = 1:size(new_flowers, 1)
    fprintf('Sample %d: [%.1f, %.1f, %.1f, %.1f] -> %s\n', ...
        i, new_flowers(i,:), new_predictions{i});
end

%% Summary
fprintf('\n===== DECISION TREE SUMMARY =====\n');
fprintf('Algorithm: Decision Tree\n');
fprintf('Dataset: Iris flowers (150 samples, 3 classes)\n');
fprintf('Best max depth: %d\n', best_depth);
fprintf('Test accuracy: %.2f%%\n', best_accuracy);
fprintf('\nDepth comparison:\n');
for i = 1:length(max_depths)
    fprintf('  Depth %d: %.2f%%\n', max_depths(i), accuracies(i));
end
fprintf('\nMost important feature: %s (%.4f)\n', ...
    feature_names{imp == max(imp)}, max(imp));
