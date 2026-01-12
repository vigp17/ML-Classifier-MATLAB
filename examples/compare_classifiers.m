% compare_classifiers.m
% Compare KNN, SVM, and Decision Tree classifiers

clear; clc; close all;

fprintf('========================================\n');
fprintf('   ML CLASSIFIER COMPARISON\n');
fprintf('========================================\n\n');

%% Step 1: Load Data
fprintf('Loading Iris dataset...\n');
load fisheriris

X = meas;
y = species;

fprintf('Dataset: %d samples, %d features, %d classes\n\n', ...
    size(X, 1), size(X, 2), length(unique(y)));

%% Step 2: Split Data (same split for fair comparison)
fprintf('Splitting data (70%% train, 30%% test)...\n');
rng(42);  % Set random seed for reproducibility

cv = cvpartition(y, 'HoldOut', 0.3);

X_train = X(training(cv), :);
y_train = y(training(cv));
X_test = X(test(cv), :);
y_test = y(test(cv));

fprintf('Training: %d samples, Test: %d samples\n\n', ...
    size(X_train, 1), size(X_test, 1));

%% Step 3: Train All Models
fprintf('Training all classifiers...\n');
fprintf('---------------------------\n\n');

% Initialize results storage
algorithm_names = {'KNN (k=1)', 'KNN (k=5)', 'SVM Linear', 'SVM Gaussian', 'Decision Tree'};
accuracies = zeros(length(algorithm_names), 1);
predictions = cell(length(algorithm_names), 1);
train_times = zeros(length(algorithm_names), 1);

% 1. KNN with k=1
fprintf('1. Training KNN (k=1)...\n');
tic;
model_knn1 = fitcknn(X_train, y_train, 'NumNeighbors', 1);
train_times(1) = toc;
predictions{1} = predict(model_knn1, X_test);
accuracies(1) = sum(strcmp(predictions{1}, y_test)) / length(y_test) * 100;
fprintf('   Accuracy: %.2f%% (trained in %.4f sec)\n\n', accuracies(1), train_times(1));

% 2. KNN with k=5
fprintf('2. Training KNN (k=5)...\n');
tic;
model_knn5 = fitcknn(X_train, y_train, 'NumNeighbors', 5);
train_times(2) = toc;
predictions{2} = predict(model_knn5, X_test);
accuracies(2) = sum(strcmp(predictions{2}, y_test)) / length(y_test) * 100;
fprintf('   Accuracy: %.2f%% (trained in %.4f sec)\n\n', accuracies(2), train_times(2));

% 3. SVM Linear
fprintf('3. Training SVM (Linear kernel)...\n');
tic;
model_svm_linear = fitcecoc(X_train, y_train, 'Learners', ...
    templateSVM('KernelFunction', 'linear'));
train_times(3) = toc;
predictions{3} = predict(model_svm_linear, X_test);
accuracies(3) = sum(strcmp(predictions{3}, y_test)) / length(y_test) * 100;
fprintf('   Accuracy: %.2f%% (trained in %.4f sec)\n\n', accuracies(3), train_times(3));

% 4. SVM Gaussian
fprintf('4. Training SVM (Gaussian kernel)...\n');
tic;
model_svm_gaussian = fitcecoc(X_train, y_train, 'Learners', ...
    templateSVM('KernelFunction', 'gaussian'));
train_times(4) = toc;
predictions{4} = predict(model_svm_gaussian, X_test);
accuracies(4) = sum(strcmp(predictions{4}, y_test)) / length(y_test) * 100;
fprintf('   Accuracy: %.2f%% (trained in %.4f sec)\n\n', accuracies(4), train_times(4));

% 5. Decision Tree
fprintf('5. Training Decision Tree (depth=3)...\n');
tic;
model_tree = fitctree(X_train, y_train, 'MaxNumSplits', 3);
train_times(5) = toc;
predictions{5} = predict(model_tree, X_test);
accuracies(5) = sum(strcmp(predictions{5}, y_test)) / length(y_test) * 100;
fprintf('   Accuracy: %.2f%% (trained in %.4f sec)\n\n', accuracies(5), train_times(5));

%% Step 4: Find Best Model
[best_acc, best_idx] = max(accuracies);
best_algorithm = algorithm_names{best_idx};

fprintf('========================================\n');
fprintf('BEST MODEL: %s\n', best_algorithm);
fprintf('Accuracy: %.2f%%\n', best_acc);
fprintf('========================================\n\n');

%% Step 5: Visualize Comparison
% Figure 1: Accuracy Comparison
figure('Position', [100, 100, 1000, 500]);

subplot(1, 2, 1);
bar(accuracies, 'FaceColor', [0.2 0.6 0.8]);
set(gca, 'XTickLabel', algorithm_names);
xtickangle(45);
ylabel('Accuracy (%)');
title('Classifier Accuracy Comparison');
ylim([min(accuracies)-5, 100]);
grid on;

% Add accuracy values on bars
for i = 1:length(accuracies)
    text(i, accuracies(i)+1, sprintf('%.2f%%', accuracies(i)), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold');
end

% Highlight best model
hold on;
bar(best_idx, best_acc, 'FaceColor', [0.8 0.2 0.2]);
hold off;

% Figure 1, Subplot 2: Training Time Comparison
subplot(1, 2, 2);
bar(train_times * 1000, 'FaceColor', [0.4 0.7 0.4]);  % Convert to milliseconds
set(gca, 'XTickLabel', algorithm_names);
xtickangle(45);
ylabel('Training Time (ms)');
title('Training Time Comparison');
grid on;

% Add time values on bars
for i = 1:length(train_times)
    text(i, train_times(i)*1000+0.5, sprintf('%.2f ms', train_times(i)*1000), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 8);
end

%% Step 6: Detailed Comparison Table
fprintf('DETAILED RESULTS TABLE:\n');
fprintf('%-20s | %-12s | %-15s\n', 'Algorithm', 'Accuracy', 'Training Time');
fprintf('========================================================\n');
for i = 1:length(algorithm_names)
    fprintf('%-20s | %10.2f%% | %12.4f sec\n', ...
        algorithm_names{i}, accuracies(i), train_times(i));
end
fprintf('========================================================\n\n');

%% Step 7: Confusion Matrices for Top 3 Models
fprintf('Creating confusion matrices for top performers...\n\n');

% Sort by accuracy to get top 3
[sorted_acc, sorted_idx] = sort(accuracies, 'descend');
top3_idx = sorted_idx(1:min(3, length(sorted_idx)));

figure('Position', [100, 100, 1200, 400]);
for i = 1:length(top3_idx)
    idx = top3_idx(i);
    subplot(1, 3, i);
    confusionchart(y_test, predictions{idx});
    title(sprintf('%s\nAccuracy: %.2f%%', algorithm_names{idx}, accuracies(idx)));
end

%% Step 8: Performance Metrics Summary
fprintf('PER-CLASS PERFORMANCE (Best Model: %s):\n', best_algorithm);
fprintf('%-15s | %-10s | %-10s | %-10s\n', 'Class', 'Precision', 'Recall', 'F1-Score');
fprintf('==========================================================\n');

classes = unique(y_test);
y_pred_best = predictions{best_idx};

overall_precision = 0;
overall_recall = 0;
overall_f1 = 0;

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
    
    fprintf('%-15s | %10.4f | %10.4f | %10.4f\n', ...
        currentClass, precision, recall, f1_score);
    
    overall_precision = overall_precision + precision;
    overall_recall = overall_recall + recall;
    overall_f1 = overall_f1 + f1_score;
end

fprintf('==========================================================\n');
fprintf('%-15s | %10.4f | %10.4f | %10.4f\n', 'AVERAGE', ...
    overall_precision/length(classes), ...
    overall_recall/length(classes), ...
    overall_f1/length(classes));
fprintf('==========================================================\n\n');

%% Step 9: Recommendations
fprintf('========================================\n');
fprintf('   RECOMMENDATIONS\n');
fprintf('========================================\n\n');

fprintf('Best Overall Model: %s (%.2f%% accuracy)\n\n', best_algorithm, best_acc);

if contains(best_algorithm, 'SVM')
    fprintf('✓ SVM is recommended for this dataset\n');
    fprintf('  - High accuracy\n');
    fprintf('  - Good generalization\n');
    fprintf('  - Handles non-linear boundaries well\n\n');
elseif contains(best_algorithm, 'KNN')
    fprintf('✓ KNN is recommended for this dataset\n');
    fprintf('  - Simple and intuitive\n');
    fprintf('  - No training phase\n');
    fprintf('  - Good for small datasets\n\n');
else
    fprintf('✓ Decision Tree is recommended for this dataset\n');
    fprintf('  - Most interpretable\n');
    fprintf('  - Fast training and prediction\n');
    fprintf('  - Easy to visualize\n\n');
end

% Find fastest model
[~, fastest_idx] = min(train_times);
fprintf('Fastest Training: %s (%.4f sec)\n', ...
    algorithm_names{fastest_idx}, train_times(fastest_idx));

% Find most accurate
fprintf('Highest Accuracy: %s (%.2f%%)\n', best_algorithm, best_acc);

fprintf('\n========================================\n');
fprintf('   COMPARISON COMPLETE!\n');
fprintf('========================================\n');