% svm_classifier.m
% Support Vector Machine classifier for Iris dataset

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

%% Step 3: Train SVM with Different Kernels
fprintf('Training SVM classifiers with different kernels...\n\n');

kernels = {'linear', 'gaussian', 'polynomial'};
models = cell(length(kernels), 1);
accuracies = zeros(length(kernels), 1);

for i = 1:length(kernels)
    fprintf('Training SVM with %s kernel...\n', kernels{i});
    
    if strcmp(kernels{i}, 'polynomial')
        models{i} = fitcecoc(X_train, y_train, 'Learners', ...
            templateSVM('KernelFunction', kernels{i}, 'PolynomialOrder', 3));
    else
        models{i} = fitcecoc(X_train, y_train, 'Learners', ...
            templateSVM('KernelFunction', kernels{i}));
    end
    
    y_pred = predict(models{i}, X_test);
    accuracies(i) = sum(strcmp(y_pred, y_test)) / length(y_test) * 100;
    
    fprintf('  %s kernel accuracy: %.2f%%\n\n', kernels{i}, accuracies(i));
end

%% Step 4: Select Best Kernel
[best_accuracy, best_idx] = max(accuracies);
best_kernel = kernels{best_idx};
best_model = models{best_idx};

fprintf('===== BEST SVM MODEL =====\n');
fprintf('Best kernel: %s\n', best_kernel);
fprintf('Accuracy: %.2f%%\n\n', best_accuracy);

%% Step 5: Detailed Evaluation of Best Model
y_pred_best = predict(best_model, X_test);

figure;
confusionchart(y_test, y_pred_best);
title(sprintf('SVM Confusion Matrix - %s kernel (%.2f%%)', best_kernel, best_accuracy));

classes = unique(y);
fprintf('Per-Class Performance (%s kernel):\n', best_kernel);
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

%% Step 6: Compare All Kernels
figure;
bar(accuracies);
set(gca, 'XTickLabel', kernels);
xlabel('Kernel Function');
ylabel('Accuracy (%)');
title('SVM Performance: Comparison of Different Kernels');
grid on;
ylim([min(accuracies)-5, 100]);

for i = 1:length(accuracies)
    text(i, accuracies(i)+1, sprintf('%.2f%%', accuracies(i)), ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold');
end

%% Step 7: Test on New Samples
fprintf('\n===== PREDICTING NEW SAMPLES =====\n');

new_flowers = [
    5.1, 3.5, 1.4, 0.2;
    6.2, 2.9, 4.3, 1.3;
    7.3, 3.0, 6.3, 1.8
];

new_predictions = predict(best_model, new_flowers);

fprintf('New flower predictions (using %s kernel):\n', best_kernel);
for i = 1:size(new_flowers, 1)
    fprintf('Sample %d: [%.1f, %.1f, %.1f, %.1f] -> %s\n', ...
        i, new_flowers(i,:), new_predictions{i});
end

%% Summary
fprintf('\n===== SVM SUMMARY =====\n');
fprintf('Algorithm: Support Vector Machine (SVM)\n');
fprintf('Dataset: Iris flowers (150 samples, 3 classes)\n');
fprintf('Best kernel: %s\n', best_kernel);
fprintf('Test accuracy: %.2f%%\n', best_accuracy);
fprintf('\nKernel comparison:\n');
for i = 1:length(kernels)
    fprintf('  %s: %.2f%%\n', kernels{i}, accuracies(i));
end
