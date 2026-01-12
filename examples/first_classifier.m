% first_classifier.m
% Your first machine learning classifier!
% This script classifies iris flowers using KNN

clear; clc; close all;

%% Step 1: Load the Data
fprintf('Loading Iris dataset...\n');
load fisheriris  % Built-in MATLAB dataset

X = meas;        % Features
y = species;     % Labels

fprintf('Dataset loaded: %d samples, %d features\n', size(X, 1), size(X, 2));
% fprintf('Classes: %s, %s, %s\n\n', unique(y){:});

%% Step 2: Visualize the Data
fprintf('Visualizing data...\n');

figure('Position', [100 100 1000 400]);

subplot(1, 2, 1);
gscatter(X(:,1), X(:,2), y, 'rgb', 'osd');
xlabel('Sepal Length (cm)');
ylabel('Sepal Width (cm)');
title('Iris Dataset - Sepal Measurements');
legend('Location', 'best');
grid on;

subplot(1, 2, 2);
gscatter(X(:,3), X(:,4), y, 'rgb', 'osd');
xlabel('Petal Length (cm)');
ylabel('Petal Width (cm)');
title('Iris Dataset - Petal Measurements');
legend('Location', 'best');
grid on;

%% Step 3: Split Data into Training and Test Sets
fprintf('Splitting data into train/test sets...\n');

cv = cvpartition(y, 'HoldOut', 0.3);

X_train = X(training(cv), :);
y_train = y(training(cv));

X_test = X(test(cv), :);
y_test = y(test(cv));

fprintf('Training set: %d samples\n', size(X_train, 1));
fprintf('Test set: %d samples\n\n', size(X_test, 1));

%% Step 4: Train the Classifier
fprintf('Training K-Nearest Neighbors classifier...\n');

k = 5;
model = fitcknn(X_train, y_train, 'NumNeighbors', k);

fprintf('Model trained with k=%d neighbors\n\n', k);

%% Step 5: Make Predictions
fprintf('Making predictions on test set...\n');

y_pred = predict(model, X_test);

fprintf('Predictions complete!\n\n');

%% Step 6: Evaluate the Model
fprintf('===== MODEL EVALUATION =====\n');

accuracy = sum(strcmp(y_pred, y_test)) / length(y_test) * 100;
fprintf('Accuracy: %.2f%%\n\n', accuracy);

figure('Position', [100 100 600 500]);
confusionchart(y_test, y_pred);
title(sprintf('Confusion Matrix (Accuracy: %.2f%%)', accuracy));

classes = unique(y);
fprintf('Per-Class Performance:\n');
fprintf('%-15s %-10s %-10s %-10s\n', 'Class', 'Precision', 'Recall', 'F1-Score');
fprintf('================================================\n');

for i = 1:length(classes)
    currentClass = classes{i};
    
    TP = sum(strcmp(y_test, currentClass) & strcmp(y_pred, currentClass));
    FP = sum(~strcmp(y_test, currentClass) & strcmp(y_pred, currentClass));
    FN = sum(strcmp(y_test, currentClass) & ~strcmp(y_pred, currentClass));
    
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

%% Step 7: Test with Different k Values
fprintf('Testing different k values...\n');

k_values = [1, 3, 5, 7, 9, 11, 15, 20];
accuracies = zeros(size(k_values));

for i = 1:length(k_values)
    temp_model = fitcknn(X_train, y_train, 'NumNeighbors', k_values(i));
    temp_pred = predict(temp_model, X_test);
    accuracies(i) = sum(strcmp(temp_pred, y_test)) / length(y_test) * 100;
end

figure(4);
clf;
plot(k_values, accuracies, 'bo-', 'LineWidth', 2, 'MarkerSize', 8);
xlabel('Number of Neighbors (k)');
ylabel('Accuracy (%)');
title('Model Performance vs. k Value');
grid on;
xlim([0 max(k_values)+2]);
ylim([min(accuracies)-5, 100]);

[best_accuracy, best_idx] = max(accuracies);
best_k = k_values(best_idx);

hold on;
plot(best_k, best_accuracy, 'r*', 'MarkerSize', 15, 'LineWidth', 2);
legend('Accuracy', sprintf('Best k=%d (%.2f%%)', best_k, best_accuracy));

fprintf('Best k value: %d with accuracy: %.2f%%\n\n', best_k, best_accuracy);

%% Step 8: Make Predictions on New Data
fprintf('===== PREDICTING NEW SAMPLES =====\n');

new_flowers = [
    5.1, 3.5, 1.4, 0.2;
    6.2, 2.9, 4.3, 1.3;
    7.3, 3.0, 6.3, 1.8
];

new_predictions = predict(model, new_flowers);

fprintf('New flower predictions:\n');
for i = 1:size(new_flowers, 1)
    fprintf('Sample %d: [%.1f, %.1f, %.1f, %.1f] -> %s\n', ...
        i, new_flowers(i,:), new_predictions{i});
end

fprintf('\n===== CLASSIFICATION COMPLETE! =====\n');

%% Summary
fprintf('\n===== SUMMARY =====\n');
fprintf('Algorithm: K-Nearest Neighbors (KNN)\n');
fprintf('Dataset: Iris flowers (150 samples, 3 classes)\n');
fprintf('Features: 4 (sepal length, sepal width, petal length, petal width)\n');
fprintf('Training samples: %d\n', size(X_train, 1));
fprintf('Test samples: %d\n', size(X_test, 1));
fprintf('Test accuracy: %.2f%%\n', accuracy);
fprintf('Best k value: %d (%.2f%% accuracy)\n', best_k, best_accuracy);