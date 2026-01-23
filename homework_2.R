## Question 3.1.a

data <- read.table(
  "credit_card_data.txt", 
  header = FALSE, 
  sep = ""
)

View(data)
#str(data)
#class(data$V11)
#typeof(data)
#class(data)

#install.packages("caret")
library(caret)

data$V11 <- as.factor(data$V11)

set.seed(1234)
index <- createDataPartition(data$V11, p=0.8, list=FALSE, times=1)

train_data <- data[index, ]
test_data <- data[-index, ]

ctrlspecs <- trainControl(
  method = "cv",
  number=10,
  savePredictions = "all"
)

#install.packages("kknn")
library(kknn)

set.seed(1234)
model <- train(
  V11 ~ .,
  data = train_data,
  method = "kknn",
  preProcess = c("center", "scale"),
  tuneGrid = expand.grid(
    kmax = c(1, 3, 5, 7, 9, 11, 15, 17, 31, 51, 77),
    distance = 2,
    kernel = "optimal"
  ),
  trControl = ctrlspecs
)

print(model)
plot(model)
print(model$bestTune)
print(model$results[which.max(model$results$Accuracy), ])

predictions <- predict(
  model, 
  newdata = test_data
)

accuracy <- mean(predictions == test_data$V11)
cat("Test accuracy = ", accuracy)

#### Cross Validation On SVM

library(kernlab)

set.seed(1234)
index <- createDataPartition(data$V11, p=0.8, list=FALSE, times=1)
train_data <- data[index, ]
test_data <- data[-index, ]

ctrlspecs <- trainControl(
  method = "cv",
  number = 10,
  savePredictions = "all"
)

set.seed(1234)
svm_model <- train(
  V11 ~ .,
  data = train_data,
  method = "svmLinear",
  preProcess = c("center", "scale"),
  tuneGrid = expand.grid(
    C = c(0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000) 
  ),
  trControl = ctrlspecs
)

print(svm_model)

plot(svm_model, 
     xlab = "C Values",
     scales = list(x = list(log = 10))) 

print(svm_model$bestTune)

svm_predictions <- predict(svm_model, newdata = test_data)
svm_accuracy <- mean(svm_predictions == test_data$V11)
cat("SVM Test accuracy =", svm_accuracy)

## Question 3.1.b

set.seed(1234)

index_b <- createDataPartition(data$V11, p=0.8, list=FALSE)
test_data_b <- data[-index_b, ]   
temp_data_b <- data[index_b, ]

index2 <- createDataPartition(temp_data_b$V11, p=0.75, list=FALSE)
train_data_b <- temp_data_b[index2, ] 
validation_data_b <- temp_data_b[-index2, ]

k_values <- c(1, 3, 5, 7, 9, 11, 15, 17, 31, 51, 77)
validation_accuracies <- numeric(11)

for(i in 1:11) {
  knn_model <- kknn(
    V11 ~ ., 
    train_data_b,          
    validation_data_b,     
    k = k_values[i], 
    distance = 2, 
    kernel = "optimal", 
    scale = TRUE
  )
  
  predictions <- fitted(knn_model)
  validation_accuracies[i] <- mean(predictions == validation_data_b$V11)
}

best_k <- k_values[which.max(validation_accuracies)]
cat("Best K after validation =", best_k)

final_model <- kknn(
  V11 ~ ., 
  train_data_b, 
  test_data_b,  
  k = best_k,
  distance = 2, 
  kernel = "optimal", 
  scale = TRUE
)

test_accuracy_b <- mean(fitted(final_model) == test_data_b$V11)
cat("Test accuracy = ", test_accuracy_b)

## Plot
plot(k_values, validation_accuracies, 
     type = "b", 
     pch = 16,   
     lwd = 1,     
     xlab = "K Value", 
     ylab = "Validation Accuracy",
     main = "K-NN Accuracy (Train-Val-Test Split)")

text(best_k, max(validation_accuracies), 
     paste0("best k = ", best_k), 
     pos = 2)

## Splitting data differently (more training data)

set.seed(1234)
index_b <- createDataPartition(data$V11, p=0.8, list=FALSE)
test_data_b <- data[-index_b, ]
temp_data_b <- data[index_b, ]

index2 <- createDataPartition(temp_data_b$V11, p=0.875, list=FALSE)
train_data_b <- temp_data_b[index2, ]      
validation_data_b <- temp_data_b[-index2, ] 

k_values <- c(1, 3, 5, 7, 9, 11, 15, 17, 31, 51, 77)
validation_accuracies <- numeric(11)

for(i in 1:11) {
  knn_model <- kknn(
    V11 ~ ., 
    train_data_b,          
    validation_data_b,     
    k = k_values[i], 
    distance = 2, 
    kernel = "optimal", 
    scale = TRUE
  )
  
  predictions <- fitted(knn_model)
  validation_accuracies[i] <- mean(predictions == validation_data_b$V11)
}

best_k <- k_values[which.max(validation_accuracies)]
cat("Best K after validation =", best_k)

final_model <- kknn(
  V11 ~ ., 
  train_data_b, 
  test_data_b,  
  k = best_k,
  distance = 2, 
  kernel = "optimal", 
  scale = TRUE
)

test_accuracy_b <- mean(fitted(final_model) == test_data_b$V11)
cat("Test accuracy = ", test_accuracy_b)

## Plot
plot(k_values, validation_accuracies, 
     type = "b", 
     pch = 16,   
     lwd = 1,     
     xlab = "K Value", 
     ylab = "Validation Accuracy",
     main = "K-NN Accuracy (Train-Val-Test Split)")

axis(1, at = k_values, labels = k_values)

## Train, Validate and Test on SVM

library(kernlab)

set.seed(1234)
index_b <- createDataPartition(data$V11, p=0.8, list=FALSE)
test_data_b <- data[-index_b, ]   
temp_data_b <- data[index_b, ]

index2 <- createDataPartition(temp_data_b$V11, p=0.75, list=FALSE)
train_data_b <- temp_data_b[index2, ] 
validation_data_b <- temp_data_b[-index2, ]

c_values <- c(0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000)
validation_accuracies_svm <- numeric(9)

for(i in 1:9) {
  svm_model <- ksvm(
    V11 ~ ., 
    data = train_data_b,
    type = "C-svc",         
    kernel = "vanilladot",   
    C = c_values[i],
    scaled = TRUE       
  )
  
  predictions <- predict(svm_model, validation_data_b)
  validation_accuracies_svm[i] <- mean(predictions == validation_data_b$V11)
}

best_c <- c_values[which.max(validation_accuracies_svm)]
cat("Best C after validation =", best_c)

final_svm_model <- ksvm(
  V11 ~ ., 
  data = train_data_b,
  type = "C-svc",
  kernel = "vanilladot",
  C = best_c,
  scaled = TRUE
)

svm_predictions <- predict(final_svm_model, test_data_b)
test_accuracy_svm <- mean(svm_predictions == test_data_b$V11)
cat("SVM Test accuracy =", test_accuracy_svm)

plot(c_values, validation_accuracies_svm, 
     type = "b", 
     pch = 16,   
     lwd = 1,
     log = "x",
     xlab = "C Value", 
     ylab = "Validation Accuracy",
     main = "SVM - Train, Validate and Test")

## Question 4.2

library(datasets)
data(iris)
summary(iris)
View(iris)

target <- iris[, 5]
class(target)
levels(target)
#print(target)

predictors <- iris[, 1:4]
print(predictors)

standardized_predictors = scale(predictors)
#print(standardized_predictors)

set.seed(1234)
within_cluster_sum_squares <- numeric(15)

for (k in 1:15) {
  km <- kmeans(
    standardized_predictors, 
    centers = k, 
    nstart = 25
  )
  
  within_cluster_sum_squares[k] <- km$tot.withinss
}

## Plot
plot(1:15, 
     within_cluster_sum_squares, 
     type = "o", 
     pch = 15,
     xlab = "Number of Clusters K",
     ylab = "Within Cluster Sum of Squares"
)

set.seed(1234)
kmeans_model <- kmeans(
  standardized_predictors, 
  centers = 3, 
  nstart = 25
)

cluster_labels <- c("setosa", "versicolor", "virginica")
predicted <- factor(kmeans_model$cluster, 
                    levels = c(1, 2, 3), 
                    labels = cluster_labels)

table(
  Predicted = predicted, 
  Actual = target
)

########## Choosing the best predictors

#install.packages("GGally")
library(GGally)

ggpairs(iris, 
        columns = 1:4, 
        aes(color = Species),
        upper = list(continuous = "points"),
        lower = list(continuous = "points"),
        diag = list(continuous = "barDiag")
        ) + ggtitle("Pairwise Comparison")

target_class <- iris[, 5]
print(target)

best_predictors <- iris[, 3:4]
print(best_predictors)

standardized_best_predictors = scale(best_predictors)
print(standardized_best_predictors)

set.seed(1234)
within_cluster_sum_squares_2 <- numeric(15)

for (k in 1:15) {
  km <- kmeans(
    standardized_best_predictors, 
    centers = k, 
    nstart = 25
  )
  
  within_cluster_sum_squares_2[k] <- km$tot.withinss
}

## Plot
plot(1:15, 
     within_cluster_sum_squares_2, 
     type = "o", 
     pch = 15,
     xlab = "Number of Clusters K",
     ylab = "Within Cluster Sum of Squares"
)

set.seed(1234)
kmeans_best_model <- kmeans(
  standardized_best_predictors, 
  centers = 3, 
  nstart = 25
)

cluster_labels <- c("versicolor", "virginica", "setosa")
predicted <- factor(kmeans_best_model$cluster, 
                    levels = c(1, 2, 3), 
                    labels = cluster_labels)

table(kmeans_best_model$cluster, target_class)

table(
  Predicted = predicted, 
  Actual = target_class
)













