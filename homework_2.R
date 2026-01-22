### Homework 2

# Question 3.1.a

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

# Question 3.1.b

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

###### Another SPLIT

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

validation_accuracies
plot(k_values, validation_accuracies, 
     type = "b", 
     pch = 16,   
     lwd = 1,     
     xlab = "K Value", 
     ylab = "Validation Accuracy",
     main = "K-NN Accuracy (Train-Val-Test Split)")

axis(1, at = k_values, labels = k_values)


