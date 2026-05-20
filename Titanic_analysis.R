library(caret)
library(rpart)
library(randomForest)
library(e1071)
library(nnet)
library(dplyr)
library(fastDummies)
library(vip)
library(pROC)

# Questão: Quais os parâmetros mais importantes na determinação da sobrevivência do passageiro?
# Dataset: https://www.kaggle.com/competitions/titanic/data
# Coloca train.csv e test.csv na mesma pasta que este script

Dados_O <- read.csv('train.csv',
                    sep = ",",
                    quote = "\"",
                    dec = ".",
                    header = TRUE)
summary(Dados_O)

# Eliminação das variáveis de identificação: PassengerId // Name // Ticket

na_counts <- sapply(Dados_O, function(x) sum(is.na(x)))
print(na_counts)
# Só temos NA no Age (177)

empty_string_counts <- sapply(Dados_O, function(x) sum(x == ""))
print(empty_string_counts)
# Cabin tem 687/891 entries "" -> eliminar coluna, sem informação suficiente para o modelo
# Embarked tem 2/891 entries "" -> transformar pela moda

#############################Limpeza e Transformação de Dados###############################

###PassengerId###
Dados_O$PassengerId <- NULL

###Survived###
Dados_O$Survived <- as.factor(Dados_O$Survived)
summary(Dados_O$Survived)

###Pclass###
Dados_O$Pclass <- as.factor(Dados_O$Pclass)
summary(Dados_O$Pclass)

###Name###
Dados_O$Name <- NULL

###Sex###
Dados_O$Sex <- ifelse(Dados_O$Sex == "male", 0, 1)
Dados_O$Sex <- factor(Dados_O$Sex, levels = c(0, 1), labels = c("male", "female"))

###Age###
Dados_O <- Dados_O %>%
  mutate(Age_Group = case_when(
    Age >= 0  & Age <= 18 ~ "0-18",
    Age >= 18 & Age <= 25 ~ "18-25",
    Age >= 26 & Age <= 35 ~ "26-35",
    Age >= 36 & Age <= 45 ~ "36-45",
    Age >= 46 & Age <= 55 ~ "46-55",
    Age >= 56 & Age <= 65 ~ "56-65",
    Age > 65               ~ "65+"
  ))

Dados_O <- Dados_O %>%
  mutate(
    Age_Group = case_when(
      Age_Group == "0-18"  ~ 1,
      Age_Group == "18-25" ~ 2,
      Age_Group == "26-35" ~ 3,
      Age_Group == "36-45" ~ 4,
      Age_Group == "46-55" ~ 5,
      Age_Group == "56-65" ~ 6,
      Age_Group == "65+"   ~ 7
    )
  )

Dados_O$Age_Group <- as.numeric(factor(Dados_O$Age_Group, levels = c("1", "2", "3", "4", "5", "6")))
Dados_O$Age <- NULL

find_mode <- function(x) {
  uniq_x <- unique(x)
  uniq_x[which.max(tabulate(match(x, uniq_x)))]
}
replace_na_with_mode <- function(x, mode_value) {
  if (!is.vector(x)) stop("Input must be a vector.")
  x[is.na(x)] <- mode_value
  return(x)
}

Age_Group_mode <- find_mode(Dados_O$Age_Group)
Dados_O$Age_Group <- replace_na_with_mode(Dados_O$Age_Group, Age_Group_mode)

###SibSp###
summary(Dados_O$SibSp)

###Parch###
summary(Dados_O$Parch)

###Ticket###
Dados_O$Ticket <- NULL

###Fare###
Dados_O$Fare <- round(Dados_O$Fare, 2)

###Cabin###
Dados_O$Cabin <- NULL

###Embarked###
Embarked_mode <- find_mode(Dados_O$Embarked)
Dados_O$Embarked <- ifelse(Dados_O$Embarked == "", Embarked_mode, Dados_O$Embarked)
Dados_O$Embarked <- as.factor(Dados_O$Embarked)
Dados_O <- dummy_cols(Dados_O, select_columns = "Embarked", remove_first_dummy = TRUE)
Dados_O$Embarked <- NULL

#################DIVISÃO DO DATASET#####################

set.seed(100)
index_1 <- createDataPartition(Dados_O$Survived, p = 0.67, list = FALSE)
train_1  <- Dados_O[index_1, ]
test_1   <- Dados_O[-index_1, ]

#########################MODELAÇÃO######################

###Random Forest###
model_rf <- randomForest(Survived ~ ., data = train_1, ntree = 100)
predicted_classes_rf      <- predict(model_rf, newdata = test_1)
predicted_probs_rf        <- predict(model_rf, newdata = test_1, type = "prob")
predicted_probs_rf_positive <- predicted_probs_rf[, "1"]

conf_matrix_rf <- confusionMatrix(predicted_classes_rf, factor(test_1$Survived))
print(conf_matrix_rf)

roc_curve_rf  <- roc(test_1$Survived, predicted_probs_rf_positive)
auc_value_rf  <- auc(roc_curve_rf)
accuracy_rf   <- conf_matrix_rf$overall["Accuracy"]
sensitivity_rf <- conf_matrix_rf$byClass["Sensitivity"]
specificity_rf <- conf_matrix_rf$byClass["Specificity"]

rf_results_table <- data.frame(
  Metric = c("Accuracy", "Sensitivity", "Specificity", "AUC"),
  Value  = c(accuracy_rf, sensitivity_rf, specificity_rf, auc_value_rf)
)
row.names(rf_results_table) <- NULL
print(rf_results_table)
varImp(model_rf)

write.csv(rf_results_table, file = "rf_results_table.csv", row.names = FALSE)
