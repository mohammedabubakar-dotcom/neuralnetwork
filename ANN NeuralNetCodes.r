library(neuralnet)
library(boot)
library(plyr)
library(NeuralNetTools)
library(fastshap)
library(pdp)
library(scales)

#############################################
# 1. Missing values check
#############################################
apply(DataANN, 2, function(x) sum(is.na(x)))

#############################################
# 2. Train-test data split 
#############################################
set.seed(123)
index <- sample(1:nrow(DataANN), round(0.70 * nrow(DataANN)))

train1 <- DataANN[index, ]
test1  <- DataANN[-index, ]

#############################################
# 3. LINEAR MODEL (LM)
#############################################
lm.fit <- glm(AI.adoption ~ Relative.advantage + Compatibility + Complexity + Observability + Trialability + Transparency, data = train1)
summary(lm.fit)

# Predictions
lm.pred <- predict(lm.fit, test1)

# MSE (LM)
MSE.lm <- mean((lm.pred - test1$AI.adoption)^2)
RMSE.lm <- sqrt(MSE.lm)

print(paste("LM MSE =", MSE.lm))
print(paste("LM RMSE =", RMSE.lm))

#############################################
# 4. MIN-MAX scaling for ANN
#############################################
mins <- apply(DataANN, 2, min)
maxs <- apply(DataANN, 2, max)

scaled <- as.data.frame(scale(DataANN, center = mins, scale = maxs - mins))

train_ <- scaled[index, ]
test_  <- scaled[-index, ]

#############################################
# 5. NEURAL NETWORK (ANN)
#############################################
set.seed(450)

nn.fit <- neuralnet(AI.adoption ~ Relative.advantage + Compatibility + Complexity + Observability + Trialability +Transparency,
  data = train_,  hidden = c(6, 2, 2), linear.output = TRUE, err.fct = "sse",
  stepmax = 1e6,  rep = 10
)


plotnet (nn.fit)#basic wıthout weights
plot(nn.fit)# advabced wıth weights
nn.fit$result.matrix

dev.off() # just for control to reset graphics device

#This function allow us to see the relative importance of each var
olden(nn.fit)
#OR use garson when you have single layet
garson(nn.fit)

# to draw the chart 4 each variable
par(mfrow=c(2,2))
gwplot(nn.fit, selected.covariate= "Relative.advantage", selected.response = "AI.adoption",  min=-1, max=1)
gwplot(nn.fit, selected.covariate= "Compatibility", selected.response = "AI.adoption",  min=-1, max=1)
gwplot(nn.fit, selected.covariate= "Complexity", selected.response = "AI.adoption",  min=-1, max=1)
gwplot(nn.fit, selected.covariate= "Observability", selected.response = "AI.adoption",  min=-1, max=1)
gwplot(nn.fit, selected.covariate= "Trialability", selected.response = "AI.adoption",  min=-1, max=1)
gwplot(nn.fit, selected.covariate= "Transparency", selected.response = "AI.adoption",  min=-1, max=1)

# we do this to show the non-linear effect and fluctuations--
pdp::partial(nn.fit, pred.var = "Relative.advantage")
pdp_Relative.advantage <- partial( object = nn.fit, pred.var = "Relative.advantage", train = train_)
plot(pdp_Relative.advantage, main = "Partial Dependence: Relative.advantage → AI.adoption")

pdp::partial(nn.fit, pred.var = "Compatibility")
pdp_Relative.advantage <- partial( object = nn.fit, pred.var = "Compatibility", train = train_)
plot(pdp_Relative.advantage, main = "Partial Dependence: Compatibility → AI.adoption")

pdp::partial(nn.fit, pred.var = "Complexity")
pdp_Relative.advantage <- partial( object = nn.fit, pred.var = "Complexity", train = train_)
plot(pdp_Relative.advantage, main = "Partial Dependence: Complexity → AI.adoption")

pdp::partial(nn.fit, pred.var = "Observability")
pdp_Relative.advantage <- partial( object = nn.fit, pred.var = "Observability", train = train_)
plot(pdp_Relative.advantage, main = "Partial Dependence: Observability → AI.adoption")

pdp::partial(nn.fit, pred.var = "Trialability")
pdp_Relative.advantage <- partial( object = nn.fit, pred.var = "Trialability", train = train_)
plot(pdp_Relative.advantage, main = "Partial Dependence: Trialability → AI.adoption")

pdp::partial(nn.fit, pred.var = "Transparency")
pdp_Relative.advantage <- partial( object = nn.fit, pred.var = "Transparency", train = train_)
plot(pdp_Relative.advantage, main = "Partial Dependence: Transparency → AI.adoption")

#############################################
# 6. ANN PREDICTIONS
#############################################
columns <- c( "Relative.advantage", "Compatibility", "Complexity", "Observability", "Trialability", "Transparency")

nn.pred.scaled <- compute(nn.fit, test_[, columns])$net.result

####INVERSE SCALE (back to original units)#####
range_y <- maxs["AI.adoption"] - mins["AI.adoption"]
min_y <- mins["AI.adoption"]

nn.pred <- nn.pred.scaled * range_y + min_y

test.real <- test_$AI.adoption * range_y + min_y

#############################################
# 7. ANN err rate checking
#############################################
MSE.nn <- mean((nn.pred - test.real)^2)
RMSE.nn <- sqrt(MSE.nn)

print(paste("ANN MSE =", MSE.nn))
print(paste("ANN RMSE =", RMSE.nn))

#############################################
# 8. MODEL COMPARISON LM versuss ANN
#############################################
print(paste("LM vs ANN MSE:", MSE.lm, "vs", MSE.nn))
print(paste("LM vs ANN RMSE:", RMSE.lm, "vs", RMSE.nn))

#############################################
# 9. 10-FOLD CV FOR LM
#############################################
set.seed(450)
lm.fit <- glm(AI.adoption ~ Relative.advantage + Compatibility + Complexity + Observability + Trialability +Transparency, data = DataANN)

cv.lm <- cv.glm(DataANN, lm.fit, K = 10)
cv.lm$delta[1]

#############################################
# 10-FOLD CV FOR ANN 
#############################################
set.seed(450)
k <- 10
cv.train.error <- numeric(k)
cv.test.error <- numeric(k)

for(i in 1:k){

  index <- sample(1:nrow(DataANN),
                  round(0.70 * nrow(DataANN)))

  train.cv <- DataANN[index, ]
  test.cv  <- DataANN[-index, ]

  # scaling inside fold (önemli)
  mins.cv <- apply(train.cv, 2, min)
  maxs.cv <- apply(train.cv, 2, max)

  train.scaled <- as.data.frame(scale(train.cv,
                                      center = mins.cv,
                                      scale = maxs.cv - mins.cv))

  test.scaled <- as.data.frame(scale(test.cv,
                                     center = mins.cv,
                                     scale = maxs.cv - mins.cv))

#ANN model settıng- multiple hidden layer
  nn.cv <- neuralnet(AI.adoption ~ Relative.advantage+Compatibility+Complexity+Observability+Trialability+Transparency,
    data = train.scaled,
    hidden = c(6, 2, 2),
    linear.output = TRUE,
    stepmax = 1e6
  )
#ANN training MSE
 pred.train <- compute(nn.cv, train.scaled[, columns])$net.result
  pred.train.real <- pred.train * (maxs.cv["AI.adoption"] - mins.cv["AI.adoption"]) + mins.cv["AI.adoption"]

  train.actual.real <- train.cv$AI.adoption
  cv.train.error[i] <- mean((pred.train.real - train.actual.real)^2)

#ANN testing MSE
  pred.test <- compute(nn.cv, test.scaled[, columns])$net.result
  pred.test.real <- pred.test * (maxs.cv["AI.adoption"] - mins.cv["AI.adoption"]) + mins.cv["AI.adoption"]

  test.actual.real <- test.cv$AI.adoption
  cv.test.error[i] <- mean((pred.test.real - test.actual.real)^2)

print(paste("Fold", i, "Train MSE =", cv.train.error[i], "Test MSE =", cv.test.error[i]))
			  
}
results <- data.frame(
  Fold = 1:k,
  Train_MSE = cv.train.error,
  Test_MSE = cv.test.error
)
results
colMeans(results[, c("Train_MSE", "Test_MSE")])

