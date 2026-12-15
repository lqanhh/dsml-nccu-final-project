# 02_real_data_check.R
# Check on real data only: compare logistic regression and KNN on all data vs. real (non-SMOTE) rows only.
# Real survey answers are whole numbers; SMOTE rows have decimals.
# Run from the project folder: source("R/02_real_data_check.R")

set.seed(2026)
suppressMessages(library(class))
raw <- read.csv("data/raw/ObesityDataSet_raw_and_data_sinthetic.csv")
raw <- raw[!duplicated(raw),]
isint <- function(x) abs(x - round(x)) < 1e-9
raw$real <- with(raw, isint(FCVC) & isint(NCP) & isint(CH2O) & isint(FAF) & isint(TUE) & isint(Age))
for (v in c("FCVC","NCP","CH2O","FAF","TUE")) raw[[v]] <- round(raw[[v]])
raw$CALC[raw$CALC=="Always"] <- "Frequently"
raw$MTRANS[raw$MTRANS %in% c("Bike","Motorbike")] <- "Bike_Motorbike"
raw$obese <- as.integer(raw$NObeyesdad %in% c("Obesity_Type_I","Obesity_Type_II","Obesity_Type_III"))
f <- obese ~ Gender + Age + family_history_with_overweight + FAVC + FCVC + NCP + CAEC + CH2O + SCC + FAF + TUE + CALC + MTRANS + SMOKE
# AUC = area under the ROC curve:
# try every threshold, compute TPR and FPR, then add up the area with trapezoids
auc <- function(p, y) {
  th  <- sort(unique(p), decreasing = TRUE)
  tpr <- c(0, sapply(th, function(t) mean(p[y == 1] >= t)))   # true positive rate
  fpr <- c(0, sapply(th, function(t) mean(p[y == 0] >= t)))   # false positive rate
  sum(diff(fpr) * (head(tpr, -1) + tail(tpr, -1)) / 2)
}
run <- function(d, reps=50) {
  X <- model.matrix(f, d)[,-1]; y <- d$obese
  res <- replicate(reps, {
    tr <- sample(nrow(d), round(.7*nrow(d))); te <- setdiff(seq_len(nrow(d)), tr)
    if (length(unique(y[tr]))<2) return(rep(NA,6))
    m <- suppressWarnings(glm(y[tr] ~ X[tr,], family=binomial))
    p <- plogis(cbind(1, X[te,]) %*% ifelse(is.na(coef(m)),0,coef(m)))
    mu <- colMeans(X[tr,]); s <- apply(X[tr,],2,sd); s[s==0] <- 1
    Z <- scale(X, mu, s)
    k1 <- as.integer(as.character(knn(Z[tr,], Z[te,], y[tr], k=1)))
    k5 <- knn(Z[tr,], Z[te,], y[tr], k=5, prob=TRUE)
    p5 <- ifelse(k5=="1", attr(k5,"prob"), 1-attr(k5,"prob"))
    c(lr_err=mean((p>.5)!=y[te]), knn1_err=mean(k1!=y[te]), knn5_err=mean((p5>.5)!=y[te]),
      lr_auc=auc(p,y[te]), knn1_auc=auc(k1,y[te]), knn5_auc=auc(p5,y[te]))
  })
  round(rowMeans(res, na.rm=TRUE),3)
}
cat("ALL data (n=",nrow(raw),", obese share", round(mean(raw$obese),2),")\n"); print(run(raw))
r <- raw[raw$real,]
cat("REAL-only (n=",nrow(r),", obese share", round(mean(r$obese),2),")\n"); print(run(r))
# twin check on full data, one split
X <- scale(model.matrix(f, raw)[,-1]); tr <- sample(nrow(raw), round(.7*nrow(raw))); te <- setdiff(seq_len(nrow(raw)),tr)
nn <- sapply(te, function(i) min(sqrt(colSums((t(X[tr,]) - X[i,])^2))))
med <- median(dist(X[sample(nrow(X),400),]))
cat("Test points whose nearest training neighbour is closer than 10% of a typical distance:", round(mean(nn < .1*med),3), "\n")
cat("  among synthetic test rows:", round(mean(nn[!raw$real[te]] < .1*med),3), " among real test rows:", round(mean(nn[raw$real[te]] < .1*med),3), "\n")
