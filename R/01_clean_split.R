# =============================================================
# 01_clean_split.R
# Final project: Obesity levels & eating habits (UCI #544)
# Purpose: clean the raw data, create outcomes, and make ONE
#          shared 70/30 train/test split for the whole team.
#
# How to run: open finalproject.Rproj, then click "Source" (not line-by-line Run).
# Input:  data/raw/ObesityDataSet_raw_and_data_sinthetic.csv
# Output: data/clean/obesity_clean.rds and .csv
# Only base R is used, so no packages need to be installed.
# =============================================================

set.seed(2026)   # team-wide seed: DO NOT change

# ---------- 1. Read raw data ----------
# Paths are relative to the project folder (open finalproject.Rproj first),
# so the script works on every teammate's computer.
raw_file <- "data/raw/ObesityDataSet_raw_and_data_sinthetic.csv"
if (!file.exists(raw_file)) {
  stop("Raw CSV not found. Put it in data/raw/ inside the project, ",
       "and make sure you opened finalproject.Rproj. Current folder: ", getwd())
}
raw <- read.csv(raw_file, stringsAsFactors = FALSE)
out_dir <- "data/clean"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cat("\n=== 1. Raw data ===\n")
cat("Rows:", nrow(raw), " Columns:", ncol(raw), "\n")
expected <- c("Gender","Age","Height","Weight","family_history_with_overweight",
              "FAVC","FCVC","NCP","CAEC","SMOKE","CH2O","SCC","FAF","TUE",
              "CALC","MTRANS","NObeyesdad")
missing_cols <- setdiff(expected, names(raw))
if (length(missing_cols) > 0) {
  stop("These columns are missing (wrong file?): ",
       paste(missing_cols, collapse = ", "))
}
cat("Missing values per column:\n"); print(colSums(is.na(raw)))

# ---------- 2. Duplicates ----------
n_dup <- sum(duplicated(raw))
cat("\n=== 2. Exact duplicate rows:", n_dup, "-> removed ===\n")
df <- raw[!duplicated(raw), ]

# ---------- 3. Rename to readable names ----------
df <- data.frame(
  gender          = df$Gender,
  age             = df$Age,
  height_m        = df$Height,
  weight_kg       = df$Weight,
  family_history  = df$family_history_with_overweight,
  high_cal_food   = df$FAVC,    # frequently eats high-calorie food (yes/no)
  veg_freq        = df$FCVC,    # vegetables in meals: 1 never, 2 sometimes, 3 always
  main_meals      = df$NCP,     # main meals per day: 1 to 4
  snacking        = df$CAEC,    # eats between meals: no/Sometimes/Frequently/Always
  smoke           = df$SMOKE,
  water           = df$CH2O,    # daily water: 1 <1L, 2 1-2L, 3 >2L
  calorie_monitor = df$SCC,     # monitors calories (yes/no)
  phys_activity   = df$FAF,     # days/week of activity: 0 none ... 3 4-5 days
  screen_time     = df$TUE,     # daily device use: 0 0-2h, 1 3-5h, 2 >5h
  alcohol         = df$CALC,    # no/Sometimes/Frequently/Always
  transport       = df$MTRANS,
  obesity_level   = df$NObeyesdad,
  stringsAsFactors = FALSE
)

# ---------- 4. Fix SMOTE-generated decimals ----------
# These were multiple-choice answers, but synthetic rows have decimals
# (e.g. veg_freq = 2.45). Round them back to the answer categories.
ord_vars <- c("veg_freq","main_meals","water","phys_activity","screen_time")
cat("\n=== 4. Share of non-integer values (synthetic rows) before rounding ===\n")
print(round(sapply(df[ord_vars], function(x) mean(x != round(x))), 3))
df[ord_vars] <- lapply(df[ord_vars], round)
df$age <- round(df$age)

# ---------- 5. Factors with sensible order ----------
freq_lv <- c("no","Sometimes","Frequently","Always")
df$snacking <- factor(df$snacking, levels = freq_lv)
# Alcohol "Always" has (almost) no observations -> merge into "Frequently"
cat("\n=== 5. Alcohol before merging ===\n"); print(table(df$alcohol))
df$alcohol[df$alcohol == "Always"] <- "Frequently"
df$alcohol <- factor(df$alcohol, levels = c("no","Sometimes","Frequently"))

yn <- c("family_history","high_cal_food","smoke","calorie_monitor")
df[yn] <- lapply(df[yn], factor, levels = c("no","yes"))
df$gender <- factor(df$gender, levels = c("Female","Male"))

cat("\nTransport before merging:\n"); print(table(df$transport))
# Bike and Motorbike are tiny groups -> merge into "Bike_Motorbike"
df$transport[df$transport %in% c("Bike","Motorbike")] <- "Bike_Motorbike"
df$transport <- factor(df$transport,
  levels = c("Public_Transportation","Automobile","Walking","Bike_Motorbike"))

lvl <- c("Insufficient_Weight","Normal_Weight","Overweight_Level_I",
         "Overweight_Level_II","Obesity_Type_I","Obesity_Type_II","Obesity_Type_III")
df$obesity_level <- factor(df$obesity_level, levels = lvl)

# ---------- 6. Outcomes ----------
df$bmi   <- df$weight_kg / df$height_m^2                          # regression Y
df$obese <- factor(ifelse(df$obesity_level %in% lvl[5:7], "yes", "no"),
                   levels = c("no","yes"))                         # classification Y

# ---------- 7. Sanity checks ----------
cat("\n=== 7a. BMI range within each obesity level (should not overlap much) ===\n")
print(aggregate(bmi ~ obesity_level, data = df,
                FUN = function(x) round(c(min = min(x), median = median(x), max = max(x)), 1)))
cat("\n=== 7b. Obese vs not ===\n"); print(table(df$obese))
cat("\n=== 7c. Gender by obesity level (check for odd patterns) ===\n")
print(table(df$obesity_level, df$gender))
if (any(is.na(df))) {
  cat("\nWARNING: NA created during cleaning in:\n")
  print(colSums(is.na(df))[colSums(is.na(df)) > 0])
}

# ---------- 8. Train/test split (70/30, stratified by obese) ----------
idx_yes <- which(df$obese == "yes"); idx_no <- which(df$obese == "no")
train_idx <- c(sample(idx_yes, round(0.7 * length(idx_yes))),
               sample(idx_no,  round(0.7 * length(idx_no))))
df$set <- ifelse(seq_len(nrow(df)) %in% train_idx, "train", "test")
cat("\n=== 8. Split ===\n"); print(table(df$set, df$obese))

# ---------- 9. Save ----------
# .rds keeps factor levels (use this in R); .csv is for viewing / Excel
saveRDS(df, file.path(out_dir, "obesity_clean.rds"))
write.csv(df, file.path(out_dir, "obesity_clean.csv"), row.names = FALSE)
cat("\nSaved to:", out_dir, "\n")
cat("Teammates load it with:  df <- readRDS('data/clean/obesity_clean.rds')\n",
    "                         train <- subset(df, set == 'train')\n",
    "                         test  <- subset(df, set == 'test')\n")
cat("REMINDER: do NOT use height_m, weight_kg, bmi or obesity_level as predictors.\n")
