# Coke classification speaker notes

Main talk **15:00** across slides 1–26. Five of those slides are title-only section landmarks: Data, Models, Quality metrics, Experiments and results, Conclusions. The project goal is a normal slide, not a landmark. Slides 27–43 are for five minutes of Q&A.

## Slide 1. Past-year cocaine use

**0:00–0:20**

This is a classification study of one survey column, cocaine. We ask whether demographics and psychological scores can separate people who reported use in the last year from people who did not.

## Slide 2. Project goal

**0:20–1:15**

The outcome is the source column Coke. A User reported use in the last 12 months, codes CL3 through CL6. A Non-user did not, codes CL0 through CL2. The inputs are five demographic attributes and seven psychological scores. The use of the result is to decide which associations are worth measuring again in a new survey. The label is what the respondent reported. It is not a diagnosis and it does not identify a cause.

## Slide 3. Data

**1:15–1:23**

First, the sample itself.

## Slide 4. Survey and yearly labels

**1:23–2:08**

There are 1,885 respondents from an online survey in 2011 and 2012. Coke records how recently cocaine use was reported, and the released rows have no missing values. The yearly split gives 417 Users, 22.12 percent, and 1,468 Non-users. That imbalance is the main fact about the label.

## Slide 5. Twelve predictors

**2:08–2:48**

On the left are age, gender, education, country and ethnicity. On the right are neuroticism, extraversion, openness, agreeableness, conscientiousness, impulsivity and sensation seeking. The record ID and the answers about other drugs are not inputs. Semeron is a fictitious drug used as a quality check.

## Slide 6. Reported use by age

**2:48–3:28**

The youngest group, 18 to 24, has 643 people and a User rate of 35.1 percent. The rate steps down in the older groups. The bars are Wilson intervals. The oldest group is small, which is why its interval is wide.

## Slide 7. Reported use by country

**3:28–4:03**

The UK is the largest country group, 1,044 people, with a User rate of 12.6 percent. The USA group has 557 people and a rate of 35.4 percent. Several other countries are much smaller. These are sample rates, not national prevalence.

## Slide 8. Associations beside age and country

**4:03–4:38**

Among men in the sample, 28.7 percent reported use, compared with 15.5 percent among women. Sensation seeking has the largest rank difference, plus 0.423, so Users tend to rank higher. Impulsivity goes the same way. Conscientiousness goes the other way. The groups still overlap, so a visible association is not yet a prediction.

## Slide 9. Limits of this sample

**4:38–5:13**

The survey was collected online in 2011 and 2012. Users are about one respondent in five. Age 65+ has 18 people and no Users. Eight people endorsed Semeron, and the primary analysis keeps them. There are no missing values and no duplicate IDs.

## Slide 10. Models

**5:13–5:21**

Next, the four families, and then how they are trained.

## Slide 11. Majority baseline

**5:21–5:53**

The baseline always says Non-user. It does not use the 12 inputs. It finds no Users and labels every Non-user correctly. Ordinary accuracy is about 78 percent. The other models have to beat this rule on balanced accuracy, which we will define in a moment.

## Slide 12. L2 logistic regression

**5:53–6:28**

Logistic regression adds a weight for each encoded input and turns the sum into a probability. An L2 penalty keeps the weights from becoming large. The inner search tries alpha 100, 10, 1 and 0.1. The model does not build interactions by itself. At the default cut, probability 0.5 or higher means User.

## Slide 13. RBF support vector classifier

**6:28–7:03**

The support vector classifier uses a radial kernel, so the boundary can curve. The search covers C of 0.1, 1 and 10, and gamma of scale, 0.03 and 0.1. Its output is a decision score, not a probability. The default cut is a score of zero.

## Slide 14. Random forest

**7:03–7:38**

The forest uses 200 trees and a vote. Trees can combine inputs. The search covers depth 4 or no depth limit, leaf size 2 or 10, and using half or all of the features at each split. The default cut is a vote share of 0.5.

## Slide 15. Training and held-out folds

**7:38–8:33**

Age and education keep their order. Country, gender and ethnicity become indicators. The seven scores are scaled using only the training rows of that fit. We use five stratified outer folds with seed 42: 1,508 people to train and 377 held out. Inside training, three stratified folds with seed 43 choose the settings by balanced accuracy. Every respondent is held out once. The same split is used for every family.

## Slide 16. Quality metrics

**8:33–8:41**

The comparison uses one metric.

## Slide 17. Balanced accuracy

**8:41–9:26**

Balanced accuracy averages User recall and Non-user recall. User recall is the share of reported Users that the model finds. Non-user recall is the share of Non-users it leaves as Non-users. Predicting Non-user for everyone is right about 78 percent of the time and scores 0.50 on this metric. Mean balanced accuracy later in the talk is the average of the five outer folds.

## Slide 18. Experiments and results

**9:26–9:34**

All of the following comparisons use those same held-out respondents, except the country holdout, which is a separate split.

## Slide 19. Four families at the default cut

**9:34–10:24**

The majority baseline is 0.5000. Logistic regression is 0.5867 and the forest is 0.5891. The default-cut SVC is the highest of these four, at 0.6103. Its User recall is 0.3357 and its Non-user recall is 0.8849. The numbers in parentheses are the standard deviation of the five outer scores.

## Slide 20. Held-out logistic probabilities

**10:24–11:04**

These are held-out probabilities from the saved default-cut logistic fits. The dashed line is 0.5. Most probabilities, including most Users, sit to the left of it. The teal lines, from 0.173 to 0.226, are cuts chosen on training scores only.

## Slide 21. Two training-only decision rules

**11:04–11:44**

One rule keeps the saved model and moves the cut using inner held-out scores from the outer training fold. The other refits the same grid with balanced class weights and keeps the default cut. Neither rule looks at the outer-test labels.

## Slide 22. Selected decision-rule comparisons

**11:44–12:34**

The table keeps the majority baseline, the default-cut SVC at 0.6103, the balanced-weight SVC at 0.7068, and balanced-weight logistic at 0.7048. The paired interval between those last two includes zero. The logistic train-chosen cut, 0.7042, is in the appendix with the rest of the rules.

## Slide 23. RBF SVC confusion counts

**12:34–13:19**

The left panel is the default cut: 277 missed Users and 169 Non-users flagged as Users. The right panel is the same family with balanced weights: 96 missed Users and 523 false Users. User recall moves from 33.6 percent to 77.0 percent.

## Slide 24. UK and USA holdouts

**13:19–13:59**

Training in the UK and testing in the USA, then the reverse, is not the five-fold average. Country is left out. Default-cut SVC scores 0.5466 and 0.5695. Balanced weights, tuned in the source country, score 0.5939 and 0.6749. Both stay below the pooled 0.7068.

## Slide 25. Conclusions

**13:59–14:07**

This is the answer to the question on the goal slide.

## Slide 26. Findings and scope

**14:07–15:00**

The 12 inputs are associated with reported past-year use in this survey. At the default cut, the SVC reaches mean balanced accuracy 0.6103 and finds about a third of Users. Balanced class weights raise that to 0.7068 and find 77 percent of Users, while only 38 percent of the people it flags reported use. Scores on the UK and USA holdouts are lower than the pooled result. The fits can guide a later survey. They are not a screen. Thank you.

## Q&A appendix

| Slide | Topic | Talking point |
| --- | --- | --- |
| 27 | Decision rules for logistic regression and the baseline | Train-chosen logistic cut 0.7042. Balanced-weight logistic 0.7048. |
| 28 | Decision rules for RBF SVC | Moving only the SVC cut reaches 0.6528. Balanced weights reach 0.7068. |
| 29 | Decision rules for random forest | The four forest rules. The paired comparisons are in the report. |
| 30 | One original attribute at a time | Sensation seeking alone reached 0.5358 mean BA. |
| 31 | Input groups in logistic regression | Demographics 0.5273, psychological scores 0.5409, all 12 inputs 0.5867. |
| 32 | RBF SVC permutation importance | Default-cut SVC. Largest drops: Age, Country, Impulsivity. |
| 33 | PCA cutoffs | Kaiser, Broken Stick, and Condition Number with constant 10, Lecture 4–3 slide 36. |
| 34 | Fold-fitted PCA results | Dimension reduction does not raise the logistic control. |
| 35 | Learning curve for RBF SVC | Default-cut SVC from about 150 training rows to 1,508. |
| 36 | Learning curve for logistic regression | The outer tests stay fixed as the training sample grows. |
| 37 | Learning curve for random forest | Training scores stay above held-out scores. |
| 38 | Transfer with balanced weights | All three families. USA to UK SVC reaches 0.6749. |
| 39 | Transfer with a source-chosen cut | The cut uses source training scores only. |
| 40 | Geographic control with raw scores | Scaling is learned in the source country from raw psychological scores. |
| 41 | Semeron sensitivity | Dropping eight respondents changes the cohort and the folds. |
| 42 | Model settings searched | The grids named on the model slides. |
| 43 | Data and course sources | Fehrman, Egan and Mirkes (2019). The report has the full tables. |
