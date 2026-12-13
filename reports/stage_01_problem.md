# Stage 1 - Problem statement and motivation

Status: complete. Target substance deliberately remains open until Stage 3 EDA.

## Research question

How well can demographic characteristics and personality traits distinguish
respondents who report using one specified substance in the past year from those
who do not, within the Drug Consumption survey collected online in 2011-2012?
This is supervised binary classification of reported past-year use. User = 1 for
CL3, CL4, CL5 and CL6; Non-user = 0 for CL0, CL1 and CL2. The target is neither
future behaviour nor a clinical diagnosis. Semeron is a fictitious control and
cannot be the target. Stage 3 will record the selected real substance and why.

## Inputs and unit of analysis

One observation is one respondent in the released survey. The twelve original
inputs are Age, Gender, Education, Country, Ethnicity, Nscore, Escore, Oscore,
Ascore, Cscore, Impulsivity and SS. Impulsivity is the Figshare name for UCI's
Impulsive. ID and every substance-response column are excluded from predictors:
an identifier is not an explanatory attribute, and using other drug responses
would answer a different research question.

## Motivation and possible use

An out-of-sample estimate of classification quality can establish whether these
existing questionnaire attributes contain useful information about reported use.
It can support exploratory survey research, compare the information in individual
attributes, and inform which measurements deserve attention in a later study.
A simple baseline is needed to show whether any fitted model adds information
beyond class prevalence. This project will not claim savings or behaviour change
that it has not measured.

## Scope and limits

The sample was recruited online and is not a probability sample of a population.
Self-report, recruitment, geography, demographic imbalance and the survey's age
limit generalisation. Classification can estimate associations within similar
survey respondents; it cannot establish causation, addiction, individual clinical
suitability, or safe high-stakes decisions. False users and false non-users both
misrepresent survey responses. Stage 5 will fix a metric and validation protocol
after the target's observed class balance is known, before classifier comparisons.

## Completion evidence

The task, inputs, intended research value and interpretation limits are stated.
No substance, exclusion, encoding, metric or model has been silently selected.
Sources: AGENTS.md; configs/experiment.yaml; data/README.md. Dataset citation:
Fehrman, Egan and Mirkes (2019),
https://doi.org/10.25392/leicester.data.c.4337687.v1 (CC BY 4.0).
