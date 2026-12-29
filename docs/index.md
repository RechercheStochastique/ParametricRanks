# AltRanks.jl Documentation

![Using ranks on 2 factors experiments](/mnt/D/Denys/git/ParametricRanks/docs/build/images/likelihoodlambdabyU.png)

The main document supporting this package is [here](/mnt/D/Denys/git/ParametricRanks/docs/build/AltRanks.pdf). All notation in the code strickly mimics the notation of the article. It provides an alternative statistical method to ANOVA to analyse IxJ factorial experiments.

In addition of the well known Wilcoxon-Mann-Whitney distribution, we introduce a new finite discrete statistical distribution called "shifted Wilcoxon distribution". This distribution is used to produce a maximum likelihood ratio test of hypothesis for two-factors experiments.

```@contents
```

## Functions

```@docs
uniMW
uniSMW
lambda
eta
graphique!
multiMW
multiSMW
multiMWpdf
multiMWrecur
estimate
approxestimate
allestimate
lambdaexpected
ANORA2x2
twosideduniMW
simulranks
```

## Index

```@index
```