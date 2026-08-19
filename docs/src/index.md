# AltRanks.jl Documentation

![Using ranks on 2 factors experiments](\Users\denys\Documents\Git\ParametricRanks\docs\build\images\likelihoodlambdabyU.png)

The main document supporting this package is [here](\Users\denys\Documents\Git\ParametricRanks\docs\build\AltRanks.pdf). All notation in the code strickly mimics the notation of the article. It provides an alternative statistical method to ANOVA to analyse IxJ factorial experiments.

In addition of the well known Wilcoxon-Mann-Whitney distribution, we introduce a new finite discrete statistical distribution called "shifted Wilcoxon distribution". This distribution is used to produce a maximum likelihood ratio test of hypothesis for two-factors experiments.

```@contents
```

## Functions

```@docs
wilcoxon
shiftedwilcoxon
lambda
eta
likelihoodestimate
ranktest2x2
twosidedwilcoxon
simulranks
```

## Index

```@index
```