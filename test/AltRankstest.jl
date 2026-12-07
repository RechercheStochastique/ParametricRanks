using Test
using AltRanks
using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter, SpecialFunctions, PolyLog, DataFrames, Random, Statistics

n = 6
m = 7

mann = uniMW(n,m, true)
mann2 = uniMW(n,m,false)
@test typeof(mann) == uniMW
@test typeof(mann2) == uniMW
@test pdf(mann, 4) == 0.002913752913752914
@test pdf(mann, 4.5) == 0.0
@test cdf(mann, 5.5) == mann[0]+mann[1]+mann[2]+mann[3]+mann[4]+mann[5]
@test logpdf(mann, 4) == log(0.002913752913752914)
@test maximum(mann) == n*m
@test minimum(mann) == 0
@test insupport(mann, -0.6) == false
@test insupport(mann, 7.0) == true
@test abs(mann[0] - mann[maximum(mann)]) < 1.0e-15
@test mann[maximum(mann)+1] == 0.0
@test mean(mann) == n*m/2
@test var(mann) == n*m*(n + m)/12.0
@test mode(mann) == 21
@test skewness(mann) == 0.0
@test kurtosis(mann, true) == kurtosis(mann, false) - 3.0
@test quantile(mann, 0.05) == 9
@test quantile(mann, 0.10) == 12
@test quantile(mann, 0.25) == 16
@test quantile(mann, 0.5) == 21
@test quantile(mann, 0.5) == mean(mann)
@test quantile(mann, 0.5) == mode(mann)
@test quantile(mann, 0.75) == 26
@test quantile(mann, 0.90) == 30
@test quantile(mann, 0.95) == 33
@test entropy(mann, ℯ) == -3.3616198837159126
rng = Xoshiro()
@test typeof(rand(rng, mann)) == Int
@test size(rand(rng, mann, 10))[1] == 10

smann = uniSMW(n, m, [0.3, 0.0], true)
smann2 = uniSMW(n, m, [0.3, 0.0], false)
@test typeof(smann) == uniSMW
@test typeof(smann2) == uniSMW
@test pdf(smann, 4) == 0.08001631177959795
@test pdf(smann, 4.5) == 0.0
@test cdf(smann, 5.5) == smann[0]+smann[1]+smann[2]+smann[3]+smann[4]+smann[5]
@test logpdf(smann, 4) == log(0.08001631177959795)
@test maximum(smann) == n*m
@test minimum(smann) == 0
@test insupport(smann, -0.6) == false
@test insupport(smann, 7.0) == true
@test smann[maximum(smann)+1] == 0.0
@test mean(smann) == 7.219052581139258
@test var(smann) == 23.724229746563978
@test mode(smann) == 6
@test skewness(smann) == 0.6910733800096398
@test kurtosis(smann, true) == kurtosis(smann, false) - 3.0
@test quantile(smann, 0.05) == 0
@test quantile(smann, 0.10) == 1
@test quantile(smann, 0.25) == 4
@test quantile(smann, 0.5) == 7
@test quantile(smann, 0.75) == 10
@test quantile(smann, 0.90) == 14
@test quantile(smann, 0.95) == 16
@test entropy(smann, ℯ) == -2.903485162627989
rng = Xoshiro()
@test typeof(rand(rng, smann)) == Int
@test size(rand(rng, smann, 10))[1] == 10

n1 = [3, 4, 3]
multimann1 = multiMW(n1, true)
@test typeof(multimann1) == multiMW
moyenne = mean(multimann1)
n2 = [4, 7, 3, 4]
multimann2 = multiMW(n2, true)
@test typeof(multimann2) == multiMW
multimann3 = multiMW(n2, false)
@test typeof(multimann3) == multiMW

multismann1 = multiSMW(n1, true)
@test typeof(multismann1) == multiSMW
multismann2 = multiSMW(multimann2)
@test typeof(multismann2) == multiSMW