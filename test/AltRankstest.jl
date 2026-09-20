using Test
using AltRanks
using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter, SpecialFunctions, PolyLog, DataFrames, Random, Statistics

n = 6
m = 7

willy = wilcoxon(n,m, true)
willy2 = wilcoxon(n,m,false)
@test typeof(willy) == wilcoxon
@test typeof(willy2) == wilcoxon
@test pdf(willy, 4) == 0.002913752913752914
@test pdf(willy, 4.5) == 0.0
@test cdf(willy, 5.5) == willy[0]+willy[1]+willy[2]+willy[3]+willy[4]+willy[5]
@test logpdf(willy, 4) == log(0.002913752913752914)
@test maximum(willy) == n*m
@test minimum(willy) == 0
@test insupport(willy, -0.6) == false
@test insupport(willy, 7.0) == true
@test abs(willy[0] - willy[maximum(willy)]) < 1.0e-15
@test willy[maximum(willy)+1] == 0.0
@test mean(willy) == n*m/2
@test var(willy) == n*m*(n + m)/12.0
@test mode(willy) == 21
@test skewness(willy) == 0.0
@test kurtosis(willy, true) == kurtosis(willy, false) - 3.0
@test quantile(willy, 0.05) == 9
@test quantile(willy, 0.10) == 12
@test quantile(willy, 0.25) == 16
@test quantile(willy, 0.5) == 21
@test quantile(willy, 0.5) == mean(willy)
@test quantile(willy, 0.5) == mode(willy)
@test quantile(willy, 0.75) == 26
@test quantile(willy, 0.90) == 30
@test quantile(willy, 0.95) == 33
@test entropy(willy, ℯ) == -3.3616198837159126
rng = Xoshiro()
@test typeof(rand(rng, willy)) == Int
@test size(rand(rng, willy, 10))[1] == 10

swilly = shiftedwilcoxon(n, m, [0.3, 0.0], true)
swilly2 = shiftedwilcoxon(n, m, [0.3, 0.0], false)
@test typeof(swilly) == shiftedwilcoxon
@test typeof(swilly2) == shiftedwilcoxon
@test pdf(swilly, 4) == 0.08001631177959795
@test pdf(swilly, 4.5) == 0.0
@test cdf(swilly, 5.5) == swilly[0]+swilly[1]+swilly[2]+swilly[3]+swilly[4]+swilly[5]
@test logpdf(swilly, 4) == log(0.08001631177959795)
@test maximum(swilly) == n*m
@test minimum(swilly) == 0
@test insupport(swilly, -0.6) == false
@test insupport(swilly, 7.0) == true
@test swilly[maximum(swilly)+1] == 0.0
@test mean(swilly) == 7.219052581139258
@test var(swilly) == 23.724229746563978
@test mode(swilly) == 6
@test skewness(swilly) == 0.6910733800096398
@test kurtosis(swilly, true) == kurtosis(swilly, false) - 3.0
@test quantile(swilly, 0.05) == 0
@test quantile(swilly, 0.10) == 1
@test quantile(swilly, 0.25) == 4
@test quantile(swilly, 0.5) == 7
@test quantile(swilly, 0.75) == 10
@test quantile(swilly, 0.90) == 14
@test quantile(swilly, 0.95) == 16
@test entropy(swilly, ℯ) == -2.903485162627989
rng = Xoshiro()
@test typeof(rand(rng, swilly)) == Int
@test size(rand(rng, swilly, 10))[1] == 10
