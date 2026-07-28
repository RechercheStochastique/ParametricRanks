using Test
using AltRanks

n = 6
m = 7
@test willy = wilcoxon(n,m)
@test mean(willy) == n*m/2

@test swilly = shiftedwilcoxon(n,m)