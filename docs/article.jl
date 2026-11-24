using AltRanks

using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter, PrettyTables, Revise, DataFrames, GLM, StatsBase

n = [3,4,3]
r = [15, 32, 8]
KWrecur(r,n)
n = [3,4,3]
r = [10, 26, 19]
W = KruskalWallis3(n);

n = 6
m = 7
N21 = 12
N22 = 14
willy1 = wilcoxon(n,m)
willy2 = wilcoxon(N21,N22)

swilly1 = shiftedwilcoxon(n, m, [0.1, 0.0])
swilly2 = shiftedwilcoxon(n, m, [0.2, 0.0])
swilly3 = shiftedwilcoxon(n, m, [0.3, 0.0])
swilly4 = shiftedwilcoxon(n, m, [0.5, 0.0])

mann1 = range(minimum(swilly1), step=1, stop=maximum(swilly1))
mann2 = range(minimum(swilly2), step=1, stop=maximum(swilly2))
mann3 = range(minimum(swilly3), step=1, stop=maximum(swilly3))
mann4 = range(minimum(swilly4), step=1, stop=maximum(swilly4))

bar(mann1, pdf(swilly1), label="", xlim=[minimum(swilly1), maximum(swilly1)], color = :black)
savefig("docs\\src\\images\\Shiftedwilcoxon10.png")
bar(mann2, pdf(swilly2), label="", xlim=[minimum(swilly2), maximum(swilly2)], color = :black)
savefig("docs\\src\\images\\Shiftedwilcoxon20.png")
bar(mann3, pdf(swilly3), label="", xlim=[minimum(swilly3), maximum(swilly3)], color = :black)
savefig("docs\\src\\images\\Shiftedwilcoxon30.png")
bar(mann4, pdf(swilly4), label="", xlim=[minimum(swilly4), maximum(swilly4)], color = :black)
savefig("docs\\src\\images\\Shiftedwilcoxon50.png")

# graphique pour lambda
n = 45
m = 50
willy1 = wilcoxon(n,m, false)
nb_step = 500
moyenne = n*m/2.0
ratio = 0.8
u = Integer(trunc(ratio*n*m))
#u = Integer(trunc(moyenne - (ratio*sqrt(moyenne) ) ) )
lambdas, likelihoods = AltRanks.someslikelihood(willy1, u, nb_step)
likelilabel = "U = " * string(ratio) * " * nm/2"
plot(lambdas, likelihoods, label=likelilabel, xlim=[0.0, 0.15], color= :black, xlabel=L"\lambda", ylabel=L"P_\lambda(U)", linestyle = [:dot])

ratio = 0.6
u = Integer(trunc(ratio*n*m))
lambdas, likelihoods = AltRanks.someslikelihood(willy1, u, nb_step)
likelilabel = "U = " * string(ratio) * " * nm/2"
plot!(lambdas, likelihoods, label=likelilabel, color= :black, linestyle = [:dashdot])
ratio = 0.4
u = Integer(trunc(ratio*n*m))
lambdas, likelihoods = AltRanks.someslikelihood(willy1, u, nb_step)
likelilabel = "U = " * string(ratio) * " * nm/2"
plot!(lambdas, likelihoods, label=likelilabel, color= :black, linestyle = [:dash])
ratio = 0.01
u = Integer(trunc(ratio*n*m))
lambdas, likelihoods = AltRanks.someslikelihood(willy1, u, nb_step)
likelilabel = "U = " * string(ratio) * " * nm/2"
plot!(lambdas, likelihoods, label=likelilabel, color= :black, linestyle = [:solid])

savefig("docs\\src\\images\\likelihoodlambdabyU.png")

# Tableau d'estimation des paramêtres et graphiques biais/variance
n = 6
m = 7
willy = wilcoxon(n, m, true)
lambdahats = zeros(Float64, maximum(willy)+1, 6)
for k in minimum(willy):maximum(willy)
    parametres = likelihoodestimate(willy, k)
    parametres[1] = round(parametres[1], sigdigits=5)
    parametres[2] = round(parametres[2], sigdigits=5)
    lambdahats[k+1, 1] = Float64(k)
    lambdahats[k+1, 2] = parametres[1]
    lambdahats[k+1, 3] = parametres[2]
    swil = shiftedwilcoxon(willy, parametres)
    lambdahats[k+1, 4] = round(pdf(swil, k), sigdigits=5)
    parametres = approxlikelihoodestimate(n, m, k)
    parametres[1] = round(parametres[1], sigdigits=5)
    parametres[2] = round(parametres[2], sigdigits=5)
    lambdahats[k+1, 5] = parametres[1]
    lambdahats[k+1, 6] = parametres[2]
end
tableau = latexify(lambdahats, env=:raw);
show(IOContext(stdout, :limit => false), "text/plain", tableau)

R = range(start=0.0, step=0.05, stop=1.0)
moy = zeros(Float64, length(R))
vari = zeros(Float64, length(R))
i = 1
for lambda in R
    vparam = [lambda, 0.0]
    moy[i] = 0.0
    vari[i] = 0.0
    swilly = shiftedwilcoxon(n, m, vparam)
    for k in minimum(swilly):maximum(swilly)
        moy[i] += lambdahats[k+1, 2] * pdf(swilly, k)
        vari[i] += lambdahats[k+1, 2] * lambdahats[k+1, 2] * pdf(swilly, k)
    end
    vari[i] = vari[i] - (moy[i] * moy[i])
    i += 1
end
plot(R, moy, label="", xlims=[0.0,1.0], ylims=[0.0,1.0], color= :black, linestyle = [:solid])
plot!(R, R, label="", color=:black, linestyle = [:dash])
savefig("docs\\src\\images\\biaisestimator.png")

plot(R, vari, label="", xlims=[0.0,1.0], color= :black, linestyle = [:solid])
savefig("docs\\src\\images\\varianceestimator.png")

# Test d'égalité des paramètre lambda/eta
n1 = 5
m1 = 7 # 5*7/2 = 35/2 = 16.5
n2 = 6
m2 = 6 # 6*6/2 = 36/2 = 18
u1 =  4
u2 = 14
willy1 = wilcoxon(n1, m1, true)
parametres1 = likelihoodestimate(willy1, u1)
swilly1 = shiftedwilcoxon(willy1, parametres1)
like1 = pdf(swilly1, u1)
willy2 = wilcoxon(n2, m2, true)
parametres2 = likelihoodestimate(willy2, u2)
swilly2 = shiftedwilcoxon(willy2, parametres2)
like2 = pdf(swilly2, u2)
parametresc = likelihoodestimate(willy1, u1, willy2, u2)
swilly1c = shiftedwilcoxon(willy1, parametresc)
like1c = pdf(swilly1c, u1)
swilly2c = shiftedwilcoxon(willy2, parametresc)
like2c = pdf(swilly2c, u2)
ratio = (like1c*like2c)/(like1*like2)
minuslogratio = (log(like1)+log(like2))-(log(like1c)+log(like2c))

ANORA2x2(n1, m1, u1, n2, m2, u2)

lambda = 0.2
M1 = Integer(trunc(lambda*n*m))-10
M2 = Integer(trunc(lambda*N21*N22))+30
low = true
lambdas, likelihoods = jointshiftedwilcoxon(freq_relW1, freq_relW2, M1, M2, nb_step, low)
labelcommon = "D_1=" * string(M1) * "," * "D_2=" * string(M2)
plot(lambdas, likelihoods, label=latexstring(labelcommon))

Mvalues = names(freq_relW1)[1]
for item in Mvalues
    lambdaestim = lambdahat(freq_relW1, item)
    println("M= ", item, "  λ= ", lambdaestim)
end

#
# Differents Distribution pour regarder le comportement des rangs.
#
n = 6
m = 7
willy = wilcoxon(n,m)
mu1 = 0.0
sigma1 = 1.0
sigma2 = 1.0
Taillesimul = 100000
R = range(-1.5, step=0.5, stop=0.0)
lambdas = zeros(Float64, length(R))
mus = zeros(Float64, length(R))
stdvarlambda = zeros(Float64, length(R))
mu_i = 1
distribs = Matrix{UnivariateDistribution}(undef, length(R)*4, 2)
i = 1
for mu2 in R
    distribs[i,1] = Normal(mu1,sigma1)
    distribs[i,2] = Normal(mu2,sigma1)
    i += 1
end
for mu2 in R
    distribs[i,1] = Logistic(mu1,sigma1)
    distribs[i,2] = Logistic(mu2,sigma1)
    i += 1
end
for mu2 in R
    distribs[i,1] = DoubleExponential(mu1,sigma1)
    distribs[i,2] = DoubleExponential(mu2,sigma1)
    i += 1
end
for mu2 in R
    distribs[i,1] = Cauchy(mu1,sigma1)
    distribs[i,2] = Cauchy(mu2,sigma1)
    i += 1
end

for i in 1:size(distribs)[1]
    resultatsim = simulranks(distribs[i,1], distribs[i,2], n, m, Taillesimul)
    lambdachapeau = zeros(Float64, size(resultatsim)[1])
    lambdamoy = 0.0
    variancelambda = 0.0
    for sim in 1:size(resultatsim)[1]
        lambdachapeau[sim], eta = likelihoodestimate(willy, resultatsim[sim])
        lambdamoy += lambdachapeau[sim]
        variancelambda += (lambdachapeau[sim] * lambdachapeau[sim])
    end
    lambdamoy /= Taillesimul
    lambdaunbiaised = (2.0 * lambdamoy) - lambdaexpected(lambdamoy, willy)[1]
    variancelambda /= Taillesimul
    variancelambda -= (lambdamoy * lambdamoy)
    swilly1 = shiftedwilcoxon(willy, [lambdamoy, 0.0])
    bar()
    graphique!(swilly1, :black)
    distributionsim = prop(freqtable(resultatsim))
    bar!(names(distributionsim)[1], collect(distributionsim), label="simulation", 
        xlims=[0, n*m], color = :white, bar_width=0.5)
    nom1 = "docs\\src\\images\\histogram_" * string(distribs[i,1])[1:6] * string(params(distribs[i,1])[1]) * "_vs_" * 
        string(distribs[i,2])[1:6]* string(params(distribs[i,2])[1])
    nom2 = ""
    for j in nom1
        if UInt(j) != 32 
            nom2 *= j 
        end
    end
    nom3 = nom2 * ".png"
    println("lambdamoy:", lambdamoy, " variancelambda:", variancelambda, " ", nom3)
    savefig(nom3)
    swilly2 = shiftedwilcoxon(willy, [lambdaunbiaised, 0.0])
    bar()
    graphique!(swilly2, :black)
    distributionsim = prop(freqtable(resultatsim))
    bar!(names(distributionsim)[1], collect(distributionsim), label="simulation", xlims=[0, n*m], color = :grey50)
    nom4 = nom2 *"_unbiaised" * ".png"
    savefig(nom4)
end

for mu2 in R
    mus[mu_i] = mu2
    distribution1 = Normal(mu1,sigma1)
    distribution2 = Normal(mu2,sigma2)
    resultatsim = simulranks(distribution1, distribution2, N1, N2, Taillesimul)
    distributionsim = prop(freqtable(resultatsim))
    graphique = bar(Ms, collect(distributionsim), label=L"", xlims=[0, N1*N2], color = :black)
    lambdachapeau = zeros(Float64, size(resultatsim)[1])
    lambdamoy = 0.0
    variancelambda = 0.0
    for sim in 1:size(resultatsim)[1]
        lambdachapeau[sim], eta = lambdahat(rel_freq, resultatsim[sim])
        lambdamoy += lambdachapeau[sim]
        variancelambda += (lambdachapeau[sim] * lambdachapeau[sim])
    end
    distrlambdachapeau = prop(freqtable(lambdachapeau))
    Ms = names(distrlambdachapeau)[1]
    println(distrlambdachapeau)
    graphique = bar(Ms, collect(distrlambdachapeau), label=L"N(%$mu1,1.0) - N(%$mu2,1.0)", 
        xlims=[0.0, 1.0], show=true, color = :black)
    nom1 = "docs\\src\\images\\histogram lambda_normal_" * string(mu1) * "_normal_" * string(mu2)* ".png"
    nom2 = ""
    for j in nom1
        if UInt(j) != 32 
            println(j, " ", UInt(j))
            nom2 *= j 
        end
    end
    savefig(graphique, nom) 
    lambdamoy /= size(resultatsim)[1]
    lambdas[mu_i] = lambdamoy
    variancelambda /= size(resultatsim)[1]
    variancelambda -= (lambdamoy * lambdamoy)
    stdvarlambda = sqrt(variancelambda)
    println(distribution1, " vs ", distribution2)
    println("Lambda estimé: ", lambdamoy, "  écart-type de l'estimation: ", stdvarlambda)
    mu_i += 1
end

scatter(mus,lambdas, xlim=[minimum(R), maximum(R)], ylim=[0.0,1.0], label=L"\lambda")
scatter!(mus,(lambdas .- (1.96*stdvarlambda)), xlim=[minimum(R), maximum(R)], ylim=[0.0,1.5], label=L"\lambda-3\sigma", markershape=[:hline],
    markerstrokewidth=2)
scatter!(mus,(lambdas .+ (1.96*stdvarlambda)), xlim=[minimum(R), maximum(R)], ylim=[0.0,1.5], label=L"\lambda+3\sigma", markershape=[:hline],
    markerstrokewidth=2)

mu2 = -1.0
sigma2 = 1.0
distribution2 = Normal(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, n, m, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"N(0,1) vs N(-1.0,1))", xlims=[0, n*m])

mu2 = -0.5
sigma2 = 1.0
distribution2 = Normal(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, n, m, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"N(0,1) vs N(-0.5,1))", xlims=[0, n*m])

# Distribution Cauchy
n = 11
m = 13
N21 = 12
N22 = 14
mu1 = 0.0
sigma1 = 1.0
mu2 = -3.5
sigma2 = 1.0
Taillesimul = 1000000
distribution1 = Cauchy(mu1,sigma1)
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, n, m, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar(Ms, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-3.5,1))", xlims=[0, n*m])

mu2 = -2.0
sigma2 = 1.0
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, n, m, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-2.0,1))", xlims=[0, n*m])

mu2 = -1.0
sigma2 = 1.0
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, n, m, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-1.0,1))", xlims=[0, n*m])

n = 6
m = 7
willy = wilcoxon(n,m)
etape = 0.01
Rg = range(start=0.0, step=etape, stop=10)
Ps = zeros(Float64, length(Rg))
logPs = zeros(Float64, length(Rg))
lambdas = zeros(Float64, length(Rg))
Ks = zeros(Float64, length(Rg))
logKs = zeros(Float64, length(Rg))
d1Ps = zeros(Float64, length(Rg))
d1logPs = zeros(Float64, length(Rg))
delta1Ks = zeros(Float64, length(Rg))
delta1logPs = zeros(Float64, length(Rg))
delta2logPs = zeros(Float64, length(Rg))
d2logPs = zeros(Float64, length(Rg))
d1Ks = zeros(Float64, length(Rg))
d2Ks = zeros(Float64, length(Rg))
k = 15
i = 1
for lambda in Rg
    lambdas[i] = lambda
    swally = shiftedwilcoxon(willy, [lambda, 0.0])
    Ps[i] = swally[k]
    #InvPs[i] = 1.0 / Ps[i]
    logPs[i] = log(Ps[i])
    Ks[i] = swally.K
    logKs[i] = log(Ks[i])
    d1Ks[i] = 0.0
    for u in (minimum(swally)+1):maximum(swally)
        d1Ks[i] += u * pdf(swally, u) * exp(-lambda*u)
    end
    d1Ks[i] = - d1Ks[i]
    #tutu[i] = d1Ks[i]/Ks[i]
    d1logPs[i] = -k - (d1Ks[i]/Ks[i])
    #d1logPs[i] = -d1logPs[i]
    for u in (minimum(swally)+2):maximum(swally)
        d2Ks[i] += u^2 * pdf(swally, u) * exp(-lambda*u)
    end
    d2Ks[i] = - d2Ks[i]
    #toto1[i] = d2Ks[i] / Ks[i]
    #toto2[i] = - (d1Ks[i]^2) / (Ks[i]^2)
    #toto[i] = toto1[i] - toto2[i]
    d2logPs[i] = ((d2Ks[i]*Ks[i]) - (d1Ks[i]^2)) / (Ks[i]^2)
    i += 1
end
#for i in 1:(length(Rg)-1)
#    delta1logPs[i] = (logPs[i+1] - logPs[i]) / etape
#    delta2logPs[i] = (d1logPs[i+1] - d1logPs[i]) / etape
#    delta1Ks[i] = (Ks[i+1] - Ks[i]) / etape
#end
scatter(lambdas, Ps, label="Pλ(k)", xlims=[0.0, 1.0])
scatter(lambdas, Ks, label="K(λ)")
scatter(lambdas, logPs, label="log(Pλ(k)))")
scatter(lambdas, logKs, label="log(K(λ))")
scatter(lambdas, d1Ks, label="d(K(λ))")
scatter(lambdas, d2Ks, label="d2(K(λ))")
scatter(lambdas, d1logPs, label="dlog(Pλ(k)))")
plscatterot!(lambdas, d2logPs, label="d2log(Pλ(k)))")
scatter(lambdas, delta2logPs, label="Δ2log(Pλ(k)))")


dataA1 = DataFrame(A = ["low","low","low","high","high","high","low","low","low","high","high","high"], 
    B =["low","low","low","low","low","low","high","high","high","high","high","high"], 
    C = [28,25,27,36,32,32,18,19,23,31,30,29])
ANORA2x2(dataA1, @formula(C ~ A + B + A*B), :latex)
ols_interA = lm(@formula(C ~ A + B + A*B), dataA1)

dataB1 = DataFrame(F1 = ["A-","A-","A-","A-","A+","A+","A+","A+","A-","A-","A-","A-","A+","A+","A+","A+"], 
    F2 = ["B-","B-","B-","B-","B-","B-","B-","B-","B+","B+","B+","B+","B+","B+","B+","B+"], 
    Y = [18.2,18.9,12.9,14.4,27.2,24.0,22.4,22.5,15.9,14.5,15.1,14.2,41.0,43.9,36.3,39.9])
ANORA2x2(dataB1, @formula(Y ~ F1 + F2 + F1*F2), :latex)

dataA2 = DataFrame(A = [0,0,0,1,1,1,0,0,0,1,1,1], B =[0,0,0,0,0,0,1,1,1,1,1,1], C = ordinalrank([28,25,27,36,32,32,18,19,23,31,30,29]))
dataB2 = DataFrame(A = [0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1], B = [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1], 
    C = ordinalrank([18.2,18.9,12.9,14.4,27.2,24.0,22.4,22.5,15.9,14.5,15.1,14.2,41.0,43.9,36.3,39.9]))
ols_interA = lm(@formula(C ~ A + B + A*B), dataA1)

ols_nointerA = lm(@formula(C ~ A + B), dataA1)
ftest(ols_interA.model, ols_nointerA.model)
ols_interB = lm(@formula(Y ~ F1 + F1 + F1*F2), dataB1)

ols_nointerB = lm(@formula(Y ~ F1 + F2), dataB1)
ftest(ols_interB.model, ols_nointerB.model)

dataA3 = DataFrame(A = [0,0,0,1,1,1,0,0,0,1,1,1], B =[0,0,0,0,0,0,1,1,1,1,1,1], 
    C = [ordinalrank([28,25,27,36,32,32]); ordinalrank([18,19,23,31,30,29])] )
U1 = sum(dataB3[1:3, "C"])
U2 = sum(dataB3[7:9 "C"])

dataB3 = DataFrame(A = [0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1], B = [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1], 
    C = [ordinalrank([18.2,18.9,12.9,14.4,27.2,24.0,22.4,22.5]) ; ordinalrank([15.9,14.5,15.1,14.2,41.0,43.9,36.3,39.9])] )
U1 = sum(dataB3[1:4, "C"])
U2 = sum(dataB3[5:8 "C"])

Formule = @formula(Y ~ F1 + F2 + F1*F2)
reponse = Formule.lhs.sym
facteur1 = Formule.rhs[1].sym
facteur2 = Formule.rhs[2].sym
dataR10 = subset(dataB1, facteur1 => x-> x .== 0)
dataR10.R = ordinalrank(dataR10[! , reponse])
dataR100 = subset(dataR10, facteur2 => x -> x .== 0)
U00 = sum(dataR100.R) - Integer((size(dataR100)[1]*(size(dataR100)[1]-1)/2))
dataR11 = subset(dataB1, :F1 => x-> x .== 1)
dataR11.R = ordinalrank(dataR11.Y)
dataR110 = subset(dataR11, :F2 => x -> x .== 0)
U10 = sum(dataR100.R) - Integer((size(dataR110)[1]*(size(dataR110)[1]-1)/2))
