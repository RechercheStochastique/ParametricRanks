using AltRanks

using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter

N11 = 11
N12 = 13
N21 = 12
N22 = 14
wilcox1 = wilcoxon(N11,N12)
wilcox2 = wilcoxon(N21,N22)
freq_relW1 = prop(wilcox1)
freq_relW2 = prop(wilcox2)

freq_relSW1 = shiftedwilcoxon(0.1, freq_relW1, true)
freq_relSW2 = shiftedwilcoxon(0.2, freq_relW1, true)
freq_relSW3 = shiftedwilcoxon(0.3, freq_relW1, true)
Distances1 = names(freq_relW1)[1]
bar(Distances1, collect(freq_relSW3), label=L"\lambda=0.3", xlabel="Distance", ylabel="Probability", xlims=[0, N11*N12])
bar!(Distances1, collect(freq_relSW2), label=L"\lambda=0.2", xlims=[0, N11*N12])
bar!(Distances1, collect(freq_relSW1), label=L"\lambda=0.1", xlims=[0, N11*N12])
bar!(Distances1, collect(freq_relW1), label=L"\lambda=0.0", xlims=[0, N11*N12])
savefig("src\\images\\Shiftedwilcoxondistributions.png")

nb_step = 500
distance = 10
lambdas, likelihoods = likelihood(freq_relW1, distance, nb_step)
likelilabel = "Distance = 10"
plot(lambdas, likelihoods, label=likelilabel, xlim=[0.0, 0.70])
distance = 20
lambdas, likelihoods = likelihood(freq_relW1, distance, nb_step)
likelilabel = "Distance = 20"
plot!(lambdas, likelihoods, label=likelilabel)
distance = 30
lambdas, likelihoods = likelihood(freq_relW1, distance, nb_step)
likelilabel = "Distance = 30"
plot!(lambdas, likelihoods, label=likelilabel)
distance = 50
lambdas, likelihoods = likelihood(freq_relW1, distance, nb_step)
likelilabel = "Distance = 50"
plot!(lambdas, likelihoods, label=likelilabel)
savefig("docs\\src\\images\\likelihoodlambdabydistance.png")

N01 = 8
N02 = 10
wilcox0 = wilcoxon(N01,N02)
freq_rel0 = prop(wilcox0)
lambdahats = lambdahat(freq_rel0)
tableau = latexify(lambdahats, env=:table, fmt = x -> round(x, sigdigits=5))
textarticle = display("text/latex", tableau)

lambda = 0.2
distance1 = Integer(trunc(lambda*N11*N12))-10
distance2 = Integer(trunc(lambda*N21*N22))+30
low = true
lambdas, likelihoods = jointshiftedwilcoxon(freq_relW1, freq_relW2, distance1, distance2, nb_step, low)
labelcommon = "D_1=" * string(distance1) * "," * "D_2=" * string(distance2)
plot(lambdas, likelihoods, label=latexstring(labelcommon))

Mvalues = names(freq_relW1)[1]
for item in Mvalues
    lambdaestim = lambdahat(freq_relW1, item)
    println("M= ", item, "  λ= ", lambdaestim)
end

# Distribution normales
N11 = 11
N12 = 13
rel_freq = prop(wilcoxon(N11,N12))
mu1 = 0.0
sigma1 = 1.0
sigma2 = 1.0
Taillesimul = 100000
R = range(-4.0, step=0.5, stop=0.0)
lambdas = zeros(Float64, length(R))
mus = zeros(Float64, length(R))
stdvarlambda = zeros(Float64, length(R))
i = 1
for mu2 in R
    mus[i] = mu2
    distribution1 = Normal(mu1,sigma1)
    distribution2 = Normal(mu2,sigma2)
    resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
    distributionsim = prop(freqtable(resultatsim))
    Distances = names(distributionsim)[1]
    #gr(fmt=:png, display_type=:none) # gr(fmt=:png, display_type=:gui)
    graphique = bar(Distances, collect(distributionsim), label=L"N(0,1) vs N(-1.5,1))", xlims=[0, N11*N12])
    nom = "histogram M, normal " * string(mu1) * " vs normal " * string(mu2) * ".png"
    savefig(graphique, nom) 
# On veut estimer lambda à partir de ce résultat de similation.
# Pour chaque élément de distributionsim on calcul lambdahat(rel_freq, distance, true)
# et on fait la moyenne. 
# On pourrait aussi essayer de "fitter" la distribution, mais comment?
    lambdachapeau = zeros(Float64, size(resultatsim)[1])
    lambdamoy = 0.0
    variancelambda = 0.0
    for i in 1:size(resultatsim)[1]
        lambdachapeau[i] = lambdahat(rel_freq, resultatsim[i])
        lambdamoy += lambdachapeau[i]
        variancelambda += (lambdachapeau[i] * lambdachapeau[i])
    end
    distrlambdachapeau = prop(freqtable(lambdachapeau))
    Distances = names(distrlambdachapeau)[1]
    graphique = bar(Distances, collect(distrlambdachapeau), label=L"N(0,1) vs N(-1.5,1))", xlims=[0, N11*N12])
    nom = "histragam lambda, normal " * string(mu1) * " vs normal " * string(mu2) * ".png"
    savefig(graphique, nom) 

    lambdamoy /= size(resultatsim)[1]
    lambdas[i] = lambdamoy
    variancelambda /= size(resultatsim)[1]
    variancelambda -= (lambdamoy * lambdamoy)
    stdvarlambda[i] = sqrt(variancelambda)
    # il faut mettre mu et lambdamoy dans un stack pour faire le graphique
    i += 1
end
scatter(mus,lambdas, xlim=[minimum(R), maximum(R)], ylim=[0.0,1.0], label=L"\lambda")
scatter!(mus,(lambdas .- (1.96*stdvarlambda)), xlim=[minimum(R), maximum(R)], ylim=[0.0,1.5], label=L"\lambda-3\sigma", markershape=[:hline],
    markerstrokewidth=2)
scatter!(mus,(lambdas .+ (1.96*stdvarlambda)), xlim=[minimum(R), maximum(R)], ylim=[0.0,1.5], label=L"\lambda+3\sigma", markershape=[:hline],
    markerstrokewidth=2)

mu2 = -1.0
sigma2 = 1.0
distribution2 = Normal(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Distances = names(distributionsim)[1]
bar!(Distances, collect(distributionsim), label=L"N(0,1) vs N(-1.0,1))", xlims=[0, N11*N12])

mu2 = -0.5
sigma2 = 1.0
distribution2 = Normal(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Distances = names(distributionsim)[1]
bar!(Distances, collect(distributionsim), label=L"N(0,1) vs N(-0.5,1))", xlims=[0, N11*N12])

# Distribution Cauchy
N11 = 11
N12 = 13
N21 = 12
N22 = 14
mu1 = 0.0
sigma1 = 1.0
mu2 = -3.5
sigma2 = 1.0
Taillesimul = 1000000
distribution1 = Cauchy(mu1,sigma1)
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Distances = names(distributionsim)[1]
bar(Distances, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-3.5,1))", xlims=[0, N11*N12])

mu2 = -2.0
sigma2 = 1.0
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Distances = names(distributionsim)[1]
bar!(Distances, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-2.0,1))", xlims=[0, N11*N12])

mu2 = -1.0
sigma2 = 1.0
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Distances = names(distributionsim)[1]
bar!(Distances, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-1.0,1))", xlims=[0, N11*N12])
