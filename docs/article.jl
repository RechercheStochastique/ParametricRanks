using AltRanks

using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter

N11 = 6
N12 = 7
N21 = 12
N22 = 14
wilcox1 = wilcoxon(N11,N12)
wilcox2 = wilcoxon(N21,N22)
freq_relW1 = prop(wilcox1)
freq_relW2 = prop(wilcox2)

freq_relSW1 = shiftedwilcoxon(0.1, freq_relW1, true)
freq_relSW2 = shiftedwilcoxon(0.2, freq_relW1, true)
freq_relSW3 = shiftedwilcoxon(0.3, freq_relW1, true)
Ms1 = names(freq_relW1)[1]
bar(Ms1, collect(freq_relSW3), label=L"\lambda=0.3", xlabel=L"k", ylabel=L"P_\lambda(k)", xlims=[0, N11*N12], color = :black)
bar!(Ms1, collect(freq_relSW2), label=L"\lambda=0.2", xlims=[0, N11*N12], color = :grey40)
bar!(Ms1, collect(freq_relSW1), label=L"\lambda=0.1", xlims=[0, N11*N12], color = :grey60)
bar!(Ms1, collect(freq_relW1), label=L"\lambda=0.0", xlims=[0, N11*N12], color = :grey80)
savefig("docs\\src\\images\\Shiftedwilcoxondistributions.png")

# graphique pour lambda
N11 = 6
N12 = 7
wilcox1 = wilcoxon(N11,N12)
freq_relW1 = prop(wilcox1)
nb_step = 500
M = 1
lambdas, likelihoods = likelihood(freq_relW1, M, nb_step)
likelilabel = "M = " * string(M)
plot(lambdas, likelihoods, label=likelilabel, ylim=[0.0,0.2], xlim=[0.0, 1.0], color= :black, xlabel=L"\lambda", ylabel=L"P_\lambda(k)", linestyle = [:dot])
M = 5
lambdas, likelihoods = likelihood(freq_relW1, M, nb_step)
likelilabel = "M = " * string(M)
plot!(lambdas, likelihoods, label=likelilabel, color= :black, linestyle = [:dashdot])
M = 10
lambdas, likelihoods = likelihood(freq_relW1, M, nb_step)
likelilabel = "M = " * string(M)
plot!(lambdas, likelihoods, label=likelilabel, color= :black, linestyle = [:dash])
M = 21
lambdas, likelihoods = likelihood(freq_relW1, M, nb_step)
likelilabel = "M = " * string(M)
plot!(lambdas, likelihoods, label=likelilabel, color= :black, linestyle = [:solid])
savefig("docs\\src\\images\\likelihoodlambdabyM.png")

N01 = 6
N02 = 7
wilcox0 = wilcoxon(N01,N02)
freq_rel0 = prop(wilcox0)
lambdahats = lambdahat(freq_rel0)
tableau = latexify(lambdahats, env=:table, fmt = x -> round(x, sigdigits=5))
textarticle = display("text/latex", tableau)

lambda = 0.2
M1 = Integer(trunc(lambda*N11*N12))-10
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

# Differents Distribution pour regarder le comportement des rangs.
N1 = 6
N2 = 7
rel_freq = prop(wilcoxon(N1,N2))
mu1 = 0.0
sigma1 = 1.0
sigma2 = 1.0
Taillesimul = 100000
R = range(-1.5, step=0.5, stop=0.0)
lambdas = zeros(Float64, length(R))
mus = zeros(Float64, length(R))
stdvarlambda = zeros(Float64, length(R))
mu_i = 1
bar()
for mu2 in R
    mus[mu_i] = mu2
    distribution1 = Normal(mu1,sigma1)
    distribution2 = Normal(mu2,sigma2)
    #distribution1 = Logistic(mu1,sigma1)
    #distribution2 = Logistic(mu2,sigma2)
    #distribution1 = DoubleExponential(mu1,sigma1)
    #distribution2 = DoubleExponential(mu2,sigma2)
    #distribution1 = Cauchy(mu1,sigma1)
    #distribution2 = Cauchy(mu2,sigma2)
    #distribution11 = Normal(mu1,sigma1)
    #distribution12 = Normal(mu2,sigma2)
    #distribution21 = Normal(mu1,3*sigma1)
    #distribution22 = Normal(mu2,3*sigma2)
    resultatsim = simulranks(distribution1, distribution2, N1, N2, Taillesimul)
    #resultatsim = simulranks(distribution11, distribution12, distribution21, distribution22, N1, 0.05, N2, 0.05, Taillesimul)
    distributionsim = prop(freqtable(resultatsim))
    Ms = names(distributionsim)[1]
    #gr(fmt=:png, display_type=:none) # gr(fmt=:png, display_type=:gui)
    #graphique = bar(Ms, collect(distributionsim), label=L"N(%$mu1,1.0) - N(%$mu2,1.0)", xlims=[0, N1*N2], color = :black)
    #graphique = bar(Ms, collect(distributionsim), label=L"L(%$mu1,1.0) - L(%$mu2,1.0)", xlims=[0, N1*N2], color = :black)
    #graphique = bar(Ms, collect(distributionsim), label=L"C(%$mu1,1.0) - C(%$mu2,1.0)", xlims=[0, N1*N2], color = :black)
    #graphique = bar(Ms, collect(distributionsim), label=L"D-E(%$mu1,1.0) - D-E(%$mu2,1.0)", xlims=[0, N1*N2], color = :black)
    #nom = "docs\\src\\images\\histogram_M_normal_" * string(mu1) * "_vs_normal_" * string(mu2) * ".png"
    #nom = "docs\\src\\images\\histogram_M_logistic_" * string(mu1) * "_vs_logistic_" * string(mu2) * ".png"
    #nom = "docs\\src\\images\\histogram_M_Cauchy_" * string(mu1) * "_vs_Cauchy_" * string(mu2) * ".png"
    #nom = "docs\\src\\images\\histogram_M_double_exponential_" * string(mu1) * "_vs_double_exponential_" * string(mu2) * ".png"
    #savefig(graphique, nom) 
# On veut estimer lambda à partir de ce résultat de similation.
# Pour chaque élément de distributionsim on calcul lambdahat(rel_freq, M, true)
# et on fait la moyenne. 
# On pourrait aussi essayer de "fitter" la distribution, mais comment?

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
    nom = "docs\\src\\images\\histogram lambda_normal_" * string(mu1) * "_normal_" * string(mu2)* ".png"
    savefig(graphique, nom) 

    lambdamoy /= size(resultatsim)[1]
    lambdas[mu_i] = lambdamoy
    variancelambda /= size(resultatsim)[1]
    variancelambda -= (lambdamoy * lambdamoy)
    stdvarlambda = sqrt(variancelambda)
    println(distribution1, " vs ", distribution2)
    println("Lambda estimé: ", lambdamoy, "  écart-type de l'estimation: ", stdvarlambda)
    # il faut mettre mu et lambdamoy dans un stack pour faire le graphique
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
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"N(0,1) vs N(-1.0,1))", xlims=[0, N11*N12])

mu2 = -0.5
sigma2 = 1.0
distribution2 = Normal(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"N(0,1) vs N(-0.5,1))", xlims=[0, N11*N12])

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
Ms = names(distributionsim)[1]
bar(Ms, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-3.5,1))", xlims=[0, N11*N12])

mu2 = -2.0
sigma2 = 1.0
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-2.0,1))", xlims=[0, N11*N12])

mu2 = -1.0
sigma2 = 1.0
distribution2 = Cauchy(mu2,sigma2)
resultatsim = simulranks(distribution1, distribution2, N11, N12, Taillesimul)
distributionsim = prop(freqtable(resultatsim))
Ms = names(distributionsim)[1]
bar!(Ms, collect(distributionsim), label=L"Cauchy(0,1) vs Cauchy(-1.0,1))", xlims=[0, N11*N12])
