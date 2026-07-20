module AltRanks

using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter, SpecialFunctions, PolyLog, DataFrames

export wilcoxon
"""
	function wilcoxon(N1::Integer, N2::Integer)

Will generate the frequency distribution of a standard Wilcoxon distribution with sample sizes N1 and N2.

Usage:
```
julia> freqW = wilcoxon(N1,N2) # to get the absolute frequencies of the distances
julia> rel_freqW = prop(freqW) # to get the distribution (summing to 1)
```

Returns the result in a NamedTable
"""
function wilcoxon(N1::Integer, N2::Integer)::NamedVector
	iter_combi = CoolLexCombinations(N1+N2,N2)
	vect_combi = collect(iter_combi);
	vect_distance = zeros(Integer, size(vect_combi));
	min = Integer(N2*(N2+1)/2)
	i = 1
	for item in vect_combi
		vect_distance[i] = sum(item) - min
		i = i+1
	end
	
	freq_distance = freqtable(vect_distance)
	return(freq_distance)
end

function shiftcoeff(a::Float64, n::Integer)
	coef = 1.0 - a
	c = a
	for i in 2:n
		coef *=  (1 - c)
		c *= a
	end
	return(coef)
end

function normalizingconst(lambda::Float64, N1::Integer, N2::Integer)::Float64
	a = 1 - lambda
	K = shiftcoeff(a, N1+N2)/(shiftcoeff(a, N1)*shiftcoeff(a, N2))
	K /= binomial(N1+N2, N2)
	return(K)
end

export shiftedwilcoxon
"""
	shiftedwilcoxon(lambda::Float64, rel_freq::NamedArrays.NamedVector{Float64}, low::Bool)

Generate the distribution of the shifted Wilcoxon distribution using the distribution of the standard wilcoxon.
Usage:
	freqW = wilcoxon(11,13)
	rel_freqW = prop(freqW)
	rel_freqSW = shiftedwilcoxon(0.2, rel_freqW, true)
	bar(names(rel_freqSW2)[1], collect(rel_freqSW2), xlims=[0, N1*N2])  # To see the graph of the distribution.

	shiftedwilcoxon(lambda::Float64, N1::Integer, N2::Integer, low::Bool)
Generate the distribution of the shifted Wilcoxon distribution using the sample sizes needed to generate a standard Wilcoxon

	shiftedwilcoxon(lambda::Float64, rel_freq::NamedVector{Float64}, distance::Integer, low::Bool)
Provides the value of the shifted Wilcoxon distribution for a specific distance.

"""
function shiftedwilcoxon(lambda::Float64, rel_freq::NamedVector{Float64}, low::Bool)::NamedVector{Float64}
	rel_freq2 = copy(rel_freq)
	distances = names(rel_freq2)[1]
	max = maximum(distances)
	K = 0.0
	if low== true
		for i in 1:size(rel_freq2)[1]
			rel_freq2[i] = rel_freq[i] * (1.0 - lambda)^distances[i]
			K += rel_freq2[i]
		end
	else
		for i in 1:size(rel_freq2)[1]
			rel_freq2[i] = rel_freq[i] * (1.0 - lambda)^(max-distances[i])
			K += rel_freq2[i]
		end
	end
	rel_freq2 = rel_freq2 ./ K
	return(rel_freq2)
end

function shiftedwilcoxon(lambda::Float64, N1::Integer, N2::Integer, low::Bool)::NamedVector
	rel_freq = prop(wilcoxon(N1, N2))
	if lambda == 0.0
		return(rel_freq)
	end
	return(shiftedwilcoxon(lambda, rel_freq, low))
end

function shiftedwilcoxon(lambda::Float64, rel_freq::NamedVector{Float64}, distance::Integer, low::Bool)::Float64
	rel_freq2 = shiftedwilcoxon(lambda, rel_freq, low)
	return(rel_freq2[distance+1])
end

function momentsshiftedwilcoxon!(infohat::Matrix{Float64}, rel_freq::NamedVector{Float64})
	for i in 1:size(infohat)[1]
		lambda = infohat[i, 2] # ça c'est le bon lambda (on suppose)
		#eta = infohat[i, 3]
		shiftedlow = shiftedwilcoxon(lambda, rel_freq, true) # donc ça c'est la bonne distribution (on suppose toujours)
		mu = 0.0
		sigma = 0.0
		for k in 0:size(infohat)[1]-1 # donc on va faire la moyenne sur k
			prob = shiftedlow[k+1] # la probabilité de k puisqu'on connait le vrai lambda
			lambdahat = infohat[k+1, 2] # donc on estimera lambda par lambdahat
			mu += lambdahat*prob
			sigma += lambdahat*lambdahat*prob 
		end
		sigma -= (mu*mu)
		infohat[i, 5] = mu
		infohat[i, 6] = sigma
		#shiftedhigh = shiftedwilcoxon(eta, rel_freq, false) # donc ça c'est la bonne distribution (on suppose toujours)
	end
	return
end

export jointshiftedwilcoxon
"""
	function jointshiftedwilcoxon(lambda::Float64, rel_freq1::NamedVector{Float64}, rel_freq2::NamedVector{Float64}, distance1::Integer, distance2::Integer, low::Bool)

Function that returns the product of the likelihoods from two different shifted Wilcoxon distributions (different N1 and N2)
but with the same lambda. It is used primarily to find the joint maximum likelihood estimator under the hylpothesis that both 
sample (with different sizes) have the same shift parameter. The function is fed into an optimising mechanism such as 
in the Optim package.

	function jointshiftedwilcoxon(rel_freq1::NamedVector{Float64}, rel_freq2::NamedVector{Float64}, distance1::Integer, distance2::Integer,	nb_step::Integer, low::Bool)
"""
function jointshiftedwilcoxon(lambda::Float64, rel_freq1::NamedVector{Float64}, rel_freq2::NamedVector{Float64}, 
		distance1::Integer, distance2::Integer, low::Bool)::Float64
	rel_freq1s = shiftedwilcoxon(lambda, rel_freq1, low)
	rel_freq2s = shiftedwilcoxon(lambda, rel_freq2, low)
	joint = rel_freq1s[distance1+1]*rel_freq2s[distance2+1]
	return(joint)
end

function jointshiftedwilcoxon(rel_freq1::NamedVector{Float64}, rel_freq2::NamedVector{Float64}, distance1::Integer, distance2::Integer,	nb_step::Integer,
			low::Bool)
	increment = 10.0/Float64(nb_step-1)
	likelihoods = zeros(Float64, nb_step)
	lambdas = zeros(Float64, nb_step)
	i = 1
	for step in -10:increment:0
		lambdas[i] = exp(step)
		rel_freqtmp = shiftedwilcoxon(lambdas[i], rel_freq1, low) 
		temp1 = rel_freqtmp[distance1+1]
		rel_freqtmp = shiftedwilcoxon(lambdas[i], rel_freq2, low) 
		temp2 = rel_freqtmp[distance2+1]
		likelihoods[i] = temp1 * temp2
		i += 1
	end
	return(lambdas, likelihoods)
end
export esperance
function esperance(lambda::Float64, n::Integer, m::Integer)
    somme1 = 0.0
    for i in 1:(n+m)
        somme1 += (i*(1.0-lambda)^i)/(1.0-(1.0-lambda)^i)
    end
    somme2 = 0.0
    for i in 1:n
        somme2 += (i*(1.0-lambda)^i)/(1.0-(1.0-lambda)^i)
     end
    somme3 = 0.0
    for i in 1:m
        somme3 += (i*(1.0-lambda)^i)/(1.0-(1.0-lambda)^i)
    end
    println("s1= ", somme1, "  s2= ", somme2, "  s3= ", somme3)
    println("E[M]= ", somme2+somme3-somme1)
end

function esperance(n::Integer, m::Integer)
	lambdas = zeros(Float64, 19)
	EM = zeros(Float64, 19)
	i = 1
	for lambda in range(0.1, step=0.05, stop=1.0)
		lambdas[i] = lambda
		somme1 = 0.0
		for i in 1:(n+m)
			somme1 += (i*(1.0-lambda)^i)/(1.0-(1.0-lambda)^i)
		end
		somme2 = 0.0
		for i in 1:n
			somme2 += (i*(1.0-lambda)^i)/(1.0-(1.0-lambda)^i)
		end
		somme3 = 0.0
		for i in 1:m
			somme3 += (i*(1.0-lambda)^i)/(1.0-(1.0-lambda)^i)
		end
		EM[i] = somme2+somme3-somme1
		i += 1
	end
	return(lambdas, EM)
end

function approxsomme(lambda::Float64, n::Integer)::Float64
	estim = 0.0
	a = log(1.0-lambda)
	#estim = (reli2(exp(a*n))+a*n*log(1-exp(a*n))-reli2(exp(a))-a*log(1-exp(a)))/(a*a)
	estim = pi*pi/(6*a*a) - (reli2(exp(a*n))+a*n*log(1.0-exp(a*n)))/(a*a)
	return(estim)
end

export likelihood
"""
	function likelihood(rel_freq::NamedVector{Float64}, distance::Integer, nb_step::Integer)

Returns two vectors using the Wilcoxon distribution. For different values of lambda ranging from 0.0 to 1.0 it Will
generate the shifted Wilcoxon distribution and extract the value of the distribution for the specified distance.
The function returns two vectors, one containing the lambdas used to generate the shifted Wilcoxon distributions 
and one containing the value of the of the distributions for the specified distance. It therefore shows the likelihood 
function of λ for a given observed distance.

Usage:
	distance = 20
	lambdas, likelihoods = likelihood(freq_relW, distance, 500) # Where freq_relW is generated by wilcoxon() and shiftwilcoxon() toether.
	likelilabel = "Distance = 20"
	plot(lambdas, likelihoods, label=likelilabel) # This will give an idea of the behaviour of the likelihood of λ when the observed distence = 20.
	
	function likelihood(N1::Integer, N2::Integer, distance::Integer, nb_step::Integer)

Returns two vectors using the sample sizes needed to build the Wilcoxon distribution. This method is slower than the method
using directly the Wilcoxon distribution. It should be avoided if it needs to be used repeatidely with the same sample sizes
In this case the Wilcoxon distribution should be generated using the function twodistribution and fed into the
first version of the likelihood function.
"""
function likelihood(rel_freq::NamedVector{Float64}, M::Integer, nb_step::Integer)
	increment = 10.0/Float64(nb_step-1)
	likelihoods = zeros(Float64, nb_step)
	lambdas = zeros(Float64, nb_step)
	max = maximum(names(rel_freq)[1])
	if M < Integer(trunc(max/2))
		low = true
	else
		low = false
	end
	i = 1
	for step in -10:increment:0
		lambdas[i] = exp(step)
		rel_freq2 = shiftedwilcoxon(lambdas[i], rel_freq, low) # on shifte la distribution selon différentes valeurs de lambda
		likelihoods[i] = rel_freq2[M+1]
		i += 1
	end
	return(lambdas, likelihoods)
end

function likelihood(N1::Integer, N2::Integer, distance::Integer, nb_step::Integer)
	rel_freq = prop(wilcoxon(N1, N2)) # on calcule la distribution de Wilcoxon non shiftée
	lambda, likelihood = likelihood(rel_freq, distance, nb_step)
	return(lambda, likelihood)
end

export lambdahat
"""
	function lambdahat(rel_freq::NamedVector{Float64}, distance::Integer)

Function to compute the maximum likelihood estimator of the shift parameter ``\\lambda`` given that "distance" is the observed value of the 
distance of the ranks of population 2 from the origin.

Usage: In this example we have to populations of size 11 and 13 and we observe a distance of '30' for poipulation 2. We estimate
lambda and compute the value of the probability of '30' with this estimated parameter.
```
julia> rel_freq = prop(wilcoxon(11,13))
julia> distance = 30	# Say, we have a distance of '30' for the observations of population 2 and we want to estimate the shift parameter lambda
julia> lambdahat = lambdahat(rel_freq, distance)	# This is the maximum likelihood estimator
julia> likelihat = shiftedwilcoxon(lambdahat, rel_freq, distance, true) # This is the probability of the observation if lambda  equals lambdahat
```

	function lambdahat(N1::Integer, N2::Integer, low::Bool)

Same as previous, except that you don't need to generate the wilcoxon distribution, it will be done for you.

	function lambdahat(rel_freq::NamedVector{Float64}, low::Bool)::NamedVector{Float64}

Function to compute the maximum likelihood estimator for all possible observed distance from 0 to ``N1N2/2``.

Usage:
```
julia> rel_freq = prop(wilcoxon(11,13))
julia> lambdahatlist = lambdahat(rel_freq)
julia> bar(collect(lambdahatlist), label=L"N_1=11, N_2=13", title="Values of " * L"\\hat{\\lambda}")
julia> latexexport = [names(lambdahatlist)[1] collect(lambdahatlist)]
julia> latexify(latexexport, env=:tabular)
```
"""
function lambdahat(rel_freq::NamedVector{Float64}, M::Integer)
	estimate = 0.0
	lambda = 0.0
	eta = 0.0
	if M < Integer(trunc(size(rel_freq)[1]/2.0)) 
		low = true
	else
		low = false
	end
	estimate = 0.0
	res = optimize(estimate -> -shiftedwilcoxon(estimate, rel_freq, M, low), 0.0, 1.0) 
	if res.minimizer < 0.00000001
		estimate = 0.0
	else
		estimate = res.minimizer
	end
	if res.minimizer > 0.99999999
		estimate = 1.0
	else
		estimate = res.minimizer
	end
	lambda = 0.0
	eta = 0.0
	if M < Integer(trunc(size(rel_freq)[1]/2.0)) 
		lambda = estimate
	else
		eta = estimate
	end
	return(; lambda, eta)
end

function lambdahat(rel_freq::NamedVector{Float64})::DataFrame
	halfsize = Integer(trunc((size(rel_freq)[1]/2))) + 1
	infovect = zeros(Float64, size(rel_freq)[1], 4)
	for M in 0:(size(rel_freq)[1])-1
		if M < halfsize
			low = true
		else
			low = false
		end
		infovect[M+1, 1] = M
#=
		lambdahat = 0.0
		res = optimize(lambdahat -> -shiftedwilcoxon(lambdahat, rel_freq, distance, low), 0.0, 1.0) 
=#
		lambda, eta = lambdahat(rel_freq, M)
		infovect[M+1, 2] = lambda
		infovect[M+1, 3] = eta
		if M < halfsize
			low = true
			estim = lambda
		else
			low = false
			estim = eta
		end
		infovect[M+1, 4] = shiftedwilcoxon(estim, rel_freq, M, low)
	end
	#momentsshiftedwilcoxon!(infovect, rel_freq)
	
	infohats = DataFrame(infovect, :auto)
	rename!(infohats, ["k", "lambda k", "eta k ", "L"] )
	return(infohats)
end

function lambdahat(N1::Integer, N2::Integer)::NamedVector{Float64}
	rel_freq = prop(wilcoxon(N1, N2))
	return(lambdahat(rel_freq))
end

function lambdahat(rel_freq1::NamedVector{Float64}, rel_freq2::NamedVector{Float64}, distance1::Integer, distance2::Integer)::Float64
	lambdahat = 0.0
	res = optimize(lambdahat -> -jointshiftedwilcoxon(lambdahat, rel_freq1, rel_freq2, distance1, distance2), 0.0, 1.0) 
	return(res.minimizer)
end

export approxlambdahat
function approxlambdahat(N1::Integer, N2::Integer, distance::Integer)
	l0 = log(N1+N2)
	l1 = log(N1)
	l2 = log(N2)
	logbinomial = ((N1+N2)*l0)-(N1*l1)-(N2*l2) - 0.5*(l0-l1-l2-log(2*pi))
	return(1-(distance/logbinomial) , 1.0-2.0*distance/(N1*N2))
end

export simulranks
"""
	function simulranks(distribution1::UnivariateDistribution, distribution2::UnivariateDistribution, N1::Integer, N2::Integer, Taillesimul::Integer)

Generate a simulation of distances from two populations with distribution1 and distribution2, each of size N1 and N2.
"""
function simulranks(distribution1::UnivariateDistribution, distribution2::UnivariateDistribution, N1::Integer, N2::Integer, Taillesimul::Integer)::Vector{Integer}
	FreqD = Vector{Integer}(undef, Taillesimul)
	for i in 1:Taillesimul
		sample1 = rand(distribution1, N1)
		sample2 = rand(distribution2,N2)

		ranks = ordinalrank([sample1; sample2])
		ranks2 = ranks[N1+1: N1+N2]
		FreqD[i] = Integer(sum(ranks2)-(N2*(N2+1)/2))
	end
	return(FreqD)
end

function simulranks(distribution11::UnivariateDistribution, distribution12::UnivariateDistribution, 
	distribution21::UnivariateDistribution, distribution22::UnivariateDistribution, N1::Integer, p1::Float64, N2::Integer, p2::Float64, Taillesimul::Integer)::Vector{Integer}
	FreqD = Vector{Integer}(undef, Taillesimul)
	N11 = trunc(round(N1*p1))
	N12 = N1-N11
	N21 = trunc(round(N2*p2))
	N22 = N2 - N21
	for i in 1:Taillesimul
		sample11 = rand(distribution11, N11)
		sample12 = rand(distribution12, N12)
		sample21 = rand(distribution21,N21)
		sample22 = rand(distribution22,N22)

		ranks = ordinalrank([sample11; sample12; sample21; sample22])
		ranks2 = ranks[N1+1: N1+N2]
		FreqD[i] = Integer(sum(ranks2)-(N2*(N2+1)/2))
	end
	return(FreqD)
end

#=
#############################################################################################
# Exemple d'utilisation
#############################################################################################
#
# Graphique de certaine distributions shiftées
#
N1 = 5
N2 = 7
frequencies = wilcoxon(N1, N2)
StrDistances = string.(names(frequencies)[1])
graphe_histo = bar()
for lambda in [0.0, 0.1, 0.2, 0.3]
	distance_vect, distribution = shiftedwilcoxon(lambda, frequencies, true)
	etiquette = "α = " * string(lambda)
	graphe_histo = bar!(StrDistances, distribution, label=etiquette, xlim=(0,N1*N2))
end
display(graphe_histo)
#savefig(graphe_histo, "/home/denys/Bureau/VSCode/Images/histograms.png")

#
# Graphique de la fonction de vraisemblance pour certaines distance
#
graphe_likelihood = plot()
for distance in [0, 1, 6, 11, 21]
	vectorX , vectorY = likelihood(frequencies, true, distance, 100)
	Distlabel = "d = " * string(dataframe_distance[ligne,1])
	graphe_likelihood = plot!(vectorX, vectorY, label = Distlabel, linewidth=2, seriestype=:path, xlim=(0.0,1.0))
end
display(graphe_likelihood)
#savefig(graphe_likelihood, "/home/denys/Bureau/VSCode/Images/likelihood.png")

#
# Estimation du maximum de vraisemblance
#
lambda = 0.0
distance=11
lower = [0.0]
upper = [1.0]
initial_x = [0.0]
res = optimize(lambda -> shiftedwilcoxon(lambda, frequencies, distance, true), 0.0, 1.0) # shiftedwilcoxon(lambda, frequencies, true, distance)
println("α = ", res.minimizer, " ", "P(d;α) = ", -res.minimum)

lambda = res.minimizer

#
# Ici on va générer des échantionns de distributions normale avec des moyennes différentes et 
# calculer la distance moyenne pour estimer le lambda moyen.
# Ultimement il serait préférable de calculer la lambda moyen des distances. On verra...
#
N1 = 11
N2 = 13
low = true
mu1 = 0.0
sigma1 = 1.0
mu2 = -1.5
sigma2 = 1.0
distribution1 = Normal(mu1,sigma1)
distribution2 = Normal(mu2,sigma2)
simulLabel = "μ1=" * string(mu1) * " σ1=" * string(sigma1) * "\nμ2=" * string(mu2) * " σ2=" * string(sigma2) * "\nN1=" * string(N1) * ", N2=" * string(N2)
tutu = "\$μ_1=0.0\\;σ_1=1.0\$\n\$μ_2=-1.5\\;σ_2=1.0\$\n\$N_1=11\\;,N_2=13\$" # Alternative à travailler
Taillesimul = 10000
simuleranks = simulranks(distribution1, distribution2, N1, N2, Taillesimul)
#
# option 1 on prend la distance moyenne et on estime lambda
#
distancemoy = Integer(round(sum(simuleranks)/size(simuleranks)[1]))
lambda = 0.0
res = optimize(lambda -> shiftedwilcoxon(lambda, frequencies, distancemoy, true), 0.0, 1.0) # shiftedwilcoxon(lambda, frequencies, true, distance)
println("α = ", res.minimizer, " ", "P(d;α) = ", -res.minimum)
lambda = res.minimizer
#
# option 2 on estime lambda pour chaque distance obtenue et on en fait la moyenne.
#
lambdas = Vector{Float64}(undef, size(simuleranks)[1])
for i in [1:size(simuleranks)[1]]
	lambda = 0.0
	res = optimize(lambda -> shiftedwilcoxon(lambda, frequencies, simuleranks[i], true), 0.0, 1.0) # shiftedwilcoxon(lambda, frequencies, true, distance)
	lambdas[i] = res.minimizer
end
lambda = Integer(round(sum(lambdas)/size(lambdas)[1]))

FreqD = freqtable(simuleranks)
FreqDcol = collect(FreqD)
Distances = range(0, size(FreqDcol)[1])
FreqRelD = FreqD./sum(FreqD)
graphique = bar(Distances, FreqDcol, label = simulLabel, xlims=(0, N1*N2))

frequencies = wilcoxon(N1, N2)
theorique = shiftedwilcoxon(0.2, frequencies, true)
theorique2 = theorique .* Taillesimul
StrDistances = string.(names(frequencies)[1])
bar!(StrDistances, theorique2, label="λ=0.2", xlims=[0,N1*N2])
=#

end # module AltRanks
