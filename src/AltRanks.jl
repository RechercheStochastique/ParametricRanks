module AltRanks

using Combinatorics
using NamedArrays
using FreqTables
using DataFrames
using Plots
using Optim
using Latexify
using LaTeXStrings
using Distributions
using StatsBase
using Documenter

export wilcoxon
"""
	function wilcoxon(N1::Integer, N2::Integer)

Will generate the frequency distribution of a standard Wilcoxon distribution with sample sizes N1 and N2.

Return the result in a NamedTable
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

export shiftedwilcoxon
"""
	shiftedwilcoxon(lambda::Float64, rel_freq::NamedArrays.NamedVector{Float64}, low::Bool)

Generate the distribution of the shifted Wilcoxon distribution using the distribution of the standard wilcoxon.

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
		for i in 1:size(distances_vect)[1]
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

export likelihood
"""
	function likelihood(rel_freq::NamedVector{Float64}, distance::Integer, nb_step::Integer, low::Bool)

Returns two vectors using the Wilcoxon distribution.
	
	function likelihood(N1::Integer, N2::Integer, distance::Integer, nb_step::Integer, low::Bool)

Returns two vectors using the sample sizes needed to build the Wilcoxon distribution. This method is slower than the method
using directly the Wilcoxon distribution. It should be avoided if it needs to be used repeatidely with the same sample sizes
In this case the Wilcoxon distribution should be generated using the function twodistribution and fed into the
first version of the likelihood function.
"""
function likelihood(rel_freq::NamedVector{Float64}, distance::Integer, nb_step::Integer, low::Bool)
	increment = 10.0/Float64(nb_step-1)
	likelihood = zeros(Float64, nb_step)
	lambda = zeros(Float64, nb_step)
	i = 1
	for step in -10:increment:0
		lambda[i] = exp(step)
		rel_freq2 = shiftedwilcoxon(lambda[i], rel_freq, low) # on shifte la distribution selon différentes valeurs de lambda
		likelihood[i] = rel_freq2[distance+1]
		i += 1
	end
	return(lambda, likelihood)
end

function likelihood(N1::Integer, N2::Integer, distance::Integer, nb_step::Integer, low::Bool)
	rel_freq = shiftedwilcoxon(0.0, N1, N2, low) # on calcule la distribution de Wilcoxon non shiftée
	lambda, likelihood = likelihood(rel_freq, distance, nb_step, low)
	return(lambda, likelihood)
end

export lambdahat
function lambdahat(rel_freq::NamedVector{Float64}, distance::Integer, low)::Float64
	lambdahat = 0.0
	lower = [0.0]
	upper = [1.0]
	initial_x = [0.0]
	res = optimize(lambdahat -> shiftedwilcoxon(lambdahat, frequencies, distance, low), 0.0, 1.0) 
#	println("α = ", res.minimizer, " ", "P(d;α) = ", -res.minimum)

	return(res.minimizer)
end

function lambdahat(frequencies::NamedVector, low=true)::NamedVector{Float64}
	lambdahatvect = zeros(Float64, size(frequencies)[1])
	lambdahatvect[1] = 1.0
	println("size(frequencies)[1] = ", size(frequencies)[1])
	for distance in 1:size(frequencies)[1]
		lambdahat = 0.0
		println("ici1")
		res = optimize(lambdahat -> shiftedwilcoxon(lambdahat, frequencies, distance, low), 0.0, 1.0) 
		lambdahatvect[i] = res.minimizer
		println(res.minimizer)
	end
	n = NamedArray(lambdahatvect, ( names(frequencies)[1] ,))
	setdimnames(n, ["Distance"])
	return(n)
end

function lambdahat(N1::Integer, N2::Integer, low=true)::NamedVector{Float64}
	frequencies = wilcoxon(N1, N2)
	return(lambdahat(frequencies, low))
end

export simulranks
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
