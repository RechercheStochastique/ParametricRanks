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

export twopopulations
function twopopulations(N1::Integer, N2::Integer)::NamedVector
	iter_combi = CoolLexCombinations(N1+N2,N2)
	vect_combi = collect(iter_combi);
	vect_distance = zeros(Integer, size(vect_combi));
	min = Integer(N2*(N2+1)/2)
	max = Integer(N1*N2)
	i = 1
	for item in vect_combi
		vect_distance[i] = sum(item) - min
		i = i+1
	end
	
	freq_distance = freqtable(vect_distance)
	return(freq_distance)
end

export MWdistribution
function MWdistribution(lambda::Float64, distances_vect::Vector{Integer}, rel_freq::Vector{Float64}, low::Bool)::Vector{Float64}
	max = maximum(distances_vect)
	rel_freq2 = zeros(Float64, size(rel_freq)[1])
	K = 0.0
	if low== true
		for i in 1:size(distances_vect)[1]
			rel_freq2[i] = rel_freq[i] * (1.0 - lambda)^distances_vect[i]
			K += rel_freq2[i]
		end
	else
		for i in 1:size(distances_vect)[1]
			rel_freq2[i] = rel_freq[i] * (1.0 - lambda)^(max-distances_vect[i])
			K += rel_freq2[i]
		end
	end
	rel_freq2 = rel_freq2 ./ K
	return(rel_freq2)
end

function MWdistribution(lambda::Float64, frequencies::NamedVector, low::Bool)::Vector{Float64}
	distances_vect = names(frequencies)
	freq = collect(frequencies)
	rel_freq = zeros(Float64, size(freq)[1])
	total = sum(freq)
	rel_freq = freq ./ total
	if lambda == 0.0
		return(rel_freq)
	end
	return(MWdistribution(lambda, distances_vect[1], rel_freq, low))
end

function MWdistribution(lambda::Float64, N1::Integer, N2::Integer, low::Bool)::Vector{Float64}
	freq_distance = twopopulations(N1, N2)
	return(MWdistribution(lambda, freq_distance, low))
end

function MWdistribution(lambda::Float64, frequencies::NamedVector, distance::Integer, low::Bool)
	rel_freq = MWdistribution(lambda, frequencies, low)
	return(rel_freq[distance+1])
end

export likelihood
function likelihood(distances_vect::Vector{Integer}, rel_freq::Vector{Float64}, distance::Integer, nb_step=100, low=true) 
	likelihood = zeros(Float64, nb_step) 
	lambda = zeros(Float64, nb_step)
	step = 10.0/Float64(nb_step-1)
	i = 1
	for step in -10:step:0
		lambda[i] = exp(step)
		rel_freq2 = MWdistribution(lambda[i], distances_vect, rel_freq, true)
		likelihood[i] = rel_freq2[distance]
		i += 1
	end
	return(lambda, rel_freq2)
end

function likelihood(frequencies::NamedVector, distance::Integer, nb_step=100, low=true)
	distances_vect = names(frequencies)
	freq = collect(frequencies)
	rel_freq = zeros(Float64, size(freq)[1])
	total = sum(freq)
	rel_freq = freq ./ total
	likelihood = zeros(Float64, nb_step) 
	lambda = zeros(Float64, nb_step)
	step = 10.0/Float64(nb_step-1)
	i = 1
	for step in -10:step:0
		lambda[i] = exp(step)
		rel_freq2 = MWdistribution(distances_vect, rel_freq, lambda[i], true)
		likelihood[i] = rel_freq2[distance]
		i += 1
	end
	return(lambda, rel_freq2)
end

export lambdahat
function lambdahat(frequencies::NamedVector, distance::Integer, low=true)::Float64
	lambdahat = 0.0
	distance=11
	lower = [0.0]
	upper = [1.0]
	initial_x = [0.0]
	res = optimize(lambdahat -> MWdistribution(lambdahat, frequencies, distance, low), 0.0, 1.0) 
#	println("α = ", res.minimizer, " ", "P(d;α) = ", -res.minimum)

	return(res.minimizer)
end

function lambdahat(frequencies::NamedVector, low=true)::NamedVector{Float64}
	lambdahatvect = zeros(Float64, size(frequencies)[1])
	lambdahatvect[1] = 1.0
	println("size(frequencies)[1] = ", size(frequencies)[1])
	for distance in 1:size(frequencies)[1]
		lambdahat = 0.0
		#lower = [0.0]
		#upper = [1.0]
		#initial_x = [0.0]
		println("ici1")
		res = optimize(lambdahat -> MWdistribution(lambdahat, frequencies, distance, low), 0.0, 1.0) 
		lambdahatvect[i] = res.minimizer
		println(res.minimizer)
	end
	n = NamedArray(lambdahatvect, ( names(frequencies)[1] ,))
	setdimnames(n, ["Distance"])
	return(n)
end

function lambdahat(N1::Integer, N2::Integer, low=true)::NamedVector{Float64}
	frequencies = twopopulations(N1, N2)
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
frequencies = twopopulations(N1, N2)
StrDistances = string.(names(frequencies)[1])
graphe_histo = bar()
for lambda in [0.0, 0.1, 0.2, 0.3]
	distance_vect, distribution = MWdistribution(lambda, frequencies, true)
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
res = optimize(lambda -> MWdistribution(lambda, frequencies, distance, true), 0.0, 1.0) # MWdistribution(lambda, frequencies, true, distance)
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
res = optimize(lambda -> MWdistribution(lambda, frequencies, distancemoy, true), 0.0, 1.0) # MWdistribution(lambda, frequencies, true, distance)
println("α = ", res.minimizer, " ", "P(d;α) = ", -res.minimum)
lambda = res.minimizer
#
# option 2 on estime lambda pour chaque distance obtenue et on en fait la moyenne.
#
lambdas = Vector{Float64}(undef, size(simuleranks)[1])
for i in [1:size(simuleranks)[1]]
	lambda = 0.0
	res = optimize(lambda -> MWdistribution(lambda, frequencies, simuleranks[i], true), 0.0, 1.0) # MWdistribution(lambda, frequencies, true, distance)
	lambdas[i] = res.minimizer
end
lambda = Integer(round(sum(lambdas)/size(lambdas)[1]))

FreqD = freqtable(simuleranks)
FreqDcol = collect(FreqD)
Distances = range(0, size(FreqDcol)[1])
FreqRelD = FreqD./sum(FreqD)
graphique = bar(Distances, FreqDcol, label = simulLabel, xlims=(0, N1*N2))

frequencies = twopopulations(N1, N2)
theorique = MWdistribution(0.2, frequencies, true)
theorique2 = theorique .* Taillesimul
bar!(StrDistances, theorique2, label="λ=0.2", xlims=[0,143])
=#

end # module AltRanks
