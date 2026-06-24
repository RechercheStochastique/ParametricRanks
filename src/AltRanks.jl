module AltRanks

using Combinatorics
using NamedArrays
using FreqTables
using DataFrames
using Plots
using Optim
using Latexify

export twopopulations
function twopopulations(N1::Integer, N2::Integer)::NamedArray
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
function MWdistribution(alpha::Float64, distances_vect::Vector{Integer}, rel_freq::Vector{Float64}, low=true)::Vector{Float64}
	max = maximum(distances_vect[1])
	rel_freq2 = zeros(Float64, size(rel_freq)[1])
	K = 0.0
	if low== true
		for i in 1:size(distances_vect[1])[1]
			rel_freq2[i] = rel_freq[i] * (1.0 - alpha)^distances_vect[1][i]
			K += rel_freq2[i]
		end
	else
		for i in 1:size(distances_vect[1])[1]
			rel_freq2[i] = rel_freq[i] * (1.0 - alpha)^(max-distances_vect[1][i])
			K += rel_freq2[i]
		end
	end
	rel_freq2 = rel_freq2 ./ K
	return(rel_freq2)
end

function MWdistribution(alpha::Float64, frequencies::NamedVector, low=true)
	distances_vect = names(frequencies)
	freq = collect(frequencies)
	rel_freq = zeros(Float64, size(freq)[1])
	total = sum(freq)
	rel_freq = freq ./ total

	if alpha != 0.0
		return(distances_vect, MWdistribution(alpha, distances_vect, rel_freq, low))
	else
		return(distances_vect, rel_freq)
	end
end

function MWdistribution(alpha::Float64, frequencies::NamedVector, low=true, distance::Integer)
	distances_vect, rel_freq = MWdistribution(alpha, frequencies, low)
	return(distances_vect[distance+1], rel_freq[distance+1])
end

export likelihood
function likelihood(distances_vect::Vector{Integer}, rel_freq::Vector{Float64}, low=true, distance::Integer, nb_step=100) 
	likelihood = zeros(Float64, nb_step) 
	alpha = zeros(Float64, nb_step)
	step = 10.0/Float64(nb_step-1)
	i = 1
	for step in -10:step:0
		alpha[i] = exp(step)
		rel_freq2 = MWdistribution(alpha[i], distances_vect, rel_freq, true)
		likelihood[i] = rel_freq2[distance]
		i += 1
	end
	return(alpha, rel_freq2)
end

function likelihood(frequencies::NamedVector, low=true, distance:Integer, nb_step=100)
	distances_vect = names(frequencies)
	freq = collect(frequencies)
	rel_freq = zeros(Float64, size(freq)[1])
	total = sum(freq)
	rel_freq = freq ./ total
	likelihood = zeros(Float64, nb_step) 
	alpha = zeros(Float64, nb_step)
	step = 10.0/Float64(nb_step-1)
	i = 1
	for step in -10:step:0
		alpha[i] = exp(step)
		rel_freq2 = MWdistribution(distances_vect, rel_freq, alpha[i], true)
		likelihood[i] = rel_freq2[distance]
		i += 1
	end
	return(alpha, rel_freq2)
end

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
for alpha in [0.0, 0.1, 0.2, 0.3]
	distance_vect, distribution = MWdistribution(alpha, frequencies, true)
	etiquette = "α = " * string(alpha)
	graphe_histo = bar!(StrDistances, distribution, label=etiquette, xlim=(0,N0*N1))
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
alpha = 0.0
distance=11
lower = [0.0]
upper = [1.0]
initial_x = [0.0]
res = optimize(alpha -> MWdistribution(alpha, frequencies, true, distance), 0.0, 1.0) # MWdistribution(alpha, frequencies, true, distance)
println("α = ", res.minimizer, " ", "P(d;α) = ", -res.minimum)

alpha = res.minimizer

end # module AltRanks
