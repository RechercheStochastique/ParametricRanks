module AltRanks

using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter, SpecialFunctions, PolyLog, DataFrames, Random, Statistics

function fwilcoxon(N1::Int, N2::Int)
	iter_combi = CoolLexCombinations(N1+N2,N2)
	vect_combi = collect(iter_combi)
	vect_distance = zeros(Integer, size(vect_combi)[1])
	min = Integer(N2*(N2+1)/2)
	i = 1
	for item in vect_combi
		vect_distance[i] = sum(item) - min
		i = i+1
	end
	
	freq_distance = prop(freqtable(vect_distance))
	w = collect(freq_distance)
	cw = zeros(Float64, size(w)[1])
	cw[1] = w[1]
	for i in 2:size(w)[1]
		cw[i] = cw[i-1] + w[i]
	end
	return(w, cw)
end

export wilcoxon
"""
	struct wilcoxon(N1::Integer, N2::Integer)

Structure inheriting from distributions.DiscreteUnivariateDistribution
"""
struct wilcoxon <: DiscreteUnivariateDistribution
    n1::Int
    n2::Int
    w::Vector{Float64}
	cw::Vector{Float64}
	function wilcoxon(n1::Int, n2::Int)
		 if (n1 < 1 || n2 < 1)
			return nothing
		 end
		 w, cw = fwilcoxon(n1, n2)
		 new(n1, n2, w, cw)
	end
end

function prtwilcoxon(io::IO, wil::wilcoxon)
	print(io, "Wilcoxon(", wil.n1, ", ", wil.n2, ")")
end

Base.show(io::IO, wil::wilcoxon) = prtwilcoxon(io, wil)

#export pdf
function Distributions.pdf(wil::wilcoxon, k::Int)
	return wil.w[k+1]
end

function Base.getindex(wil::wilcoxon, k::Int)
	if insupport(wil, k)
		return wil.w[k+1]
	else
		return 0.0
	end
end

#export rand
#function rand(rng::AbstractRNG, wil::wilcoxon)
function Base.rand(rng::AbstractRNG, wil::wilcoxon)
	x = rand(rng, 1)
	i = 0
	while x > wil.cw[i]
		i += 1
	end
	return i-1
end
#=
function rand(wil::wilcoxon, t::Int)::Vector{Int}
	sample = zeros(Int, t)
	while t > 0
		x = rand(rng, 1)
		i = 0
		while x > wil.cw[i]
			i += 1
		end
		sample[t] = i-1
	end
	return sample
end
=#
#function sampler(wil::wilcoxon) = wil
#
#end

#export logpdf
#function logpdf(wil::wilcoxon, x::Real)
function Distributions.logpdf(wil::wilcoxon, x::Real)
	if insupport(wil, x) == false 
		return -Inf
	end
	if x != trunc(x)
		return -Inf
	end
	i = Int(trunc(x))
	return log(wil.w[i+1])
end

#export cdf
#function cdf(wil::wilcoxon, x::Real)
function Distributions.cdf(wil::wilcoxon, x::Real)
	i = Int(round(x))
	return wil.cw[i+1]
end

#export quantile
#function quantile(wil::wilcoxon, q::Real)
function Distributions.quantile(wil::wilcoxon, q::Real)
	return cdf(wil, q)
end

#export minimum
#function minimum(wil::wilcoxon)
function Base.minimum(wil::wilcoxon)
	return(0)
end

#export maximum
#function maximum(wil::wilcoxon)
function Base.maximum(wil::wilcoxon)
	return(wil.n1*wil.n2)
end

#export insupport
#function insupport(wil::wilcoxon, x::Real)
function Distributions.insupport(wil::wilcoxon, x::Real)
	if x != trunc(x) 
		return false
	end
	if x < 0.0 || x > maximum(wil) 
		return false
	end
	return true
end

#export mean
#function mean(wil::wilcoxon)
function Statistics.mean(wil::wilcoxon)
	return(Float64(wil.n1)*Float64(wil.n2)/2.0)
end

#export var
#function var(wil::wilcoxon)
function Distributions.var(wil::wilcoxon)
	x1 = Float64(wil.n1)
	x2 = Float64(wil.n2)
	return x1*x2*(x1 + x2)/12.0
end

#export modes
#function modes(wil::wilcoxon)
function Distributions.modes(wil::wilcoxon)
	m = zeros(Float64, 1)
	m[1] = mode(wil)
	return [m]
end

#export mode
#function mode(wil::wilcoxon)
function Distributions.mode(wil::wilcoxon)
	return Statistics.mean(wil)
end

#export skewness
#function skewness(wil::wilcoxon)
function Distributions.skewness(wil::wilcoxon)
	return (0.0)
end

#export kurtosis
#function kurtosis(wil::wilcoxon, excess::Bool)
function Distributions.kurtosis(wil::wilcoxon, excess::Bool)
	quad = 0.0
	moy = Statistics.mean(wil)
	for i in 1:size(wil.w)[1]
		quad += (i-1-moy)*(i-1-moy)*(i-1-moy)*(i-1-moy)*wil.w[i]
	end
	vari = var(wil)
	quad = quad/(vari*vari)
	if excess == true
		quad -= 3.0
	end
	return quad
end

#export entropy
#function entropy(wil::wilcoxon, b::Real)
function Distributions.entropy(wil::wilcoxon, b::Real)
	entrop = 0.0
	for i in 1:size(wil.w)[1]
		entrop += swil.w[i]*log(swil.w[i], b)
	end
	return entrop
end
#mgf(d::UnivariateDistribution, ::Any)
#cf(d::UnivariateDistribution, ::Any)

function shiftwil(wil::wilcoxon, param::Vector{Float64})
	lambda = param[1]
	eta = param[2]
	if lambda != 0.0 && eta != 0.0 
		return nothing, nothing
	end
	if lambda < 0.0 || lambda > 1.0 || eta < 0.0 || eta > 1.0
		return nothing, nothing
	end
	swilw = zeros(Float64, size(wil.w)[1])
	if lambda == 0.0 && eta == 0.0
		swilw = copy(wil.w)
		K = 0.0
	else
		max = wil.n1 * wil.n2
		K = 0.0
		if lambda != 0.0
			for i in 1:size(wil.w)[1]
				swilw[i] = wil.w[i] * (1.0 - lambda)^(i-1)
				K += swilw[i]
			end
		end
		if eta != 0.0
			for i in 1:size(wil.w)[1]
				swilw[i] = wil.w[i] * (1.0 - eta)^(max-i+1)
				K += swilw[i]
			end
		end
		swilw = swilw ./ K
		cswil = zeros(Float64, size(swilw)[1])
		cswil[1] = swilw[1]
		for i in 2:size(swilw)[1]
			cswil[i] = cswil[i-1] + swilw[i]
		end
	end
	return swilw, cswil, K
end

export shiftedwilcoxon
struct shiftedwilcoxon <: DiscreteUnivariateDistribution
    n1::Int
    n2::Int
	param::Vector{Float64}
    w::Vector{Float64}
	cw::Vector{Float64}
    K::Float64
	function shiftedwilcoxon(n1::Int, n2::Int, param::Vector{Float64}) 
		if (n1 < 1 || n2 < 1 || (param[1]*param[2]) != 0.0)
			return nothing
		end
		wil = wilcoxon(n1, n2); 
		sw, csw, K = shiftwil(wil, param)
		new(n1, n2, param, sw, csw, K)
	end
	shiftedwilcoxon(n1::Int, n2::Int, lambda::Float64, eta::Float64) = shiftedwilcoxon(n1, n2, [lambda, eta])
	shiftedwilcoxon(n1::Int, n2::Int) = (n1 < 1 || n2 < 1) ? nothing : new(n1, n2, [0.0, 0.0])
	function shiftedwilcoxon(wil::wilcoxon, param::Vector{Float64})
		if param[1]*param[2] != 0.0
			return nothing
		end
		sw, csw, K = shiftwil(wil, [lambda, eta]); 
		new(n1, n2, [lambda, eta], sw, csw, K)
	end
end

export lambda
function lambda(swil::shiftedwilcoxon)::Float64
	return swil.param[1]
end

export eta
function eta(swil::shiftedwilcoxon)::Float64
	return swil.param[2]
end

function prtshiftedwilcoxon(io::IO, swil::shiftedwilcoxon)
	print(io, "ShftWilcoxon(", swil.n1, ",", swil.n2, ",[", swil.param[1], ",", swil.param[2], "])")
end

Base.show(io::IO, swil::shiftedwilcoxon) = prtshiftedwilcoxon(io, swil)

function Distributions.pdf(swil::shiftedwilcoxon, k::Int)
	return swil.w[k+1]
end

#export likepdf
function likepdf(param::Vector{Float64}, wil::wilcoxon, k::Int)
	swil = shiftedwilcoxon(wil, param)
	value = -Distributions.pdf(swil, k)
	return value
end

function Base.getindex(swil::shiftedwilcoxon, k::Int)
	if insupport(swil, k)
		return swil.w[k+1]
	else
		return 0.0
	end
end

#function rand(rng::AbstractRNG, swil::shiftedwilcoxon)
function Base.rand(rng::AbstractRNG, swil::shiftedwilcoxon)
	x = rand(rng, 1)
	cumul = swil.w[1]
	i = 0
	while x > cumul
		i += 1
		cumul += swil.w[i]
	end
	return i
end

#sampler(d::Distribution)

#function logpdf(swil::shiftedwilcoxon, x::Real)
function Distributions.logpdf(swil::shiftedwilcoxon, x::Real)
	if insupport(swil, x) == false 
		return -Inf
	end
	if x != trunc(x)
		return -Inf
	end
	i = Int(trunc(x))
	return log(swil.w[i+1])
end

#function cdf(swil::shiftedwilcoxon, x::Real)
function Distributions.cdf(swil::shiftedwilcoxon, x::Real)
	cumul = swil.w[1]
	i = 0
	while x > cumul
		i += 1
		cumul += swil.w[i]
	end
	return i
end

#function quantile(swil::shiftedwilcoxon, q::Real)
function Distributions.quantile(swil::shiftedwilcoxon, q::Real)
	return cdf(swil, q)
end

#function minimum(swil::shiftedwilcoxon)
function Base.minimum(swil::shiftedwilcoxon)
	return 0.0
end

#function maximum(swil::shiftedwilcoxon)
function Base.maximum(swil::shiftedwilcoxon)
	return(swil.n1*swil.n2)
end

#function insupport(swil::shiftedwilcoxon, x::Int)
function Distributions.insupport(swil::shiftedwilcoxon, x::Int)
	if x < 0.0 || x > maximum(swil) 
		return false
	end
	return true
end

#function insupport(swil::shiftedwilcoxon, x::Real)
function Distributions.insupport(swil::shiftedwilcoxon, x::Real)
	if x != trunc(x) 
		return false
	end
	if x < 0.0 || x > maximum(swil) 
		return false
	end
	return true
end

#function mean(swil::shiftedwilcoxon)
function Statistics.mean(swil::shiftedwilcoxon)
	moy = 0.0
	for i in 1:size(swil.w)[1]
		moy += (i-1)*swil.w[i]
	end
	return(moy / size(swil.w)[1])
end

#function var(swil::shiftedwilcoxon)
function Distributions.var(swil::shiftedwilcoxon)
	moy = Statistics.mean(swil)
	var = 0.0
	for i in 1:size(swil.w)[1]
		var += (i-1-moy)*(i-1-moy)*swil.w[i]
	end
	return var
end

#function modes(swil::shiftedwilcoxon)
function Distributions.modes(swil::shiftedwilcoxon)
	m = zeros(Float64, 1)
	m[1] = mode(swil)
	return [m]
end

#function mode(swil::shiftedwilcoxon)
function Distributions.mode(swil::shiftedwilcoxon)
	m = 0
	for i in 2:size(swil.w)[1]
		if swil.w[i] > swil.w[i-1]
			m = i-1
		else
			return m
		end
	end
	return m
end

#function skewness(swil::shiftedwilcoxon)
function Distributions.skewness(swil::shiftedwilcoxon)
	skew = 0.0
	moy = Statistics.mean(swil)
	for i in 1:size(swil.w)[1]
		skew += (i-1-moy)*(i-1-moy)*(i-1-moy)*swil.w[i]
	end
	vari = var(wil)
	skew = skew/(vari^(3.0/2.0))
	return skew
end

#function kurtosis(swil::shiftedwilcoxon, excess::Bool)
function Distributions.kurtosis(swil::shiftedwilcoxon, excess::Bool)
	quad = 0.0
	for i in 1:size(swil.w)[1]
		quad += (i-1-moy)*(i-1-moy)*(i-1-moy)*(i-1-moy)*swil.w[i]
	end
	vari = var(wil)
	quad = quad/(vari*vari)
	if excess == true
		quad -= 3.0
	end
	return quad
end

#function entropy(swil::shiftedwilcoxon, b::Real)
function Distributions.entropy(swil::shiftedwilcoxon, b::Real)
	entrop = 0.0
	for i in 1:size(swil.w)[1]
		entrop += swil.w[i]*log(swil.w[i], b)
	end
	return entrop
end
#=
mgf(swil::shiftedwilcoxon, ::Any)
cf(swil::shiftedwilcoxon, ::Any)
=#

export slikelihood
function slikelihood(param::Vector{Float64}, wil::wilcoxon, k::Integer)::Float64
	swil = shiftedwilcoxon(wil, param)
	return(Distributions.pdf(swil, k))
end

# Pour fin de graphique dans l'article
function someslikelihood(wil::wilcoxon, k::Integer, nb_step::Integer)
	increment = 10.0/Float64(nb_step-1)
	likelihoods = zeros(Float64, nb_step)
	lambdas = zeros(Float64, nb_step)
	i = 1
	for step in -10:increment:0
		lambdas[i] = exp(step)
		swil = shiftedwilcoxon(wil, [lambda[i], 0.0])
		likelihoods[i] = Distributions.pdf(swil, k)
		i += 1
	end
	return(lambdas, likelihoods)
end

export jointslikelihood
function jointslikelihood(param::Vector{Float64}, wil1::wilcoxon, wil2::wilcoxon, k::Integer, l::Integer)::Float64
	swil1 = shiftedwilcoxon(wil1, param)
	swil2 = shiftedwilcoxon(wil2, param)
	return(Distributions.pdf(swil1, k)*Distributions.pdf(swil2, l))
end

export oneparamlikelihood
function oneparamlikelihood(zeta::Float64, wil::wilcoxon, k::Int)
	if abs(zeta) > 1.0
		return Inf
	end
	param = [0.0, 0.0]
	if zeta < 0 
		param[2] = -zeta
	else
		param[1] = zeta
	end
	return (likepdf(param, wil, k))
end

export estimate
function estimate(wil::wilcoxon, k::Int)
	zeta = 0.0
	res = optimize(zeta -> oneparamlikelihood(zeta, wil, k), -1.0 , 1.0) 
	if (abs(res.minimizer) < 0.00000001)
		zeta = 0.0
	else
		zeta = res.minimizer
	end
	param = [0.0, 0.0]
	if zeta < 0.0
		if zeta < -0.99999999
			param[2] = 1.0
		else
			param[2] = - zeta
		end
	else
		if zeta > 0.99999999
			lambda = 1.0
		else
			lambda = zeta
		end
	end
	return(param)
end

export simulranks
"""
	function simulranks(distribution1::UnivariateDistribution, distribution2::UnivariateDistribution, N1::Integer, N2::Integer, Taillesimul::Integer)

Generate a simulation of distances from two populations with distribution1 and distribution2, each of size N1 and N2.
"""
function simulranks(distribution1::UnivariateDistribution, distribution2::UnivariateDistribution, N1::Integer, N2::Integer, Taillesimul::Integer)::Vector{Integer}
	rand(Xoshiro(), Bool)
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
StrDistances = range(start=0, step=1, stop=N1*N2)
graphe_histo = bar()
for lambda in [0.0, 0.1, 0.2, 0.3]
	param = [lambda, 0.0]
	distance_vect, distribution = shiftedwilcoxon(frequencies, param)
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
param = [0.0, 0.0]
k = 11
initial_x = [0.0]
lambdaopt = lambdahat(wil, k)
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
