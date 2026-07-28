module AltRanks

using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, StatsBase, Documenter, SpecialFunctions, PolyLog, DataFrames, Random, Statistics

function fwilcoxon(n::Int, m::Int)
	iter_combi = CoolLexCombinations(n+m,n)
	vect_combi = collect(iter_combi)
	vect_distance = zeros(Integer, size(vect_combi)[1])
	min = Integer(n*(m+1)/2)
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
	struct wilcoxon(n::Integer, m::Integer) <: DiscreteUnivariateDistribution

This is the Wilcoxon-Mann-Whitney distribution. It starts at 0, so it is the Wilcoxon distribution minus n(m+1)/2. It
inherits all the methods of a DiscreteUnivariateDistribution except for the moment generating function and the characteristic function.
"""
struct wilcoxon <: DiscreteUnivariateDistribution
    n::Int
    m::Int
    w::Vector{Float64}
	cw::Vector{Float64}
	function wilcoxon(n::Int, m::Int)
		 if (n < 1 || m < 1)
			return nothing
		 end
		 w, cw = fwilcoxon(n, m)
		 new(n, m, w, cw)
	end
end

function prtwilcoxon(io::IO, wil::wilcoxon)
	print(io, "Wilcoxon(", wil.n, ", ", wil.m, ")")
end

Base.show(io::IO, wil::wilcoxon) = prtwilcoxon(io, wil)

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

function Base.rand(rng::AbstractRNG, wil::wilcoxon)::Int
	x = rand(rng, 1)[1]
	i = 1
	while x > wil.cw[i]
		i += 1
	end
	return i-1
end

function Base.rand(rng::AbstractRNG, wil::wilcoxon, t::Int)::Vector{Int}
	sample = zeros(Int, t)
	x = rand(rng, t)
	while t > 0
		i = 1
		while x[t] > wil.cw[i]
			i += 1
		end
		sample[t] = i-1
		t -= 1
	end
	return sample
end

sampler(wil::wilcoxon) = wil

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

function Distributions.cdf(wil::wilcoxon, x::Real)
	i = Int(trunc(x))
	return wil.cw[i+1]
end

function Distributions.quantile(wil::wilcoxon, q::Real)::Int
	for i in minimum(wil):maximum(wil)
		if cdf(wil, i) >= q
			return i 
		end
	end
	return maximum(wil)
end

function Base.minimum(wil::wilcoxon)
	return 0
end

function Base.maximum(wil::wilcoxon)
	return(wil.n*wil.m)
end

function Distributions.insupport(wil::wilcoxon, x::Real)
	if x != trunc(x) 
		return false
	end
	if x < minimum(wil) || x > maximum(wil) 
		return false
	end
	return true
end

function Statistics.mean(wil::wilcoxon)
	return(Float64(wil.n)*Float64(wil.m)/2.0)
end

function Distributions.var(wil::wilcoxon)
	x1 = Float64(wil.n)
	x2 = Float64(wil.m)
	return x1*x2*(x1 + x2)/12.0
end

function Distributions.modes(wil::wilcoxon)
	m = zeros(Int, 1)
	m[1] = mode(wil)
	return m
end

function Distributions.mode(wil::wilcoxon)
	return Int(Statistics.mean(wil))
end

function Distributions.skewness(wil::wilcoxon)
	return (0.0)
end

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

function Distributions.entropy(wil::wilcoxon, b::Real)
	entrop = 0.0
	for i in 1:size(wil.w)[1]
		entrop += wil.w[i]*log(b, wil.w[i])
	end
	return entrop
end

#mgf(d::UnivariateDistribution, ::Any)
#cf(d::UnivariateDistribution, ::Any)

function shiftwil(wil::wilcoxon, param::Vector{Float64})
	K = 0.0
	if param[1] != 0.0 && param[2] != 0.0 
		return nothing, nothing
	end
	if param[1] < 0.0 || param[1] > 1.0 || param[2] < 0.0 || param[2] > 1.0
		return nothing, nothing
	end
	swilw = zeros(Float64, size(wil.w)[1])
	if param[1] == 0.0 && param[2] == 0.0
		copy!(wil.w, swilw)
		K = 1.0
	else
		max = wil.n * wil.m
		K = 0.0
		if param[1] != 0.0
			for i in 1:size(wil.w)[1]
				swilw[i] = wil.w[i] * (1.0 - param[1])^(i-1)
				K += swilw[i]
			end
		end
		if param[2] != 0.0
			for i in 1:size(wil.w)[1]
				swilw[i] = wil.w[i] * (1.0 - param[2])^(max-i+1)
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
"""
	struct shiftedwilcoxon(n::Integer, m::Integer, param) <: DiscreteUnivariateDistribution

This is the shifted Wilcoxon-Mann-Whitney distribution. It
inherits all the methods of a DiscreteUnivariateDistribution except for the moment generating function and the characteristic function.
"""
struct shiftedwilcoxon <: DiscreteUnivariateDistribution
    n::Int
    m::Int
	param::Vector{Float64}
    w::Vector{Float64}
	cw::Vector{Float64}
    K::Float64
	function shiftedwilcoxon(n::Int, m::Int, param::Vector{Float64}) 
		if (n < 1 || m < 1 || (param[1]*param[2]) != 0.0)
			return nothing
		end
		wil = wilcoxon(n, m); 
		sw, csw, K = shiftwil(wil, param)
		new(n, m, param, sw, csw, K)
	end
	shiftedwilcoxon(n::Int, m::Int, lambda::Float64, eta::Float64) = shiftedwilcoxon(n, m, [lambda, eta])
	shiftedwilcoxon(n::Int, m::Int) = (n < 1 || m < 1) ? nothing : new(n, m, [0.0, 0.0])
	function shiftedwilcoxon(wil::wilcoxon, param::Vector{Float64})
		if param[1]*param[2] != 0.0
			return nothing
		end
		sw, csw, K = shiftwil(wil, [lambda, eta]); 
		new(n, m, [lambda, eta], sw, csw, K)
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
	print(io, "ShftWilcoxon(", swil.n, ",", swil.m, ",[λ=", swil.param[1], ", η=", swil.param[2], "])")
end

Base.show(io::IO, swil::shiftedwilcoxon) = prtshiftedwilcoxon(io, swil)

function Distributions.pdf(swil::shiftedwilcoxon, k::Int)
	return swil.w[k+1]
end

function likepdf(param::Vector{Float64}, wil::wilcoxon, k::Int)
	swil = shiftedwilcoxon(wil, param)
	value = -Distributions.pdf(swil, k)
	return value
end

function Base.getindex(swil::shiftedwilcoxon, k::Int)
	if insupport(swil, k)
		return pdf(swil, k)
	else
		return 0.0
	end
end

function Base.rand(rng::AbstractRNG, swil::shiftedwilcoxon)
	x = rand(rng, 1)
	i = minimum(swil)
	while cdf(swil, i) < x
		i += 1
	end
	return i
end

function Base.rand(rng::AbstractRNG, swil::shiftedwilcoxon, t::Int)::Vector{Int}
	sample = zeros(Int, t)
	x = rand(rng, t)
	while t > 0
		i = minimum(swil)
		while cdf(swil, i) < x
			i += 1
		end
		sample[t] = i
		t -= 1
	end
	return sample
end

sampler(swil::shiftedwilcoxon) = swil

function Distributions.logpdf(swil::shiftedwilcoxon, x::Real)
	if insupport(swil, x) == false 
		return -Inf
	end
	if x != trunc(x)
		return -Inf
	end
	i = Int(trunc(x))
	return log(pdf(swil, i))
end

function Distributions.cdf(swil::shiftedwilcoxon, x::Real)
	i = Int(trunc(x))
	return swil.cw[i+1]
end

function Distributions.quantile(swil::shiftedwilcoxon, q::Real)
	for i in minimum(swil):maximum(swil)
		if cdf(swil, i) >= q
			return i
		end
	end 
	return maximum(swil)
end

function Base.minimum(swil::shiftedwilcoxon)::Int
	return 0
end

function Base.maximum(swil::shiftedwilcoxon)::Int
	return(swil.n*swil.m)
end

function Distributions.insupport(swil::shiftedwilcoxon, x::Int)
	if x < minimum(swil) || x > maximum(swil) 
		return false
	end
	return true
end

function Distributions.insupport(swil::shiftedwilcoxon, x::Real)
	if x != trunc(x) 
		return false
	end
	if x < 0.0 || x > maximum(swil) 
		return false
	end
	return true
end

function Statistics.mean(swil::shiftedwilcoxon)
	moy = 0.0
	for i in minimum(swil):maximum(swil)
		moy += i*pdf(swil, i)
	end
	return moy
end

function Distributions.var(swil::shiftedwilcoxon)
	moy = Statistics.mean(swil)
	var = 0.0
	for i in minimum(swil):maximum(swil)
		var += (i-moy)*(i-moy)*pdf(swil, i)
	end
	return var
end

function Distributions.modes(swil::shiftedwilcoxon)
	m = zeros(Float64, 1)
	m[1] = mode(swil)
	return [m]
end

function Distributions.mode(swil::shiftedwilcoxon)::Int
	max = 0.0
	mode = 0
	for i in minimum(swil):maximum(swil)
		if pdf(swil, i) > max
			mode = i
			max = pdf(swil, i)
		end
	end
	return mode
end

function Distributions.skewness(swil::shiftedwilcoxon)
	skew = 0.0
	moy = Statistics.mean(swil)
	for i in minimum(swil):maximum(swil)
		skew += (i-moy)*(i-moy)*(i-moy)*pdf(swil, i)
	end
	vari = var(swil)
	skew = skew/(vari^(3.0/2.0))
	return skew
end

function Distributions.kurtosis(swil::shiftedwilcoxon, excess::Bool)
	quad = 0.0
	moy = Statistics.mean(swil)
	for i in minimum(swil):maximum(swil)
		quad += (i-moy)*(i-moy)*(i-moy)*(i-moy)*pdf(swil, i)
	end
	vari = var(swil)
	quad = quad/(vari*vari)
	if excess == true
		quad -= 3.0
	end
	return quad
end

function Distributions.entropy(swil::shiftedwilcoxon, b::Real)
	entrop = 0.0
	for i in minimum(swil):maximum(swil)
		entrop += pdf(swil, i)*log(b, pdf(swil, i))
	end
	return entrop
end
#=
mgf(swil::shiftedwilcoxon, ::Any)
cf(swil::shiftedwilcoxon, ::Any)
=#

#export slikelihood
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

#export jointslikelihood
function jointslikelihood(param::Vector{Float64}, wil1::wilcoxon, wil2::wilcoxon, k::Integer, l::Integer)::Float64
	swil1 = shiftedwilcoxon(wil1, param)
	swil2 = shiftedwilcoxon(wil2, param)
	return(Distributions.pdf(swil1, k)*Distributions.pdf(swil2, l))
end

#export oneparamlikelihood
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
	function simulranks(distribution1::UnivariateDistribution, distribution2::UnivariateDistribution, n::Integer, m::Integer, Taillesimul::Integer)

Generate a simulation of distances from two populations with distribution1 and distribution2, each of size n and m.
"""
function simulranks(distribution1::UnivariateDistribution, distribution2::UnivariateDistribution, n::Integer, m::Integer, Taillesimul::Integer)::Vector{Integer}
	rand(Xoshiro(), Bool)
	FreqD = Vector{Integer}(undef, Taillesimul)
	for i in 1:Taillesimul
		sample1 = rand(distribution1, n)
		sample2 = rand(distribution2,m)

		ranks = ordinalrank([sample1; sample2])
		ranks2 = ranks[n+1: n+m]
		FreqD[i] = Integer(sum(ranks2)-(m*(m+1)/2))
	end
	return(FreqD)
end

function simulranks(distribution11::UnivariateDistribution, distribution12::UnivariateDistribution, 
	distribution21::UnivariateDistribution, distribution22::UnivariateDistribution, n::Integer, p1::Float64, m::Integer, p2::Float64, Taillesimul::Integer)::Vector{Integer}
	FreqD = Vector{Integer}(undef, Taillesimul)
	n1 = trunc(round(n*p1))
	n2 = n-n1
	m1 = trunc(round(m*p2))
	m2 = m - m1
	for i in 1:Taillesimul
		sample11 = rand(distribution11, n1)
		sample12 = rand(distribution12, n2)
		sample21 = rand(distribution21, m1)
		sample22 = rand(distribution22, m2)

		ranks = ordinalrank([sample11; sample12; sample21; sample22])
		ranks2 = ranks[n+1: n+m]
		FreqD[i] = Integer(sum(ranks2)-(m*(m+1)/2))
	end
	return(FreqD)
end

end # module AltRanks
