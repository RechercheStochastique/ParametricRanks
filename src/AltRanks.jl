module AltRanks

const LIMITE = 1.0 #10.0
const LIMITETHRESHOLD = 0.9999999

using Combinatorics, NamedArrays, FreqTables, Plots, Optim, Latexify, LaTeXStrings, Distributions, GLM, LinearAlgebra 
using StatsBase, Documenter, SpecialFunctions, PolyLog, DataFrames, Random, Statistics, PrettyTables, Revise

function asymptoticuniSMW(n::Integer, m::Integer, lambda::Float64)
	mu = n*m/2.0
	sigma2 = n*m*(n+m+1)/12.0
	K = (1.0 - lambda)^mu * exp((log(1.0-lambda)*sigma2)^2.0)
	return(K)
end

function asymptoticuniSMWcdf(n::Integer, m::Integer)
	moyenne = m*n/2.0
	ecarttype = sqrt(m*n*(m+n+1)/12.0)
	normale = Normal(0,1)
	mycdf = zeros(Float64, n*m+1)
	for k in 0:((m*n)-1)
		x2 = (k - moyenne + 0.5)/ ecarttype
		mycdf[k+1] = Distributions.cdf(normale, x2)
	end
	mycdf[m*n+1] = 1.0
	return mycdf
end

function uniMWcdf(n::Integer, m::Integer)
	frequences = uniMWfreq(n, m)
	cdf = zeros(Float64, size(frequences)[1])
	K = 1.0 / Float64(binomial(n+m, n))
	cdf[1] = frequences[1] * K
	for i in 2:(n*m)
		cdf[i] = cdf[i-1] + (frequences[i] * K)
	end
	cdf[n*m+1] = 1.0
	return cdf
end

function uniMWfreq(n::Integer, m::Integer)::Vector{Integer}
	max = n*m
	frequences = zeros(Integer, max+1)
	if isodd(max) == true
		for u in 0:Integer((max-1)/2)
			frequences[u+1] = uniMWrecur(n, m, u)
			frequences[max-u + 1] = frequences[u+1]
		end
	else
		mid = Integer((max/2)-1)
		for u in 0:mid
			frequences[u+1] = uniMWrecur(n, m, u)
			frequences[max-u + 1] = frequences[u+1]
		end
		frequences[mid + 2] = uniMWrecur(n, m, mid+1)
	end
	return frequences
end

function uniMWrecur(n::Integer, m::Integer, U::Integer)::Integer
	if U < 0 
		#println(stderr, "U négatif")
		return 0 
	end 
	if U > n*m 
		#println(stderr, "U > n*m")
		return 0
	end
	if U == 0 || U == 1 || U == (n*m)-1 || U == n*m
		return 1
	end
	if n == 1 
		return 1
	end
	if m == 1 
		return 1
	end
	if U > (n*m) / 2 
		U = (n*m) - U
	end
	if U >= n
		return( uniMWrecur(n-1, m, U) + uniMWrecur(n, m-1, U-n) )
	else
		return( uniMWrecur(n-1, m, U))
	end
end

export uniMW
"""
	struct uniMW(n::Integer, m::Integer) <: DiscreteUnivariateDistribution

This is the univariate Mann-Whitney distribution. 
It inherits all the methods of a DiscreteUnivariateDistribution.
"""
struct uniMW <: DiscreteUnivariateDistribution
	n::Int
    m::Int
	cdf::Vector{Float64}
    exact::Bool
	function uniMW(n::Int, m::Int, exact::Bool)
		 if (n < 1 || m < 1)
			return nothing
		 end
		 if exact == true
			cdf = uniMWcdf(n,m) #funiMW(n, m)
		 	new(n, m, cdf, true)
		 else
			cdf = asymptoticuniSMWcdf(n, m)
		 	new(n, m, cdf, false)
		 end
	end
	function uniMW(n::Int, m::Int)
		 return uniMW(n, m, true)
	end
end

# validateuniMW returns true if all is well and false if not
function validateuniMW(wil::uniMW)::Bool
	frequences = uniMWfreq(wil.n, wil.m)
	if sum(frequences) != binomial(wil.n+wil.m, wil.n)
		return false
	end
	moyenne = 0.0
	variance = 0.0
	for i in 2:size(wil.cdf)
		moyenne += (i-1) * (wil.cdf[i] - wil.cdf[i-1])
		variance += (i-1) * (wil.cdf[i] - wil.cdf[i-1])
	end
	variance =- (moyenne * moyenne)
	if wil.exact == true
		if moyenne != mean(wil)
			return false
		end
		if variance != var(wil)
			return false
		end
	else
		if ((moyenne - mean(wil)) / mean(wil)) > 0.0001
			return false
		end
		if ((variance - var(wil)) / var(wil)) > 0.0001
			return false
		end
	end
	return true
end

function prtuniMW(io::IO, wil::uniMW)
	print(io, "Wilcoxon(n=", wil.n, ", m=", wil.m, ") exact=", wil.exact)
end

Base.show(io::IO, wil::uniMW) = prtuniMW(io, wil)

function Statistics.mean(wil::uniMW)
	return(Float64(wil.n)*Float64(wil.m)/2.0)
end

function Distributions.var(wil::uniMW)
	x1 = Float64(wil.n)
	x2 = Float64(wil.m)
	return x1*x2*(x1 + x2)/12.0
end

function Distributions.modes(wil::uniMW)
	m = zeros(Int, 1)
	m[1] = mode(wil)
	return m
end

function Distributions.mode(wil::uniMW)
	return Int(Statistics.mean(wil))
end

function Distributions.skewness(wil::uniMW)
	return (0.0)
end

function uniSMW(wil::uniMW, param1::Float64, param2::Float64)
	K = 0.0
	if param1 != 0.0 && param2 != 0.0 
		return nothing, nothing
	end
	if param1 < 0.0  || param2 < 0.0 
		return nothing, nothing
	end
	if param1 > 1.0  || param1 > 1.0 
		return nothing, nothing
	end
	cswil = zeros(Float64, size(wil.cdf)[1])
	if param1 == 0.0 && param2 == 0.0
		copy!(cswil, wil.cdf)
		K = 1.0
	else
		if param1 == 1.0 # degeneree à 0
			cswil .= 1.0
			K = 1.0
		else
			if param2 == 1.0 # degeneree a nm
				cswil[size(wil.cdf)[1]] = 1.0
				K = 1.0
			else
				swilw = zeros(Float64, size(cswil)[1])
				max = wil.n * wil.m
				K = 0.0
				if param1 != 0.0
					for k in minimum(wil):maximum(wil)
						swilw[k+1] = pdf(wil, k) * ((1.0 - param1)^k)
						K += swilw[k+1]
					end
				end
				if param2 != 0.0
					for k in minimum(wil):maximum(wil)
						swilw[k+1] = pdf(wil, k) * ((1.0 - param2)^(max-k))
						K += swilw[k+1]
					end
				end
				swilw = swilw ./ K
				cswil[1] = swilw[1]
				for k in 2:(size(swilw)[1]-1)
					cswil[k] = cswil[k-1] + swilw[k]
				end
				cswil[size(swilw)[1]] = 1.0
			end
		end
	end
	return cswil, K
end

export uniSMW
"""
	struct uniSMW(n::Integer, m::Integer, param) <: DiscreteUnivariateDistribution

This is the shifted Mann-Whitney distribution. It
inherits all the methods of a DiscreteUnivariateDistribution except for the moment generating function and the characteristic function.
"""
struct uniSMW <: DiscreteUnivariateDistribution
    n::Int
    m::Int
	param::Vector{Float64}
	cdf::Vector{Float64}
    K::Float64
	exact::Bool
	function uniSMW(n::Int, m::Int, param::Vector{Float64}, exact::Bool) 
		if (n < 1 || m < 1 || (param[1]*param[2]) != 0.0)
			return nothing
		end
		wil = uniMW(n, m, exact); 
		cdf, K = uniSMW(wil, param)
		new(n, m, param, cdf, K, exact)
	end
	function uniSMW(n::Int, m::Int, param::Vector{Float64}) 
		return uniSMW(n, m, param, true)
	end
	uniSMW(n::Int, m::Int, lambda::Float64, eta::Float64, exact) = uniSMW(n, m, [lambda, eta], exact)
	uniSMW(n::Int, m::Int, lambda::Float64, eta::Float64) = uniSMW(n, m, [lambda, eta], true)
	function uniSMW(wil::uniMW, param::Vector{Float64})
		if (param[1]*param[2] != 0.0) || (param[1]  < 0.0) || (param[2] < 0.0)
			return nothing
		end
		cdf, K = uniSMW(wil, [param[1], param[2]])
		new(wil.n, wil.m, [param[1], param[2]], cdf, K, wil.exact)
	end
end

export lambda
"""
	function lambda(swil::uniSMW)::Float64

Returns the value of the lambda parameter of a shifted uniMW distribution.
```math
P_{\\lambda \\eta}(u) = \\frac{w_u (1-\\lambda)^u) (1-\\eta)^{nm-u})}{K(\\lambda)K(\\eta)}  \\text{ for }  u = 0, 1, 2, ..., nm
```
where K(λ) and K(η) are the normalizing constants for the λ and η parameters respectively:
```math
K(x) = \\sum_{i=0}^{nm} w_i(1-x)^i
```
"""
function lambda(swil::uniSMW)::Float64
	return swil.param[1]
end

export eta
"""
	function eta(swil::uniSMW)::Float64

Returns the value of the eta parameter of a shifted uniMW distribution.
```math
P_{\\lambda \\eta}(u) = \\frac{w_u(1-\\lambda)^u(1-\\eta)^{nm-u})}{K(\\lambda)K(\\eta)}  \\text{ for }  u = 0, 1, 2, ..., nm
```
where K(λ) and K(η) are the normalizing constants for the λ and η parameters respectively:
```math
K(x) = \\sum_{i=0}^{nm} w_i(1-x)^i
```
"""
function eta(swil::uniSMW)::Float64
	return swil.param[2]
end

function prtuniSMW(io::IO, swil::uniSMW)
	print(io, "ShftWilcoxon(n=", swil.n, ", m=", swil.m, ",[λ=", swil.param[1], ", η=", swil.param[2], "]) exact=", swil.exact)
end


Base.show(io::IO, swil::uniSMW) = prtuniSMW(io, swil)

export graphique!
"""
	function graphique!(swil::uniSMW, couleur:: Symbol)
"""
function graphique!(swil::uniSMW, couleur:: Symbol)
	origine = range(minimum(swil), step=1, stop=maximum(swil))
	abcisse = zeros(Float64, length(origine))
	for i in minimum(swil):maximum(swil)
		abcisse[i+1] = pdf(swil, i)
	end
	etiquette = "λ=" * string(round(lambda(swil), sigdigits=4)) * " η=" * string(round(eta(swil), sigdigits=4))
	bar!(origine, abcisse, label=etiquette, color = couleur)
end

function Distributions.pdf(swil::Union{uniMW, uniSMW}, x::Real)
	if x != trunc(x) 
		return 0
	end
	if Distributions.insupport(swil, x) == false
		return 0.0
	end
	k = Integer(trunc(x))
	if k == 0
		return swil.cdf[1]
	else
		return swil.cdf[k+1]- swil.cdf[k]
	end
end

function Distributions.pdf(swil::Union{uniMW, uniSMW})::Vector{Float64}
	w = zeros(Float64, size(swil.cdf)[1])
	w[1] = swil.cdf[1]
	for k in (minimum(swil)+1):maximum(swil)
		w[k+1] = swil.cdf[k+1] - swil.cdf[k]
	end
	return w
end

function negpdf(param::Vector{Float64}, wil::uniMW, u::Int)
	swil = uniSMW(wil, param)
	value = -Distributions.pdf(swil, u)
	return value
end

function negpdf(param::Vector{Float64}, wil1::uniMW, k1::Int, wil2::uniMW, k2::Int)
	swil1 = uniSMW(wil1, param)
	swil2 = uniSMW(wil2, param)
	value = -(Distributions.pdf(swil1, k1) * Distributions.pdf(swil2, k2))
	return value
end

function Base.getindex(swil::Union{uniMW, uniSMW}, k::Int)
	if Distributions.insupport(swil, k) == true
		return Distributions.pdf(swil, k)
	else
		return 0.0
	end
end

function Base.rand(rng::AbstractRNG, swil::Union{uniMW, uniSMW})
	x = rand(rng, 1)[1]
	k = minimum(swil)
	while cdf(swil, k) < x
		k += 1
	end
	return k
end

function Base.rand(rng::AbstractRNG, swil::Union{uniMW, uniSMW}, t::Int)::Vector{Int}
	sample = zeros(Int, t)
	x = rand(rng, t)
	while t > 0
		k = minimum(swil)
		while cdf(swil, k) < x[t]
			k += 1
		end
		sample[t] = k
		t -= 1
	end
	return sample
end

sampler(swil::Union{uniMW, uniSMW}) = swil

function Distributions.logpdf(swil::Union{uniMW, uniSMW}, x::Real)
	if insupport(swil, x) == false 
		return -Inf
	end
	if x != trunc(x)
		return -Inf
	end
	k = Int(trunc(x))
	p = pdf(swil, k)
	return log(p)
end

function Distributions.cdf(swil::Union{uniMW, uniSMW}, x::Real)
	k = Int(trunc(x))
	if k > maximum(swil) return 1.0 end
	if k < minimum(swil) return 0.0 end
	return swil.cdf[k+1]
end

function Distributions.quantile(swil::Union{uniMW, uniSMW}, q::Real)
	if (q < 0) || (q > 1) return NaN end
	if q == 0 return minimum(swil) end
	if q == 1.0 return maximum(swil) end
	for k in minimum(swil):maximum(swil)
		if cdf(swil, k) >= q
			return k
		end
	end 
	return maximum(swil)
end

function Base.minimum(swil::Union{uniMW, uniSMW})::Int
	return 0
end

function Base.maximum(swil::Union{uniMW, uniSMW})::Int
	return(swil.n*swil.m)
end

function Distributions.insupport(swil::Union{uniMW, uniSMW}, x::Real)
	if x < minimum(swil) || x > maximum(swil) 
			return false
	end
	return true
end

function Distributions.insupport(swil::Union{uniMW, uniSMW}, x::Vector{Real})
	for y in x
		if y < minimum(swil) || y > maximum(swil) 
			return false
		end
	end
	return true
end

function Statistics.mean(swil::uniSMW)
	moy = 0.0
	for k in minimum(swil):maximum(swil)
		moy += k*pdf(swil, k)
	end
	return moy
end

function Distributions.var(swil::uniSMW)
	moy = Statistics.mean(swil)
	var = 0.0
	for k in minimum(swil):maximum(swil)
		var += (k-moy)*(k-moy)*pdf(swil, k)
	end
	return var
end

function Distributions.modes(swil::uniSMW)
	m = zeros(Float64, 1)
	m[1] = mode(swil)
	return m
end

function Distributions.mode(swil::uniSMW)::Int
	max = 0.0
	mode = 0
	for k in minimum(swil):maximum(swil)
		if pdf(swil, k) > max
			mode = k
			max = pdf(swil, k)
		end
	end
	return mode
end

function Distributions.skewness(swil::uniSMW)
	skew = 0.0
	moy = Statistics.mean(swil)
	for k in minimum(swil):maximum(swil)
		skew += (k-moy)*(k-moy)*(k-moy)*pdf(swil, k)
	end
	vari = var(swil)
	skew = skew/(vari^(3.0/2.0))
	return skew
end

function Distributions.kurtosis(swil::Union{uniMW, uniSMW}, excess::Bool)
	quad = 0.0
	moy = Statistics.mean(swil)
	for k in minimum(swil):maximum(swil)
		quad += (k-moy)*(k-moy)*(k-moy)*(k-moy)*pdf(swil, k)
	end
	vari = var(swil)
	quad = quad/(vari*vari)
	if excess == true
		quad -= 3.0
	end
	return quad
end

function Distributions.entropy(swil::Union{uniMW, uniSMW}, b::Real)
	entrop = 0.0
	for k in minimum(swil):maximum(swil)
		entrop += pdf(swil, k)*log(b, pdf(swil, k))
	end
	return entrop
end

function Distributions.mgf(swil::Union{uniMW, uniSMW}, t::Real)
	mgf = 0.0
	for u in minimum(swil):maximum(swil)
		mgf += exp(t*u)*pdf(swil, t)
	end
	return mgf
end

function Distributions.cf(swil::Union{uniMW, uniSMW}, t::Real)::Complex
	charact = ComplexF64(0.0, 0.0)
	for u in minimum(swil):maximum(swil)
		charact += exp(Complex(0.0, 1.0)*Complex(t, 0.0)*Complex(u, 0.0))
	end
	return charact
end

#
# Multivariate version
#

function multiMWvalid(r::Vector{Int64}, n::Vector{Int64})::Bool
	K = size(r)[1]
	if K != size(n)[1] 
		return false 
	end
	if sum(n .>= 0) != K 
		return false 
	end
	if sum(r .>= 0) != K 
		return false 
	end
	N = sum(n)
	R = sum(r)
	if R != Int64(N*(N+1)/2) 
		return false 
	end
	return true
end

export multiMW
"""
	struct multiMW <: DiscreteMultivariateDistribution
"""
struct multiMW <: DiscreteMultivariateDistribution
	n::Vector{Int64}
	pdf::Array{Float64}
    exact::Bool
	function multiMW(n::Vector{Int64}, exact::Bool)
		if sum(n .== 0) != 0
			return nothing
		end
		if exact == true
			pdf = multiMWpdf(n)
			pdf = pdf ./ sum(pdf)
		 	new(n, pdf, true)
		else
			pdf = approxmultiMWpdf(n)
		 	new(n, pdf, false)
		end
	end
	function multiMW(n::Vector{Int64})
		multiMW(n, true)
	end
end

export multiSMW
"""
	struct multiSMW <: DiscreteMultivariateDistribution
"""
struct multiSMW <: DiscreteMultivariateDistribution
	n::Vector{Int64}
	pdf::Array{Float64}
	K::Float64
	lambda_eta::Array{Vector{Float64}}
    exact::Bool
	function multiSMW(n::Vector{Int64}, lambda_eta::Array{Vector{Float64}}, exact::Bool)
		if sum(n .== 0) != 0
			return nothing
		end
		if exact == true
			pdf = multiMWpdf(n)
			pdf = pdf ./ sum(pdf)
			if checkparam(lambda_eta, size(n)[1]) == true
				K = shiftMWpdf!(n, lambda_eta, pdf)
		 		new(n, pdf, K, lambda_eta, true)
			else
				return nothing
			end
		else
			pdf = approxmultiMWpdf(n)
			if checkparam(lambda_eta, size(n)[1]) == true
				K = shiftMWpdf!(n, lambda_eta, pdf)
		 		new(n, pdf, K, lambda_eta, false)
			else
				return nothing
			end
		end
	end
	function multiSMW(n::Vector{Int64}, lambda_eta::Array{Vector{Float64}})
		return multiSMW(n, lambda_eta, true)
	end
	function multiSMW(multimw::multiMW, lambda_eta::Array{Vector{Float64}})
		n = copy(multimw.n)
		pdf = copy(multimw.pdf)
		if checkparam(lambda_eta, size(n)[1]) == true
			K = shiftMWpdf!(n, lambda_eta, pdf)
			println("valeur de K=", K)
		 	new(n, pdf, K, lambda_eta, multimw.exact)
		end
	end
end

function prtmultiMW(io::IO, multimw::multiMW)
	print(io, "MultivariateMW(n=", multimw.n, ") exact=", multimw.exact)
end

Base.show(io::IO, multimw::multiMW) = prtmultiMW(io, multimw)

function prtmultiSMW(io::IO, multismw::multiSMW)
	print(io, "ShftedMultivariateMW(n=", multismw.n, " [lambda, eta]=", multismw.lambda_eta, " K=", multismw.K, ") exact=", multismw.exact)
end

Base.show(io::IO, multismw::multiSMW) = prtmultiSMW(io, multismw)

function checkparam(lambda_eta::Array{Vector{Float64}}, K::Int64)
	if size(lambda_eta)[1] != K
		return false
	end
	for i in 1:K 
		if size(lambda_eta[i])[1] != 2 
			return false 
		end
		if lambda_eta[i][1] < 0.0 || lambda_eta[i][1] > 1.0 || lambda_eta[i][2] < 0.0 || lambda_eta[i][2] > 1.0
			return false
		end
		if (lambda_eta[i][1] * lambda_eta[i][2]) != 0
			return false
		end
	end
	return true
end

function shiftMWpdf!(n::Vector{Int64}, lambda_eta::Array{Vector{Float64}}, pdf::Array{Float64})
	I = size(lambda_eta)[1]
	N = sum(n)
	sumRmax = Int64(N*(N+1)/2)
	for j in 1:length(pdf)
		coord = collect(Tuple(CartesianIndices(pdf)[j])) 
		#coord = coord .- 1 # shift to 0 based values (again!)
		for i in 1:I
			max = n[i] * (N - n[i]) # the equivalent of n*m for the one dimensional case.
			pdf[coord...] = pdf[coord...] * (1.0 - lambda_eta[i][1])^(coord[i]-1) * (1.0 - lambda_eta[i][2])^(max - coord[i] + 1)
		end
		max = n[I] * (N - n[I]) 
		coordI = sumRmax - sum(coord) # to get the last value of U
		pdf[coord...] = pdf[coord...] * (1.0 - lambda_eta[I][1])^(coordI-1) * (1.0 - lambda_eta[I][2])^(max - coordI + 1)
	end
	K = sum(pdf)
	inverse = 1.0 / K
	pdf .*= inverse
	return K
end

function Base.minimum(mwil::Union{multiMW, multiSMW}, i::Int)::Int
	return 0
end

function Base.maximum(mwil::Union{multiMW, multiSMW}, i::Int)::Int
	N = sum(mwil.n)
	return(mwil.n[i]*(N-mwil.n[i]))
end

function Distributions.length(d::Union{multiMW, multiSMW})::Int
	return size(d.n)[1]
end

function Distributions.size(d::Union{multiMW, multiSMW})::Int
	return (size(d.n)[1],)
end

function Distributions.eltype(d::Union{multiMW, multiSMW})::Int
	return (eltype(d.n))
end

function Distributions.mean(d::multiMW)::Vector{Float64}
	N = sum(d.n)
	m = N .- d.n 
	m = m ./ 2
	moyenne = n .* m
	return moyenne
end

function Distributions.mean(d::multiSMW)::Vector{Float64}
	I = size(d.n)[1]
	mu = zeros(Float64, I)
	for j in 1:length(d.pdf)
		coord = collect(Tuple(CartesianIndices(d.pdf)[j])) 
		for i1 in 1:I
			mu[i1] += (coord[i1]-1) * pdf[coord...]
		end
	end
	return mu
end

function Distributions.var(d::multiMW)::Vector{Float64}
	n2 = Float64.(d.n)
	N = sum(n2)
	m = N .- Float64.(n2)
	variance = (n2 .*m) .* (n2 .+ m .+ 1) ./ 12
	return variance
end

function Distributions.var(d::multiSMW)::Vector{Float64}
	I = size(d.n)[1]
	variance = zeros(Float64, I)
	for j in 1:length(d.pdf)
		coord = collect(Tuple(CartesianIndices(d.pdf)[j])) 
		for i in 1:I
			mu[i] += (coord[i]-1) * pdf[coord...]
		end
	end
	mu = mean(d)
	for i in 1:I
		variance[i] += (mu[i] * mu[i])
	end
	return variance
end

function Distributions.std(d::Union{multiMW, multiSMW})::Vector{Float64}
	variance = var(d)
	standarddeviation = sqrt.(variance)
	return standarddeviation
end

function Distributions.cov(d::Union{multiMW, multiSMW})::Array{Float64}
	I = size(d.n)[1]
	sigma = zeros(Float64, I, I)
	for j in 1:length(d.pdf)
		coord = collect(Tuple(CartesianIndices(d.pdf)[j])) 
		for i1 in 1:I
			for i2 in 1:I
				sigma[i1,i2] += (coord[i1]-1) * (coord[i2]-1) * pdf[coord...]
			end
		end
	end
	mu = mean(d)
	for i1 in 1:I
		for i2 in 1:I
			sigma[i1,i2] -= (mu[i1] * mu[i2])
		end
	end
	return sigma
end

function Distributions.cor(d::Union{multiMW, multiSMW})::Array{Float64}
	I = size(d.n)[1]
	sigma = cov(d)
	standard = std(d)
	for i1 in 1:I
		for i2 in 1:I
			sigma[i1,i2] /= (standard[i1] * standard[i2])
		end
	end
	return sigma
end

function Distributions.entropy(d::Union{multiMW, multiSMW})
	entropy = 0.0
	descartes = CartesianIndices(d.pdf)
	for j in 1:length(d.pdf)
		entropy -= descartes[j] * log(descartes[j])
	end
	return entropy
end

function Distributions.insupport(d::Union{multiMW,multiSMW}, x::AbstractArray)::Bool
	if size(x)[1] != length(d) 
		return false
	end
	N = sum(d.n)
	N2 = sum(n .* n)
	maxU = Int64.((n .* (N .- n)) ./ 2)
	sumUmax = Int64((N^2 - N2) / 2)
	if isa(x, Vector) == true
		if sum(x) != sumUmax
			return false
		end
		for i in 1:length(d)
			if (x[i] < 0) || (x[i] > maxU[i])
				return false
			end
		end
	else
		for j in 1:size(x)[2]
			if sum(x[:,j]) != sumUmax
				return false
			end
		end
		for i in 1:length(d)
			if (x[i,j] < d.min[i]) || (x[i,j] > d.max[i])
				return false
			end
		end
	end
	return true
end

function Distributions.pdf(d::Union{multiMW,multiSMW}, x::AbstractArray)
	if eltype(x) != Int
		return 0.0
	end
	#
	# Beware, x has to be shifted by 1 
	#
	y = x .+ 1
	if insupport(d, x) == true
		if isa(x, Vector) == true
			z = d.pdf[y...]
		else
			z = Vector{Int}(undef, size(x)[2])
			for j in 1:size(y)[2]
				z[j] = d.pdf[y[:j]...]
			end
		end
	else
		return 0.0
	end
	return z
end

function Distributions.logpdf(d::Union{multiMW,multiSMW}, x::AbstractArray)
	z = pdf(d, x)
	if z isa(float) 
		if z > 0.0
			z = log(z)
		else
			return -Inf 
		end
	else
		for i in 1:size(z)[1]
			z[i] = log(z[i])
		end
	end
	return z
end

function prepareMWpdf(n::Vector{Int64})
	K = size(n)[1]
	if sum(n .>= 0) != K 
		println(stderr, "There are null values in vector n")
		return nothing 
	end
	N = sum(n)
	ranksum = zeros(Int64, K)
	volume = 1
	min = zeros(Int64, K)
	max = zeros(Int64, K)
	dims = zeros(Int64, K-1)
	globalmin = 1.0
	for i in 1:K
		min[i] = Integer(n[i]*(n[i]+1)/2)
		max[i] = Integer(n[i]*(N-((n[i]-1)/2)))
		if i < K 
			dims[i] = max[i] - min[i] + 1
			volume *= dims[i] 
		end
		globalmin *= min[i]
	end
	W = zeros(Float64, dims...) 
	return ranksum, min, max, W
end

export multiMWpdf
"""
"""
function multiMWpdf(n::Vector{Int64})
	ranksum, min, max, W = prepareMWpdf(n)
	K = size(n)[1]
	N = sum(n)
	sumRmax = Int64(N*(N+1)/2)
	grandtotal = 0.0
	for j in 1:length(W)
		coord = collect(Tuple(CartesianIndices(W)[j]))
		somme = 0
		for i in 1:(K-1)
			ranksum[i] = coord[i] + min[i] - 1
			somme += ranksum[i]
		end
		ranksum[K] = sumRmax - somme 
		acceptable = true
		for k in 1:K
			if ((ranksum[k] < min[k]) || (ranksum[k] > max[k]))
				acceptable = false
			end
		end
		if acceptable == true
			#print(" ", ranksum)
			total = multiMWrecur(copy(ranksum), copy(n))
			grandtotal += total
			W[coord...] = total # <- values are put at "coord". This is equivalent to U+1
		end
	end
	if grandtotal != multinomial(n...)
		println(stderr, "multinomial(n...)=", multinomial(n...), " vs computed=", grandtotal)
	end
	return W
end

function approxmultiMWpdf(n::Vector{Int64})
	Ustat, min, max, W = prepareMWpdf(n)
	K = size(n)[1]
	N = sum(n)
	N2 = sum(n .* n)
	m = n ./ N
	normalmean = (n .* (N .- n)) .* 0.5 # expected value of U[i] = n[i]*(N-n[i])/2
	covnormal = (Diagonal(m) - m*transpose(m)) .* sqrt(N^3/12)
	#
	# We now truncate tris to K-1 dimension because the distribution is singular
	#
	meantrunc = normalmean[1:K-1]
	covtrunc = covnormal[1:K-1, 1:K-1]
	approximatmultiMW = MvNormal(meantrunc, covtrunc)
	sumUmax = Int64((N^2 - N2) / 2) #Int64(N*(N+1)/2)
	for j in 1:length(W)
		coord = collect(Tuple(CartesianIndices(W)[j]))
		somme = 0
		for i in 1:(K-1)
			Ustat[i] = coord[i] - 1
			somme += Ustat[i]
		end
		Ustat[K] = sumUmax - somme # we still need to compute the resulting sum of ranks to make sure it sums to sumRmax
		acceptable = true
		for k in 1:K
			if ((Ustat[k] < 0) || (Ustat[k] > n[k]*(N-n[k])))
				acceptable = false
			end
		end
		if acceptable == true
			Ustattrunc = Ustat[1:K-1]
			total = pdf(approximatmultiMW, Ustattrunc)
			W[coord...] = total
		end
	end
	
	inverse = 1.0 / sum(W)
	W .*= inverse
	return W
end

function approxmultiMWpdf2(n::Vector{Int64})
	Ustat, min, max, A = prepareMWpdf(n)
	I = size(n)[1]
	N = sum(n)
	N2 = sum(n .* n)
	v = n[1:I-1] ./ N
	average = Vector{Float64}(undef, I-1)
	stddev = Vector{Float64}(undef, I-1)
	for i in 1:I-1
		average[i] = Float64(n[i]*m[i]/2)
		stddev[i] = sqrt(Float64(n[i]*m[i](n[i]+m[i]+1)/12))
	end
	covnormal = (Diagonal(v) - v*transpose(v)) .* sqrt(N^3/12)
	chol = cholesky(covnormal)
	W = vector{uniMW}(undef, I-1)
	for i in 1:I-1
		W[i] = uniMW(n[i], m[i])
	end
	D = Vector{Float64}(undef, I-1)
	E = Vector{Float64}(undef, I-1)
	F = Vector{Int64}(undef, I-1)
	probac = 0.0
	for j in 1:length(A)
		coord = collect(Tuple(CartesianIndices(A)[j])) 
		probac = 0.0
		for i in 1:I-1
			probac *= pdf(W[i], coord[i])
		end
		for i in 1:I-1
			D[i] = (Float64(coord[i]) - average[i]) / stddev[i]
		end
		for i1 in 1:I-1
			E[i1] = 0.0
			for i2 in 1:I-1
				E[i1] += D[i2] * chol[i1,i2]
			end
		end
		for i in 1:I-1
			D[i] = average[i] + (E[i] * stddev[i])
		end
		for i in 1:I-1
			F[i] = Int64(round(D[i]))
		end
		A[F...] +=probac
	end
	return A
end

export multiMWrecur
"""
	function multiMWrecur(r::Vector{Int64}, n::Vector{Int64})::Int64
"""
function multiMWrecur(r::Vector{Int64}, n::Vector{Int64})::Int64 # en fait c'est la fonction pdf
	if prod(r .* n) == 0
		println(stderr, "no nul values are allowed in r or n !")
		return 0
	end
	K = size(n)[1]
	N = sum(n)
	if sum(r) != Integer(N*(N+1)/2)
		println(stderr, "the sum of r is not equal to N(N+1)/2 !")
		println(stderr, "         r=", r, "; n=", n, "; total=", total)
		return 0
	end
	total = Int64(0)
	if K == 2 # c'est une Wilcoxon dans ce cas
		n1 = n[1]
		m1 = n[2]
		u1 = r[1] - Integer(n1*(n1+1)/2) 
		if !((u1 < 0) || (u1 > n1*m1))
			total += uniMWrecur(n1, m1, u1)
		end
	else
		for i in 1:K
			ra = r[i]
			na = n[i]
			r[i] =  r[i] - N
			n[i] = n[i] - 1
			if ((r[i] > 0) && (n[i] > 0))
				r2 = copy(r) 
				n2 = copy(n)
				total += multiMWrecur(r2, n2)
				r2 = nothing
				n2 = nothing
			else
				if ((r[i] == 0) && (n[i] == 0)) # il faut reduire la taille des vecteur
					r2 = zeros(Int64, K-1)
					n2 = zeros(Int64, K-1)
					l = 1
					for j in 1:K
						if j != i
							r2[l] = r[j]
							n2[l] = n[j]
							l += 1
						end
					end
					total += multiMWrecur(r2, n2)
					r2 = nothing
					n2 = nothing
				end
			end
			r[i] = ra
			n[i] = na 
		end
	end
	#println("r=", r, "; n=", n, "; total=", total)
	return total
end

#
# Parameter estimation for shifted uniSMW
#

#=
function slikelihood(param::Vector{Float64}, wil::uniMW, k::Integer)::Float64
	swil = uniSMW(wil, param)
	return(Distributions.pdf(swil, k))
end

function someslikelihood(wil::uniMW, k::Integer, nb_step::Integer)
	increment = 10.0/Float64(nb_step-1)
	likelihoods = zeros(Float64, nb_step+1)
	lambdas = zeros(Float64, nb_step+1)
	lambdas[1] = 0.0
	likelihoods[1] = Distributions.pdf(wil, k)
	i = 2
	for step in -10:increment:0
		lambdas[i] = exp(step)
		swil = uniSMW(wil, [lambdas[i], 0.0])
		likelihoods[i] = Distributions.pdf(swil, k)
		i += 1
	end
	return(lambdas, likelihoods)
end
=#

function altpdf(zeta::Float64, wil::uniMW, u::Int)
	if abs(zeta) > LIMITETHRESHOLD
		return LIMITE
	end
	param = [0.0, 0.0]
	if zeta < 0 
		param[2] = -zeta
	else
		param[1] = zeta
	end
	return (negpdf(param, wil, u))
end

function altpdf(zeta::Float64, wil1::uniMW, k1::Int, wil2::uniMW, k2::Int)
	if abs(zeta) > LIMITETHRESHOLD
		return LIMITE
	end
	param = [0.0, 0.0]
	if zeta < 0 
		param[2] = -zeta
	else
		param[1] = zeta
	end
	return (negpdf(param, wil1, k1, wil2, k2))
end

export estimate
"""
	function estimate(n::Int, m::Int, U::Int)

This method will return a vector of two Float64 numbers containing the maximum likelihood 
estimated values of the shift parameters for two set of ranked observations with size 'n' and 'm' 
respecively when the observed Mann-Whitney statistic equal 'k'. The value of the likelyhood 
with those estimates can then be computed using the parameters.

Usage:

	param = estimate(n, m, u)
	swil = uniSMW(n, m, param)
	likelihood = pdf(swil, u)

	function estimate(n1::Int, m1::Int, u1::Int, n2::Int, m2::Int, u2::Int)

Returns the joint maximum likelihood estimator of two shifted uniMW distributions when the observed values 
are k1 and k2. n1 and m1 are the parameter of the first distribution while n2, m2 are those of the 
second distribution. It retruns a vector of two parameters: [λ, η]

	function estimate(wil1::uniMW, u1::Int, wil2::uniMW, u2::Int)

Same as the first use but two uniMW distributions are passed as arguments instead of n1,m1,n2,m2. This
is a bit faster since the uniMW distributions do not have to be generated as in the first method.
"""
function estimate(n::Int, m::Int, U::Int)
	wil = uniMW(n, m)
	estimate(wil, U)
end

function estimate(wil::uniMW, U::Int)
	param = [0.0, 0.0]
	if U == 0
		param = [LIMITE, 0.0]
		return(param)
	end
	if U == maximum(wil)
		param = [0.0, LIMITE]
		return(param)
	end
	zeta = 0.0
	res = optimize(zeta -> altpdf(zeta, wil, U), -LIMITE , LIMITE) 
	if (abs(res.minimizer) < 0.00000001)
		zeta = 0.0
	else
		zeta = res.minimizer
	end
	if zeta < 0.0
		if zeta < -LIMITETHRESHOLD
			param[2] = LIMITE
		else
			param[2] = - zeta
		end
	else
		if zeta > LIMITETHRESHOLD
			param[1] = LIMITE
		else
			param[1] = zeta
		end
	end
	return(param)
end

function estimate(wil::uniMW, Us::Vector{Int})
	params = Matrix{Float64}(undef, size(Us)[1], 2)
	i = 1
	for U in Us
		param = estimate(wil, U)
		params[i,1] = param[1]
		params[i,2] = param[2]
	end
	return params
end

function estimate(n1::Int, m1::Int, U1::Int, n2::Int, m2::Int, U2::Int)
	wil1 = uniMW(n1, m1)
	wil2 = uniMW(n2, m2)
	return estimate(wil1, U1, wil2, U2)
end

function estimate(wil1::uniMW, U1::Int, wil2::uniMW, U2::Int)
	zeta = 0.0
	res = optimize(zeta -> altpdf(zeta, wil1, U1, wil2, U2), -LIMITE , LIMITE) 
	if (abs(res.minimizer) < 0.00000001)
		zeta = 0.0
	else
		zeta = res.minimizer
	end
	param = [0.0, 0.0]
	if zeta < 0.0
		if zeta < -LIMITETHRESHOLD
			param[2] = LIMITE
		else
			param[2] = - zeta
		end
	else
		if zeta > LIMITETHRESHOLD
			param[1] = LIMITE
		else
			param[1] = zeta
		end
	end
	return(param)
end

#
# Approximate estimation 
#

export approxestimate
"""
	function approxestimate(n::Int, m::Int, U::Int)
"""
function approxestimate(n::Int, m::Int, U::Int)
	param = [0.0, 0.0]
	denominator = n*m*(n+m+1)
	if U < n*m/2.0
		numerator = 12.0*(U - (n*m/2.0))
		param[1] = 1.0 - exp(numerator/denominator)
	else
		if U > n*m/2.0
			numerator = 12.0*((n*m/2.0) - U)
			param[2] = 1.0 - exp(numerator/denominator)
		end
	end
	return param
end

function approxestimate(wil::uniMW, U::Int)
	return approxestimate(wil.n, wil.m, U)
end

export allestimate
"""
	function allestimate(wil::uniMW)

Will compute the complete table of likelihood estimates based on the 
provided Wilcoxon distribution. 
Returns a (nm+1) X 4 array with columns U, λ, η and P(U)
"""
function allestimate(wil::uniMW)
	params = Matrix{Float64}(undef, maximum(wil)-minimum(wil)+1, 4)
	for U in minimum(wil):maximum(wil)
		parametres = estimate(wil, U)
    	parametres[1] = round(parametres[1], sigdigits=5)
    	parametres[2] = round(parametres[2], sigdigits=5)
    	params[U + 1, 1] = Float64(U)
    	params[U + 1, 2] = parametres[1]
    	params[U + 1, 3] = parametres[2]
    	swil = uniSMW(wil, parametres)
    	params[U + 1, 4] = round(pdf(swil, U), sigdigits=5)
	end
	return params
end

export lambdaexpected
"""
	function lambdaexpected(lambda::Float64, wil::uniMW)

Computes the expected value of the maximum likelihood estimator for a given value of λ.
The table of all estimated values is created and then the expected value is computed using the "real" value of 
lambda.
"""
function lambdaexpected(lambda::Float64, wil::uniMW)
	table = allestimate(wil)
	assumedrealparam = [lambda, 0.0]
	expectedparam = [ 0.0, 0.0]
	swil = uniSMW(wil, assumedrealparam)
	for u in minimum(wil):maximum(wil)
		expectedparam[1] += table[u + 1, 2] * pdf(swil, u)
		expectedparam[2] += table[u + 1, 3] * pdf(swil, u)
	end
	return expectedparam
end

#
# Hypothesis testing for 2x2 design
#

export ANORA2x2
"""
	function ANORA2x2(n1::Int, m1::Int, k1::Int, n2::Int, m2::Int, k2::Int)

Performs a rank analysis on a 2 X 2 factorial experiment. The result is displayed in 
a ranks analysis table

```julia-repl
julia> df = DataFrame(F1 = [0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1], F2 = [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1], 
       Y = [18.2,18.9,12.9,14.4,27.2,24.0,22.4,22.5,15.9,14.5,15.1,14.2,41.0,43.9,36.3,39.9])
	   ANORA2x2(df, @formula(Y ~ F1 + F2 + F1*F2))
```

"""
function ANORA2x2(df::DataFrame, formule::FormulaTerm, outputtype=:text)
	rankinfo = extractANORA2x2(df, formule.lhs.sym, formule.rhs[1].sym, formule.rhs[2].sym)
	#println(rankinfo)
	rankanalysis = calculANORA2x2(rankinfo)
	#println(rankanalysis)
	presentANORA2x2(rankinfo, rankanalysis, formule.lhs.sym, formule.rhs[1].sym, formule.rhs[2].sym, outputtype)
	rankinfo = extractANORA2x2(df, formule.lhs.sym, formule.rhs[2].sym, formule.rhs[1].sym)
	#println(rankinfo)
	rankanalysis = calculANORA2x2(rankinfo)
	#println(rankanalysis)
	presentANORA2x2(rankinfo, rankanalysis, formule.lhs.sym, formule.rhs[2].sym, formule.rhs[1].sym, outputtype)
end

function extractANORA2x2(originaldf::DataFrame, reponse::Symbol, fixedfactor::Symbol, acrossfactor::Symbol)
	df = deepcopy(originaldf)
	acrossvalues = unique(df[!, acrossfactor])
	fixedvalues = unique(df[!, fixedfactor])
	df_f1_0 = subset(df, acrossfactor => x-> x .== acrossvalues[1])
	acrossvalues = unique(df[!, acrossfactor])
	df_f1_0.R = ordinalrank(df_f1_0[! , reponse])
	df_f1_0_f2_0 = subset(df_f1_0, fixedfactor => x -> x .== fixedvalues[1])
	n1 = size(df_f1_0_f2_0)[1]
	m1 = size(df_f1_0)[1] - n1
	u1 = sum(df_f1_0_f2_0.R) - Integer((n1*(n1+1)/2))

	df_f1_1 = subset(df, acrossfactor => x-> x .== acrossvalues[2])
	df_f1_1.R = ordinalrank(df_f1_1[! , reponse])
	df_f1_1_f2_0 = subset(df_f1_1, fixedfactor => x -> x .== fixedvalues[1])
	n2 = size(df_f1_1_f2_0)[1]
	m2 = size(df_f1_1)[1] - n2
	u2 = sum(df_f1_1_f2_0.R) - Integer((n2*(n2+1)/2))
	return (;n1, m1, u1,  n2, m2, u2, fixedvalues, acrossvalues)
end

function calculANORA2x2(rankinfo::NamedTuple)
	willy1 = uniMW(rankinfo.n1, rankinfo.m1)
	parametres1 = estimate(willy1, rankinfo.u1)
	swilly1 = uniSMW(willy1, parametres1)
	like1 = pdf(swilly1, rankinfo.u1)
	p_value1 = twosideduniMW(willy1, rankinfo.u1)
	willy2 = uniMW(rankinfo.n2, rankinfo.m2)
	parametres2 = estimate(willy2, rankinfo.u2)
	swilly2 = uniSMW(willy2, parametres2)
	like2 = pdf(swilly2, rankinfo.u2)
	p_value2 = twosideduniMW(willy2, rankinfo.u2)
	parametresc = estimate(willy1, rankinfo.u1, willy2, rankinfo.u2)
	loglikeli, probloglikeli = analyseANORA2x2(rankinfo.n1, rankinfo.m1, rankinfo.n2, rankinfo.m2, like1, like2, parametresc)
	minuslogratio = loglikeli[rankinfo.u2+1, rankinfo.u1+1]
	p_valuec = 0.0
	for x1 in 0:(rankinfo.n1*rankinfo.m1)
		for x2 in 0:(rankinfo.n2*rankinfo.m2)
			if loglikeli[x2+1, x1+1] >= minuslogratio
				p_valuec += probloglikeli[x2+1, x1+1]
			end
		end
	end
	return (;parametres1, like1, p_value1, parametres2, like2, p_value2, parametresc, minuslogratio, p_valuec)
end

function presentANORA2x2(rankinfo::NamedTuple, rankanalysis::NamedTuple, response::Symbol, fixedfactor::Symbol, acrossfactor::Symbol, outputtype=:text)
	ANORA = zeros(Float64, 3,5)
	ANORA[1,1] = rankinfo.u1
	ANORA[1,2] = rankanalysis.parametres1[1]
	ANORA[1,3] = rankanalysis.parametres1[2]
	ANORA[1,4] = -log(rankanalysis.like1)
	ANORA[1,5] = rankanalysis.p_value1
	ANORA[2,1] = rankinfo.u2
	ANORA[2,2] = rankanalysis.parametres2[1]
	ANORA[2,3] = rankanalysis.parametres2[2]
	ANORA[2,4] = -log(rankanalysis.like2)
	ANORA[2,5] = rankanalysis.p_value2
	ANORA[3,2] = rankanalysis.parametresc[1]
	ANORA[3,3] = rankanalysis.parametresc[2]
	ANORA[3,4] = rankanalysis.minuslogratio
	ANORA[3,5] = rankanalysis.p_valuec
	titre = "2x2 ANORA, Response=" * string(response) * ", Fixed factor=" * string(fixedfactor) * ", Across factor=" * string(acrossfactor)
	pretty_table(
		ANORA;
		column_labels = ["U", "λ", "η", "-log(L)", "p-value"],
    	row_labels = [string(fixedfactor) * " = " * string(rankinfo.fixedvalues[1]), string(fixedfactor) * " = " * string(rankinfo.fixedvalues[2]), "Combined"],
    	title = titre,
		backend = outputtype
    )
	print("\n")
end

function analyseANORA2x2(n1::Int, m1::Int, n2::Int, m2::Int, like1::Float64, like2::Float64, parametresc::Vector{Float64})
	loglikeli = zeros(Float64, (n2*m2)+1, (n1*m1)+1)
	probloglikeli = zeros(Float64, (n2*m2)+1, (n1*m1)+1)
	willy1 = uniMW(n1, m1)
	willy2 = uniMW(n2, m2)
	loglike1_2 = log(like1) + log(like2)
	swilly1c = uniSMW(willy1, parametresc)
	swilly2c = uniSMW(willy2, parametresc)
	for u1 in 0:(n1*m1)
		for u2 in 0:(n2*m2)
			like1c = pdf(swilly1c, u1)
			like2c = pdf(swilly2c, u2)
			minuslogratio = loglike1_2 - (log(like1c) + log(like2c))
			loglikeli[u2+1, u1+1] = minuslogratio
			probloglikeli[u2+1, u1+1] = like1c * like2c
		end
	end
	#println("somme des prob = ", sum(probloglikeli))
	return (loglikeli, probloglikeli)
end


export twosideduniMW
"""
	function twosideduniMW(wil::uniMW, k::Int)::Float64

Performs a two-sided Wilcoxon-Mann-Whitney test of ranks
"""
function twosideduniMW(will::uniMW, u::Int)::Float64
	if u == mean(will) 
		return 1 
	end
	if u > mean(will)
		pvalue = 1 - cdf(will, u)
		pvalue += cdf(will, maximum(will)-u)
	else
		pvalue = cdf(will, u)
		pvalue += 1 - cdf(will, maximum(will)-u)
	end
	return pvalue
end

#
# Parameter estimation for multiSMW 
#

function negpdf(params::Array{Vector{Float64}}, wil::multiMW, u::Vector{Int})
	smwil = multiSMW(wil, params)
	value = -Distributions.pdf(smwil, u)
	return value
end

function negpdf(params::Array{Vector{Float64}}, mwil1::multiMW, u1::Vector{Int}, mwil2::multiMW, u2::Vector{Int})
	smwil1 = multiSMW(mwil1, params)
	smwil2 = multiSMW(mwil2, params)
	value = -(Distributions.pdf(smwil1, u1) * Distributions.pdf(smwil2, u2))
	return value
end

function altpdf(zeta::Vector{Float64}, mwil::multiMW, u::Vector{Int})
	if sum(abs.(zeta) .> LIMITETHRESHOLD) != 0
		return LIMITE
	end
	params = Array{Vector{Float64}}(undef, size(zeta)[1])
	for i in 1:size(zeta)[1] 
		params[i] = zeros(Float64, 2) 
		if zeta[i] < 0 
			parms[i][2] = -zeta
		else
			params[i][1] = zeta
		end
	end
	return (negpdf(param, mwil, u))
end

function altpdf(zeta::Vector{Float64}, mwil1::multiMW, u1::Vector{Int}, mwil2::multiMW, u2::Vector{Int})
	if sum(abs.(zeta) .> LIMITETHRESHOLD) != 0
		return LIMITE
	end
	params = Array{Vector{Float64}}(undef, size(zeta)[1])
	for i in 1:size(zeta)[1] 
		params[i] = zeros(Float64, 2) 
		if zeta[i] < 0 
			parms[i][2] = -zeta
		else
			params[i][1] = zeta
		end
	end
	return (negpdf(params, mwil1, u1, mwil2, u2))
end

function estimate(n::Vector{Int}, u::Vector{Int}, exact::Bool)
	mwil = multiMW(n, exact)
	estimate(mwil, u)
end

function estimate(mwil::multiMW, u::Vector{Int})
	params = Array{Vector{Float64}}(undef, size(zeta)[1])
	for i in 1:size(u)[1] 
		params[i] = zeros(Float64, 2) 
		if u[i] == 0
			params[i] = [LIMITE, 0.0]
		else
			if u[i] == maximum(mwil, i)
				params[i] = [0.0, LIMITE]
			end
		end
	end
	zeta = zeros(Float64, size(mwil.n)[1]-1)
	initial_x = zero(Float64, size(zeta)[1])
	lower = zero(Float64, size(zeta)[1])
	upper = zero(Float64, size(zeta)[1])
	for i in 1:size(zeta)[1]
		initial_x[i] = 0.0
		lower[i] = -LIMITE
		upper[i] = LIMITE
	end
	optimize(f, lower, upper, initial_x, NelderMead())
	for i in 1:size(res.minimizer)[1]
		if (abs(res.minimizer[i]) < 0.00000001)
			zeta[i] = 0.0
		else
			zeta[i] = res.minimizer[i]
		end
		if zeta[i] < 0.0
			if zeta[i] < -LIMITETHRESHOLD
				params[i][2] = LIMITE
			else
				params[i][2] = - zeta[i]
			end
		else
			if zeta[i] > LIMITETHRESHOLD
				params[i][1] = LIMITE
			else
				params[i][1] = zeta[i]
			end
		end
	end
	return(params)
end
#=
function estimate(wil::uniMW, Us::Vector{Int})
	params = Matrix{Float64}(undef, size(Us)[1], 2)
	i = 1
	for U in Us
		param = estimate(wil, U)
		params[i,1] = param[1]
		params[i,2] = param[2]
	end
	return params
end

function estimate(n1::Int, m1::Int, U1::Int, n2::Int, m2::Int, U2::Int)
	wil1 = uniMW(n1, m1)
	wil2 = uniMW(n2, m2)
	return estimate(wil1, U1, wil2, U2)
end

function estimate(wil1::uniMW, U1::Int, wil2::uniMW, U2::Int)
	zeta = 0.0
	res = optimize(zeta -> altpdf(zeta, wil1, U1, wil2, U2), -LIMITE , LIMITE) 
	if (abs(res.minimizer) < 0.00000001)
		zeta = 0.0
	else
		zeta = res.minimizer
	end
	param = [0.0, 0.0]
	if zeta < 0.0
		if zeta < -LIMITETHRESHOLD
			param[2] = LIMITE
		else
			param[2] = - zeta
		end
	else
		if zeta > LIMITETHRESHOLD
			param[1] = LIMITE
		else
			param[1] = zeta
		end
	end
	return(param)
end
=#

#
# Simulation functions
#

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
