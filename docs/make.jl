using Documenter, HyperArrays

makedocs(
    sitename = "HyperArrays.jl",
    modules = [HyperArrays],
    authors = "Umut Guney and HyperArrays Contributors",
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://umuttanhediyeler.github.io/HyperArrays.jl/stable/",
    ),
    checkdocs = :none,
    pages = [
        "Home" => "index.md",
        "Theory, Error Semantics & Limits" => "theory_and_limits.md",
        "Benchmarks" => "benchmarks.md",
        "API Reference" => "api.md",
    ],
)

deploydocs(repo = "github.com/umuttanhediyeler/HyperArrays.jl.git", devbranch = "main")
