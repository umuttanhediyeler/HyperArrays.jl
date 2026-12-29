# Scientific Benchmarks

Run the isolated benchmark suite (keeps root `Project.toml` zero-dependency):

```bash
julia --project=benchmarks -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia -t auto --project=benchmarks benchmarks/bench_scientific.jl
```
