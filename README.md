# Corank Bounds and Hodge Classes in Bilinear Complete Intersections

Daniel Ayomide Shittu, Rowan University

[Preprint PDF](output/pdf/hodge.pdf) · [LaTeX source](papers/hodge/hodge.tex) · [Zenodo preprint](https://doi.org/10.5281/zenodo.24773888)

For a smooth complete intersection of $2m$ bilinear equations in
$\mathbb P^{2m-1}\times\mathbb P^{2m-1}$, the associated matrix pencil has
at most $\binom{3m-1}{m}$ directions of corank $m$. This theorem
uses the primitive intersection pairing of the projective kernel fibers
and applies to arbitrary complex matrices.

The paper also presents computer-assisted constructions of symmetric
marked fourfold families with 19 and 22 corank-three directions. It gives
an argument for very general rational middle Hodge ranks 22 and 25,
respectively. The characteristic-zero marked deformation and relative
residue comparison are written out for specialist review.

## Replay the finite checks

Use Python 3 with NumPy and SymPy.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy sympy
./verify.sh
~~~

The replay reconstructs the marked normal equations, the first-order
deformations, and all 14,175 quadratic Segre relations. It independently
checks the stored Segre and first-order residual inverse minors.
The file `all18.npz` retains its archival name and contains 19 marks.

| Marks | Segre rank | Even rank | Base odd rank | Odd residual rank |
| ---: | ---: | ---: | ---: | ---: |
| 19 | 171 | 1,711 | 1,034 | 11 |
| 22 | 231 | 1,771 | 1,188 | 22 |

The witnesses and replay logic come from the author's
`QuietCollisionHodgeBundleV12`. The period calculation uses integer
accumulators in its modular elimination. The individual finite checks
are described in the paper's appendix.

## Build the PDF

~~~sh
tectonic --outdir output/pdf papers/hodge/hodge.tex
~~~

## Acknowledgments and license

ChatGPT (web, OpenAI), Gemini Neon (Google), and OpenAI Codex assisted
during the project. The preprint contains the AI disclosure.

The paper and data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The verification code is available under the [MIT License](LICENSE).
