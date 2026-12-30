# Vega Compute

- Proceed in verifiable increments. Before every functional change, define the cases, write the tests, and observe the expected failure. Implement the minimum necessary, rerun the tests, and refactor with a green suite.
- Apply SOLID by separating computation, measurement, backend choice, and persistence. Keep NumPy as the base dependency and import GPU dependencies only in the paths that need them.
- Use agents for independent verification and targeted reviews. Avoid concurrent benchmarks on the same machine. Consult the primary technical sources for uncertain APIs and record the references.
- Before the next step, run pytest, Ruff check and format --check, and Pyright with the local venv. For GPU code, verify on hardware as well, declare any skipped tests, and record the results in the plan.
- Keep the raw samples free of private data. Separate kernel duration, synchronized time with full readback, and application cost. Keep the experimental profiles separate from the active ones.
- Never commit or publish without an explicit request.
- The repository must not reference the owner's other private projects; only the open project fft may be linked. One exception, allowed by the owner: the function `analyze_river` may be cited as an example, with no more than a vague description of its project and nothing about where the owner lives.
