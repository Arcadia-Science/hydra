.PHONY: test lint typecheck clean networks part1-data part2-data part3-data part3-floors all-data pub-check

test:
	pytest

lint:
	ruff check src tests pub1 scripts

typecheck:
	mypy src

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

PY ?= python

# the Part 2 boolean networks, into outputs/pub1/networks/ (Phase 3 reads Phase 2's output); tests/test_generate_networks.py
# checks them against src/hydra_jacobian/data/boolean_networks/
networks:
	$(PY) -m pub1.part2_boolean.generate_networks.generate_redundancy_phase2
	$(PY) -m pub1.part2_boolean.generate_networks.generate_redundancy_phase3
	$(PY) -m pub1.part2_boolean.generate_networks.generate_redundancy_phase3_extended
	$(PY) -m pub1.part2_boolean.generate_networks.generate_phase3_function_isolation
	$(PY) -m pub1.part2_boolean.generate_networks.generate_phase3_relabel_sanity

part1-data:
	$(PY) -m pub1.part1_xnor.fig2_data
	$(PY) -m pub1.part1_xnor.fig3_data
	$(PY) -m pub1.part1_xnor.fig4_data
	$(PY) -m pub1.part1_xnor.fig2_plot
	$(PY) -m pub1.part1_xnor.fig3_plot
	$(PY) -m pub1.part1_xnor.fig4_plot

part2-data:
	$(PY) -m pub1.part2_boolean.fig5_data
	$(PY) -m pub1.part2_boolean.fig5_plot
	$(PY) -m pub1.part2_boolean.network_floors
	$(PY) -m pub1.part2_boolean.fig6_data.export
	$(PY) -m pub1.part2_boolean.fig6_data.export_duplicate_ablation
	$(PY) -m pub1.part2_boolean.fig6_data.plot
	$(PY) -m pub1.part2_boolean.fig7_data.export
	$(PY) -m pub1.part2_boolean.fig7_data.plot
	$(PY) -m pub1.part2_boolean.fig8_data.export
	$(PY) -m pub1.part2_boolean.fig8_data.plot
	$(PY) -m pub1.part2_boolean.table1_data

part3-data:
	$(PY) -m pub1.part3_ablation.fig9_data
	$(PY) -m pub1.part3_ablation.fig9_plot
	$(PY) -m pub1.part3_ablation.fig10_11_12_data.export
	$(PY) -m pub1.part3_ablation.fig10_11_12_data.export_orthogonal_overturn
	$(PY) -m pub1.part3_ablation.fig10_11_12_data.plot

# not in all-data or pub-check (about 15 min); tests/test_pub_claims.py skips its claims until it has run
part3-floors:
	$(PY) -m pub1.part3_ablation.ablation_floors

all-data: part1-data part2-data part3-data

pub-check: all-data
	pytest tests/test_pub_claims.py
