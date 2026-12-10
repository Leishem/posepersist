.PHONY: reproduce test lint

reproduce:
	conda run -n iaml python -m bench.freeze_phase4_fusion
	conda run -n iaml python -m bench.b1_agreement --limit 308
	conda run -n iaml python -m bench.b2_persistence --prolif-systems 120
	conda run -n iaml python -m bench.b3_pose_discrimination --limit 24
	conda run -n iaml python -m bench.b4_ablations
	conda run -n iaml python -m bench.b5_case_studies
	conda run -n iaml python -m bench.make_paper_numbers

test:
	conda run -n iaml python -m pytest -q

lint:
	conda run -n iaml ruff check .
