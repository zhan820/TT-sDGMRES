from plot_four_suite import report, json, Path
root=Path(__file__).resolve().parents[1]
report(json.loads((root/'records.json').read_text(encoding='utf8')),root/'plots')
