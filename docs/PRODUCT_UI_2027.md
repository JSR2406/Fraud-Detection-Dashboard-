# FraudShield — risk intelligence workbench

The approved VentureOS V2 benchmark was adapted into a domain-specific, original analyst workspace. It is not the VentureOS design or stack.

## Design and scope
- Custom vector shield with a signal trace, native favicon, editorial workbench hero, slate surfaces, warm amber emphasis, readable chart series and visible keyboard focus. The signal glyph is explicitly illustrative, not a live feed. No external fonts or JS animation packages.
- Actual dataset-source warning, separate model-artifact detection and validity, safe failure when source is missing without silent synthetic fallback, native linked workflow entry points, calculated summary metrics, labeled distributions, segment sample sizes with rates and native filtered sample tables.
- Scoring stays advisory-only, with actual underlying trusted artifact and API behavior preserved. No new payment, transaction action, model, automatic approval, risk claim, training, or real-data promotion. Real-mode home table avoids raw identifiers; synthetic example retains inspection functionality. Existing inference and model-training code is unchanged apart from presentation colors.
- Shared palette and responsive stacking apply to the existing Streamlit pages, including customer intelligence. The project retains its real architecture.
- Inspiration: [Stripe Radar](https://stripe.com/in/radar) for distinguishing risk evidence from decisions, [Sift's explainability approach](https://sift.com/blog/lost-transparency-blackbox-ml-and-other-hidden-risks-of-outsourced-fraud-solutions/) for showing the most relevant evidence first. No brand assets, claims, or third-party code adopted.

## Verify
```sh
python -m pip install -r requirements.txt pytest
python -m pytest tests/test_dashboard_smoke.py tests/test_anomaly_demo.py -q
python -m py_compile app.py src/styles.py src/visualizations.py pages/*.py
FRAUD_DATA_MODE=demo streamlit run app.py
```

Use a locally generated trusted demo artifact only for isolated scoring tests. Never upload production transaction files to an unreviewed deployment. The previous anomaly comparison is unchanged; this UI revision does not claim real-world accuracy or release a model. A local browser flow is not evidence of hosted access or production readiness.
