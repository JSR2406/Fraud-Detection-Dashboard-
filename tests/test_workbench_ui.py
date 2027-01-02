"""Streamlit framework-native smoke tests on synthetic rows only."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]

def test_workbench_loads_demo_and_filters_records():
    # Current test run uses configured demo environment. Do not open real files.
    import fraud_ml.config as cfg
    from src.data_loader import load_data
    from dataclasses import replace
    from unittest.mock import patch
    import src.data_loader as data_loader
    demo_settings=replace(cfg.settings,data_mode='demo',artifact_path=ROOT/'nonexistent-review-artifact.joblib')
    load_data.clear()
    with patch.object(cfg,'settings',demo_settings), patch.object(data_loader,'settings',demo_settings):
        view=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
        assert not view.exception
        assert any('SYNTHETIC DATA IN USE' in warning.value for warning in view.warning)
        assert any(m.label=='Labeled transactions' and m.value=='5,000' for m in view.metric)
        assert any(m.label=='Fraud-labeled share' for m in view.metric)
        option=next(c for c in view.checkbox if c.label=='Fraud-labeled records only')
        option.set_value(True).run()
        assert not view.exception
        assert any('Displayed source:' in item.value for item in view.caption)
    load_data.clear()
