from monitoring.ulb_drift import psi
def test_distribution_shift():
    assert psi(list(range(100)),list(range(100)))["psi"]==0
    assert psi(list(range(100)),list(range(100,200)))["status"]=="review"
def test_missing():
    assert psi([1,2,3],[float("nan")])["status"]=="insufficient_data"
    assert psi([1]*100,[1]*90+[float("nan")]*10)["status"]=="review"
def test_constant():
    assert psi([1]*100,[1]*100)["psi"]==0
